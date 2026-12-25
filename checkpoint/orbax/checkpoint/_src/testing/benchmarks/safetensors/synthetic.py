# Copyright 2026 The Orbax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Writes synthetic HuggingFace-style SafeTensors checkpoints for benchmarks.

The fixtures mimic a Llama-style decoder's tensor names, shapes and on-disk
order (sorted by name within each file, as the reference writer does, so the
small norm vectors sit between the large matrices), spread over several
files. The bytes are seeded random, so a misplaced or swapped byte range is
detected by a value check, and every run of the same arguments writes the
same files.

Optional extras exercise loader edge cases:

* `f8_scales`: one `F8_E8M0` block-scale tensor per layer, the dtype
  FP8/FP4 checkpoints store their scales in.
* `edge_tensors`: a zero-byte tensor, a scalar and a small tensor whose dims
  no mesh axis divides.
"""

from __future__ import annotations

import dataclasses
import json
import zlib

from etils import epath
import numpy as np
from orbax.checkpoint._src.testing.benchmarks.safetensors import st_format


@dataclasses.dataclass(frozen=True)
class ModelShape:
  """The dimensions of a Llama-style decoder."""

  num_layers: int
  hidden: int
  intermediate: int
  vocab: int
  kv_heads_dim: int  # Width of the K and V projections (GQA).


PRESETS: dict[str, ModelShape] = {
    # ~4 MiB; for unit tests.
    "tiny": ModelShape(
        num_layers=2, hidden=128, intermediate=512, vocab=1024, kv_heads_dim=32
    ),
    # ~2.5 GiB in BF16.
    "llama3-1b": ModelShape(
        num_layers=16,
        hidden=2048,
        intermediate=8192,
        vocab=128256,
        kv_heads_dim=512,
    ),
    # ~15 GiB in BF16.
    "llama3-8b": ModelShape(
        num_layers=32,
        hidden=4096,
        intermediate=14336,
        vocab=128256,
        kv_heads_dim=1024,
    ),
}

# Elements per `F8_E8M0` block scale (the MX block size).
_SCALE_BLOCK = 32


def _layer_tensors(
    i: int, m: ModelShape, dtype: str, f8_scales: bool
) -> list[st_format.TensorSpec]:
  """Returns the parameter and optional scale specs for one decoder layer."""
  p = f"model.layers.{i}."
  h, inter, kv = m.hidden, m.intermediate, m.kv_heads_dim
  specs = [
      st_format.TensorSpec(p + "input_layernorm.weight", dtype, (h,)),
      st_format.TensorSpec(p + "post_attention_layernorm.weight", dtype, (h,)),
      st_format.TensorSpec(p + "self_attn.q_proj.weight", dtype, (h, h)),
      st_format.TensorSpec(p + "self_attn.k_proj.weight", dtype, (kv, h)),
      st_format.TensorSpec(p + "self_attn.v_proj.weight", dtype, (kv, h)),
      st_format.TensorSpec(p + "self_attn.o_proj.weight", dtype, (h, h)),
      st_format.TensorSpec(p + "mlp.gate_proj.weight", dtype, (inter, h)),
      st_format.TensorSpec(p + "mlp.up_proj.weight", dtype, (inter, h)),
      st_format.TensorSpec(p + "mlp.down_proj.weight", dtype, (h, inter)),
  ]
  if f8_scales:
    specs.append(
        st_format.TensorSpec(
            p + "mlp.down_proj.weight_scale",
            "F8_E8M0",
            (h, inter // _SCALE_BLOCK),
        )
    )
  return specs


def _seeded_bytes(seed: int, spec: st_format.TensorSpec) -> bytes:
  # Stable across processes (unlike `hash`), and distinct per tensor.
  rng = np.random.default_rng([seed, zlib.crc32(spec.name.encode())])
  return rng.bytes(spec.nbytes)


def write_checkpoint(
    out_dir: epath.Path,
    preset: str,
    *,
    num_files: int = 2,
    dtype: str = "BF16",
    f8_scales: bool = False,
    edge_tensors: bool = False,
    seed: int = 0,
) -> list[epath.Path]:
  """Writes a synthetic checkpoint as `model-0000k-of-0000n.safetensors`.

  Layers are split into `num_files` contiguous groups; the embedding goes to
  the first file and the final norm and LM head to the last, as HuggingFace
  sharded checkpoints do. A `model.safetensors.index.json` is written too.

  Args:
    out_dir: Directory to write into (created if missing).
    preset: A key of `PRESETS`.
    num_files: Number of `.safetensors` files.
    dtype: SafeTensors dtype string of the weights.
    f8_scales: Whether to add an `F8_E8M0` block-scale tensor per layer.
    edge_tensors: Whether to add a zero-byte, a scalar and an indivisible tensor
      to the last file.
    seed: Seed of the random tensor bytes.

  Returns:
    The files written, in order.
  """
  m = PRESETS[preset]
  if not 1 <= num_files <= m.num_layers:
    raise ValueError(f"num_files must be in [1, {m.num_layers}].")
  groups: list[list[st_format.TensorSpec]] = [[] for _ in range(num_files)]
  for i in range(m.num_layers):
    groups[i * num_files // m.num_layers].extend(
        _layer_tensors(i, m, dtype, f8_scales)
    )
  groups[0].append(
      st_format.TensorSpec(
          "model.embed_tokens.weight", dtype, (m.vocab, m.hidden)
      )
  )
  groups[-1].append(
      st_format.TensorSpec("model.norm.weight", dtype, (m.hidden,))
  )
  groups[-1].append(
      st_format.TensorSpec("lm_head.weight", dtype, (m.vocab, m.hidden))
  )
  if edge_tensors:
    groups[-1] += [
        st_format.TensorSpec("extra.empty", dtype, (0, 64)),
        st_format.TensorSpec("extra.scalar", "F32", ()),
        st_format.TensorSpec("extra.indivisible", "F32", (7, 3)),
    ]
  out_dir.mkdir(parents=True, exist_ok=True)
  written: list[epath.Path] = []
  weight_map: dict[str, str] = {}
  total = 0
  for k, group in enumerate(groups):
    group.sort(key=lambda t: t.name)
    path = out_dir / f"model-{k + 1:05d}-of-{num_files:05d}.safetensors"
    st_format.write_file(
        path,
        group,
        lambda t: _seeded_bytes(seed, t),
        metadata={"format": "pt"},
    )
    written.append(path)
    for t in group:
      weight_map[t.name] = path.name
      total += t.nbytes
  (out_dir / "model.safetensors.index.json").write_text(
      json.dumps(
          {"metadata": {"total_size": total}, "weight_map": weight_map},
          indent=2,
      )
  )
  return written
