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

r"""One-shot prep for the safetensors load benchmark: stage a model + spec.

Downloads a model from the HF Hub (`--repo`), reads an already-staged copy
(`--local-dir`, may be `gs://`) or writes a seeded synthetic Llama-style one
(`--synthetic=<preset>` into `--download_dir`, see `synthetic.py`), then
optionally mirrors it to GCS (`--gcs`) and optionally writes the per-tensor
sharding JSON the benchmark consumes (`--sharding-out`, one `--strategy` per
run). Example:

  # Or run via python command:
  #   python -m orbax.checkpoint._src.testing.benchmarks.safetensors.prepare \\
      --repo mistralai/Mistral-7B-v0.1 \\
      --gcs gs://orbax-benchmarks/fixtures/mistral7b/ \\
      --axis-size 8 --strategy fsdp \\
      --sharding-out gs://orbax-benchmarks/sharding/mistral7b_fsdp8.json

  # A local multi-file fixture, no network needed:
  #   prepare --synthetic=tiny --download_dir=$ROOT/tiny \\
  #       --axis-size 8 --strategy tp_inner \\
  #       --sharding-out $ROOT/tiny_tp8.json

Needs `huggingface_hub` for `--repo` (plus `HF_TOKEN` for gated models) and an
authenticated `gcloud` storage for `--gcs`.
"""

from __future__ import annotations

import json
import subprocess
import tempfile

from absl import app
from absl import flags
from etils import epath
from orbax.checkpoint._src.testing.benchmarks.safetensors import st_format
from orbax.checkpoint._src.testing.benchmarks.safetensors import synthetic

# Keep the preparation API available without importing CLI flags in the matrix.
build_config = st_format.build_config


def _snapshot_download(repo_id: str, dest: epath.Path) -> epath.Path:
  """Downloads a repo's `*.safetensors` (+ index) from the HF Hub to `dest`."""
  try:
    import huggingface_hub as hf_hub  # pylint: disable=g-import-not-at-top
  except ImportError as e:
    raise SystemExit(
        "huggingface_hub is required for --repo; install with "
        "`pip install huggingface_hub`."
    ) from e
  return epath.Path(
      hf_hub.snapshot_download(  # pyrefly: ignore[no-matching-overload]
          repo_id=repo_id,
          local_dir=dest,
          allow_patterns=["*.safetensors", "*.safetensors.index.json"],
      )
  )


def _mirror_to_gcs(local_dir: epath.Path, gcs_uri: str) -> None:
  """Mirrors a model dir to GCS via `gcloud storage rsync` (idempotent)."""
  subprocess.run(
      [
          "gcloud",
          "storage",
          "rsync",
          str(local_dir),
          gcs_uri,
          "-r",
      ],
      check=True,
  )




def _write_sharding(
    model_dir: epath.Path, axis_size: int, strategy: str, out: str
) -> int:
  """Builds the sharding config from `model_dir` and writes it to `out`."""
  cfg = build_config(model_dir, axis_size, strategy)
  dest = epath.Path(out)
  if dest.parent and "://" not in out:
    dest.parent.mkdir(parents=True, exist_ok=True)
  dest.write_text(json.dumps(cfg, indent=2))
  return len(cfg)


_REPO = flags.DEFINE_string("repo", None, "HF Hub repo id to download.")
_LOCAL_DIR = flags.DEFINE_string(
    "local_dir",
    None,
    "Already-staged model dir (local or gs://) to read instead.",
)
_GCS = flags.DEFINE_string(
    "gcs", None, "Mirror the model's safetensors to this gs:// bucket."
)
_SHARDING_OUT = flags.DEFINE_string(
    "sharding-out", None, "Write the sharding JSON here (local or gs://)."
)
_AXIS_SIZE = flags.DEFINE_integer(
    "axis-size",
    None,
    "Mesh axis size (= participating devices); needs --sharding-out.",
)
_STRATEGY = flags.DEFINE_enum(
    "strategy",
    "fsdp",
    ["fsdp", "tp_inner", "hsdp"],
    "fsdp splits dim 0; tp_inner splits the last dim; hsdp replicates across"
    " rows.",
)
_DOWNLOAD_DIR = flags.DEFINE_string(
    "download_dir",
    None,
    "Keep the --repo download here instead of a temp dir; where --synthetic"
    " writes.",
)
_SYNTHETIC = flags.DEFINE_enum(
    "synthetic",
    None,
    sorted(synthetic.PRESETS),
    "Write a seeded synthetic Llama-style checkpoint of this size into"
    " --download_dir instead of downloading one.",
)
_SYNTHETIC_FILES = flags.DEFINE_integer(
    "synthetic_files", 2, "Number of files --synthetic writes."
)
_SYNTHETIC_F8_SCALES = flags.DEFINE_bool(
    "synthetic_f8_scales",
    False,
    "Add an F8_E8M0 block-scale tensor per layer to --synthetic.",
)
_SYNTHETIC_EDGE_TENSORS = flags.DEFINE_bool(
    "synthetic_edge_tensors",
    False,
    "Add a zero-byte, a scalar and an indivisible tensor to --synthetic.",
)
_SYNTHETIC_SEED = flags.DEFINE_integer(
    "synthetic_seed", 0, "Seed of the --synthetic tensor bytes."
)

flags.mark_flags_as_mutual_exclusive(
    ["repo", "local_dir", "synthetic"], required=True
)


def _validate_flags() -> None:
  """Rejects conflicting destinations and incomplete preparation requests."""
  is_mirroring = bool(_GCS.value)
  if not is_mirroring and not _SHARDING_OUT.value and not _SYNTHETIC.value:
    raise app.UsageError("nothing to do: pass --gcs and/or --sharding_out.")
  if _SHARDING_OUT.value and _AXIS_SIZE.value is None:
    raise app.UsageError("--sharding_out requires --axis_size.")
  if _SYNTHETIC.value and not _DOWNLOAD_DIR.value:
    raise app.UsageError("--synthetic requires --download_dir.")


def main(argv: list[str]) -> None:
  del argv  # Unused; inputs come from flags.
  _validate_flags()

  def _run(model_dir: epath.Path) -> None:
    if _GCS.value and model_dir != epath.Path(_GCS.value):
      print(f">>> Mirroring {model_dir} -> {_GCS.value}")
      _mirror_to_gcs(model_dir, _GCS.value)
    if _SHARDING_OUT.value:
      n = _write_sharding(
          model_dir, _AXIS_SIZE.value, _STRATEGY.value, _SHARDING_OUT.value  # pyrefly: ignore[bad-argument-type]
      )
      print(f">>> Wrote {n} tensor entries to {_SHARDING_OUT.value}")

  if _SYNTHETIC.value:
    dest = epath.Path(_DOWNLOAD_DIR.value)  # pyrefly: ignore[bad-argument-type]
    written = synthetic.write_checkpoint(
        dest,
        _SYNTHETIC.value,
        num_files=_SYNTHETIC_FILES.value,
        f8_scales=_SYNTHETIC_F8_SCALES.value,
        edge_tensors=_SYNTHETIC_EDGE_TENSORS.value,
        seed=_SYNTHETIC_SEED.value,
    )
    print(f">>> Wrote {len(written)} synthetic files to {dest}")
    _run(dest)
  elif _REPO.value:
    if _DOWNLOAD_DIR.value:
      dest = epath.Path(_DOWNLOAD_DIR.value)
    else:
      model_slug = _REPO.value.replace("/", "--")
      dest = (
          epath.Path(tempfile.gettempdir())
          / "safetensors-prepare-model"
          / model_slug
      )
    _run(_snapshot_download(_REPO.value, dest))
  else:
    _run(epath.Path(_LOCAL_DIR.value))  # pyrefly: ignore[bad-argument-type]


if __name__ == "__main__":
  app.run(main)
