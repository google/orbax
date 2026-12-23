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

"""Minimal SafeTensors file format helpers for the benchmark tooling.

Deliberately independent of Orbax's `SafetensorsLayout`: the benchmark uses
these to write synthetic fixtures and to check what the loader returned
against the file's bytes, so they must not share the loader's planning or
reading code.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
import dataclasses
import json
import math
import struct
from typing import Any, IO

from etils import epath
import ml_dtypes
import numpy as np

# u64 little-endian header length, then that many bytes of JSON.
HEADER_LEN_BYTES = 8

# SafeTensors dtype string -> numpy dtype.
DTYPES: dict[str, np.dtype] = {
    "BOOL": np.dtype(np.bool_),
    "I8": np.dtype(np.int8),
    "U8": np.dtype(np.uint8),
    "I16": np.dtype(np.int16),
    "U16": np.dtype(np.uint16),
    "I32": np.dtype(np.int32),
    "U32": np.dtype(np.uint32),
    "I64": np.dtype(np.int64),
    "U64": np.dtype(np.uint64),
    "F16": np.dtype(np.float16),
    "F32": np.dtype(np.float32),
    "F64": np.dtype(np.float64),
    "BF16": np.dtype(ml_dtypes.bfloat16),
    "F8_E5M2": np.dtype(ml_dtypes.float8_e5m2),
    "F8_E4M3": np.dtype(ml_dtypes.float8_e4m3fn),
    "F8_E8M0": np.dtype(ml_dtypes.float8_e8m0fnu),
}


def read_header(path: epath.Path) -> tuple[dict[str, Any], int]:
  """Returns a file's JSON header and the byte offset of its data section."""
  with path.open("rb") as f:
    (header_len,) = struct.unpack("<Q", f.read(HEADER_LEN_BYTES))
    if header_len > 100_000_000:
      raise ValueError(f"Oversized SafeTensors header in {path}.")
    return json.loads(f.read(header_len)), HEADER_LEN_BYTES + header_len


def read_tensor(
    path: epath.Path, info: dict[str, Any], data_start: int
) -> np.ndarray:
  """Reads one whole tensor with a single plain read, as its numpy dtype."""
  with path.open("rb") as stream:
    return read_from_stream(stream, info, data_start)


def read_from_stream(
    stream: IO[bytes], info: dict[str, Any], data_start: int
) -> np.ndarray:
  """Reads a tensor from a file kept open across all its tensors."""
  begin, end = info["data_offsets"]
  dtype = DTYPES[info["dtype"]]
  if (
      not 0 <= begin <= end
      or end - begin != math.prod(info["shape"]) * dtype.itemsize
  ):
    raise ValueError(f"Invalid offsets: {begin}, {end}.")
  stream.seek(data_start + begin)
  data = stream.read(end - begin)
  if len(data) != end - begin:
    raise EOFError(f"File ends inside tensor at byte {data_start + begin}.")
  return np.frombuffer(data, dtype=dtype).reshape(info["shape"])


@dataclasses.dataclass(frozen=True)
class TensorSpec:
  """One tensor of a file to write: its name, dtype string and shape."""

  name: str
  dtype: str
  shape: tuple[int, ...]

  @property
  def nbytes(self) -> int:
    return math.prod(self.shape) * DTYPES[self.dtype].itemsize


def write_file(
    path: epath.Path,
    tensors: Sequence[TensorSpec],
    fill: Callable[[TensorSpec], bytes],
    metadata: dict[str, str] | None = None,
) -> None:
  """Writes a SafeTensors file, streaming one tensor's bytes at a time.

  Tensors are laid out in the given order. The header is padded with spaces
  to a multiple of 8 bytes, as the reference implementation does.

  Args:
    path: The file to write.
    tensors: The tensors, in file order.
    fill: Returns a tensor's `nbytes` bytes.
    metadata: Optional `__metadata__` string map.
  """
  header: dict[str, Any] = {}
  if metadata:
    header["__metadata__"] = metadata
  offset = 0
  for t in tensors:
    header[t.name] = {
        "dtype": t.dtype,
        "shape": list(t.shape),
        "data_offsets": [offset, offset + t.nbytes],
    }
    offset += t.nbytes
  header_bytes = json.dumps(header, separators=(",", ":")).encode()
  header_bytes += b" " * (-len(header_bytes) % 8)
  with path.open("wb") as f:
    f.write(struct.pack("<Q", len(header_bytes)))
    f.write(header_bytes)
    for t in tensors:
      data = fill(t)
      if len(data) != t.nbytes:
        raise ValueError(f"fill({t.name}) returned {len(data)} bytes.")
      f.write(data)


def files(path: epath.Path) -> Iterable[epath.Path]:
  """Returns the `.safetensors` files at `path` (a file or a directory)."""
  if path.is_dir():
    return sorted(path.glob("*.safetensors"))
  return [path]


def sharding(
    shape: Sequence[int], axis_size: int, strategy: str
) -> dict[str, Any]:
  """Returns a target mesh and partition spec; replicate indivisible leaves."""
  if strategy not in ("fsdp", "tp_inner", "hsdp") or axis_size < 1:
    raise ValueError(
        f"Invalid strategy {strategy!r} or device count {axis_size}."
    )
  axis = "tp" if strategy == "tp_inner" else "fsdp"
  dim = -1 if axis == "tp" else 0
  if strategy == "hsdp":
    if axis_size < 4 or axis_size % 2:
      raise ValueError("HSDP needs an even device count of at least four.")
    # A [2, 8] mesh requires splitting a physical axis on a 4x4 TPU.
    # Preserve both physical axes for square topologies.
    side = math.isqrt(axis_size)
    replicas = side if side**2 == axis_size else 2
    axis_size //= replicas
    mesh = {"shape": [replicas, axis_size], "axes": ["replica", axis]}
  else:
    mesh = {"shape": [axis_size], "axes": [axis]}
  spec: list[str | None] = [None] * len(shape)
  if len(shape) >= 2 and shape[dim] % axis_size == 0:
    spec[dim] = axis
  return {"mesh": mesh, "spec": spec}


def build_config(
    model_dir: epath.Path, axis_size: int, strategy: str
) -> dict[str, Any]:
  """Builds the `{name: {shape, dtype, sharding}}` map for every tensor.

  Args:
    model_dir: Directory of `*.safetensors` files (local or `gs://`).
    axis_size: Total number of devices, including replicas.
    strategy: One of fsdp, tp_inner or hsdp.

  Returns:
    The sharding-config map `get_abstract_state_from_sharding_config` consumes.

  Raises:
    ValueError: If `strategy` is unknown, no tensors are found, or a dtype is
      unsupported.
  """
  paths = list(files(model_dir))
  if not paths:
    raise ValueError(
        f"No `.safetensors` files found under {model_dir}. A cached HF model "
        "lives under $HF_HOME/hub/models--<org>--<repo>/snapshots/<sha>/."
    )
  out: dict[str, dict[str, Any]] = {}
  for f in paths:
    for name, info in read_header(f)[0].items():
      if name == "__metadata__":
        continue
      if name in out:
        raise ValueError(
            f"Tensor {name!r} appears in more than one file under {model_dir}; "
            "check the model's index file."
        )
      dtype = info["dtype"]
      if dtype not in DTYPES:
        raise ValueError(
            f"Tensor {name!r} has unsupported dtype {dtype!r}; supported: "
            + ", ".join(sorted(DTYPES))
        )
      shape = list(info["shape"])
      out[name] = {
          "shape": shape,
          # numpy/ml_dtypes names are the ones jnp.dtype() accepts.
          "dtype": DTYPES[dtype].name,
          "sharding": sharding(shape, axis_size, strategy),
      }
  return out
