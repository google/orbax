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

"""Defines `SafetensorsLayout`, the handler for Safetensors checkpoints.

Loading is driven by the target sharding: each process resolves which shards of
each tensor its own devices need, maps those shards to byte ranges in the file,
and reads exactly those ranges. There is no cross-process communication and no
XLA compilation -- resharding happens purely through which bytes each process
reads. This mirrors how the v0 array deserializer
(`_src/serialization/serialization.py`) drives reads from
`jax.sharding.Sharding.devices_indices_map`, with hand-computed byte ranges
standing in for TensorStore's chunk index.

Byte runs from every tensor a process needs in one file are coalesced under a
bounded-over-read policy: a `max_over_read_ratio` cap on
`block_size / needed_bytes`. By default the cap is picked per file from the
planned runs themselves -- no over-read when the sharding already maps to few
contiguous reads, whole-span reads when the plan would otherwise fragment
into a very large number of small strided requests (a warning then reports
the over-read cost of that sharding). Each coalesced block is then split at a
fixed chunk size and the chunks are read concurrently, with total in-flight
bytes bounded by the shared restore budget
(`MemoryOptions.read_concurrent_bytes`). Peak host memory beyond the
destination shard buffers is bounded at that budget regardless of block,
shard, or file size, while a block larger than one chunk -- the single-host
whole-file case especially -- is fetched as parallel ranged reads instead of
one long single-stream read. As each file's reads complete, its tensors are
assembled into `jax.Array`s and their host buffers released while other files
are still reading.
"""

import asyncio
import atexit
import collections
from collections.abc import Awaitable, Callable, Sequence
from concurrent import futures
import dataclasses
import json
import math
import os
import threading
import time
from typing import Any, NamedTuple, cast
import urllib.parse

from absl import logging
import humanize
import jax
import jax.numpy as jnp
import numpy as np
from orbax.checkpoint.experimental.v1._src.context import context as context_lib
from orbax.checkpoint.experimental.v1._src.layout import checkpoint_layout
from orbax.checkpoint.experimental.v1._src.metadata import types as metadata_types
from orbax.checkpoint.experimental.v1._src.path import types
from orbax.checkpoint.v0._src.arrays import numpy_utils
from orbax.checkpoint.v0._src.arrays import types as arrays_types
from orbax.checkpoint.v0._src.multihost import multihost
from orbax.checkpoint.v0._src.path import async_path
from orbax.checkpoint.v0._src.path import fs_probe
from orbax.checkpoint.v0._src.path import utils as path_utils
from orbax.checkpoint.v0._src.serialization import limits
from orbax.checkpoint.v0._src.tree import utils as tree_utils

CheckpointLayout = checkpoint_layout.CheckpointLayout
InvalidLayoutError = checkpoint_layout.InvalidLayoutError
Path = types.Path
Checkpointable = checkpoint_layout.Checkpointable
AbstractCheckpointable = checkpoint_layout.AbstractCheckpointable

HEADER_NUM_BYTES = 8
SAFETENSORS_SUFFIX = ".safetensors"


async def matches_markers(index: fs_probe.DirectoryIndex) -> bool:
  """Returns whether `index` shows discriminating markers of this layout."""
  if not index.exists():
    return False
  return index.path().suffix == SAFETENSORS_SUFFIX or bool(
      index.with_suffix(SAFETENSORS_SUFFIX)
  )


# Read-planning defaults. `SafetensorsOptions` overrides the over-read ratio
# (`max_over_read_ratio`) and the chunk size (`read_chunk_bytes`); the
# in-flight budget comes from `MemoryOptions.read_concurrent_bytes`.
#
# With `max_over_read_ratio` unset, each file's ratio is picked from its
# planned runs (`_auto_over_read_ratio`): 1.0 when coalescing at the gap floor
# already leaves at most this many reads -- large contiguous shards gain
# nothing from over-reading -- and the file's `span / needed` otherwise, which
# collapses a fragmented (strided inner-dim) plan into whole-span reads
# instead of an unbounded number of small requests.
_AUTO_MAX_READS_PER_FILE = 1024
# Always coalesce runs separated by less than this gap, regardless of the
# over-read ratio. Below roughly a page the per-read overhead -- a syscall
# locally, an RTT on object storage -- dwarfs the cost of reading the gap, so a
# strict ratio would otherwise shatter tiny strided reads into many microscopic
# requests. Larger gaps stay governed by `max_over_read_ratio`, where the
# read-count-vs-egress tradeoff is genuinely backend-dependent.
_DEFAULT_MIN_COALESCE_GAP = 4096  # one page
# `_DEFAULT_MAX_IN_FLIGHT_BYTES` caps total bytes the loader holds in flight
# across all concurrent reads in one load call. Chunks run concurrently up to
# the budget, so peak host memory beyond destination shard buffers is bounded
# at `max_in_flight_bytes` regardless of block, shard, or file size.
_DEFAULT_MAX_IN_FLIGHT_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
# Coalesced blocks are split at this size and the pieces are read
# concurrently (subject to the in-flight budget). One ranged read runs at
# single-stream throughput -- on object storage a small fraction of what
# concurrent range reads achieve -- so a large block is fetched as parallel
# chunks rather than one long read. Remote paths default to 32 MiB (up to 64
# concurrent streams under the 2 GiB budget) to saturate network storage, while
# local paths default to 128 MiB to keep per-request overhead negligible.
_DEFAULT_READ_CHUNK_BYTES = 128 * 1024 * 1024  # 128 MiB
_DEFAULT_REMOTE_READ_CHUNK_BYTES = 32 * 1024 * 1024  # 32 MiB
# Dedicated persistent thread pool size for blocking ranged chunk reads,
# avoiding asyncio's default `min(32, cpu_count + 4)` cap and per-loop pool
# creation across calls.
_DEFAULT_READ_THREADS = 64

_read_executor: futures.ThreadPoolExecutor | None = None
_read_executor_lock = threading.Lock()


def _shutdown_read_executor() -> None:
  """Shuts down and clears the shared read executor."""
  global _read_executor
  with _read_executor_lock:
    executor = _read_executor
    _read_executor = None
  if executor is not None:
    executor.shutdown(wait=False)


def _get_read_executor() -> futures.ThreadPoolExecutor:
  """Returns the lazy-initialized persistent executor for chunk reads."""
  global _read_executor
  executor = _read_executor
  if executor is not None:
    return executor
  with _read_executor_lock:
    if _read_executor is None:
      _read_executor = futures.ThreadPoolExecutor(
          max_workers=_DEFAULT_READ_THREADS,
          thread_name_prefix="orbax_safetensors_read",
      )
      atexit.register(_shutdown_read_executor)
    return _read_executor


def _is_remote_path(path: Path) -> bool:
  """Returns whether `path` refers to remote storage."""
  if path_utils.get_storage_type(path) != "other":
    return True
  scheme = urllib.parse.urlparse(os.fspath(path)).scheme
  return bool(scheme) and len(scheme) > 1


def _default_read_chunk_bytes(path: Path) -> int:
  """Returns the default ranged-read chunk size for `path`."""
  if _is_remote_path(path):
    return _DEFAULT_REMOTE_READ_CHUNK_BYTES
  return _DEFAULT_READ_CHUNK_BYTES


# Heavy over-read under the automatic ratio means the target sharding
# fragments the checkpoint's byte layout and whole spans were read to keep the
# request count bounded. Surface it so the extra bytes are diagnosable: the
# sharding, not the loader, is the thing to change. Over-read from gap-floor
# merges alone stays well below this.
_OVER_READ_WARN_RATIO = 1.5


def _get_dtypes() -> dict[str, Any]:
  """Returns the mapping from safetensor `dtype` strings to NumPy `dtypes`."""
  return {
      "BOOL": np.bool_,
      "I8": np.int8,
      "U8": np.uint8,
      "I16": np.int16,
      "U16": np.uint16,
      "I32": np.int32,
      "U32": np.uint32,
      "I64": np.int64,
      "U64": np.uint64,
      "F16": np.float16,
      "F32": np.float32,
      "F64": np.float64,
      "BF16": jnp.bfloat16,
      "F8_E5M2": jnp.float8_e5m2,
      "F8_E4M3": jnp.float8_e4m3fn,
      "F8_E8M0": jnp.float8_e8m0fnu,
  }


def _get_array_properties(info: dict[str, Any]) -> tuple[tuple[int, ...], Any]:
  """Parses shape and dtype from one tensor's safetensors header entry."""
  try:
    dtype = _get_dtypes()[info["dtype"]]
  except KeyError as e:
    raise ValueError(f"Unsupported dtype in SafeTensors header: {e}") from e
  return tuple(info["shape"]), dtype


async def _read_header(path: Path) -> tuple[dict[str, Any], int]:
  """Reads a safetensors header, returning it and the data-section offset."""
  async with async_path.open_file(path, mode="rb") as f:
    if not (size_bytes := cast(bytes, await f.read(HEADER_NUM_BYTES))):
      raise ValueError(f"Could not read header size from {path}.")
    header_size = int.from_bytes(size_bytes, byteorder="little")
    header_bytes = cast(bytes, await f.read(header_size))
    if len(header_bytes) != header_size:
      raise ValueError(f"Could not read header content from {path}.")
    return json.loads(header_bytes), HEADER_NUM_BYTES + header_size


async def _discover_files(path: Path) -> list[Path]:
  """Returns the `.safetensors` file(s) at `path` (a file or a directory)."""
  if await async_path.is_dir(path):
    return sorted(await async_path.glob(path, f"*{SAFETENSORS_SUFFIX}"))
  return [path]


@dataclasses.dataclass(frozen=True)
class _FileHeader:
  path: Path
  header: dict[str, Any]
  data_start: int
  length: int
  mtime: float


# Parsed headers by file path, with the `(length, mtime)` they were read at.
# Repeated loads of one checkpoint, such as one load per group of weights,
# then cost one `stat` per file instead of an open and two reads.
_HEADER_CACHE_MAX_FILES = 4096
_header_cache: collections.OrderedDict[
    str, tuple[tuple[int, float], dict[str, Any], int]
] = collections.OrderedDict()
_header_cache_lock = threading.Lock()


async def _read_file_header(path: Path) -> _FileHeader:
  """Stats `path` and reads its header, or reuses it if the file is unchanged.

  Args:
    path: A `.safetensors` file.

  Returns:
    The file's parsed header, data-section offset, length and mtime.
  """
  stat = await async_path.async_stat(path)
  key, version = os.fspath(path), (stat.length, stat.mtime)
  with _header_cache_lock:
    cached = _header_cache.get(key)
    if cached is not None and cached[0] == version:
      _header_cache.move_to_end(key)
      _, header, data_start = cached
      return _FileHeader(path, header, data_start, stat.length, stat.mtime)
  header, data_start = await _read_header(path)
  # Without an mtime a rewrite of the same length would go unnoticed.
  if stat.mtime:
    with _header_cache_lock:
      _header_cache[key] = (version, header, data_start)
      _header_cache.move_to_end(key)
      while len(_header_cache) > _HEADER_CACHE_MAX_FILES:
        _header_cache.popitem(last=False)
  return _FileHeader(path, header, data_start, stat.length, stat.mtime)


async def _read_all_headers(path: Path) -> list[_FileHeader]:
  """Reads every file's header concurrently.

  A sharded HuggingFace checkpoint can span hundreds of files; reading their
  headers one after another costs one storage round trip each, so they are
  fetched in parallel.

  Args:
    path: A `.safetensors` file, or a directory containing such files.

  Returns:
    One entry per file, in sorted file order.
  """
  files = await _discover_files(path)
  return list(await asyncio.gather(*map(_read_file_header, files)))


def _check_file_length(file: _FileHeader) -> None:
  """Fails fast if a file is too short to hold the tensors its header declares.

  The header records each tensor's `data_offsets` relative to the start of the
  data section (`data_start` bytes in). A truncated or partially-copied file
  still parses, but the byte-range reads that follow would run past EOF and
  surface as a confusing mid-load failure on whichever host owns the missing
  bytes. The file's `stat` turns that into a clear up-front error.

  Args:
    file: The file's header and stat.

  Raises:
    ValueError: If the file is shorter than the data its header declares.
  """
  required = file.data_start + max(
      (
          info["data_offsets"][1]
          for name, info in file.header.items()
          if name != "__metadata__"
      ),
      default=0,
  )
  if file.length < required:
    raise ValueError(
        f"SafeTensors file {file.path} is truncated: its header declares tensor"
        f" data through byte {required}, but the file is only {file.length}"
        " bytes."
    )


def _normalize_index(
    index: arrays_types.Index, global_shape: arrays_types.Shape
) -> arrays_types.IndexBounds:
  """Converts a sharding index (tuple of slices/ints) into (start, stop) pairs."""
  resolved = numpy_utils.resolve_slice(index, global_shape)
  for s in resolved:  # pyrefly: ignore[not-iterable]
    if s.step not in (None, 1):
      raise ValueError(f"Strided shard index is unsupported: {s}.")
  return tuple((int(s.start), int(s.stop)) for s in resolved)  # pyrefly: ignore[not-iterable]


def _byte_strides(global_shape: arrays_types.Shape, itemsize: int) -> list[int]:
  """Row-major byte stride along each dimension."""
  strides = [itemsize] * len(global_shape)
  acc = itemsize
  for i in range(len(global_shape) - 1, -1, -1):
    strides[i] = acc
    acc *= global_shape[i]
  return strides


def _byte_run_offsets(
    bounds: arrays_types.IndexBounds,
    global_shape: arrays_types.Shape,
    itemsize: int,
    tensor_base: int,
) -> tuple[np.ndarray, int]:
  """Returns a shard's run offsets in file order, and the length of every run.

  A safetensors tensor is a single contiguous row-major blob. The slice of it
  a device owns is contiguous in the file only along trailing dimensions, so a
  shard is a set of equally sized runs: exactly one run when the shard splits
  only the leading dimension (the FSDP / 1-D case), and one run per index of
  the outer dimensions when it splits an inner dimension.

  Args:
    bounds: Per-dimension `(start, stop)` of the shard, from `_normalize_index`.
    global_shape: Shape of the whole tensor.
    itemsize: Bytes per element.
    tensor_base: Absolute byte offset of the tensor's first element in the file.

  Returns:
    The absolute byte offset of each run, ascending, and the run length.
  """
  if (ndim := len(global_shape)) == 0:  # Scalar.
    return np.array([tensor_base], np.int64), itemsize
  strides = _byte_strides(global_shape, itemsize)
  full_trailing = 0
  for i in range(ndim - 1, -1, -1):
    if bounds[i] == (0, global_shape[i]):
      full_trailing += 1
    else:
      break
  if (boundary := ndim - full_trailing - 1) < 0:
    return np.array([tensor_base], np.int64), strides[0] * global_shape[0]
  run_length = (bounds[boundary][1] - bounds[boundary][0]) * strides[boundary]
  offsets = np.array(
      [tensor_base + bounds[boundary][0] * strides[boundary]], np.int64
  )
  for dim in range(boundary - 1, -1, -1):
    outer = np.arange(*bounds[dim], dtype=np.int64) * strides[dim]
    offsets = (outer[:, None] + offsets).ravel()
  return offsets, run_length


def index_domain_to_byte_runs(
    bounds: arrays_types.IndexBounds,
    global_shape: arrays_types.Shape,
    itemsize: int,
    tensor_base: int,
) -> list[tuple[int, int]]:
  """`_byte_run_offsets` as a list of `(offset, length)` runs, by offset."""
  offsets, length = _byte_run_offsets(
      bounds, global_shape, itemsize, tensor_base
  )
  return [(offset, length) for offset in offsets.tolist()]


@dataclasses.dataclass(frozen=True)
class _CoalescedBlock:
  """One scheduled read covering several registered runs."""

  start: int  # Absolute byte offset of the read.
  end: int  # Exclusive end byte offset.
  members: tuple[int, ...]  # Indices into the scheduler's request list.


def _partition_runs(
    runs: Sequence[tuple[int, int]] | np.ndarray,
    max_over_read_ratio: float,
    min_coalesce_gap: int = _DEFAULT_MIN_COALESCE_GAP,
) -> list[_CoalescedBlock]:
  """Greedily partitions `(offset, length)` runs into coalesced read blocks.

  Each emitted block is split at the read chunk size into one or more ranged
  reads and demultiplexed back to its member runs (`_plan_chunk_reads`). The
  partitioner absorbs the next run into the current block when *either* of two
  conditions holds:

  - `block_size / needed_bytes <= max_over_read_ratio` -- bounding per-host
    egress amplification. With `max_over_read_ratio == 2.0`, a host pulls at
    most `2x` the bytes it actually needs from this file.
  - the gap to the next run is `<= min_coalesce_gap` -- an absolute floor. The
    ratio test is purely relative, so it would otherwise reject merging tiny
    runs across tiny gaps, shattering strided reads into many microscopic
    requests; below ~a page the per-read overhead dominates and reading the
    gap is always cheaper than a second request.

  Block size is intentionally unbounded here. Peak in-flight memory is bounded
  separately by the shared byte budget (`max_in_flight_bytes`), which also
  enforces correctness for any block too large to read in one go. This
  separation makes the partition policy purely about over-read and the
  budget purely about memory -- each knob expressing one concern.

  The single-host degenerate case -- this process needs every byte of the
  file -- has ratio `1.0` everywhere and collapses to a single block per file.
  FSDP with one contiguous shard per host per file likewise collapses to one
  block per host.

  Args:
    runs: `(offset, length)` byte runs, or an `(n, 2)` array of them; need
      not be sorted. Assumed non-overlapping, as `_byte_run_offsets` produces.
    max_over_read_ratio: Upper bound on `block_size / needed_bytes` per block.
      Must be `>= 1.0`; `1.0` disables any over-read.
    min_coalesce_gap: Runs separated by at most this many bytes are always
      merged, regardless of the ratio. `0` disables the floor (pure ratio).

  Returns:
    A list of `_CoalescedBlock` covering every input run, with each block's
    `members` tuple recording the indices (into the original `runs`) it
    serves. Members are in the order the partitioner encountered them after
    sorting by offset.
  """
  runs = np.asarray(runs, dtype=np.int64).reshape(-1, 2)
  if not runs.size:
    return []
  if max_over_read_ratio < 1.0:
    raise ValueError(
        f"max_over_read_ratio must be >= 1.0, got {max_over_read_ratio}."
    )
  order = np.argsort(runs[:, 0], kind="stable")
  offsets, lengths = runs[order, 0], runs[order, 1]
  ends = offsets + lengths
  # A run within `min_coalesce_gap` of the runs before it always joins their
  # block, so the greedy pass only decides at the first run of each group of
  # such runs, with that run's own size.
  gaps = offsets[1:] - np.maximum.accumulate(ends)[:-1]
  firsts = np.concatenate([[0], np.flatnonzero(gaps > min_coalesce_gap) + 1])
  group_end = np.maximum.reduceat(ends, firsts).tolist()
  group_needed = np.add.reduceat(lengths, firsts).tolist()
  first_start = offsets[firsts].tolist()
  first_end = ends[firsts].tolist()
  first_length = lengths[firsts].tolist()
  bounds = [*firsts.tolist(), len(runs)]

  blocks: list[_CoalescedBlock] = []
  head = 0
  cur_start, cur_end, cur_needed = first_start[0], group_end[0], group_needed[0]
  for g in range(1, len(bounds) - 1):
    new_size = max(cur_end, first_end[g]) - cur_start
    if new_size <= max_over_read_ratio * (cur_needed + first_length[g]):
      cur_end = max(cur_end, group_end[g])
      cur_needed += group_needed[g]
      continue
    members = tuple(order[bounds[head] : bounds[g]].tolist())
    blocks.append(_CoalescedBlock(cur_start, cur_end, members))
    head = g
    cur_start, cur_end = first_start[g], group_end[g]
    cur_needed = group_needed[g]
  members = tuple(order[bounds[head] :].tolist())
  blocks.append(_CoalescedBlock(cur_start, cur_end, members))
  return blocks


def _auto_over_read_ratio(
    runs: Sequence[tuple[int, int]] | np.ndarray,
) -> float:
  """Picks one file's over-read ratio from its planned run geometry.

  No single ratio suits every sharding. A process reading a few large
  contiguous runs gains nothing from merging across gaps -- that only
  wastes bytes. One reading thousands of tiny strided runs is better off
  reading the whole span, but the ratio where the plan collapses is the
  file's `span / needed`, which shifts with sharding and topology. Values
  in between buy more requests *and* more waste, so the choice is binary
  and the runs themselves decide it.

  Args:
    runs: `(offset, length)` byte runs planned for one file, or an `(n, 2)`
      array of them; need not be sorted. Assumed non-overlapping, as
      `_byte_run_offsets` produces.

  Returns:
    `1.0` when merging only sub-floor gaps already leaves at most
    `_AUTO_MAX_READS_PER_FILE` reads; otherwise the file's whole-span ratio
    `span / needed`, which bounds every block and collapses uniform strided
    plans into whole-span reads.
  """
  runs = np.asarray(runs, dtype=np.int64).reshape(-1, 2)
  if not runs.size:
    return 1.0
  order = np.argsort(runs[:, 0], kind="stable")
  offsets = runs[order, 0]
  max_end = np.maximum.accumulate(offsets + runs[order, 1])
  gaps = offsets[1:] - max_end[:-1]
  num_reads = 1 + np.count_nonzero(gaps > _DEFAULT_MIN_COALESCE_GAP)
  if num_reads <= _AUTO_MAX_READS_PER_FILE:
    return 1.0
  span = max_end[-1] - offsets[0]
  return max(1.0, float(span / runs[:, 1].sum()))


def _replicated_sharding() -> jax.sharding.Sharding:
  """A `NamedSharding` that fully replicates an array across all devices."""
  mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("_safetensors_replica",))
  return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())


class _FileEntry(NamedTuple):
  """Where to find one tensor in the on-disk checkpoint."""

  path: Path  # The .safetensors file this tensor lives in.
  info: dict[str, Any]  # The tensor's entry from the file's header.
  data_start: int  # Byte offset of the file's data section.


class _Read(NamedTuple):
  """Equal-length byte runs of one tensor, landing back to back in `dst`."""

  offsets: int | np.ndarray  # Ascending offset of each run; an int for one.
  length: int  # Length of each run in bytes.
  dst: np.ndarray  # Flat `uint8` destination view, `length` bytes per run.
  tag: int = 0  # Which tensor of the file the runs belong to.


class _ChunkWrite(NamedTuple):
  """The pieces of one chunk that land in one `_Read`'s buffer."""

  read: _Read
  src: np.ndarray  # Chunk-local start of each piece, ascending.
  size: np.ndarray  # Length of each piece in bytes.
  at: np.ndarray  # Offset of each piece in `read.dst`.


class _ChunkRead(NamedTuple):
  """One ranged read and the buffer copies its bytes serve."""

  offset: int  # Absolute byte offset of the read.
  length: int  # Length of the read in bytes.
  writes: tuple[_ChunkWrite, ...]


class _ReadStats(NamedTuple):
  """Per-file read accounting, aggregated for the fragmentation hint."""

  needed_bytes: int  # Bytes the planned runs actually need.
  read_bytes: int  # Bytes the coalesced blocks pull (>= needed_bytes).
  num_reads: int  # Coalesced blocks (ranged-read requests; ~1 per file ideal).
  num_gets: int  # Actual storage GETs (>= num_reads; blocks split per chunk).


def _plan_chunk_reads(
    reads: Sequence[_Read],
    max_over_read_ratio: float | None,
    chunk_bytes: int,
) -> tuple[list[_ChunkRead], _ReadStats]:
  """Plans the ranged reads serving one file's byte runs.

  The runs are coalesced into blocks under the over-read ratio cap
  (`_partition_runs`), then each block is split at `chunk_bytes` so that a
  large block becomes several concurrent ranged reads instead of one long
  single-stream read. Every chunk carries its precomputed buffer copies, so
  chunks can complete in any order and no per-run state is needed at read
  time.

  Args:
    reads: The byte runs to serve, each with its destination buffer.
    max_over_read_ratio: Upper bound on `block_size / needed_bytes` per block.
      `None` picks the ratio from this file's runs (`_auto_over_read_ratio`).
    chunk_bytes: Maximum size of one ranged read. Must be positive and at most
      the in-flight byte budget, so any single chunk can be reserved.

  Returns:
    The chunk reads covering every run, and the file's read accounting.
  """
  offsets = np.concatenate(
      [np.atleast_1d(np.asarray(r.offsets, np.int64)) for r in reads]
  )
  counts = [np.size(r.offsets) for r in reads]
  lengths = np.repeat([r.length for r in reads], counts)
  owners = np.repeat(np.arange(len(reads)), counts)
  dst_offsets = np.concatenate(
      [np.arange(n, dtype=np.int64) * r.length for n, r in zip(counts, reads)]
  )
  ends = offsets + lengths
  runs = np.stack([offsets, lengths], axis=1)
  if max_over_read_ratio is None:
    max_over_read_ratio = _auto_over_read_ratio(runs)
  blocks = _partition_runs(runs, max_over_read_ratio)
  chunks: list[_ChunkRead] = []
  for block in blocks:
    members = np.asarray(block.members)  # Sorted by run offset.
    member_offsets = offsets[members]
    reached = np.maximum.accumulate(ends[members])
    for chunk_start in range(block.start, block.end, chunk_bytes):
      chunk_end = min(chunk_start + chunk_bytes, block.end)
      first = np.searchsorted(reached, chunk_start, side="right")
      last = np.searchsorted(member_offsets, chunk_end, side="left")
      runs_in = members[first:last]
      lo = np.maximum(offsets[runs_in], chunk_start)
      hi = np.minimum(ends[runs_in], chunk_end)
      keep = lo < hi
      runs_in, lo, hi = runs_in[keep], lo[keep], hi[keep]
      writes = _chunk_writes(
          reads,
          owners[runs_in],
          src=lo - chunk_start,
          size=hi - lo,
          at=dst_offsets[runs_in] + lo - offsets[runs_in],
      )
      chunks.append(_ChunkRead(chunk_start, chunk_end - chunk_start, writes))
  return chunks, _ReadStats(
      needed_bytes=int(lengths.sum()),
      read_bytes=sum(b.end - b.start for b in blocks),
      num_reads=len(blocks),
      num_gets=len(chunks),
  )


def _chunk_writes(
    reads: Sequence[_Read],
    owners: np.ndarray,
    src: np.ndarray,
    size: np.ndarray,
    at: np.ndarray,
) -> tuple[_ChunkWrite, ...]:
  """Groups a chunk's pieces, given in file order, by destination read."""
  order = np.argsort(owners, kind="stable")
  groups = np.split(order, np.flatnonzero(np.diff(owners[order])) + 1)
  return tuple(
      _ChunkWrite(reads[owners[g[0]]], src[g], size[g], at[g])
      for g in groups
      if g.size
  )


class _ReadBuffers:
  """Chunk-sized read buffers that the read threads of one load reuse.

  Reading every chunk into a newly allocated buffer pays a page fault per page
  and an unmap per chunk, from every read thread at once. Reused buffers pay
  that once each. At most `max_free` idle buffers are kept, so with
  `max_free = budget // size` idle read memory stays within the in-flight
  byte budget. The pool is freed with the load.
  """

  def __init__(self, size: int, max_free: int = 1):
    self._size = size
    self._max_free = max_free
    self._free: list[np.ndarray] = []
    self._lock = threading.Lock()

  def take(self) -> np.ndarray:
    with self._lock:
      if self._free:
        return self._free.pop()
    return np.empty(self._size, np.uint8)

  def give(self, buf: np.ndarray) -> None:
    with self._lock:
      if len(self._free) < self._max_free:
        self._free.append(buf)


def _read_into(f: Any, dst: np.ndarray) -> int:
  """Fills `dst` from the current position of `f`, as far as the file allows.

  Args:
    f: A file opened for binary reads.
    dst: A flat `uint8` buffer to fill.

  Returns:
    The number of bytes read; less than `len(dst)` only at the end of the file.
  """
  if not hasattr(f, "readinto"):  # E.g. `tf.io.gfile.GFile`.
    data = f.read(len(dst))
    dst[: len(data)] = np.frombuffer(data, np.uint8)
    return len(data)
  n = 0
  while n < len(dst) and (got := f.readinto(dst[n:])):
    n += got
  return n


def _read_chunk_into(
    path: Path, chunk: _ChunkRead, buffers: _ReadBuffers
) -> None:
  """Reads one chunk and copies its runs out, on the calling thread.

  The copying happens on the reading thread, so chunks are copied in parallel
  and the event loop stays free to start new reads.

  Args:
    path: The file to read from.
    chunk: The byte range to read and the buffer copies it serves.
    buffers: Where to borrow the buffer the chunk is read into.

  Raises:
    EOFError: If the file ends inside the chunk.
  """
  if not chunk.writes:
    return
  buf = buffers.take()
  try:
    data = buf[: chunk.length]
    with path.open("rb") as f:
      f.seek(chunk.offset)
      n = _read_into(f, data)
    if n != chunk.length:
      raise EOFError(f"{path} ends inside a tensor at byte {chunk.offset + n}.")
    for w in chunk.writes:
      _copy_pieces(data, w)
  finally:
    buffers.give(buf)


def _copy_pieces(data: np.ndarray, write: _ChunkWrite) -> None:
  """Copies a write's pieces out of a chunk's bytes.

  The pieces of one strided shard are equally long and equally spaced, so
  each maximal run of such pieces is copied as one 2-D strided array instead
  of piece by piece.

  Args:
    data: The chunk's bytes.
    write: The pieces to copy and where they land.
  """
  src, size, at = write.src, write.size, write.at
  step = np.diff(src)
  breaks = np.ones(len(src), dtype=bool)
  breaks[1:] = (size[1:] != size[:-1]) | (at[1:] != at[:-1] + size[:-1])
  breaks[2:] |= step[1:] != step[:-1]
  starts = [*np.flatnonzero(breaks).tolist(), len(src)]
  for i, j in zip(starts[:-1], starts[1:]):
    n, length = j - i, int(size[i])
    stride = int(step[i]) if n > 1 else length
    pieces = np.lib.stride_tricks.as_strided(
        data[src[i] :], shape=(n, length), strides=(stride, 1), writeable=False
    )
    write.read.dst[at[i] : at[i] + n * length].reshape(n, length)[...] = pieces


async def _read_chunk(
    path: Path,
    chunk: _ChunkRead,
    byte_budget: limits.LimitInFlightBytes,
    buffers: _ReadBuffers,
) -> None:
  """Reads one chunk into its destination buffers.

  Args:
    path: The file to read from. Each read opens its own handle, so chunks are
      safe to issue concurrently.
    chunk: The byte range to read and the buffer copies it serves.
    byte_budget: The shared in-flight byte limiter; the chunk's bytes stay
      reserved until they have been copied out.
    buffers: The load's reusable read buffers.
  """
  start_reserve = time.time()
  async with limits.reserved_bytes(byte_budget, chunk.length):
    wait_time = time.time() - start_reserve
    start_read = time.time()
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(
        _get_read_executor(), _read_chunk_into, path, chunk, buffers
    )
    read_time = time.time() - start_read
    logging.vlog(
        1,
        "Read chunk of size %d bytes from %s at offset %d (limit wait: %.3f s,"
        " drive read: %.3f s)",
        chunk.length,
        path.name,
        chunk.offset,
        wait_time,
        read_time,
    )


async def _read_file(
    path: Path,
    reads: Sequence[_Read],
    byte_budget: limits.LimitInFlightBytes,
    max_over_read_ratio: float | None,
    chunk_bytes: int,
    on_ready: Callable[[int], None] | None = None,
    buffers: _ReadBuffers | None = None,
) -> _ReadStats:
  """Serves all of one file's byte runs with concurrent ranged reads.

  Args:
    path: The `.safetensors` file to read from.
    reads: The byte runs this host needs from the file.
    byte_budget: The shared in-flight byte limiter (shared across files).
    max_over_read_ratio: Upper bound on `block_size / needed_bytes` per block.
      `None` picks the ratio from this file's runs (`_auto_over_read_ratio`).
    chunk_bytes: Maximum size of one ranged read.
    on_ready: Called with a `_Read.tag` as soon as the last chunk holding bytes
      for that tag has been read, while the file's other chunks keep reading.
    buffers: Reusable read buffers, shared by every file of one load; `None`
      gives this file its own.

  Returns:
    The file's read accounting.
  """
  if not reads:
    return _ReadStats(needed_bytes=0, read_bytes=0, num_reads=0, num_gets=0)
  chunks, stats = _plan_chunk_reads(reads, max_over_read_ratio, chunk_bytes)
  buffers = buffers or _ReadBuffers(chunk_bytes)
  pending = collections.Counter()
  for c in chunks:
    pending.update(w.read.tag for w in c.writes)

  async def read(chunk: _ChunkRead) -> None:
    await _read_chunk(path, chunk, byte_budget, buffers)
    for w in chunk.writes:
      pending[w.read.tag] -= 1
      if not pending[w.read.tag] and on_ready is not None:
        on_ready(w.read.tag)

  await asyncio.gather(*map(read, chunks))
  return stats


def _allocate_buffer(
    shape: tuple[int, ...], dtype: np.dtype
) -> tuple[np.ndarray, np.ndarray]:
  """Allocates a contiguous buffer + a flat `uint8` view over its bytes.

  The flat view is the canonical write-target for byte-level chunk copies; it
  works uniformly for scalars (`shape == ()`), 1-D, and N-D buffers, where
  `np.ndarray.view(uint8)` on a 0-D array does not.

  Args:
    shape: Shape of the typed buffer to allocate.
    dtype: Element dtype of the typed buffer.

  Returns:
    A `(buffer, flat_u8)` pair: the typed `shape`-shaped array and a flat
    `uint8` view aliasing the same memory.
  """
  num_elements = math.prod(shape) if shape else 1
  flat_u8 = np.empty(num_elements * dtype.itemsize, dtype=np.uint8)
  buf = flat_u8.view(dtype).reshape(shape)
  return buf, flat_u8


def _plan_whole_tensor(
    entry: _FileEntry, tag: int = 0
) -> tuple[list[_Read], Callable[[], np.ndarray]]:
  """Plans one full-tensor read into a host array.

  Used when no `abstract_state` is given -- there is no target sharding to
  drive a partial read, so each tensor is materialised in full on this host.
  The chunk reads write directly into the pre-allocated array; the returned
  builder just returns it.

  Args:
    entry: The file entry describing the tensor's location and header info.
    tag: The `_Read.tag` of the tensor's runs.

  Returns:
    The tensor's byte runs, and a builder that returns the materialised
    array once they have been read.
  """
  shape, dtype = _get_array_properties(entry.info)
  dtype = np.dtype(dtype)
  begin, end = entry.info["data_offsets"]
  buf, flat_u8 = _allocate_buffer(shape, dtype)
  read = _Read(entry.data_start + begin, end - begin, flat_u8, tag)
  return [read], lambda: buf


def _plan_sharded_tensor(
    entry: _FileEntry,
    abstract_leaf: Any,
    tag: int = 0,
) -> tuple[list[_Read], Callable[[], jax.Array]]:
  """Plans the shard reads this process's devices need for one tensor.

  For each unique index domain owned by one of this process's devices, the
  shard buffer is allocated once, and each of the shard's byte runs targets
  the prefix of that buffer it occupies. The returned builder turns the
  populated buffers into a sharded `jax.Array`.

  Args:
    entry: The file entry describing the tensor's location and header info.
    abstract_leaf: The abstract array (shape, dtype, sharding) to build.
    tag: The `_Read.tag` of the tensor's runs.

  Returns:
    The tensor's byte runs, and a builder that assembles the populated shard
    buffers into a `jax.Array` once they have been read.

  Raises:
    ValueError: If the abstract state's shape disagrees with the checkpoint.
  """
  file_shape, file_dtype = _get_array_properties(entry.info)
  file_dtype = np.dtype(file_dtype)
  tensor_base = entry.data_start + entry.info["data_offsets"][0]

  global_shape = tuple(abstract_leaf.shape)
  out_dtype = np.dtype(abstract_leaf.dtype)
  if global_shape != file_shape:
    raise ValueError(
        f"Shape mismatch: abstract state has {global_shape}, the checkpoint"
        f" has {file_shape}."
    )
  sharding = getattr(abstract_leaf, "sharding", None) or _replicated_sharding()

  this_process = multihost.process_index()
  index_to_devices: dict[arrays_types.IndexBounds, list[jax.Device]] = (
      collections.defaultdict(list)
  )
  for device, index in sharding.devices_indices_map(global_shape).items():
    if device.process_index == this_process:
      index_to_devices[_normalize_index(index, global_shape)].append(device)

  reads: list[_Read] = []
  shard_specs: list[tuple[np.ndarray, list[jax.Device]]] = []
  for bounds, devices in index_to_devices.items():
    shard_shape = tuple(stop - start for start, stop in bounds)
    shard_buf, shard_flat_u8 = _allocate_buffer(shard_shape, file_dtype)
    offsets, run_length = _byte_run_offsets(
        bounds, global_shape, file_dtype.itemsize, tensor_base
    )
    reads.append(_Read(offsets, run_length, shard_flat_u8, tag))
    shard_specs.append((shard_buf, devices))

  def build() -> jax.Array:
    arrays: list[jax.Array] = []
    # Consume front-to-back, releasing each shard's host buffer once its data
    # is on-device instead of holding every buffer until the load returns.
    # Popping here also frees the file_dtype original the moment `astype` makes
    # the out_dtype copy, so a conversion's transient overlaps just one shard.
    # `pop(0)` preserves order; the per-process shard count is small.
    while shard_specs:
      shard_buf, devices = shard_specs.pop(0)
      if out_dtype != file_dtype:
        shard_buf = shard_buf.astype(out_dtype)
      for d in devices:
        arrays.append(
            jax.device_put(shard_buf, jax.sharding.SingleDeviceSharding(d))
        )
      del shard_buf
    # `dtype` is required when a process contributes no shards (it cannot be
    # inferred from an empty buffer list).
    return jax.make_array_from_single_device_arrays(
        global_shape, sharding, arrays, dtype=out_dtype
    )

  return reads, build


def _record_read_stats(stats: Sequence[_ReadStats]) -> None:
  """Reports this host's read accounting via `jax.monitoring`.

  Emitted once per load with the per-host totals -- a single scalar per name,
  since a metric collector keyed by name would keep only the last of repeated
  emissions. Mirrors how the TensorStore restore path self-reports
  `/jax/orbax/read/...`, so a benchmark can capture safetensors reads through
  the standard jax.monitoring listener with no dependency on this loader.

  Two read counts are reported: `num_reads` is the coalesced blocks (~1 per
  file when fully coalesced), and `storage_reads` is the actual GETs issued,
  which is >= `num_reads` because a block larger than the read chunk size is
  fetched as several concurrent ranged reads.

  Args:
    stats: Per-file read accounting from each file's reads.
  """
  jax.monitoring.record_scalar(
      "/jax/orbax/read/safetensors/bytes_read",
      float(sum(s.read_bytes for s in stats)),
  )
  jax.monitoring.record_scalar(
      "/jax/orbax/read/safetensors/num_reads",
      float(sum(s.num_reads for s in stats)),
  )
  jax.monitoring.record_scalar(
      "/jax/orbax/read/safetensors/storage_reads",
      float(sum(s.num_gets for s in stats)),
  )


def _warn_if_over_read(
    stats: Sequence[_ReadStats],
    max_over_read_ratio_is_auto: bool,
) -> None:
  """Logs a one-shot hint when the load read far more bytes than it needed.

  Under the automatic per-file ratio, heavy over-read happens only when the
  target sharding maps to many small strided runs per process and whole spans
  were read instead to keep the request count bounded. The extra bytes are
  the cost of that sharding's byte layout, not a loader inefficiency, so the
  actionable advice is a sharding whose per-process ranges are contiguous.
  Fires once, only on the primary process, and only for the automatic ratio
  (someone who set the knob has already weighed the tradeoff).

  Args:
    stats: Per-file read accounting from each file's reads.
    max_over_read_ratio_is_auto: Whether the user left `max_over_read_ratio`
      unset (the per-file automatic choice).
  """
  if not max_over_read_ratio_is_auto:
    return
  if multihost.process_index() != 0:
    return
  total_needed = sum(s.needed_bytes for s in stats)
  total_read = sum(s.read_bytes for s in stats)
  if total_needed == 0:
    return
  over_read = total_read / total_needed
  if over_read < _OVER_READ_WARN_RATIO:
    return
  logging.warning(
      "Safetensors load read %s to serve %s of needed bytes (%.1fx"
      " over-read). The target sharding needs many small strided ranges per"
      " process, so whole spans were read instead to keep the request count"
      " bounded. A sharding whose per-process ranges are contiguous (e.g."
      " partitioning the leading dimension) avoids the extra bytes.",
      humanize.naturalsize(total_read, binary=True),
      humanize.naturalsize(total_needed, binary=True),
      over_read,
  )


class SafetensorsLayout(CheckpointLayout):
  """Handles checkpoints in the HuggingFace Safetensors format.

  Inherits the abstract methods of :py:class:`~.CheckpointLayout`. Loading is
  resharding-aware: see the module docstring. Saving is not yet supported.
  """

  def __init__(self):
    if multihost.is_pathways_backend():
      raise ValueError(
          "SafetensorsLayout is not supported on Pathways backend."
      )

  async def validate_checkpointables(self, path: Path):
    """Validates that `path` is a SafeTensors file or a directory of them."""
    if await async_path.is_file(path):
      if path.suffix == SAFETENSORS_SUFFIX:
        return
      raise InvalidLayoutError(
          f"Failed to interpret path {path} as a SafeTensors checkpoint. A"
          " SafeTensors checkpoint must be a file with the"
          f" '{SAFETENSORS_SUFFIX}' suffix."
      )
    elif await async_path.is_dir(path):
      files = list(await async_path.glob(path, f"*{SAFETENSORS_SUFFIX}"))
      if not files:
        raise InvalidLayoutError(
            f"Directory {path} does not contain any '{SAFETENSORS_SUFFIX}'"
            " files."
        )
    else:
      raise InvalidLayoutError(
          f"Path {path} is neither a file nor a directory or does not exist."
      )

  async def get_checkpointable_names(  # pyrefly: ignore[bad-override]
      self, path: Path
  ) -> list[str]:
    del path
    return []

  async def validate(self, path: Path, checkpointable_name: str | None) -> None:
    """No-op: there is nothing PyTree-specific to validate."""
    del path, checkpointable_name

  async def checkpointables_metadata(
      self, path: Path
  ) -> metadata_types.CheckpointMetadata[dict[str, AbstractCheckpointable]]:
    """A SafeTensors checkpoint is always a flat checkpoint; use `metadata`."""
    raise NotImplementedError(
        "SafetensorsLayout does not support `.checkpointables_metadata`. Use"
        " `.metadata` instead."
    )

  async def metadata(
      self, path: Path, checkpointable_name: str | None
  ) -> metadata_types.CheckpointMetadata[AbstractCheckpointable]:
    """Returns the flat checkpoint metadata for the Safetensors checkpoint."""
    del checkpointable_name  # Safetensors is always flat; name is unused.
    files = await _read_all_headers(path)
    commit_timestamp_nsecs = (
        max(int(f.mtime * 1_000_000_000) for f in files) if files else None
    )
    item_metadata: dict[str, jax.ShapeDtypeStruct] = {}
    custom_metadata: dict[str, Any] = {}
    for f in files:
      for name, info in f.header.items():
        if name == "__metadata__":
          if info:
            custom_metadata.update(info)
          continue
        if name in item_metadata:
          raise ValueError(f"Duplicate tensor {name} found in multiple files.")
        shape, dtype = _get_array_properties(info)
        item_metadata[name] = jax.ShapeDtypeStruct(shape=shape, dtype=dtype)
    return metadata_types.CheckpointMetadata(
        path=path,
        metadata=item_metadata,
        commit_timestamp_nsecs=commit_timestamp_nsecs,
        custom_metadata=custom_metadata,
    )

  async def load(
      self,
      path: Path,
      checkpointable_name: str | None = None,
      abstract_state: AbstractCheckpointable | None = None,
  ) -> Awaitable[Checkpointable]:
    """Loads a flat PyTree of arrays from a SafeTensors checkpoint.

    Args:
      path: A `.safetensors` file, or a directory containing such files.
      checkpointable_name: Unused; SafeTensors checkpoints expose one
        checkpointable.
      abstract_state: An optional flat dict mapping tensor name to an abstract
        leaf (`jax.ShapeDtypeStruct`). When provided, each leaf's sharding
        drives the load: every process reads only the byte ranges its own
        devices need. When `None`, every tensor is materialised in full on this
        host (single-process only).

    Returns:
      An awaitable resolving to the loaded flat dict of arrays.

    Raises:
      ValueError: If `abstract_state` is provided but is not a flat dict.
    """
    del checkpointable_name
    if abstract_state is not None and not tree_utils.is_flat_dict(
        abstract_state
    ):
      raise ValueError("The PyTree is not a flat dictionary.")
    file_index = await self._build_file_index(path)
    return self._load(path, file_index, abstract_state)

  async def load_checkpointables(
      self,
      path: Path,
      abstract_checkpointables: dict[str, AbstractCheckpointable] | None = None,
  ) -> Awaitable[dict[str, Checkpointable]]:
    raise NotImplementedError(
        "SafetensorsLayout does not support `.load_checkpointables`. Use"
        " `.load` instead."
    )

  async def save_checkpointables(
      self,
      path: types.PathAwaitingCreation,
      *,
      checkpointables: dict[str, Checkpointable],
  ) -> Awaitable[None]:
    """Raises: saving to Safetensors is not supported."""
    del path, checkpointables
    raise NotImplementedError(
        "Saving to Safetensors format is not supported yet."
    )

  async def _build_file_index(self, path: Path) -> dict[str, _FileEntry]:
    """Maps each tensor name to where to find it (`_FileEntry`)."""
    files = await _read_all_headers(path)
    for f in files:
      _check_file_length(f)
    file_index: dict[str, _FileEntry] = {}
    for f in files:
      for name, info in f.header.items():
        if name == "__metadata__":
          continue
        if name in file_index:
          raise ValueError(f"Duplicate tensor {name} found in multiple files.")
        file_index[name] = _FileEntry(f.path, info, f.data_start)
    return file_index

  async def _load(
      self,
      path: Path,
      file_index: dict[str, _FileEntry],
      abstract_state: dict[str, Any] | None,
  ) -> dict[str, Any]:
    """Background load phase: plans reads, reads files, assembles arrays."""
    context = context_lib.get_context()
    opts = context.safetensors_options
    # In-flight read bytes reuse the shared restore knob,
    # `MemoryOptions.read_concurrent_bytes` (the same limit TensorStore restore
    # uses). `None` means "no limit" there, but the chunk sizing here needs a
    # finite budget, so fall back to the loader default.
    read_concurrent_bytes = context.memory_options.read_concurrent_bytes
    max_in_flight_bytes = (
        read_concurrent_bytes
        if read_concurrent_bytes is not None
        else _DEFAULT_MAX_IN_FLIGHT_BYTES
    )
    read_chunk_bytes = (
        opts.read_chunk_bytes
        if opts.read_chunk_bytes is not None
        else _default_read_chunk_bytes(path)
    )
    if read_chunk_bytes <= 0:
      raise ValueError(
          f"read_chunk_bytes must be positive, got {read_chunk_bytes}."
      )
    chunk_bytes = min(read_chunk_bytes, max_in_flight_bytes)
    # One shared limiter across every file. Peak in-flight memory for the
    # entire load is bounded at `max_in_flight_bytes` regardless of how many
    # files or how large each file is. `LimitInFlightBytes` reserves strictly
    # fewer bytes than its max, so size it one over: a single chunk can then
    # reserve the full `max_in_flight_bytes`, and concurrent reservations
    # still sum to at most `max_in_flight_bytes`.
    byte_budget = limits.LimitInFlightBytes(max_in_flight_bytes + 1)

    if abstract_state is None:
      if multihost.process_count() > 1:
        raise ValueError(
            "abstract_state must be provided for multi-process loading."
        )
      names = list(file_index.keys())
    else:
      for name in abstract_state:
        if name not in file_index:
          raise KeyError(
              f"Tensor '{name}' not found in Safetensors checkpoint."
          )
      names = sorted(abstract_state)

    # Phase 1 (sync): compute every byte range this process needs, grouped by
    # file, and pre-allocate the destination buffers. Each tensor's `build()`
    # turns its (yet-unfilled) buffers into an array once its file is read.
    reads_by_file: dict[Path, list[_Read]] = collections.defaultdict(list)
    builds_by_file: dict[Path, list[tuple[str, Callable[[], Any]]]] = (
        collections.defaultdict(list)
    )
    for name in names:
      entry = file_index[name]
      tag = len(builds_by_file[entry.path])
      if abstract_state is None:
        reads, build = _plan_whole_tensor(entry, tag)
      else:
        reads, build = _plan_sharded_tensor(entry, abstract_state[name], tag)
      reads_by_file[entry.path].extend(reads)
      builds_by_file[entry.path].append((name, build))

    # Phase 2 (async): every file's chunks in parallel, bounded together by
    # the shared limiter. The chunk reads fill the pre-allocated buffers in
    # place. Each tensor is assembled as soon as its own bytes are in, so
    # host-to-device transfer overlaps the file's remaining reads. Assembly
    # stays on this thread: `device_put` only starts the transfer, and moving
    # it to the read threads' pool made loads slower.
    arrays: dict[str, Any] = {}
    buffers = _ReadBuffers(chunk_bytes, max_in_flight_bytes // chunk_bytes)

    async def load_file(file_path: Path) -> _ReadStats:
      builds = builds_by_file.pop(file_path)

      def assemble(tag: int) -> None:
        name, build = builds[tag]
        arrays[name] = build()

      stats = await _read_file(
          file_path,
          reads_by_file.pop(file_path),
          byte_budget,
          opts.max_over_read_ratio,
          chunk_bytes,
          on_ready=assemble,
          buffers=buffers,
      )
      # Tensors with no bytes to read had no chunk to wait for.
      for name, build in builds:
        if name not in arrays:
          arrays[name] = build()
      return stats

    stats = await asyncio.gather(*map(load_file, list(reads_by_file)))
    _record_read_stats(stats)
    _warn_if_over_read(stats, opts.max_over_read_ratio is None)
    return {name: arrays[name] for name in names}
