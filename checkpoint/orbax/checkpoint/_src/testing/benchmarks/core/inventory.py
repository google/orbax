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

"""Post-save directory inventory: file count, total bytes, format mix.

`small_file_pct` (fraction <1 MiB) is the GCS small-object canary —
small-object dominance kills aggregate throughput on object stores and
typically signals that `chunk_byte_size` is set too low.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from concurrent import futures
import dataclasses
import itertools

from absl import logging
from etils import epath

_SMALL_FILE_THRESHOLD_BYTES: int = 1 * 1024 * 1024
# Threads that list directories and stat files. Only the primary host scans
# while the others wait at a barrier, and one listing or stat on a remote
# filesystem can take ~100 ms, so a serial walk of a many-host checkpoint can
# outlast the barrier.
_SCAN_THREADS: int = 64


@dataclasses.dataclass(frozen=True)
class CheckpointInventory:
  total_bytes: int = 0
  file_count: int = 0
  small_file_count: int = 0
  small_file_pct: float = 0.0
  largest_file_bytes: int = 0
  smallest_file_bytes: int = 0
  format: Mapping[str, int] = dataclasses.field(default_factory=dict)
  format_bytes: Mapping[str, int] = dataclasses.field(default_factory=dict)
  metadata_bytes: int = 0


def _classify_file(name: str) -> str:
  """Buckets a leaf filename into a format category.

  Args:
    name: The leaf filename to classify.

  Returns:
    One of "ocdbt", "zarr3", "safetensors", "metadata", or "other".
  """
  if name.startswith("ocdbt.process_") or name == "manifest.ocdbt":
    return "ocdbt"
  if name in (
      "zarray",
      "zgroup",
      "zarr.json",
      ".zarray",
      ".zgroup",
      ".zattrs",
  ) or name.endswith(".zarr"):
    return "zarr3"
  if name.endswith(".safetensors"):
    return "safetensors"
  if name in (
      "_METADATA",
      "_sharding",
      "_CHECKPOINT_METADATA",
      "model.safetensors.index.json",
  ):
    return "metadata"
  return "other"


def _is_metadata_file(name: str, bucket: str) -> bool:
  """Returns whether a file represents checkpoint or format metadata."""
  return bucket == "metadata" or name in (
      "manifest.ocdbt",
      "zarray",
      "zgroup",
      "zarr.json",
      ".zarray",
      ".zgroup",
      ".zattrs",
  )


def _list_dir(path: epath.Path) -> list[epath.Path]:
  """Returns the children of `path`, or none if it cannot be listed."""
  try:
    return list(path.iterdir())
  except OSError as e:
    logging.warning("inventory: cannot iterdir %s: %s", path, e)
    return []


def _stat_entry(path: epath.Path) -> tuple[bool, int | None]:
  """Returns (is_dir, size); size is None for a directory or a failed stat."""
  try:
    stat = path.stat()
  except (OSError, AttributeError) as e:
    logging.warning("inventory: cannot stat %s: %s", path, e)
    return False, None
  if stat.is_directory:
    return True, None
  return False, stat.length


def _iter_file_sizes(path: epath.Path) -> Iterator[tuple[str, int]]:
  """Yields (leaf_name, size_bytes) for every file under path; logs IO errors.

  Walks one directory level at a time, listing the level's directories and
  then stating their children in parallel.

  Args:
    path: The directory to walk.

  Yields:
    (leaf_name, size_bytes) per file, level by level.
  """
  with futures.ThreadPoolExecutor(_SCAN_THREADS) as pool:
    directories = [path]
    while directories:
      children = list(
          itertools.chain.from_iterable(pool.map(_list_dir, directories))
      )
      directories = []
      for child, (is_dir, size) in zip(
          children, pool.map(_stat_entry, children)
      ):
        if is_dir:
          directories.append(child)
        elif size is not None:
          yield child.name, size


def scan_checkpoint(path: epath.Path) -> CheckpointInventory:
  """Walks `path` recursively and returns file counts + size totals.

  Scan failures log a warning rather than raise, so a benchmark that completed
  successfully isn't marked failed just because the post-save walk hit an IO
  error.

  Args:
    path: The checkpoint directory to inventory.

  Returns:
    The inventory, or an empty one if the path doesn't exist.
  """
  path = epath.Path(path)
  if not path.exists():
    return CheckpointInventory()

  total_bytes = small_file_count = largest = metadata_bytes = 0
  smallest = -1
  file_count = 0
  format_counts: dict[str, int] = {}
  format_bytes: dict[str, int] = {}
  for name, size in _iter_file_sizes(path):
    file_count += 1
    total_bytes += size
    if size < _SMALL_FILE_THRESHOLD_BYTES:
      small_file_count += 1
    largest = max(largest, size)
    smallest = size if smallest < 0 else min(smallest, size)
    bucket = _classify_file(name)
    format_counts[bucket] = format_counts.get(bucket, 0) + 1
    format_bytes[bucket] = format_bytes.get(bucket, 0) + size
    if _is_metadata_file(name, bucket):
      metadata_bytes += size

  return CheckpointInventory(
      total_bytes=total_bytes,
      file_count=file_count,
      small_file_count=small_file_count,
      small_file_pct=(small_file_count / file_count) if file_count else 0.0,
      largest_file_bytes=largest,
      smallest_file_bytes=max(smallest, 0),
      format=dict(format_counts),
      format_bytes=dict(format_bytes),
      metadata_bytes=metadata_bytes,
  )


def inventory_to_metrics(
    inventory: CheckpointInventory,
    *,
    logical_bytes: int | None = None,
) -> dict[str, tuple[float, str]]:
  """Converts a CheckpointInventory into `5_inventory/*` metric entries.

  Emits flat numeric metrics so storage space, file count, small-file ratio,
  metadata overhead, and compression ratio flow into RunRecord, LiveStatus, and
  ab_compare automatically.

  Args:
    inventory: Directory inventory produced by `scan_checkpoint`.
    logical_bytes: Optional uncompressed logical payload size in bytes.

  Returns:
    Mapping of `5_inventory/<leaf>` to `(value, unit)`.
  """
  if inventory.file_count == 0 and inventory.total_bytes == 0:
    return {}
  out: dict[str, tuple[float, str]] = {
      "5_inventory/on_disk_total_bytes": (
          float(inventory.total_bytes),
          "bytes",
      ),
      "5_inventory/file_count": (float(inventory.file_count), "count"),
      "5_inventory/small_file_count": (
          float(inventory.small_file_count),
          "count",
      ),
      "5_inventory/small_file_pct": (
          float(inventory.small_file_pct) * 100.0,
          "%",
      ),
      "5_inventory/metadata_bytes": (float(inventory.metadata_bytes), "bytes"),
  }
  if inventory.total_bytes > 0:
    out["5_inventory/metadata_overhead_pct"] = (
        100.0 * inventory.metadata_bytes / inventory.total_bytes,
        "%",
    )
    if logical_bytes is not None and logical_bytes > 0:
      out["5_inventory/logical_bytes"] = (float(logical_bytes), "bytes")
      out["5_inventory/compression_ratio"] = (
          float(logical_bytes) / float(inventory.total_bytes),
          "ratio",
      )
  return out
