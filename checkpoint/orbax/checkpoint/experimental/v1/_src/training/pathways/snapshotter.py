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

"""Manages asynchronous in-memory backups of JAX array states on Pathways.

Supports two modes through one `Snapshotter` class:

1. **Full-replica host mode** (`fault_tolerance=None`, default): copies each
   slice's full replica to `pinned_host` memory and restores surviving replicas
   onto the target mesh.
2. **Peer-redundant striped mode** (`fault_tolerance=k >= 0`): splits arrays
   along `replica_axis_index`, stages a fast local copy first so donated
   training steps never wait on cross-slice transfers, and places `k` peer
   copies of slice-sharded leaves (plus `min(R, k + 1)` balanced copies of
   slice-replicated leaves) in either `"pinned_host"` RAM (default, zero
   steady-state HBM) or `"device"` HBM. Any `k` simultaneous slice failures
   remain recoverable, including arrays partitioned across slices (such as
   ZeRO-1 optimizer state).
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Mapping, Sequence
import concurrent.futures
import dataclasses
import functools
import logging
import math
import queue
import threading
import time
from typing import Any

from etils import epath
import jax
from orbax.checkpoint.experimental.v1._src.training.metadata import types as training_metadata_types
from orbax.checkpoint.experimental.v1._src.training.pathways import peer_placement
from orbax.checkpoint.experimental.v1._src.tree import types as tree_types

PyTree = tree_types.PyTree
NamedSharding = jax.sharding.NamedSharding
PartitionSpec = jax.sharding.PartitionSpec

_VALID_STORAGE_MEMORY_KINDS = frozenset(("pinned_host", "device"))
_DEFAULT_ASSEMBLE_CHUNK_BYTES = 256 * 1024 * 1024
_MAX_REPLICATED_PLAN_CACHE_SIZE = 32


@dataclasses.dataclass(frozen=True)
class SnapshotMemoryEstimate:
  """Estimated per-device snapshot memory on the busiest slice.

  Attributes:
    steady_hbm_bytes: Resident HBM bytes per device between saves.
    peak_hbm_bytes: Peak HBM bytes per device during in-flight saves or
      chunked restore (including transient staging and chunk buffers).
    steady_host_bytes: Resident `pinned_host` bytes per device between saves.
    peak_host_bytes: Peak `pinned_host` bytes per device with `max_in_flight`
      concurrent saves.
  """

  steady_hbm_bytes: int
  peak_hbm_bytes: int
  steady_host_bytes: int
  peak_host_bytes: int


def is_shardable_array(x: ...) -> bool:  # pyrefly: ignore[invalid-annotation]
  """Returns True if x is a concrete shardable array."""
  return isinstance(x, jax.Array)


def _is_array_or_abstract(value: Any) -> bool:
  return isinstance(value, (jax.Array, jax.ShapeDtypeStruct))


def _is_prng_key(x: Any) -> bool:
  """Returns True if x has a JAX PRNGKeyArray dtype."""
  return _is_array_or_abstract(x) and jax.dtypes.issubdtype(
      x.dtype, jax.dtypes.prng_key
  )


def _unwrap_if_prng_key(x: Any) -> Any:
  """Extracts the underlying key data buffer if x is a PRNGKeyArray."""
  return jax.random.key_data(x) if _is_prng_key(x) else x


def _wrap_if_prng_key(x: Any, orig_x: Any) -> Any:
  """Wraps raw array x into a PRNGKeyArray if orig_x was a PRNGKeyArray."""
  if _is_prng_key(orig_x):
    return jax.random.wrap_key_data(x, dtype=orig_x.dtype)
  return x


def _named_mesh(leaf_or_sharding: Any) -> jax.sharding.Mesh | None:
  """Returns the concrete `Mesh` of `leaf_or_sharding`, or None if absent."""
  if isinstance(leaf_or_sharding, NamedSharding):
    sharding = leaf_or_sharding
  elif _is_array_or_abstract(leaf_or_sharding):
    sharding = leaf_or_sharding.sharding
  else:
    return None
  if isinstance(sharding, NamedSharding) and isinstance(
      sharding.mesh, jax.sharding.Mesh
  ):
    return sharding.mesh
  return None


def _slice_index(device: jax.Device) -> int:
  """Returns the physical slice index of `device` (0 on CPU devices)."""
  if device.platform == "cpu":
    return 0
  return 0 if device.slice_index is None else int(device.slice_index)


def _safe_delete_array(array: jax.Array) -> None:
  """Explicitly frees `array`'s device/host buffer, ignoring already-deleted."""
  try:
    if not array.is_deleted():
      array.delete()
  except (jax.errors.JaxRuntimeError, RuntimeError):
    # Buffer was already freed or belonged to a failed slice.
    pass


def _safe_delete_arrays(arrays: Sequence[jax.Array]) -> None:
  for array in arrays:
    _safe_delete_array(array)


def _spec_entry_axes(entry: Any) -> tuple[str, ...]:
  if entry is None:
    return ()
  if isinstance(entry, str):
    return (entry,)
  return tuple(entry)


def _used_axes(entries: Sequence[Any]) -> set[str]:
  used: set[str] = set()
  for entry in entries:
    used.update(_spec_entry_axes(entry))
  return used


def _strip_axis_from_entry(entry: Any, axis: str) -> Any:
  """Removes `axis` from one PartitionSpec dimension entry, keeping others."""
  remaining = tuple(
      axis_name for axis_name in _spec_entry_axes(entry) if axis_name != axis
  )
  if not remaining:
    return None
  if len(remaining) == 1:
    return remaining[0]
  return remaining


def _sharded_dim(spec: PartitionSpec, axis: str) -> int | None:
  """Returns the dimension `spec` shards over `axis`, or None if replicated."""
  for dim, entry in enumerate(spec):
    axes = _spec_entry_axes(entry)
    if axis in axes:
      if axes[0] != axis:
        raise ValueError(
            f"Snapshotter peer mode requires replica axis {axis!r} to be the"
            f" major axis of the dimension it shards, got {spec}."
        )
      return dim
  return None


def _shard_nbytes(shape: Sequence[int], dtype: Any, sharding: Any) -> int:
  """Returns the bytes of one per-device shard of an array or abstract leaf."""
  shard_shape = sharding.shard_shape(tuple(shape))
  if jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key):
    data = jax.eval_shape(
        jax.random.key_data, jax.ShapeDtypeStruct(shard_shape, dtype)
    )
    return math.prod(data.shape) * data.dtype.itemsize
  return math.prod(shard_shape) * jax.numpy.dtype(dtype).itemsize


def _submesh(
    mesh: jax.sharding.Mesh, axis_index: int, start: int, stop: int
) -> jax.sharding.Mesh:
  index = [slice(None)] * mesh.devices.ndim
  index[axis_index] = slice(start, stop)
  return jax.sharding.Mesh(
      mesh.devices[tuple(index)], mesh.axis_names, axis_types=mesh.axis_types
  )


def _block_until_ready_batched(arrays: Sequence[jax.Array]) -> None:
  """Waits for `arrays`, doubling a single array to avoid cached ready futures.

  On Pathways, `jax.block_until_ready([x])` for a single array hits
  `Array::GetReadyFuture`, which returns a cached future that can miss slice
  death. Passing at least two elements forces `Client::GetReadyFuture`.

  Args:
    arrays: Sequence of arrays to wait on.
  """
  if not arrays:
    return
  arr_list = list(arrays)
  jax.block_until_ready(arr_list * 2 if len(arr_list) == 1 else arr_list)


def _is_replica_active(replica_tree: tree_types.PyTree) -> bool:
  """Returns True if `replica_tree`'s slice placements are reachable."""
  probes = {
      _named_mesh(array) or array.sharding: array
      for array in _extract_arrays(replica_tree)
  }
  if not probes:
    return True
  try:
    _block_until_ready_batched(list(probes.values()))
    return True
  except (jax.errors.JaxRuntimeError, RuntimeError):
    return False


def _extract_arrays(tree: tree_types.PyTree) -> list[jax.Array]:
  """Returns unwrapped `jax.Array` leaves of `tree`."""
  return [
      _unwrap_if_prng_key(leaf)
      for leaf in jax.tree.leaves(tree)
      if is_shardable_array(leaf)
  ]


def _replace_arrays(
    tree: tree_types.PyTree, arrays: Sequence[jax.Array]
) -> tree_types.PyTree:
  """Returns `tree` with its `jax.Array` leaves replaced by `arrays`."""
  leaves, tree_def = jax.tree.flatten(tree)
  array_iter = iter(arrays)
  for i, leaf in enumerate(leaves):
    if is_shardable_array(leaf):
      leaves[i] = _wrap_if_prng_key(next(array_iter), leaf)
  return jax.tree.unflatten(tree_def, leaves)


def _resolve_host_futures(tree: tree_types.PyTree) -> tree_types.PyTree:
  """Materializes any `concurrent.futures.Future` non-array leaves on commit."""
  leaves, treedef = jax.tree.flatten(tree)
  if not any(isinstance(leaf, concurrent.futures.Future) for leaf in leaves):
    return tree
  resolved = [
      leaf.result() if isinstance(leaf, concurrent.futures.Future) else leaf
      for leaf in leaves
  ]
  return jax.tree.unflatten(treedef, resolved)


def _validate_array_replica_counts(
    arrays: Sequence[jax.Array],
    replica_axis_index: int,
) -> tuple[dict[jax.sharding.Mesh, list[int]], int]:
  """Groups `arrays` by `NamedSharding` mesh and validates replica counts."""
  groups: dict[jax.sharding.Mesh, list[int]] = {}
  unmeshed = None
  for i, array in enumerate(arrays):
    if (mesh := _named_mesh(array)) is not None:
      groups.setdefault(mesh, []).append(i)
    elif unmeshed is None:
      unmeshed = array
  if not groups:
    return {}, 1
  if unmeshed is not None:
    raise ValueError(
        "Expected NamedSharding when a mesh is present, got"
        f" {unmeshed.sharding}."
    )
  counts = {mesh.shape[mesh.axis_names[replica_axis_index]] for mesh in groups}
  if len(counts) > 1:
    raise ValueError(
        "All JAX arrays must have the same number of replicas along the"
        f" replica axis, got {sorted(counts)}."
    )
  return groups, next(iter(counts))


def _can_match_global_submeshes(
    replica_arrays: Sequence[jax.Array],
    replica_mesh: jax.sharding.Mesh,
    global_mesh: jax.sharding.Mesh,
    axis_index: int,
) -> bool:
  """Returns whether `replica_arrays` can match `global_mesh` slice-locally."""
  axis_name = replica_mesh.axis_names[axis_index]
  specs = [
      tuple(array.sharding.spec)
      for array in replica_arrays
      if isinstance(array.sharding, NamedSharding)
  ]
  return (
      global_mesh.axis_names == replica_mesh.axis_names
      and global_mesh.axis_types == replica_mesh.axis_types
      and replica_mesh.shape == {**global_mesh.shape, axis_name: 1}
      and axis_name not in jax.tree.leaves(specs)
  )


def _put_arrays(arrays_tree: Any, target_shardings: Any = None) -> Any:
  """Moves arrays via device memory onto target or existing device shardings."""
  arrays, treedef = jax.tree.flatten(arrays_tree)
  if not arrays:
    return arrays_tree
  shardings = (
      [array.sharding.with_memory_kind(None) for array in arrays]
      if target_shardings is None
      else jax.tree.leaves(target_shardings)
  )

  def _move(stage: Sequence[Any]) -> None:
    indices = [
        i
        for i, (array, stage_sharding, target_sharding) in enumerate(
            zip(arrays, stage, shardings, strict=True)
        )
        if array.sharding != target_sharding
        and array.sharding != stage_sharding
    ]
    if indices:
      moved = jax.device_put(
          [arrays[i] for i in indices], [stage[i] for i in indices]
      )
      for i, array in zip(indices, moved, strict=True):
        arrays[i] = array

  # 1. Copy to device memory on source devices so pinned_host buffers never
  #    cross slices (b/574655289).
  _move([array.sharding.with_memory_kind(None) for array in arrays])
  # 2. Reshard in device memory onto target devices.
  _move([sharding.with_memory_kind(None) for sharding in shardings])
  # 3. Move to the target memory kind.
  _move(shardings)
  return jax.tree.unflatten(treedef, arrays)


def _replicate_single_device_leaves(
    tree: tree_types.PyTree,
) -> tree_types.PyTree:
  """Replicates single-device array leaves across a mesh in `tree`."""
  arrays = _extract_arrays(tree)
  mesh = next(
      (
          named_mesh
          for array in arrays
          if (named_mesh := _named_mesh(array)) is not None
      ),
      None,
  )
  if mesh is None or not any(
      isinstance(array.sharding, jax.sharding.SingleDeviceSharding)
      for array in arrays
  ):
    return tree
  replicated = NamedSharding(mesh, PartitionSpec())
  shardings: list[Any] = []
  for array in arrays:
    if isinstance(array.sharding, jax.sharding.SingleDeviceSharding):
      memory_kind = array.sharding.memory_kind
      if memory_kind is not None:
        shardings.append(replicated.with_memory_kind(memory_kind))
      else:
        shardings.append(replicated)
    else:
      shardings.append(array.sharding)
  return _replace_arrays(tree, _put_arrays(arrays, shardings))


def _get_pathwaysutils(*, require_reshard: bool = False):
  """Imports and returns pathwaysutils experimental (and optional reshard)."""
  try:
    # pylint: disable=g-import-not-at-top
    from pathwaysutils.experimental import concatenate_by_mesh_axis  # pyrefly: ignore[missing-import]
    from pathwaysutils.experimental import split_by_mesh_axis  # pyrefly: ignore[missing-import]
    reshard = None
    if require_reshard:
      # Optional runtime Pathways dependency loaded lazily.
      from pathwaysutils import reshard  # pyrefly: ignore[missing-import]
  except ImportError as e:
    raise ImportError(
        "Snapshotter requires pathwaysutils. Please ensure pathwaysutils is"
        " installed or linked via"
        " //orbax/checkpoint/experimental/v1:pathways_support."
    ) from e
  return concatenate_by_mesh_axis, split_by_mesh_axis, reshard


@functools.lru_cache(maxsize=64)
def _cached_chunk_concat(
    dims: tuple[int, ...],
    out_shardings: tuple[Any, ...],
):
  """Returns a cached jitted concatenate kernel for one non-divisible chunk."""

  def _concat(*per_piece):
    return [
        jax.numpy.concatenate(
            [piece_arrays[idx] for piece_arrays in per_piece], axis=dim
        )
        for idx, dim in enumerate(dims)
    ]

  return jax.jit(_concat, out_shardings=list(out_shardings))


def _choose_replicated_donor(
    live_holders: Sequence[int],
    slice_ids: Sequence[int],
    target_slice_ids: frozenset[int],
    donor_bytes: Sequence[int],
) -> int:
  """Picks a live holder for a replicated leaf, preferring target slices."""
  return min(
      live_holders,
      key=lambda section: (
          0 if slice_ids[section] in target_slice_ids else 1,
          donor_bytes[section],
          section,
      ),
  )


@dataclasses.dataclass(frozen=True)
class _PeerMeshLayout:
  """Slice sections and placement plan for one mesh group in peer mode."""

  mesh: jax.sharding.Mesh
  axis: str
  slice_ids: tuple[int, ...]
  submeshes: tuple[jax.sharding.Mesh, ...]
  plan: peer_placement.PlacementPlan


@dataclasses.dataclass(frozen=True)
class _PeerArrayInfo:
  """Saved metadata for one concrete `jax.Array` leaf in peer mode."""

  leaf_index: int
  mesh_key: int
  shape: tuple[int, ...]
  dtype: Any
  spec: PartitionSpec
  sharded_dim: int | None
  key_impl: Any
  stored_memory_kind: str


@dataclasses.dataclass
class _PeerMeshGroupState:
  """Saved copies for one mesh group inside a `_PeerGeneration`."""

  layout: _PeerMeshLayout
  sharded_positions: list[int]
  sharded: dict[int, dict[int, list[jax.Array]]]
  replicated: dict[int, dict[int, jax.Array]]

  def arrays(self) -> list[jax.Array]:
    out: list[jax.Array] = []
    for holders in self.sharded.values():
      for copies in holders.values():
        out.extend(copies)
    for holders in self.replicated.values():
      out.extend(holders.values())
    return out


@dataclasses.dataclass
class _PeerGeneration:
  """One committed peer-striped snapshot generation across all mesh groups."""

  step: int
  epoch: int
  treedef: Any
  host_leaves: dict[int, Any]
  num_leaves: int
  infos: list[_PeerArrayInfo]
  groups: dict[int, _PeerMeshGroupState]

  def arrays(self) -> list[jax.Array]:
    out: list[jax.Array] = []
    for group in self.groups.values():
      out.extend(group.arrays())
    return out


@dataclasses.dataclass
class _StagedPeerRequest:
  """Local-copy-first request queued onto an epoch worker.

  `state` and `split_by_mesh_axis` alias views are already dropped before this
  request is enqueued, so the training step can immediately donate live buffers
  without waiting on cross-slice transfers or D2H copies.
  """

  step: int
  epoch: int
  start_time: float
  treedef: Any
  host_leaves: dict[int, Any]
  num_leaves: int
  infos: list[_PeerArrayInfo]
  layouts: dict[int, _PeerMeshLayout]
  sharded_positions: dict[int, list[int]]
  # local_sharded[mesh_key][piece] -> local staged arrays (1 per sharded pos).
  local_sharded: dict[int, dict[int, list[jax.Array]]]
  # local_replicated[mesh_key][pos][holder] -> local staged array.
  local_replicated: dict[int, dict[int, dict[int, jax.Array]]]

  def all_staged_arrays(self) -> list[jax.Array]:
    out: list[jax.Array] = []
    for by_piece in self.local_sharded.values():
      for copies in by_piece.values():
        out.extend(copies)
    for by_pos in self.local_replicated.values():
      for by_holder in by_pos.values():
        out.extend(by_holder.values())
    return out


class _EpochWorkerPool:
  """Bounded daemon worker pool scoped to a single Snapshotter epoch.

  Replacing this pool on `cancel_pending()` guarantees that a thread stuck in
  `jax.block_until_ready` on a dead slice cannot wedge subsequent attempts.
  """

  def __init__(
      self,
      epoch: int,
      max_workers: int,
      handler: Callable[[_StagedPeerRequest], None],
  ):
    """Initializes the instance."""
    self._epoch = epoch
    self._queue: queue.Queue[_StagedPeerRequest | None] = queue.Queue(
        maxsize=max_workers
    )
    self._threads: list[threading.Thread] = []
    for idx in range(max_workers):
      thread = threading.Thread(
          target=self._run,
          args=(handler,),
          name=f"Snapshotter-e{epoch}-w{idx}",
          daemon=True,
      )
      thread.start()
      self._threads.append(thread)

  def _run(self, handler: Callable[[_StagedPeerRequest], None]) -> None:
    while True:
      item = self._queue.get()
      try:
        if item is None:
          return
        handler(item)
      finally:
        self._queue.task_done()

  def put_nowait(self, item: _StagedPeerRequest) -> None:
    self._queue.put_nowait(item)

  def close_nonblocking(self) -> list[_StagedPeerRequest]:
    """Drains unstarted queued items and signals idle workers to exit."""
    drained: list[_StagedPeerRequest] = []
    while True:
      try:
        item = self._queue.get_nowait()
      except queue.Empty:
        break
      self._queue.task_done()
      if item is not None:
        drained.append(item)
    for _ in self._threads:
      try:
        self._queue.put_nowait(None)
      except queue.Full:
        break
    return drained


class Snapshotter:
  """Manages asynchronous in-memory backups of JAX array states on Pathways."""

  def __init__(
      self,
      *,
      replica_axis_index: int = 0,
      fault_tolerance: int | None = None,
      storage_memory_kind: str = "pinned_host",
      max_in_flight: int = 1,
      assemble_chunk_bytes: int = _DEFAULT_ASSEMBLE_CHUNK_BYTES,
  ):
    """Initializes the instance.

    Args:
      replica_axis_index: The index of the mesh axis representing data/model
        replicas (typically physical slices connected by DCN).
      fault_tolerance: Optional number of simultaneous slice failures `k >= 0`
        to survive using peer-redundant placement. When `None` (default), keeps
        the legacy full-replica `pinned_host` behavior. When set to `k >= 0`,
        each slice's piece of slice-sharded leaves is stored locally plus on `k`
        distinct peer slices, and slice-replicated leaves are kept on
        `min(R, k + 1)` load-balanced slices.
      storage_memory_kind: Where peer-striped snapshots live: `"pinned_host"`
        (default, zero steady-state HBM) or `"device"` (peer HBM). Only
        `"pinned_host"` is allowed when `fault_tolerance is None`.
      max_in_flight: Maximum number of overlapping saves in flight (default 1;
        set to 2 when saving every step so copies can pipeline while the next
        step runs).
      assemble_chunk_bytes: Per-device HBM ceiling for each chunk during the
        non-divisible shrink assemble fallback (e.g. 4 -> 3 slices).

    Raises:
      ValueError: If any argument is out of range or incompatible.
    """
    if isinstance(replica_axis_index, bool) or replica_axis_index < 0:
      raise ValueError(
          f"replica_axis_index must be a non-negative int, got"
          f" {replica_axis_index!r}."
      )
    if fault_tolerance is not None and (
        isinstance(fault_tolerance, bool)
        or not isinstance(fault_tolerance, int)
        or fault_tolerance < 0
    ):
      raise ValueError(
          "fault_tolerance must be None or a non-negative int, got"
          f" {fault_tolerance!r}."
      )
    if storage_memory_kind not in _VALID_STORAGE_MEMORY_KINDS:
      raise ValueError(
          "storage_memory_kind must be one of"
          f" {sorted(_VALID_STORAGE_MEMORY_KINDS)}, got"
          f" {storage_memory_kind!r}."
      )
    if fault_tolerance is None and storage_memory_kind != "pinned_host":
      raise ValueError(
          "storage_memory_kind='device' requires fault_tolerance to be set."
      )
    if isinstance(max_in_flight, bool) or max_in_flight < 1:
      raise ValueError(
          f"max_in_flight must be a positive int, got {max_in_flight!r}."
      )
    if isinstance(assemble_chunk_bytes, bool) or assemble_chunk_bytes < 1:
      raise ValueError(
          "assemble_chunk_bytes must be a positive int, got"
          f" {assemble_chunk_bytes!r}."
      )

    (
        self._concatenate_by_mesh_axis,
        self._split_by_mesh_axis,
        self._reshard,
    ) = _get_pathwaysutils(require_reshard=fault_tolerance is not None)
    self.replica_axis_index = replica_axis_index
    self._fault_tolerance = fault_tolerance
    self._storage_memory_kind = storage_memory_kind
    self._max_in_flight = max_in_flight
    self._assemble_chunk_bytes = assemble_chunk_bytes

    self._lock = threading.Lock()
    self._epoch = 0
    self._in_flight = 0
    self._idle = threading.Event()
    self._idle.set()
    self._active_loads = 0
    self._deferred_deletes: list[jax.Array] = []
    self._stats: collections.Counter[str] = collections.Counter()

    # Legacy full-replica state (kept compatible with existing tests).
    self._latest_snapshot: tuple[list[tree_types.PyTree], int] | None = None
    self._queue: queue.Queue[Any] = queue.Queue(maxsize=max_in_flight)
    self._worker_thread = threading.Thread(
        target=self._worker, args=(self._queue,), daemon=True
    )
    if self._fault_tolerance is None:
      self._worker_thread.start()

    # Peer-striped state.
    self._latest_peer: _PeerGeneration | None = None
    self._peer_layouts: dict[jax.sharding.Mesh, _PeerMeshLayout] = {}
    self._replicated_plan_cache: dict[
        tuple[jax.sharding.Mesh, int, tuple[int, ...]],
        Sequence[tuple[int, ...]],
    ] = {}
    self._peer_pool: _EpochWorkerPool | None = None

  @property
  def fault_tolerance(self) -> int | None:
    """Simultaneous slice failures tolerated, or None in legacy mode."""
    return self._fault_tolerance

  @property
  def storage_memory_kind(self) -> str:
    """Memory kind where peer-striped snapshots are stored."""
    return self._storage_memory_kind

  @property
  def max_in_flight(self) -> int:
    """Maximum number of overlapping asynchronous saves allowed."""
    return self._max_in_flight

  @property
  def stats(self) -> Mapping[str, int]:
    """Counts of saves dispatched, committed, skipped, cancelled, and failed."""
    with self._lock:
      return dict(self._stats)

  @property
  def latest(self) -> training_metadata_types.CheckpointMetadata[None] | None:
    """Metadata for the most recently committed backup, or None if absent."""
    with self._lock:
      if self._fault_tolerance is not None:
        if self._latest_peer is None:
          return None
        step = self._latest_peer.step
      else:
        if self._latest_snapshot is None:
          return None
        _, step = self._latest_snapshot
    return training_metadata_types.CheckpointMetadata(
        step=step,
        path=epath.Path(),
        metadata=None,
    )

  def _retire_arrays(self, arrays: Sequence[jax.Array]) -> None:
    """Deletes `arrays` immediately, or defers until active loads finish."""
    if not arrays:
      return
    with self._lock:
      if self._active_loads > 0:
        self._deferred_deletes.extend(arrays)
        return
    _safe_delete_arrays(arrays)

  def _begin_load(self) -> None:
    with self._lock:
      self._active_loads += 1

  def _end_load(self) -> None:
    to_delete: list[jax.Array] = []
    with self._lock:
      self._active_loads -= 1
      if self._active_loads == 0 and self._deferred_deletes:
        to_delete = self._deferred_deletes
        self._deferred_deletes = []
    _safe_delete_arrays(to_delete)

  # ---------------------------------------------------------------------------
  # Legacy full-replica worker and helpers (`fault_tolerance is None`).
  # ---------------------------------------------------------------------------

  def _worker(self, work_queue: queue.Queue[Any]) -> None:
    """Processes background snapshot requests in legacy full-replica mode."""
    while True:
      item = work_queue.get()
      if item is None:
        work_queue.task_done()
        return
      pinned_state, step, epoch = item
      try:
        jax.block_until_ready(_extract_arrays(pinned_state))
        pinned_state = _resolve_host_futures(pinned_state)
      except (jax.errors.JaxRuntimeError, RuntimeError, ValueError):
        logging.exception("Failed to snapshot state at step %d.", step)
      else:
        with self._lock:
          if epoch == self._epoch:
            self._latest_snapshot = (pinned_state, step)
            self._stats["committed"] += 1
          else:
            self._stats["dropped_cancelled"] += 1
      finally:
        del pinned_state
        with self._lock:
          if epoch == self._epoch and self._in_flight > 0:
            self._in_flight -= 1
            if self._in_flight == 0:
              self._idle.set()
        work_queue.task_done()

  def _to_snapshot_state(
      self,
      state: tree_types.PyTree,
      *,
      may_alias: bool = False,
  ) -> list[tree_types.PyTree]:
    """Converts a PyTree into replica PyTrees in pinned host memory."""
    replicated = _replicate_single_device_leaves(state)
    arrays = _extract_arrays(replicated)
    if not arrays:
      return [state]
    mesh_groups, num_replicas = _validate_array_replica_counts(
        arrays, self.replica_axis_index
    )
    pinned = jax.device_put(
        arrays,
        [array.sharding.with_memory_kind("pinned_host") for array in arrays],
        may_alias=may_alias,
    )
    if num_replicas == 1:
      # Avoid calling split_by_mesh_axis for a single replica since it does not
      # short-circuit.
      return [_replace_arrays(replicated, pinned)]

    replicas = [list(arrays) for _ in range(num_replicas)]
    for mesh, indices in mesh_groups.items():
      axis = mesh.axis_names[self.replica_axis_index]
      for replica_index, group_replica in enumerate(
          self._split_by_mesh_axis.split_by_mesh_axis(
              [pinned[i] for i in indices], axis
          )
      ):
        for i, array in zip(indices, group_replica, strict=True):
          replicas[replica_index][i] = array
    return [_replace_arrays(replicated, replica) for replica in replicas]

  # ---------------------------------------------------------------------------
  # Peer-striped planning and memory estimation (`fault_tolerance is not None`).
  # ---------------------------------------------------------------------------

  def _peer_layout_for(self, mesh: jax.sharding.Mesh) -> _PeerMeshLayout:
    """Computes and caches slice sections and peer placement for `mesh`."""
    cached = self._peer_layouts.get(mesh)
    if cached is not None:
      return cached
    if self._fault_tolerance is None:
      raise RuntimeError("Peer layout requested outside peer-striped mode.")
    if self.replica_axis_index >= len(mesh.axis_names):
      raise ValueError(
          f"replica_axis_index {self.replica_axis_index} is out of range for"
          f" mesh axes {mesh.axis_names}."
      )
    axis = mesh.axis_names[self.replica_axis_index]
    axis_size = mesh.shape[axis]
    num_slices = len({_slice_index(device) for device in mesh.devices.flat})
    if axis_size % num_slices:
      raise ValueError(
          f"Replica axis {axis!r} of size {axis_size} does not split evenly"
          f" over {num_slices} slices."
      )
    section_size = axis_size // num_slices
    submeshes: list[jax.sharding.Mesh] = []
    slice_ids: list[int] = []
    for section in range(num_slices):
      submesh = _submesh(
          mesh,
          self.replica_axis_index,
          section * section_size,
          (section + 1) * section_size,
      )
      ids = {_slice_index(device) for device in submesh.devices.flat}
      if len(ids) != 1:
        raise ValueError(
            f"Section {section} of replica axis {axis!r} spans slices"
            f" {sorted(ids)}; each section must lie on one slice."
        )
      submeshes.append(submesh)
      slice_ids.append(ids.pop())
    effective_k = min(self._fault_tolerance, num_slices - 1)
    if effective_k < self._fault_tolerance:
      logging.warning(
          "Snapshotter: %d live slice(s) can hold only %d of %d requested peer"
          " copies; keeping local copies until more slices join.",
          num_slices,
          effective_k,
          self._fault_tolerance,
      )
    layout = _PeerMeshLayout(
        mesh=mesh,
        axis=axis,
        slice_ids=tuple(slice_ids),
        submeshes=tuple(submeshes),
        plan=peer_placement.PlacementPlan.create(num_slices, effective_k),
    )
    self._peer_layouts[mesh] = layout
    return layout

  def _replicated_assignment_for(
      self,
      mesh: jax.sharding.Mesh,
      num_slices: int,
      num_copies: int,
      sizes: Sequence[int],
  ) -> Sequence[tuple[int, ...]]:
    """Returns cached LPT slice assignments for replicated leaves on `mesh`."""
    key = (mesh, num_copies, tuple(sizes))
    cached = self._replicated_plan_cache.get(key)
    if cached is not None:
      return cached
    assignment = peer_placement.assign_replicated(sizes, num_slices, num_copies)
    if len(self._replicated_plan_cache) >= _MAX_REPLICATED_PLAN_CACHE_SIZE:
      self._replicated_plan_cache.clear()
    self._replicated_plan_cache[key] = assignment
    return assignment

  def estimate_memory(
      self,
      abstract_state: tree_types.PyTree,
      *,
      min_slices: int | None = None,
  ) -> SnapshotMemoryEstimate:
    """Estimates per-device HBM and host RAM on the busiest slice.

    Unlike uniform averages, replicated leaves use exact LPT bin packing
    (`peer_placement.max_replicated_bytes_per_slice`) so giant scanned tensors
    are accounted for accurately. When `min_slices` is given and smaller than
    the current slice count `R`, sharded leaf sizes are scaled by
    `R / min_slices` to reflect worst-case shrink growth.

    Args:
      abstract_state: PyTree of arrays or `jax.ShapeDtypeStruct`s.
      min_slices: Optional minimum slice count the job can shrink to. When
        None, estimates memory at the current mesh's slice count without
        shrink scaling.

    Returns:
      `SnapshotMemoryEstimate` with steady and peak bytes per device.
    """
    if min_slices is not None and (
        isinstance(min_slices, bool) or min_slices < 1
    ):
      raise ValueError(
          f"min_slices must be a positive int, got {min_slices!r}."
      )
    leaves = [
        leaf
        for leaf in jax.tree.leaves(abstract_state)
        if _is_array_or_abstract(leaf)
    ]
    if not leaves:
      return SnapshotMemoryEstimate(0, 0, 0, 0)

    if self._fault_tolerance is None:
      total_host = sum(
          _shard_nbytes(leaf.shape, leaf.dtype, leaf.sharding)
          for leaf in leaves
      )
      return SnapshotMemoryEstimate(
          steady_hbm_bytes=0,
          peak_hbm_bytes=0,
          steady_host_bytes=total_host,
          peak_host_bytes=(1 + self._max_in_flight) * total_host,
      )

    # Group by mesh to measure busiest slice per mesh and sum across meshes.
    sharded_hbm = 0
    sharded_host = 0
    replicated_hbm_sizes: dict[jax.sharding.Mesh, list[int]] = {}
    replicated_host_sizes: dict[jax.sharding.Mesh, list[int]] = {}
    mesh_slices: dict[jax.sharding.Mesh, int] = {}
    max_single_sharded_full = 0

    for leaf in leaves:
      sharding = leaf.sharding
      mesh = _named_mesh(sharding)
      if mesh is None or not isinstance(sharding, NamedSharding):
        # Single-device leaf: replicated onto the primary mesh if one exists.
        continue
      num_slices = len({_slice_index(device) for device in mesh.devices.flat})
      mesh_slices[mesh] = num_slices
      axis = mesh.axis_names[self.replica_axis_index]
      nbytes = _shard_nbytes(leaf.shape, leaf.dtype, sharding)
      effective_mem = (
          "pinned_host"
          if sharding.memory_kind == "pinned_host"
          else self._storage_memory_kind
      )
      is_sharded = _sharded_dim(sharding.spec, axis) is not None
      if is_sharded:
        shrink_scale = (
            num_slices / min_slices
            if min_slices is not None and min_slices < num_slices
            else 1.0
        )
        scaled = math.ceil(nbytes * shrink_scale)
        max_single_sharded_full = max(
            max_single_sharded_full, nbytes * num_slices
        )
        if effective_mem == "device":
          sharded_hbm += scaled
        else:
          sharded_host += scaled
      else:
        if effective_mem == "device":
          replicated_hbm_sizes.setdefault(mesh, []).append(nbytes)
        else:
          replicated_host_sizes.setdefault(mesh, []).append(nbytes)

    if not mesh_slices:
      return SnapshotMemoryEstimate(0, 0, 0, 0)

    # Worst-case effective k across current mesh (or min_slices).
    max_slices = max(mesh_slices.values())
    effective_k = min(self._fault_tolerance, max(0, max_slices - 1))
    copies = effective_k + 1

    busiest_rep_hbm = sum(
        peer_placement.max_replicated_bytes_per_slice(
            sizes,
            mesh_slices[mesh],
            min(self._fault_tolerance, max(0, mesh_slices[mesh] - 1)),
        )
        for mesh, sizes in replicated_hbm_sizes.items()
    )
    busiest_rep_host = sum(
        peer_placement.max_replicated_bytes_per_slice(
            sizes,
            mesh_slices[mesh],
            min(self._fault_tolerance, max(0, mesh_slices[mesh] - 1)),
        )
        for mesh, sizes in replicated_host_sizes.items()
    )

    steady_hbm = copies * sharded_hbm + busiest_rep_hbm
    steady_host = copies * sharded_host + busiest_rep_host

    # Transient HBM staging during save:
    # - device mode: local copies ARE part of the in-flight generation.
    # - pinned_host mode: 1 local staging copy per in-flight save, deleted on
    #   commit, so peak HBM is max_in_flight * (sharded_host + busiest_rep_host)
    #   while steady_hbm is 0.
    # During restore: non-donated fast-path copies or chunked assemble cap.
    save_peak_hbm = (
        (1 + self._max_in_flight) * steady_hbm
        + self._max_in_flight * (sharded_host + busiest_rep_host)
    )
    if max_single_sharded_full > 0:
      chunk_transient = min(self._assemble_chunk_bytes, max_single_sharded_full)
    else:
      chunk_transient = 0
    restore_transient_hbm = max(
        sharded_hbm + sharded_host + busiest_rep_hbm + busiest_rep_host,
        chunk_transient,
    )
    peak_hbm = max(save_peak_hbm, steady_hbm + restore_transient_hbm)
    peak_host = (1 + self._max_in_flight) * steady_host
    return SnapshotMemoryEstimate(
        steady_hbm_bytes=steady_hbm,
        peak_hbm_bytes=peak_hbm,
        steady_host_bytes=steady_host,
        peak_host_bytes=peak_host,
    )

  # ---------------------------------------------------------------------------
  # Saving (unified entrypoint).
  # ---------------------------------------------------------------------------

  def save(
      self,
      step: int,
      state: tree_types.PyTree,
      *,
      may_alias: bool = False,
  ) -> None:
    """Asynchronously backs up `state` for `step`.

    If previous snapshot requests are still occupying all `max_in_flight`
    slots, this request is skipped without blocking.

    In peer-striped mode (`fault_tolerance is not None`), this call takes a fast
    batched local copy first and drops all aliases to `state` before returning,
    so a subsequent donated training step never waits on cross-slice transfers
    or host D2H copies.

    Args:
      step: Training step number associated with `state`.
      state: PyTree to back up. Non-array leaves (including
        `concurrent.futures.Future` resolved on commit) are preserved.
      may_alias: If True in legacy mode, array leaves already in `pinned_host`
        memory may be aliased instead of copied.
    """
    if self._fault_tolerance is None:
      self._save_legacy(step, state, may_alias=may_alias)
    else:
      self._save_peer(step, state)

  def _save_legacy(
      self,
      step: int,
      state: tree_types.PyTree,
      *,
      may_alias: bool = False,
  ) -> None:
    """Enqueues a legacy full-replica pinned-host backup for `step`."""
    with self._lock:
      if self._queue.full() or self._in_flight >= self._max_in_flight:
        self._stats["skipped_busy"] += 1
        logging.warning("Snapshotter busy. Skipping snapshot for step %d", step)
        return
      self._in_flight += 1
      self._idle.clear()
      epoch = self._epoch
      target_queue = self._queue

    try:
      pinned_state = self._to_snapshot_state(state, may_alias=may_alias)
      target_queue.put_nowait((pinned_state, step, epoch))
    except Exception:
      with self._lock:
        if epoch == self._epoch and self._in_flight > 0:
          self._in_flight -= 1
          if self._in_flight == 0:
            self._idle.set()
      raise

  def _save_peer(self, step: int, state: tree_types.PyTree) -> None:
    """Stages local copies and enqueues a peer-redundant backup for `step`."""
    with self._lock:
      if self._in_flight >= self._max_in_flight:
        self._stats["skipped_busy"] += 1
        skipped = self._stats["skipped_busy"]
        pool = None
        epoch = self._epoch
      else:
        skipped = 0
        self._in_flight += 1
        self._idle.clear()
        epoch = self._epoch
        if self._peer_pool is None:
          self._peer_pool = _EpochWorkerPool(
              epoch=epoch,
              max_workers=self._max_in_flight,
              handler=self._peer_worker_handle,
          )
        pool = self._peer_pool

    if skipped or pool is None:
      logging.warning(
          "Snapshotter busy (%d in flight). Skipping snapshot for step %d"
          " (%d skipped).",
          self._max_in_flight,
          step,
          skipped,
      )
      return

    start = time.perf_counter()
    try:
      request = self._stage_peer_local(step, state, epoch, start)
    except Exception:
      self._release_in_flight(epoch)
      raise

    with self._lock:
      still_current = epoch == self._epoch and pool is self._peer_pool
    if not still_current:
      _safe_delete_arrays(request.all_staged_arrays())
      self._release_in_flight(epoch)
      return

    try:
      pool.put_nowait(request)
    except queue.Full:
      _safe_delete_arrays(request.all_staged_arrays())
      self._release_in_flight(epoch)
      return
    with self._lock:
      self._stats["dispatched"] += 1

  def _release_in_flight(self, epoch: int) -> None:
    with self._lock:
      if epoch == self._epoch and self._in_flight > 0:
        self._in_flight -= 1
        if self._in_flight == 0:
          self._idle.set()

  def _stage_peer_local(
      self,
      step: int,
      state: tree_types.PyTree,
      epoch: int,
      start_time: float,
  ) -> _StagedPeerRequest:
    """Takes fast local copies on owning slices and drops `state` aliases."""
    leaves, treedef = jax.tree.flatten(state)
    host_leaves = {
        i: leaf for i, leaf in enumerate(leaves) if not is_shardable_array(leaf)
    }
    indexed = [
        (i, leaf) for i, leaf in enumerate(leaves) if is_shardable_array(leaf)
    ]
    if not indexed:
      return _StagedPeerRequest(
          step=step,
          epoch=epoch,
          start_time=start_time,
          treedef=treedef,
          host_leaves=host_leaves,
          num_leaves=len(leaves),
          infos=[],
          layouts={},
          sharded_positions={},
          local_sharded={},
          local_replicated={},
      )

    primary_mesh = next(
        (
            mesh
            for _, arr in indexed
            if (mesh := _named_mesh(arr)) is not None
        ),
        None,
    )
    if primary_mesh is None:
      raise ValueError(
          "Snapshotter peer mode requires at least one array with"
          " NamedSharding."
      )

    # Unwrap PRNG keys, replicate SingleDeviceSharding onto primary_mesh,
    # and reject unsupported shardings (such as GSPMDSharding) explicitly.
    raw_arrays: list[jax.Array] = []
    infos: list[_PeerArrayInfo] = []
    mesh_to_key: dict[jax.sharding.Mesh, int] = {}
    layouts: dict[int, _PeerMeshLayout] = {}
    group_indices: dict[int, list[int]] = collections.defaultdict(list)

    single_device_indices: list[int] = []
    single_device_targets: list[Any] = []
    for pos, (leaf_index, arr) in enumerate(indexed):
      key_impl = None
      shape = tuple(arr.shape)
      dtype = arr.dtype
      if _is_prng_key(arr):
        key_impl = jax.random.key_impl(arr)
        arr = jax.random.key_data(arr)
      sharding = arr.sharding
      if isinstance(sharding, jax.sharding.SingleDeviceSharding):
        target = NamedSharding(
            primary_mesh,
            PartitionSpec(),
            memory_kind=sharding.memory_kind,
        )
        single_device_indices.append(pos)
        single_device_targets.append(target)
        mesh = primary_mesh
        spec = PartitionSpec()
        mem_kind = sharding.memory_kind
      elif isinstance(sharding, NamedSharding) and isinstance(
          sharding.mesh, jax.sharding.Mesh
      ):
        mesh = sharding.mesh
        spec = sharding.spec
        mem_kind = sharding.memory_kind
      else:
        raise ValueError(
            "Snapshotter peer mode requires NamedSharding or"
            f" SingleDeviceSharding, got {sharding}."
        )
      mesh_key = mesh_to_key.get(mesh)
      if mesh_key is None:
        mesh_key = len(mesh_to_key)
        mesh_to_key[mesh] = mesh_key
        layouts[mesh_key] = self._peer_layout_for(mesh)
      layout = layouts[mesh_key]
      stored_mem = (
          "pinned_host"
          if mem_kind == "pinned_host"
          else self._storage_memory_kind
      )
      raw_arrays.append(arr)
      infos.append(
          _PeerArrayInfo(
              leaf_index=leaf_index,
              mesh_key=mesh_key,
              shape=shape,
              dtype=dtype,
              spec=spec,
              sharded_dim=_sharded_dim(spec, layout.axis),
              key_impl=key_impl,
              stored_memory_kind=stored_mem,
          )
      )
      group_indices[mesh_key].append(pos)

    if single_device_indices:
      replicated_singles = _put_arrays(
          [raw_arrays[pos] for pos in single_device_indices],
          single_device_targets,
      )
      for pos, rep_arr in zip(
          single_device_indices, replicated_singles, strict=True
      ):
        raw_arrays[pos] = rep_arr

    # Take one batched local copy per mesh group so donated training steps
    # immediately release `state` without waiting on DCN or host D2H.
    sharded_positions: dict[int, list[int]] = {}
    local_sharded: dict[int, dict[int, list[jax.Array]]] = {}
    local_replicated: dict[int, dict[int, dict[int, jax.Array]]] = {}

    for mesh_key, positions in group_indices.items():
      layout = layouts[mesh_key]
      plan = layout.plan
      group_arrays = [raw_arrays[pos] for pos in positions]
      if plan.num_slices == 1:
        views = [group_arrays]
      else:
        views = list(
            self._split_by_mesh_axis.split_by_mesh_axis(
                group_arrays, layout.axis, plan.num_slices, donate=False
            )
        )

      sharded_pos = [
          pos for pos in positions if infos[pos].sharded_dim is not None
      ]
      replicated_pos = [
          pos for pos in positions if infos[pos].sharded_dim is None
      ]
      pos_to_local = {pos: idx for idx, pos in enumerate(positions)}
      sharded_positions[mesh_key] = sharded_pos

      local_sources: list[jax.Array] = []
      local_targets: list[Any] = []
      local_tags: list[tuple[str, int, int]] = []

      # Sharded leaves: stage each slice's own piece locally in device HBM
      # (or pinned_host if input was already host-offloaded).
      for piece in range(plan.num_slices):
        submesh = layout.submeshes[piece]
        for pos in sharded_pos:
          local_idx = pos_to_local[pos]
          src = views[piece][local_idx]
          stage_mem = (
              "pinned_host"
              if src.sharding.memory_kind == "pinned_host"
              else "device"
          )
          local_sources.append(src)
          local_targets.append(
              NamedSharding(submesh, infos[pos].spec, memory_kind=stage_mem)
          )
          local_tags.append(("sharded", piece, pos))

      # Replicated leaves: stage ONLY on the assigned k + 1 balanced slices.
      rep_sizes = [
          _shard_nbytes(
              raw_arrays[pos].shape,
              raw_arrays[pos].dtype,
              raw_arrays[pos].sharding,
          )
          for pos in replicated_pos
      ]
      assignment = self._replicated_assignment_for(
          layout.mesh, plan.num_slices, plan.num_copies, rep_sizes
      )
      for pos, holders in zip(replicated_pos, assignment, strict=True):
        local_idx = pos_to_local[pos]
        for holder in holders:
          submesh = layout.submeshes[holder]
          src = views[holder][local_idx]
          stage_mem = (
              "pinned_host"
              if src.sharding.memory_kind == "pinned_host"
              else "device"
          )
          local_sources.append(src)
          local_targets.append(
              NamedSharding(submesh, infos[pos].spec, memory_kind=stage_mem)
          )
          local_tags.append(("replicated", pos, holder))

      staged = (
          jax.device_put(local_sources, local_targets, may_alias=False)
          if local_sources
          else []
      )
      sharded_map: dict[int, list[jax.Array]] = {
          piece: [] for piece in range(plan.num_slices)
      }
      rep_map: dict[int, dict[int, jax.Array]] = {
          pos: {} for pos in replicated_pos
      }
      for (kind, first_key, second_key), arr in zip(
          local_tags, staged, strict=True
      ):
        if kind == "sharded":
          sharded_map[first_key].append(arr)
        else:
          rep_map[first_key][second_key] = arr
      local_sharded[mesh_key] = sharded_map
      local_replicated[mesh_key] = rep_map

    return _StagedPeerRequest(
        step=step,
        epoch=epoch,
        start_time=start_time,
        treedef=treedef,
        host_leaves=host_leaves,
        num_leaves=len(leaves),
        infos=infos,
        layouts=layouts,
        sharded_positions=sharded_positions,
        local_sharded=local_sharded,
        local_replicated=local_replicated,
    )

  def _peer_worker_handle(self, request: _StagedPeerRequest) -> None:
    """Copies local staged buffers to final peer destinations and commits."""
    temp_to_delete: list[jax.Array] = []
    dest_arrays_all: list[jax.Array] = []
    committed = False
    try:
      with self._lock:
        if request.epoch != self._epoch:
          self._stats["dropped_cancelled"] += 1
          temp_to_delete.extend(request.all_staged_arrays())
          return

      groups: dict[int, _PeerMeshGroupState] = {}
      for mesh_key, layout in request.layouts.items():
        plan = layout.plan
        sharded_pos = request.sharded_positions[mesh_key]
        local_sharded = request.local_sharded[mesh_key]
        local_rep = request.local_replicated[mesh_key]

        sharded_out: dict[int, dict[int, list[jax.Array]]] = {
            piece: {holder: [] for holder in plan.holders(piece)}
            for piece in range(plan.num_slices)
        }
        rep_out: dict[int, dict[int, jax.Array]] = {
            pos: {} for pos in local_rep
        }

        xfer_sources: list[jax.Array] = []
        xfer_targets: list[Any] = []
        xfer_tags: list[tuple[str, int, int]] = []

        # 1. Sharded pieces: keep or move local copy, and send to k peers.
        for piece in range(plan.num_slices):
          piece_locals = local_sharded[piece]
          for idx, pos in enumerate(sharded_pos):
            info = request.infos[pos]
            src = piece_locals[idx]
            target_mem = info.stored_memory_kind
            # Owning slice's local copy.
            if src.sharding.memory_kind == target_mem:
              sharded_out[piece][piece].append(src)
            else:
              xfer_sources.append(src)
              xfer_targets.append(
                  NamedSharding(
                      layout.submeshes[piece],
                      info.spec,
                      memory_kind=target_mem,
                  )
              )
              xfer_tags.append(("sharded", piece, piece))
              temp_to_delete.append(src)
            # Peer copies on distinct offset slices.
            for peer in plan.peers(piece):
              xfer_sources.append(src)
              xfer_targets.append(
                  NamedSharding(
                      layout.submeshes[peer],
                      info.spec,
                      memory_kind=target_mem,
                  )
              )
              xfer_tags.append(("sharded", piece, peer))

        # 2. Replicated leaves: move staged local copies to target memory kind.
        for pos, holders_map in local_rep.items():
          info = request.infos[pos]
          target_mem = info.stored_memory_kind
          for holder, src in holders_map.items():
            if src.sharding.memory_kind == target_mem:
              rep_out[pos][holder] = src
            else:
              xfer_sources.append(src)
              xfer_targets.append(
                  NamedSharding(
                      layout.submeshes[holder],
                      info.spec,
                      memory_kind=target_mem,
                  )
              )
              xfer_tags.append(("replicated", pos, holder))
              temp_to_delete.append(src)

        # Avoid sending pinned_host buffers across slices (b/574655289).
        moved = self._move_save_transfers(xfer_sources, xfer_targets)
        for (kind, first_key, second_key), arr in zip(
            xfer_tags, moved, strict=True
        ):
          if kind == "sharded":
            sharded_out[first_key][second_key].append(arr)
          else:
            rep_out[first_key][second_key] = arr

        group_state = _PeerMeshGroupState(
            layout=layout,
            sharded_positions=sharded_pos,
            sharded=sharded_out,
            replicated=rep_out,
        )
        groups[mesh_key] = group_state
        dest_arrays_all.extend(group_state.arrays())

      if dest_arrays_all:
        _block_until_ready_batched(dest_arrays_all)

      resolved_host = {
          i: (
              leaf.result()
              if isinstance(leaf, concurrent.futures.Future)
              else leaf
          )
          for i, leaf in request.host_leaves.items()
      }
      generation = _PeerGeneration(
          step=request.step,
          epoch=request.epoch,
          treedef=request.treedef,
          host_leaves=resolved_host,
          num_leaves=request.num_leaves,
          infos=request.infos,
          groups=groups,
      )

      old_gen: _PeerGeneration | None = None
      with self._lock:
        if request.epoch != self._epoch:
          self._stats["dropped_cancelled"] += 1
        elif (
            self._latest_peer is None
            or generation.step > self._latest_peer.step
        ):
          old_gen = self._latest_peer
          self._latest_peer = generation
          self._stats["committed"] += 1
          committed = True
        else:
          self._stats["dropped_stale"] += 1

      if old_gen is not None:
        self._retire_arrays(old_gen.arrays())
      if not committed:
        _safe_delete_arrays(dest_arrays_all)
      else:
        logging.debug(
            "Snapshotter: committed step %d (%s) in %.1f ms.",
            request.step,
            self._storage_memory_kind,
            (time.perf_counter() - request.start_time) * 1e3,
        )
    except (jax.errors.JaxRuntimeError, RuntimeError, ValueError):
      with self._lock:
        self._stats["commit_errors"] += 1
        latest_step = (
            None if self._latest_peer is None else self._latest_peer.step
        )
      logging.exception(
          "Snapshotter: peer save of step %d failed (keeping step %s).",
          request.step,
          latest_step,
      )
      _safe_delete_arrays(dest_arrays_all)
      temp_to_delete.extend(request.all_staged_arrays())
    finally:
      if temp_to_delete:
        # Never delete arrays that became part of the committed generation.
        keep_ids = {id(arr) for arr in dest_arrays_all} if committed else set()
        _safe_delete_arrays(
            [arr for arr in temp_to_delete if id(arr) not in keep_ids]
        )
      self._release_in_flight(request.epoch)

  def _move_save_transfers(
      self,
      sources: Sequence[jax.Array],
      targets: Sequence[Any],
  ) -> list[jax.Array]:
    """Moves staged save buffers to destination slices and memory kinds."""
    if not sources:
      return []
    # Fast path when no source is pinned_host crossing slices (common case:
    # sources are local HBM buffers; cross-slice device->device or
    # device->pinned_host works in one batched device_put).
    cross_slice_pinned_src = any(
        src.sharding.memory_kind == "pinned_host"
        and src.sharding.device_set != dst.device_set
        for src, dst in zip(sources, targets, strict=True)
    )
    if not cross_slice_pinned_src:
      return list(jax.device_put(list(sources), list(targets), may_alias=False))
    # Safe hop via source device memory if a pinned_host leaf must cross slices
    # (avoids b/574655289 on older Pathways workers).
    return list(_put_arrays(list(sources), list(targets)))

  # ---------------------------------------------------------------------------
  # Lifecycle: cancel_pending and join.
  # ---------------------------------------------------------------------------

  def cancel_pending(self) -> None:
    """Drops in-flight and queued saves while preserving the latest snapshot.

    Swaps out the background worker(s) so that a thread hung inside
    `jax.block_until_ready` on a dead slice cannot wedge subsequent saves or
    `join()` calls.
    """
    old_pool: _EpochWorkerPool | None = None
    old_queue: queue.Queue[Any] | None = None
    legacy_drained: list[Any] = []
    with self._lock:
      self._epoch += 1
      was_in_flight = self._in_flight > 0
      self._in_flight = 0
      self._idle.set()
      if self._fault_tolerance is not None:
        old_pool = self._peer_pool
        self._peer_pool = None
      else:
        old_queue = self._queue
        while True:
          try:
            item = old_queue.get_nowait()
          except queue.Empty:
            break
          old_queue.task_done()
          if item is not None:
            legacy_drained.append(item)
        if was_in_flight:
          # Old worker may be wedged on a dead slice; replace queue and thread.
          self._queue = queue.Queue(maxsize=self._max_in_flight)
          self._worker_thread = threading.Thread(
              target=self._worker, args=(self._queue,), daemon=True
          )
          self._worker_thread.start()
        else:
          old_queue = None

    if old_pool is not None:
      for req in old_pool.close_nonblocking():
        _safe_delete_arrays(req.all_staged_arrays())
    if old_queue is not None:
      try:
        old_queue.put_nowait(None)
      except queue.Full:
        # Replaced daemon worker is already busy or exiting.
        pass
    for pinned_state, _, _ in legacy_drained:
      del pinned_state

  def join(self, timeout: float | None = None) -> bool:
    """Blocks until all in-flight saves for the current epoch finish.

    Args:
      timeout: Optional maximum seconds to wait. `None` waits indefinitely.

    Returns:
      True if all in-flight saves completed, False if `timeout` elapsed.
    """
    if self._fault_tolerance is None and timeout is None:
      self._queue.join()
      return True
    return self._idle.wait(timeout)

  # ---------------------------------------------------------------------------
  # Loading (`load` and `try_load`).
  # ---------------------------------------------------------------------------

  def load(
      self,
      abstract_state: tree_types.PyTree,
      *,
      reset_snapshot_state: bool = True,
  ) -> tree_types.PyTree:
    """Restores the latest committed snapshot onto `abstract_state` shardings.

    Args:
      abstract_state: Abstract PyTree specifying target shapes and shardings.
      reset_snapshot_state: If True, resets snapshot state to the restored
        layout.

    Returns:
      The restored PyTree on target shardings.

    Raises:
      RuntimeError: If no snapshot exists or surviving slices cannot cover all
        pieces of the state.
    """
    if self._fault_tolerance is not None:
      _, restored = self._load_peer(
          abstract_state,
          reset_snapshot_state=reset_snapshot_state,
          raise_on_unavailable=True,
      )
      if restored is None:
        raise RuntimeError("No snapshots available to restore from.")
      return restored
    return self._load_legacy(
        abstract_state, reset_snapshot_state=reset_snapshot_state
    )

  def try_load(
      self,
      abstract_state: tree_types.PyTree,
      *,
      reset_snapshot_state: bool | None = None,
  ) -> tuple[int, tree_types.PyTree] | tuple[None, None]:
    """Restores the latest committed snapshot if recoverable, else None pair.

    Matches the `(step, restored_state)` contract of Pathways `Snapshotter`.
    Propagates `JaxRuntimeError` (e.g., if a slice dies mid-restore) and
    `ValueError` (if `abstract_state` does not match the saved state).

    Args:
      abstract_state: Abstract PyTree specifying target shapes and shardings.
      reset_snapshot_state: If `True`, resets snapshot state to the restored
        layout; if `False`, leaves the snapshot unchanged; if `None` (default),
        resets only when the target mesh has more than one slice.

    Returns:
      `(step, restored_state)` on success, or `(None, None)` if no snapshot is
      committed or surviving slices cannot cover every piece.
    """
    self.join()
    if self._fault_tolerance is not None:
      return self._load_peer(
          abstract_state,
          reset_snapshot_state=reset_snapshot_state,
          raise_on_unavailable=False,
      )
    with self._lock:
      snap = self._latest_snapshot
    if snap is None:
      return None, None
    _, step = snap
    reset = (
        self._has_multiple_target_slices(abstract_state)
        if reset_snapshot_state is None
        else reset_snapshot_state
    )
    try:
      restored = self._load_legacy(abstract_state, reset_snapshot_state=reset)
    except RuntimeError as e:
      logging.warning("Snapshotter.try_load: %s", e)
      with self._lock:
        if self._latest_snapshot is snap:
          self._latest_snapshot = None
      return None, None
    return step, restored

  def _has_multiple_target_slices(
      self, abstract_state: tree_types.PyTree
  ) -> bool:
    """Returns whether the first NamedSharding mesh spans multiple slices."""
    for leaf in jax.tree.leaves(abstract_state):
      mesh = _named_mesh(leaf)
      if mesh is not None:
        return len({_slice_index(device) for device in mesh.devices.flat}) > 1
    return False

  def _load_legacy(
      self,
      abstract_state: tree_types.PyTree,
      *,
      reset_snapshot_state: bool = True,
  ) -> tree_types.PyTree:
    """Restores the latest legacy full-replica snapshot onto target shards."""
    with self._lock:
      if self._latest_snapshot is None:
        raise RuntimeError("No snapshots available to restore from.")
      replica_trees, step = self._latest_snapshot

    active_trees = [tree for tree in replica_trees if _is_replica_active(tree)]
    if not active_trees:
      raise RuntimeError("No active replicas found.")

    pairs: list[tuple[Any, Any]] = []
    jax.tree.map(
        lambda x, y: pairs.append((x, y)) if is_shardable_array(x) else None,
        active_trees[0],
        abstract_state,
    )
    inactive_count = len(replica_trees) - len(active_trees)
    if inactive_count > 0:
      for orig_leaf, abstract_leaf in pairs:
        if orig_leaf.shape != tuple(abstract_leaf.shape):
          raise RuntimeError(
              "Cannot restore replica-partitioned array after"
              f" {inactive_count} inactive replica(s): replica shape"
              f" {orig_leaf.shape} != target shape"
              f" {tuple(abstract_leaf.shape)}."
          )

    device_arrays = self._restore_replicas(
        active_trees, [_named_mesh(abstract_leaf) for _, abstract_leaf in pairs]
    )
    for array, (orig_leaf, abstract_leaf) in zip(
        device_arrays, pairs, strict=True
    ):
      restored_shape = _wrap_if_prng_key(array, orig_leaf).shape
      if (target_shape := tuple(abstract_leaf.shape)) != restored_shape:
        raise ValueError(
            f"Restored replica shape mismatch: {target_shape} !="
            f" {restored_shape}."
        )
    restored_arrays = _put_arrays(
        device_arrays, [abstract_leaf.sharding for _, abstract_leaf in pairs]
    )
    jax.block_until_ready(restored_arrays)
    restored_state = _replace_arrays(active_trees[0], restored_arrays)

    if reset_snapshot_state:
      new_snapshot_state = self._to_snapshot_state(restored_state)
      with self._lock:
        self._latest_snapshot = (new_snapshot_state, step)

    return restored_state

  def _restore_mesh_group(
      self,
      group_replicas: Sequence[list[jax.Array]],
      replica_mesh: jax.sharding.Mesh | None,
      global_mesh: jax.sharding.Mesh | None,
  ) -> list[jax.Array]:
    """Restores one mesh-homogeneous group of replica arrays to device."""
    if replica_mesh is None:
      return _put_arrays(group_replicas[0])
    axis_index = self.replica_axis_index
    axis_name = replica_mesh.axis_names[axis_index]
    if global_mesh is None or not _can_match_global_submeshes(
        group_replicas[0], replica_mesh, global_mesh, axis_index
    ):
      slices = _put_arrays(group_replicas)
    else:
      submeshes = [
          jax.sharding.Mesh(
              global_mesh.devices.take([i], axis_index),
              global_mesh.axis_names,
              global_mesh.axis_types,
          )
          for i in range(global_mesh.shape[axis_name])
      ]
      pinned = {_named_mesh(replica[0]): replica for replica in group_replicas}
      missing = [submesh for submesh in submeshes if submesh not in pinned]
      keys = list(pinned) if missing else submeshes
      donors = _put_arrays([pinned[submesh] for submesh in keys])
      specs = [array.sharding.spec for array in donors[0]]
      filled = _put_arrays(
          [
              [donors[(k + j) % len(donors)][j] for j in range(len(specs))]
              for k in range(len(missing))
          ],
          [
              [NamedSharding(submesh, spec) for spec in specs]
              for submesh in missing
          ],
      )
      by_mesh = dict(zip(keys, donors)) | dict(zip(missing, filled))
      slices = [by_mesh[submesh] for submesh in submeshes]
    if len(slices) == 1:
      return slices[0]
    return self._concatenate_by_mesh_axis.concatenate_by_mesh_axis(
        slices, axis_name
    )

  def _restore_replicas(
      self,
      active_trees: Sequence[tree_types.PyTree],
      global_meshes: Sequence[jax.sharding.Mesh | None],
  ) -> list[jax.Array]:
    """Moves `active_trees` to device memory and concatenates along slices."""
    replicas = [_extract_arrays(tree) for tree in active_trees]
    if not replicas[0]:
      return []
    groups: dict[Any, list[int]] = {}
    for i, (arr, global_mesh) in enumerate(
        zip(replicas[0], global_meshes, strict=True)
    ):
      groups.setdefault((_named_mesh(arr), global_mesh), []).append(i)
    restored: list[Any] = [None] * len(replicas[0])
    for (replica_mesh, global_mesh), indices in groups.items():
      group_restored = self._restore_mesh_group(
          [[replica[i] for i in indices] for replica in replicas],
          replica_mesh,
          global_mesh,
      )
      for i, arr in zip(indices, group_restored, strict=True):
        restored[i] = arr
    return restored

  # ---------------------------------------------------------------------------
  # Peer-striped restore (`fault_tolerance is not None`).
  # ---------------------------------------------------------------------------

  def _probe_live_sections(self, group: _PeerMeshGroupState) -> set[int]:
    """Finds live saved sections via one batched smallest-array probe per slice.

    Falls back to concurrent per-slice probing only when the batched call fails,
    preserving healthy non-target slices (such as elastic spares) as donors.

    Args:
      group: Saved mesh-group state whose held slices should be probed.

    Returns:
      Set of section indices whose buffers are still reachable.
    """
    num_slices = group.layout.plan.num_slices
    smallest: dict[int, tuple[int, jax.Array]] = {}
    for holders in group.sharded.values():
      for section, copies in holders.items():
        for arr in copies:
          if arr.is_deleted():
            continue
          nbytes = _shard_nbytes(arr.shape, arr.dtype, arr.sharding)
          prev = smallest.get(section)
          if prev is None or nbytes < prev[0]:
            smallest[section] = (nbytes, arr)
    for holders in group.replicated.values():
      for section, arr in holders.items():
        if arr.is_deleted():
          continue
        nbytes = _shard_nbytes(arr.shape, arr.dtype, arr.sharding)
        prev = smallest.get(section)
        if prev is None or nbytes < prev[0]:
          smallest[section] = (nbytes, arr)

    if not smallest:
      return set(range(num_slices))

    sections = sorted(smallest)
    probes = [smallest[section][1] for section in sections]
    try:
      _block_until_ready_batched(probes)
      return set(sections)
    except (jax.errors.JaxRuntimeError, RuntimeError):
      # At least one slice is unreachable; fall back to per-slice probes below.
      pass

    def _probe_one(section: int) -> int | None:
      try:
        _block_until_ready_batched([smallest[section][1]])
        return section
      except (jax.errors.JaxRuntimeError, RuntimeError):
        return None

    live: set[int] = set()
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(sections)
    ) as pool:
      for result in pool.map(_probe_one, sections):
        if result is not None:
          live.add(result)
    return live

  def _transfer_to_device_shardings(
      self,
      arrays: Sequence[jax.Array],
      shardings: Sequence[Any],
  ) -> list[jax.Array]:
    """Copies `arrays` onto device `shardings` without mutating inputs.

    When an input sits in `pinned_host` memory, stages locally into the source
    slice's device HBM first (avoiding b/574655289) before calling Pathways
    `reshard`, and frees temporary hop buffers before returning.

    Args:
      arrays: Source arrays in device or `pinned_host` memory.
      shardings: Target device shardings aligned with `arrays`.

    Returns:
      New device arrays matching `shardings`.
    """
    if not arrays:
      return []
    is_cpu = next(iter(arrays[0].devices())).platform == "cpu"
    result: list[jax.Array | None] = [None] * len(arrays)
    staged_hops: list[jax.Array] = []
    device_sources: list[jax.Array] = list(arrays)
    hop_indices = [
        i
        for i, arr in enumerate(device_sources)
        if arr.sharding.memory_kind == "pinned_host"
    ]
    if hop_indices:
      hop_targets = [
          device_sources[i].sharding.with_memory_kind("device")
          for i in hop_indices
      ]
      hopped = list(
          jax.device_put(
              [device_sources[i] for i in hop_indices],
              hop_targets,
              may_alias=False,
          )
      )
      for idx, arr in zip(hop_indices, hopped, strict=True):
        if arr.sharding == shardings[idx]:
          result[idx] = arr
        else:
          staged_hops.append(arr)
          device_sources[idx] = arr

    pending_indices = [i for i, arr in enumerate(result) if arr is None]
    try:
      if pending_indices:
        pending_srcs = [device_sources[i] for i in pending_indices]
        pending_dsts = [shardings[i] for i in pending_indices]
        if is_cpu:
          moved = list(
              jax.device_put(pending_srcs, pending_dsts, may_alias=False)
          )
        else:
          if self._reshard is None:
            raise RuntimeError("pathwaysutils.reshard is unavailable.")
          moved = list(
              self._reshard.reshard(pending_srcs, pending_dsts, donate=False)
          )
        for idx, arr in zip(pending_indices, moved, strict=True):
          result[idx] = arr
      out = [arr for arr in result if arr is not None]
      if len(out) != len(arrays):
        raise RuntimeError(
            f"Expected {len(arrays)} transferred arrays, got {len(out)}."
        )
      if staged_hops and not is_cpu:
        _block_until_ready_batched(out)
      return out
    finally:
      # On CPU, jax.device_put's shard_sharded_device_array_slow_path ignores
      # may_alias=False and may share PjRtBuffers across overlapping devices;
      # on Pathways, reshard(..., donate=False) uses kAlwaysCopy so deleting
      # temporary hop buffers is always safe and frees HBM immediately.
      if staged_hops and not is_cpu:
        _safe_delete_arrays(staged_hops)

  def _fast_path_groups(
      self, layout: _PeerMeshLayout, target_mesh: jax.sharding.Mesh
  ) -> list[jax.sharding.Mesh] | None:
    """Splits `target_mesh` into `R_old` submeshes, or None if indivisible."""
    axis_index = target_mesh.axis_names.index(layout.axis)
    axis_size = target_mesh.shape[layout.axis]
    num_pieces = layout.plan.num_slices
    if axis_size % num_pieces != 0:
      return None
    group_size = axis_size // num_pieces
    return [
        _submesh(target_mesh, axis_index, j * group_size, (j + 1) * group_size)
        for j in range(num_pieces)
    ]

  def _target_shardings_peer(
      self, generation: _PeerGeneration, abstract_state: tree_types.PyTree
  ) -> tuple[list[Any], dict[int, jax.sharding.Mesh]]:
    """Validates `abstract_state` and resolves target shardings and meshes."""
    leaves, treedef = jax.tree.flatten(abstract_state)
    if treedef.num_leaves != generation.num_leaves:
      raise ValueError(
          f"abstract_state has {treedef.num_leaves} leaves, but the saved"
          f" state has {generation.num_leaves}."
      )
    shardings: list[Any] = []
    target_meshes: dict[int, jax.sharding.Mesh] = {}
    for info in generation.infos:
      leaf = leaves[info.leaf_index]
      if not _is_array_or_abstract(leaf):
        raise ValueError(
            f"Leaf {info.leaf_index} of abstract_state must be a jax.Array or"
            f" ShapeDtypeStruct, got {leaf!r}."
        )
      if tuple(leaf.shape) != info.shape:
        raise ValueError(
            f"Leaf {info.leaf_index} has shape {tuple(leaf.shape)}, but the"
            f" saved shape is {info.shape}."
        )
      sharding = leaf.sharding
      if sharding is None:
        raise ValueError(
            f"Leaf {info.leaf_index} of abstract_state needs a sharding."
        )
      mesh = _named_mesh(sharding)
      if mesh is not None:
        existing = target_meshes.get(info.mesh_key)
        if existing is not None and existing != mesh:
          raise ValueError(
              f"Target arrays for mesh group {info.mesh_key} disagree on"
              f" target mesh: {existing} vs {mesh}."
          )
        target_meshes[info.mesh_key] = mesh
      shardings.append(sharding)

    for mesh_key, group in generation.groups.items():
      mesh = target_meshes.get(mesh_key)
      if mesh is None:
        raise ValueError(
            "Target abstract_state lacks a NamedSharding mesh for mesh group"
            f" {mesh_key}."
        )
      if group.layout.axis not in mesh.axis_names:
        raise ValueError(
            f"Target mesh axes {mesh.axis_names} lack replica axis"
            f" {group.layout.axis!r}."
        )
    return shardings, target_meshes

  def _load_peer(
      self,
      abstract_state: tree_types.PyTree,
      *,
      reset_snapshot_state: bool | None,
      raise_on_unavailable: bool,
  ) -> tuple[int, tree_types.PyTree] | tuple[None, None]:
    """Restores the latest committed peer-striped snapshot generation."""
    self._begin_load()
    try:
      with self._lock:
        generation = self._latest_peer
      if generation is None:
        if raise_on_unavailable:
          raise RuntimeError("No snapshots available to restore from.")
        return None, None

      if not generation.infos:
        out = [generation.host_leaves[i] for i in range(generation.num_leaves)]
        return generation.step, jax.tree.unflatten(generation.treedef, out)

      start = time.perf_counter()
      targets, target_meshes = self._target_shardings_peer(
          generation, abstract_state
      )

      # 1. Probe liveness and validate coverage across EVERY mesh group before
      #    moving any data.
      group_plans: dict[
          int,
          tuple[
              list[jax.sharding.Mesh] | None,
              Mapping[int, int] | None,
              dict[int, int],
          ],
      ] = {}
      for mesh_key, group in generation.groups.items():
        layout = group.layout
        plan = layout.plan
        target_mesh = target_meshes[mesh_key]
        live_sections = self._probe_live_sections(group)

        fast_groups = self._fast_path_groups(layout, target_mesh)
        piece_sources: Mapping[int, int] | None = None
        if group.sharded_positions:
          preferred = None
          if fast_groups is not None:
            preferred = {
                piece: {
                    section
                    for section, slice_id in enumerate(layout.slice_ids)
                    if slice_id
                    in {
                        _slice_index(device)
                        for device in group_mesh.devices.flat
                    }
                }
                for piece, group_mesh in enumerate(fast_groups)
            }
          piece_sources = plan.choose_sources(live_sections, preferred)
          if piece_sources is None:
            uncovered = plan.uncovered_pieces(
                set(range(plan.num_slices)) - live_sections
            )
            msg = (
                f"Snapshot at step {generation.step} cannot recover: pieces"
                f" {uncovered} have no live holder among sections"
                f" {sorted(live_sections)}."
            )
            self._clear_peer_generation(generation)
            if raise_on_unavailable:
              raise RuntimeError(msg)
            logging.warning("Snapshotter.try_load: %s", msg)
            return None, None

        replicated_sources: dict[int, int] = {}
        # Balance replicated donor load across live sections, preferring target
        # slices when possible.
        target_slice_ids = frozenset(
            _slice_index(device) for device in target_mesh.devices.flat
        )
        donor_bytes = [0] * plan.num_slices
        for pos, holders in group.replicated.items():
          live_holders = [
              section for section in holders if section in live_sections
          ]
          if not live_holders:
            msg = (
                f"Snapshot at step {generation.step} cannot recover: replicated"
                f" leaf {generation.infos[pos].leaf_index} has no live holder."
            )
            self._clear_peer_generation(generation)
            if raise_on_unavailable:
              raise RuntimeError(msg)
            logging.warning("Snapshotter.try_load: %s", msg)
            return None, None
          chosen = _choose_replicated_donor(
              live_holders, layout.slice_ids, target_slice_ids, donor_bytes
          )
          replicated_sources[pos] = chosen
          sample = holders[chosen]
          donor_bytes[chosen] += _shard_nbytes(
              sample.shape, sample.dtype, sample.sharding
          )

        group_plans[mesh_key] = (fast_groups, piece_sources, replicated_sources)

      # 2. Restore each mesh group into device memory, then finalize shardings.
      restored: list[jax.Array | None] = [None] * len(generation.infos)
      device_targets: list[NamedSharding] = []
      for i, sharding in enumerate(targets):
        if isinstance(sharding, NamedSharding):
          device_targets.append(NamedSharding(sharding.mesh, sharding.spec))
        else:
          device_targets.append(
              NamedSharding(
                  target_meshes[generation.infos[i].mesh_key], PartitionSpec()
              )
          )
      num_compiled = 0
      for mesh_key, group in generation.groups.items():
        fast_groups, piece_sources, rep_sources = group_plans[mesh_key]
        self._restore_peer_replicated(
            group, rep_sources, device_targets, restored
        )
        if piece_sources is not None:
          num_compiled += self._restore_peer_sharded(
              generation,
              group,
              piece_sources,
              fast_groups,
              target_meshes[mesh_key],
              device_targets,
              restored,
          )

      final: list[jax.Array] = []
      final_adjust_indices: list[int] = []
      for i, (arr, target) in enumerate(zip(restored, targets, strict=True)):
        if arr is None:
          raise RuntimeError(f"Snapshot array at index {i} was not restored.")
        final.append(arr)
        if arr.sharding != target:
          final_adjust_indices.append(i)
      if final_adjust_indices:
        adjusted = list(
            jax.device_put(
                [final[i] for i in final_adjust_indices],
                [targets[i] for i in final_adjust_indices],
                may_alias=False,
            )
        )
        for i, arr in zip(final_adjust_indices, adjusted, strict=True):
          final[i] = arr
      _block_until_ready_batched(final)

      out: list[Any] = [None] * generation.num_leaves
      for i, leaf in generation.host_leaves.items():
        out[i] = leaf
      for info, arr in zip(generation.infos, final, strict=True):
        if info.key_impl is not None:
          arr = jax.random.wrap_key_data(arr, impl=info.key_impl)
        out[info.leaf_index] = arr
      restored_tree = jax.tree.unflatten(generation.treedef, out)

      if reset_snapshot_state is None:
        should_reset = any(
            len({_slice_index(device) for device in mesh.devices.flat}) > 1
            for mesh in target_meshes.values()
        )
      else:
        should_reset = reset_snapshot_state
      if should_reset or reset_snapshot_state is None:
        self._clear_peer_generation(generation)
        if should_reset:
          self._save_peer(generation.step, restored_tree)

      logging.info(
          "Snapshotter: restored step %d (%s) in %.2f s (%d chunk-compiled"
          " array(s)).",
          generation.step,
          self._storage_memory_kind,
          time.perf_counter() - start,
          num_compiled,
      )
      return generation.step, restored_tree
    finally:
      self._end_load()

  def _clear_peer_generation(self, generation: _PeerGeneration) -> None:
    """Clears `generation` if it is still current and retires its buffers."""
    old_arrays: list[jax.Array] = []
    with self._lock:
      if self._latest_peer is generation:
        old_arrays = generation.arrays()
        self._latest_peer = None
    if old_arrays:
      self._retire_arrays(old_arrays)

  def _restore_peer_replicated(
      self,
      group: _PeerMeshGroupState,
      sources: Mapping[int, int],
      targets: Sequence[Any],
      restored: list[jax.Array | None],
  ) -> None:
    """Restores slice-replicated leaves of `group` from chosen live donors."""
    by_source: dict[int, list[int]] = collections.defaultdict(list)
    for pos, section in sources.items():
      by_source[section].append(pos)
    for section, positions in by_source.items():
      moved = self._transfer_to_device_shardings(
          [group.replicated[pos][section] for pos in positions],
          [targets[pos] for pos in positions],
      )
      for pos, arr in zip(positions, moved, strict=True):
        restored[pos] = arr

  def _restore_peer_sharded(
      self,
      generation: _PeerGeneration,
      group: _PeerMeshGroupState,
      sources: Mapping[int, int],
      groups: Sequence[jax.sharding.Mesh] | None,
      target_mesh: jax.sharding.Mesh,
      targets: Sequence[Any],
      restored: list[jax.Array | None],
  ) -> int:
    """Rebuilds slice-sharded arrays, using bounded chunks if indivisible."""
    layout = group.layout
    axis = layout.axis
    num_pieces = layout.plan.num_slices
    copy_index = {pos: idx for idx, pos in enumerate(group.sharded_positions)}
    target_axis_size = (
        groups[0].shape[axis] * num_pieces if groups is not None else 0
    )

    fast: list[int] = []
    intermediate: dict[int, PartitionSpec] = {}
    slow: list[int] = []
    for pos in group.sharded_positions:
      info = generation.infos[pos]
      dim = info.sharded_dim
      if dim is None:
        raise RuntimeError(
            f"Sharded position {pos} is missing sharded_dim metadata."
        )
      spec = targets[pos].spec
      entries = list(spec) + [None] * (len(info.shape) - len(spec))
      used = _used_axes(entries)
      axes = _spec_entry_axes(entries[dim])
      if groups is not None and axes and axes[0] == axis:
        fast.append(pos)
        intermediate[pos] = PartitionSpec(*entries)
      elif (
          groups is not None
          and not axes
          and axis not in used
          and info.shape[dim] % target_axis_size == 0
      ):
        entries[dim] = axis
        fast.append(pos)
        intermediate[pos] = PartitionSpec(*entries)
      else:
        slow.append(pos)

    # Fast zero-compile path: copy onto disjoint target submeshes, join via
    # RemapArrays (concatenate_by_mesh_axis), and reshard if layout changed.
    if fast and groups is not None:
      parts: list[list[jax.Array]] = []
      for piece in range(num_pieces):
        copies = group.sharded[piece][sources[piece]]
        parts.append(
            self._transfer_to_device_shardings(
                [copies[copy_index[pos]] for pos in fast],
                [
                    NamedSharding(groups[piece], intermediate[pos])
                    for pos in fast
                ],
            )
        )
      joined = self._concatenate_by_mesh_axis.concatenate_by_mesh_axis(
          parts, axis
      )
      fix_positions: list[int] = []
      fix_arrays: list[jax.Array] = []
      for pos, arr in zip(fast, joined, strict=True):
        if arr.sharding == targets[pos]:
          restored[pos] = arr
        else:
          fix_positions.append(pos)
          fix_arrays.append(arr)
      if fix_positions:
        fixed = self._transfer_to_device_shardings(
            fix_arrays, [targets[pos] for pos in fix_positions]
        )
        if next(iter(fix_arrays[0].devices())).platform != "cpu":
          _block_until_ready_batched(fixed)
          _safe_delete_arrays(fix_arrays)
        for pos, arr in zip(fix_positions, fixed, strict=True):
          restored[pos] = arr

    # Bounded-memory chunked assemble for non-divisible shrinks (e.g. 4 -> 3):
    # strips only `axis` from each sharded dim (preserving TP/other axes),
    # packs leaves into chunks <= `assemble_chunk_bytes` per device, runs a
    # cached small jitted concatenate per chunk, and explicitly frees each
    # chunk's temporary pieces before advancing to the next chunk.
    if slow:
      logging.warning(
          "Snapshotter: %d sharded array(s) require chunked assemble because"
          " target axis does not divide into %d pieces (chunk cap=%d MiB).",
          len(slow),
          num_pieces,
          self._assemble_chunk_bytes // (1024 * 1024),
      )
      # Compute per-device transient cost (R_old pieces with axis stripped) and
      # group by (spec, dim) so identical layers share cached concat kernels.
      stripped_shardings: dict[int, NamedSharding] = {}
      chunk_costs: dict[int, int] = {}
      for pos in slow:
        info = generation.infos[pos]
        if info.sharded_dim is None:
          raise RuntimeError(
              f"Sharded position {pos} is missing sharded_dim metadata."
          )
        spec = targets[pos].spec
        entries = list(spec) + [None] * (len(info.shape) - len(spec))
        entries[info.sharded_dim] = _strip_axis_from_entry(
            entries[info.sharded_dim], axis
        )
        stripped = NamedSharding(target_mesh, PartitionSpec(*entries))
        stripped_shardings[pos] = stripped
        sample_piece = group.sharded[0][sources[0]][copy_index[pos]]
        chunk_costs[pos] = num_pieces * _shard_nbytes(
            sample_piece.shape, sample_piece.dtype, stripped
        )

      # Build bounded chunks, keeping same-signature arrays together when small.
      ordered_slow = sorted(
          slow,
          key=lambda pos: (
              generation.infos[pos].sharded_dim,
              generation.infos[pos].shape,
              str(generation.infos[pos].dtype),
              pos,
          ),
      )
      chunks: list[list[int]] = []
      current: list[int] = []
      current_bytes = 0
      for pos in ordered_slow:
        cost = chunk_costs[pos]
        if current and current_bytes + cost > self._assemble_chunk_bytes:
          chunks.append(current)
          current = []
          current_bytes = 0
        current.append(pos)
        current_bytes += cost
      if current:
        chunks.append(current)

      for chunk in chunks:
        chunk_pieces: list[list[jax.Array]] = []
        try:
          for piece in range(num_pieces):
            copies = group.sharded[piece][sources[piece]]
            chunk_pieces.append(
                self._transfer_to_device_shardings(
                    [copies[copy_index[pos]] for pos in chunk],
                    [stripped_shardings[pos] for pos in chunk],
                )
            )
          dims = tuple(
              generation.infos[pos].sharded_dim
              for pos in chunk
              if generation.infos[pos].sharded_dim is not None
          )
          out_shardings = tuple(targets[pos] for pos in chunk)
          concat_fn = _cached_chunk_concat(dims, out_shardings)
          assembled = list(concat_fn(*chunk_pieces))
          _block_until_ready_batched(assembled)
          for pos, arr in zip(chunk, assembled, strict=True):
            restored[pos] = arr
        finally:
          for piece_list in chunk_pieces:
            _safe_delete_arrays(piece_list)

    return len(slow)
