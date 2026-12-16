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

"""Manages asynchronous backups of JAX array states to pinned host memory."""

from collections.abc import Sequence
import dataclasses
import logging
import queue
import threading
from typing import Any

from etils import epath
import jax
from orbax.checkpoint.experimental.v1._src.training.metadata import types as training_metadata_types
from orbax.checkpoint.experimental.v1._src.training.pathways import striped
from orbax.checkpoint.experimental.v1._src.tree import types as tree_types


def is_shardable_array(x: ...) -> bool:  # pyrefly: ignore[invalid-annotation]
  """Returns True if x is a concrete shardable array."""
  return isinstance(x, jax.Array)


_is_prng_key = striped.is_prng_key


def _unwrap_if_prng_key(x: Any) -> Any:
  """Extracts the underlying key data buffer if x is a PRNGKeyArray."""
  return jax.random.key_data(x) if _is_prng_key(x) else x


def _wrap_if_prng_key(x: Any, orig_x: Any) -> Any:
  """Wraps raw array x into a PRNGKeyArray if orig_x was a PRNGKeyArray."""
  if _is_prng_key(orig_x):
    return jax.random.wrap_key_data(x, dtype=orig_x.dtype)
  return x


def _named_mesh(leaf: Any) -> jax.sharding.Mesh | None:
  """Returns `leaf`'s `Mesh` if it uses `NamedSharding`, else None."""
  sharding = getattr(leaf, "sharding", None)
  if isinstance(sharding, jax.sharding.NamedSharding) and isinstance(
      sharding.mesh, jax.sharding.Mesh
  ):
    return sharding.mesh
  return None


def _is_replica_active(replica_tree: tree_types.PyTree) -> bool:
  """Returns True if `replica_tree`'s slice placements are reachable."""
  probes = {
      _named_mesh(array) or array.sharding: array
      for array in _extract_arrays(replica_tree)
  }
  if not probes:
    return True
  unwrapped = list(probes.values())
  try:
    jax.block_until_ready(unwrapped * 2 if len(unwrapped) == 1 else unwrapped)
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
  specs = [tuple(getattr(array.sharding, "spec")) for array in replica_arrays]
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
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  shardings = [
      replicated
      if isinstance(array.sharding, jax.sharding.SingleDeviceSharding)
      else array.sharding
      for array in arrays
  ]
  return _replace_arrays(tree, _put_arrays(arrays, shardings))


def _safe_delete_arrays(obj: Any) -> None:
  """Deletes all live JAX arrays in `obj`, suppressing runtime errors."""
  for leaf in jax.tree.leaves(obj):
    if isinstance(leaf, striped.StripedSnapshot):
      _safe_delete_arrays(leaf.slice_blocks)
      if not leaf.may_alias_sidecar:
        _safe_delete_arrays(leaf.sidecar_slices)
    else:
      striped.safe_delete_array(leaf)


def _collect_striped_targets(
    snapshot: striped.StripedSnapshot,
) -> list[jax.Array]:
  """Collects underlying JAX arrays to wait on for a ``StripedSnapshot``."""
  targets: list[jax.Array] = []
  for slice_tuple in snapshot.slice_blocks:
    targets.extend(slice_tuple)
  if snapshot.sidecar_slices is not None:
    targets.extend(_extract_arrays(snapshot.sidecar_slices))
  return targets


def _finalize_restored_arrays(
    arrays: Sequence[jax.Array],
    pairs: Sequence[tuple[Any, Any]],
) -> list[jax.Array]:
  """Validates restored shapes and moves `arrays` onto target shardings."""
  for array, (orig_leaf, abstract_leaf) in zip(arrays, pairs, strict=True):
    restored_shape = _wrap_if_prng_key(array, orig_leaf).shape
    if (target_shape := tuple(abstract_leaf.shape)) != restored_shape:
      raise ValueError(
          f"Restored replica shape mismatch: {target_shape} !="
          f" {restored_shape}."
      )
  return _put_arrays(
      list(arrays), [abstract_leaf.sharding for _, abstract_leaf in pairs]
  )


def _get_pathwaysutils():
  """Imports and returns pathwaysutils experimental modules."""
  try:
    # pylint: disable=g-import-not-at-top
    from pathwaysutils.experimental import concatenate_by_mesh_axis  # pyrefly: ignore[missing-import]
    from pathwaysutils.experimental import split_by_mesh_axis  # pyrefly: ignore[missing-import]
  except ImportError as e:
    raise ImportError(
        "Snapshotter requires pathwaysutils. Please ensure pathwaysutils is"
        " installed or linked via"
        " //orbax/checkpoint/experimental/v1:pathways_support."
    ) from e
  return concatenate_by_mesh_axis, split_by_mesh_axis


@dataclasses.dataclass(frozen=True)
class _FullReplicaSaveTask:
  """Queued background task for a full-replica snapshot."""

  pinned_state: list[tree_types.PyTree]
  step: int
  may_alias: bool = False


@dataclasses.dataclass(frozen=True)
class _StripedSaveTask:
  """Queued background task for a striped HBM-staged snapshot."""

  step: int
  plan: striped.StripePlan
  mesh: jax.sharding.Mesh
  hbm_blocks: tuple[jax.Array, ...]
  sidecar_slices: list[Any] | None
  may_alias: bool = False


class Snapshotter:
  """Manages asynchronous backups of JAX array states to pinned host memory."""

  def __init__(
      self,
      *,
      replica_axis_index: int = 0,
      fault_tolerance: int | None = None,
      reuse_pinned_host_buffers: bool = True,
  ):
    """Initializes Snapshotter.

    Args:
      replica_axis_index: The index of the mesh axis representing data/model
        replicas. Typically corresponds to physical slices (connected by DCN).
      fault_tolerance: Maximum simultaneous slice losses to tolerate with
        striped snapshotting. When ``None``, stores full-replica snapshots on
        every slice (default HEAD behavior). When set, striped mode compiles on
        the first matching save and temporarily stages packed blocks in device
        HBM until the background D2H transfer finishes (with an internal 256 MiB
        guardrail on temporary scratch HBM, excluding the staged output blocks).
      reuse_pinned_host_buffers: If ``True``, retains one extra spare copy of
        striped ``slice_blocks`` in ``pinned_host`` memory (roughly 2x
        steady-state striped block RAM; sidecar slices are retired immediately)
        so matching saves donate and reuse pinned host buffers.
    """
    if fault_tolerance is not None and fault_tolerance < 0:
      raise ValueError(
          f"fault_tolerance must be non-negative, got {fault_tolerance}."
      )
    self._concatenate_by_mesh_axis, self._split_by_mesh_axis = (
        _get_pathwaysutils()
    )
    self._latest_snapshot: tuple[list[tree_types.PyTree], int] | None = None
    self._latest_snapshot_may_alias: bool = False
    self._latest_striped: striped.StripedSnapshot | None = None
    self._spare_striped: striped.StripedSnapshot | None = None
    self._lock = threading.Lock()
    self._save_in_progress: bool = False
    self._active_loads = 0
    self._deferred_deletes: list[Any] = []
    self._queue = queue.Queue(maxsize=1)
    self.replica_axis_index = replica_axis_index
    self._fault_tolerance = fault_tolerance
    self._reuse_pinned_host_buffers = reuse_pinned_host_buffers
    self._striped_cache = striped.ProgramCache(
        max_entries=8,
        max_entries_by_namespace={"join": 64},
    )

    self._worker_thread = threading.Thread(target=self._worker, daemon=True)
    self._worker_thread.start()

  def _retire_objects(self, objs: Sequence[Any]) -> None:
    """Deletes retired snapshots now or defers until active loads finish."""
    items = [obj for obj in objs if obj is not None]
    if not items:
      return
    with self._lock:
      if self._active_loads > 0:
        self._deferred_deletes.extend(items)
        return
    for obj in items:
      _safe_delete_arrays(obj)

  def _publish_snapshot(
      self,
      *,
      full_replica: tuple[list[tree_types.PyTree], int] | None = None,
      may_alias: bool = False,
      striped_snap: striped.StripedSnapshot | None = None,
      retain_spare: bool = False,
  ) -> None:
    """Atomically publishes a snapshot and retires displaced arrays."""
    to_retire: list[Any] = []
    with self._lock:
      if (
          self._latest_snapshot is not None
          and not self._latest_snapshot_may_alias
      ):
        to_retire.append(self._latest_snapshot[0])
      if (
          retain_spare
          and self._latest_striped is not None
          and self._active_loads == 0
      ):
        old = self._latest_striped
        # Only slice_blocks are donated on reuse; retire sidecars immediately.
        if old.sidecar_slices is not None and not old.may_alias_sidecar:
          to_retire.append(old.sidecar_slices)
        to_retire.append(self._spare_striped)
        self._spare_striped = dataclasses.replace(
            old, sidecar_slices=None, may_alias_sidecar=False
        )
      else:
        to_retire.append(self._latest_striped)
        if not (striped_snap is not None and retain_spare):
          to_retire.append(self._spare_striped)
          self._spare_striped = None
      self._latest_striped = striped_snap
      self._latest_snapshot = full_replica
      self._latest_snapshot_may_alias = (
          may_alias if full_replica is not None else False
      )
    self._retire_objects(to_retire)

  def _end_load(self) -> None:
    """Decrements active load count and drains any deferred deletions."""
    to_delete: list[Any] = []
    with self._lock:
      self._active_loads -= 1
      if self._active_loads == 0 and self._deferred_deletes:
        to_delete = self._deferred_deletes
        self._deferred_deletes = []
    for obj in to_delete:
      _safe_delete_arrays(obj)

  def _pop_compatible_spare(
      self, plan: striped.StripePlan
  ) -> striped.StripedSnapshot | None:
    """Pops ``_spare_striped`` if compatible with `plan`, retiring mismatches."""
    spare: striped.StripedSnapshot | None = None
    stale_spare: striped.StripedSnapshot | None = None
    with self._lock:
      if self._spare_striped is not None and self._active_loads == 0:
        candidate = self._spare_striped
        self._spare_striped = None
        if (
            candidate.plan.cache_signature == plan.cache_signature
            and candidate.plan.slice_device_ids == plan.slice_device_ids
        ):
          spare = candidate
        else:
          stale_spare = candidate
    if stale_spare is not None:
      _safe_delete_arrays(stale_spare)
    return spare

  def _stage_striped(
      self,
      replicated: tree_types.PyTree,
      *,
      may_alias: bool,
  ) -> (
      tuple[
          striped.StripePlan,
          jax.sharding.Mesh,
          tuple[jax.Array, ...],
          list[Any] | None,
      ]
      | None
  ):
    """Stages strippable HBM blocks and sidecar slices, or returns None."""
    if self._fault_tolerance is None:
      return None
    plan = striped.plan_striping(
        replicated,
        replica_axis_index=self.replica_axis_index,
        fault_tolerance=self._fault_tolerance,
    )
    if plan is None:
      return None
    leaves, _ = jax.tree_util.tree_flatten(replicated)
    strippable_leaves = [leaves[idx] for idx in plan.strippable_indices]
    mesh = strippable_leaves[0].sharding.mesh
    # TODO(stoelinga): Avoid blocking the first save() on cold compilation
    # (e.g., pre-compile asynchronously and skip/fall back until ready).
    prog = striped.try_compile_stripe_program(self._striped_cache, plan, mesh)
    if prog is None:
      return None
    hbm_blocks = tuple(prog(*strippable_leaves))
    try:
      sidecar_slices: list[Any] | None = None
      if plan.sidecar_indices:
        sidecar_tree = tuple(leaves[idx] for idx in plan.sidecar_indices)
        if not _extract_arrays(sidecar_tree):
          sidecar_slices = [sidecar_tree] * plan.num_slices
        else:
          sidecar_slices = self._to_snapshot_state(
              sidecar_tree, may_alias=may_alias
          )
          if len(sidecar_slices) != plan.num_slices:
            raise ValueError(
                "All JAX arrays must have the same number of replicas along the"
                f" replica axis, got {len(sidecar_slices)} and"
                f" {plan.num_slices}."
            )
    except Exception:
      _safe_delete_arrays(hbm_blocks)
      raise
    return plan, mesh, hbm_blocks, sidecar_slices

  def _copy_hbm_to_slice_blocks(
      self,
      plan: striped.StripePlan,
      mesh: jax.sharding.Mesh,
      hbm_blocks: tuple[jax.Array, ...],
      spare: striped.StripedSnapshot | None,
  ) -> tuple[tuple[jax.Array, ...], ...]:
    """Copies striped HBM blocks to per-slice ``pinned_host`` blocks."""
    spare_whole: tuple[jax.Array, ...] | None = None
    pinned_blocks: tuple[jax.Array, ...] | None = None
    try:
      if spare is not None:
        spare_whole = tuple(
            self._concatenate_by_mesh_axis.concatenate_by_mesh_axis(
                list(spare.slice_blocks), plan.replica_axis
            )
        )
        copy_prog = striped.compile_or_get_copy_to_donated_pinned(
            self._striped_cache, plan, mesh
        )
        pinned_blocks = tuple(copy_prog(hbm_blocks, spare_whole))
      else:
        pinned_blocks = tuple(
            jax.device_put(
                list(hbm_blocks),
                [
                    blk.sharding.with_memory_kind("pinned_host")
                    for blk in hbm_blocks
                ],
            )
        )
    finally:
      _safe_delete_arrays(hbm_blocks)
      _safe_delete_arrays(spare_whole)
      _safe_delete_arrays(spare)

    try:
      split_result = self._split_by_mesh_axis.split_by_mesh_axis(
          pinned_blocks, plan.replica_axis, donate=True
      )
      return tuple(tuple(slice_tuple) for slice_tuple in split_result)
    except Exception:
      _safe_delete_arrays(pinned_blocks)
      raise

  def _materialize_striped_snapshot(
      self,
      step: int,
      plan: striped.StripePlan,
      mesh: jax.sharding.Mesh,
      hbm_blocks: tuple[jax.Array, ...],
      sidecar_slices: list[Any] | None,
      *,
      spare: striped.StripedSnapshot | None = None,
      may_alias: bool = False,
  ) -> striped.StripedSnapshot:
    """Copies staged HBM blocks to host, blocks until ready, and returns it."""
    slice_blocks: tuple[tuple[jax.Array, ...], ...] | None = None
    try:
      slice_blocks = self._copy_hbm_to_slice_blocks(
          plan, mesh, hbm_blocks, spare
      )
      candidate = striped.StripedSnapshot(
          step=step,
          plan=plan,
          slice_blocks=slice_blocks,
          sidecar_slices=sidecar_slices,
          may_alias_sidecar=may_alias,
      )
      jax.block_until_ready(_collect_striped_targets(candidate))
      return candidate
    except Exception:
      _safe_delete_arrays(slice_blocks)
      if not may_alias:
        _safe_delete_arrays(sidecar_slices)
      raise

  def _process_striped_hbm(
      self,
      step: int,
      plan: striped.StripePlan,
      mesh: jax.sharding.Mesh,
      hbm_blocks: tuple[jax.Array, ...],
      sidecar_slices: list[Any] | None,
      *,
      may_alias: bool = False,
  ) -> None:
    """Transfers staged HBM blocks to host memory and publishes snapshot."""
    spare = (
        self._pop_compatible_spare(plan)
        if self._reuse_pinned_host_buffers
        else None
    )
    try:
      candidate = self._materialize_striped_snapshot(
          step,
          plan,
          mesh,
          hbm_blocks,
          sidecar_slices,
          spare=spare,
          may_alias=may_alias,
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.exception(
          "Failed to snapshot striped state at step %d: %s", step, e
      )
      return
    self._publish_snapshot(
        striped_snap=candidate, retain_spare=self._reuse_pinned_host_buffers
    )

  def _worker(self):
    """Processes background snapshot requests from the queue."""
    while True:
      task = self._queue.get()
      try:
        if isinstance(task, _StripedSaveTask):
          self._process_striped_hbm(
              task.step,
              task.plan,
              task.mesh,
              task.hbm_blocks,
              task.sidecar_slices,
              may_alias=task.may_alias,
          )
        else:
          pinned_state = task.pinned_state
          step = task.step
          try:
            jax.block_until_ready(_extract_arrays(pinned_state))
          except (jax.errors.JaxRuntimeError, RuntimeError) as e:
            logging.exception(
                "Failed to snapshot state at step %d: %s", step, e
            )
          else:
            self._publish_snapshot(
                full_replica=(pinned_state, step), may_alias=task.may_alias
            )
          finally:
            del pinned_state
      except Exception as e:  # pylint: disable=broad-exception-caught
        logging.exception("Snapshotter worker error: %s", e)
      finally:
        del task
        with self._lock:
          self._save_in_progress = False
        self._queue.task_done()

  def _to_snapshot_state(
      self,
      state: tree_types.PyTree,
      *,
      may_alias: bool = False,
  ) -> list[tree_types.PyTree]:
    """Converts a PyTree into a list of replica PyTrees in pinned host memory.

    Args:
      state: The PyTree to be converted and split.
      may_alias: If True, array leaves already in ``pinned_host`` memory may be
        aliased instead of copied.

    Returns:
      A list of PyTrees where each PyTree represents a single replica of
      `state`. Non-array leaves (e.g., scalars, strings, metadata, Python
      objects) are preserved across all replica PyTrees.
    """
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

  def save(
      self,
      step: int,
      state: tree_types.PyTree,
      *,
      may_alias: bool = False,
  ) -> None:
    """Backs up JAX array states to pinned host memory, asynchronously.

    If previous snapshotting requests are still in progress, this request may
    be skipped.

    By default, the saved state contains all replicas of user data. When
    ``fault_tolerance`` is configured, strippable leaves are striped across
    slices with ``fault_tolerance + 1`` copies each (falling back to full
    replicas when ineligible or over budget). When restoring via ``load``,
    snapshotter reconstructs user data as long as required replicas/pieces
    remain reachable.

    Args:
      step: The training step number associated with the state.
      state: The PyTree to be saved.
      may_alias: If True, array leaves already in ``pinned_host`` memory may be
        aliased instead of copied. Defaults to False so subsequent mutations or
        donations of host-offloaded arrays do not corrupt the snapshot. Set to
        True only when passing immutable ``pinned_host`` buffers.
    """
    with self._lock:
      if self._save_in_progress:
        logging.warning("Snapshotter busy. Skipping snapshot for step %d", step)
        return
      self._save_in_progress = True

    try:
      source = (
          _replicate_single_device_leaves(state)
          if self._fault_tolerance is not None
          else state
      )
      staged = self._stage_striped(source, may_alias=may_alias)
      if staged is not None:
        plan, mesh, hbm_blocks, sidecar_slices = staged
        self._queue.put(
            _StripedSaveTask(
                step=step,
                plan=plan,
                mesh=mesh,
                hbm_blocks=hbm_blocks,
                sidecar_slices=sidecar_slices,
                may_alias=may_alias,
            )
        )
        return

      pinned_state = self._to_snapshot_state(source, may_alias=may_alias)

      self._queue.put(
          _FullReplicaSaveTask(
              pinned_state=pinned_state, step=step, may_alias=may_alias
          )
      )
    except BaseException:
      with self._lock:
        self._save_in_progress = False
      raise

  def _reset_from_restored_state(
      self, restored_state: tree_types.PyTree, step: int
  ) -> None:
    """Rebuilds the in-memory backup from ``restored_state``."""
    source = (
        _replicate_single_device_leaves(restored_state)
        if self._fault_tolerance is not None
        else restored_state
    )
    staged = self._stage_striped(source, may_alias=False)
    if staged is None:
      new_snapshot_state = self._to_snapshot_state(source)
      jax.block_until_ready(_extract_arrays(new_snapshot_state))
      self._publish_snapshot(full_replica=(new_snapshot_state, step))
      return

    plan, mesh, hbm_blocks, sidecar_slices = staged
    new_snap = self._materialize_striped_snapshot(
        step, plan, mesh, hbm_blocks, sidecar_slices
    )
    self._publish_snapshot(striped_snap=new_snap)

  def _restore_tree_from_replicas(
      self,
      active_trees: Sequence[tree_types.PyTree],
      abstract_tree: tree_types.PyTree,
      *,
      block: bool = False,
  ) -> tree_types.PyTree:
    """Restores a PyTree from active full-replica trees onto `abstract_tree`."""
    pairs: list[tuple[Any, Any]] = []
    jax.tree.map(
        lambda x, y: pairs.append((x, y)) if is_shardable_array(x) else None,
        active_trees[0],
        abstract_tree,
    )
    if not pairs:
      return active_trees[0]
    device_arrays = self._restore_replicas(
        active_trees, [_named_mesh(abstract_leaf) for _, abstract_leaf in pairs]
    )
    restored_arrays = _finalize_restored_arrays(device_arrays, pairs)
    if block:
      jax.block_until_ready(restored_arrays)
    return _replace_arrays(active_trees[0], restored_arrays)

  def _load_full_replica_snapshot(
      self,
      replica_trees: list[tree_types.PyTree],
      step: int,
      abstract_state: tree_types.PyTree,
      *,
      reset_snapshot_state: bool,
  ) -> tree_types.PyTree:
    """Restores state from full-replica snapshots."""
    active_trees = [tree for tree in replica_trees if _is_replica_active(tree)]
    if not active_trees:
      raise RuntimeError("No active replicas found.")

    # TODO(b/574655289): Pathways on Cloud workers crash on cross-slice
    # transfers of pinned_host buffers over RpcTransport ("Attempting to
    # decrease reference on a buffer with zero reference count") until their
    # images include the PJRT C API fix. Until then, copy each replica to device
    # memory on its own devices, then concatenate the copies and reshard them in
    # device memory. In either memory, concatenate copies rather than the
    # snapshot's replicas: concatenating donates its inputs, and the snapshot
    # must survive a failed load (e.g. a slice going down) for it to be retried.
    restored_state = self._restore_tree_from_replicas(
        active_trees, abstract_state, block=True
    )

    if reset_snapshot_state:
      self._reset_from_restored_state(restored_state, step)

    return restored_state

  def _load_striped_snapshot(
      self,
      snap: striped.StripedSnapshot,
      abstract_state: tree_types.PyTree,
      *,
      reset_snapshot_state: bool,
  ) -> tree_types.PyTree:
    """Restores state from a ``StripedSnapshot`` onto ``abstract_state``."""
    abs_leaves, abs_treedef = jax.tree_util.tree_flatten(abstract_state)
    if abs_treedef != snap.plan.treedef:
      raise ValueError(
          "abstract_state treedef does not match saved snapshot treedef."
      )

    smallest_idx = min(
        range(len(snap.slice_blocks[0])),
        key=lambda i: snap.slice_blocks[0][i].nbytes,
    )
    alive_slices: list[int] = []
    dead_device_ids: set[int] = set()
    for slice_idx, slice_tuple in enumerate(snap.slice_blocks):
      if _is_replica_active(slice_tuple[smallest_idx]):
        alive_slices.append(slice_idx)
      else:
        dead_device_ids.update(snap.plan.slice_device_ids[slice_idx])
    if dead_device_ids:
      self._striped_cache.evict_devices(dead_device_ids)

    target_mesh = _named_mesh(abs_leaves[snap.plan.strippable_indices[0]])
    compatible_mesh = False
    if (
        target_mesh is not None
        and tuple(target_mesh.axis_names) == snap.plan.mesh_axis_names
        and all(t == jax.sharding.AxisType.Auto for t in target_mesh.axis_types)
    ):
      norm_idx = striped.normalize_axis_index(
          self.replica_axis_index, target_mesh.axis_names
      )
      target_other_sizes = tuple(
          int(target_mesh.shape[ax])
          for i, ax in enumerate(target_mesh.axis_names)
          if i != norm_idx
      )
      compatible_mesh = target_other_sizes == snap.plan.other_axis_sizes

    effective_target_ids = (
        striped.get_slice_device_ids(target_mesh, self.replica_axis_index)
        if compatible_mesh and target_mesh is not None
        else [snap.plan.slice_device_ids[s] for s in alive_slices]
    )
    sources, slot_to_saved = striped.build_sources_table(
        snap.plan, alive_slices, effective_target_ids
    )

    slot_device_blocks: list[tuple[jax.Array, ...]] = []
    try:
      for slot_idx, saved_slice in enumerate(slot_to_saved):
        if saved_slice is not None:
          slot_device_blocks.append(
              tuple(_put_arrays(snap.slice_blocks[saved_slice]))
          )
        else:
          assert target_mesh is not None
          submesh = striped.make_slice_submesh(
              target_mesh, self.replica_axis_index, slot_idx
          )
          zero_prog = striped.compile_or_get_zero_fill_program(
              self._striped_cache, snap.plan, submesh
          )
          slot_device_blocks.append(tuple(zero_prog()))
      if len(slot_device_blocks) == 1:
        device_blocks = slot_device_blocks[0]
      else:
        device_blocks = self._concatenate_by_mesh_axis.concatenate_by_mesh_axis(
            slot_device_blocks, snap.plan.replica_axis
        )
    except Exception:
      _safe_delete_arrays(slot_device_blocks)
      raise

    join_sharding = device_blocks[0].sharding
    assert isinstance(join_sharding, jax.sharding.NamedSharding)
    assert isinstance(join_sharding.mesh, jax.sharding.Mesh)
    restored_strippable = striped.run_join_program(
        self._striped_cache,
        snap.plan,
        join_sharding.mesh,
        device_blocks,
        sources,
    )
    restored_leaves: list[Any] = [None] * len(abs_leaves)

    try:
      strippable_pairs = [
          (arr, abs_leaves[idx])
          for idx, arr in zip(
              snap.plan.strippable_indices, restored_strippable, strict=True
          )
      ]
      final_strippable = _finalize_restored_arrays(
          restored_strippable, strippable_pairs
      )
      restored_strippable = []
      for idx, leaf in zip(
          snap.plan.strippable_indices, final_strippable, strict=True
      ):
        restored_leaves[idx] = leaf

      if snap.plan.sidecar_indices:
        assert snap.sidecar_slices is not None
        active_sidecars = [
            s for s in snap.sidecar_slices if _is_replica_active(s)
        ]
        if not active_sidecars:
          raise RuntimeError("No active replicas found.")
        abs_sidecar = tuple(abs_leaves[i] for i in snap.plan.sidecar_indices)
        restored_sidecar = self._restore_tree_from_replicas(
            active_sidecars, abs_sidecar
        )
        for idx, val in zip(
            snap.plan.sidecar_indices, restored_sidecar, strict=True
        ):
          restored_leaves[idx] = val

      restored_state = jax.tree_util.tree_unflatten(
          abs_treedef, restored_leaves
      )
      jax.block_until_ready(_extract_arrays(restored_state))
      if reset_snapshot_state:
        self._reset_from_restored_state(restored_state, snap.step)
    except Exception:
      _safe_delete_arrays(restored_strippable)
      _safe_delete_arrays(restored_leaves)
      raise

    return restored_state

  def load(
      self,
      abstract_state: tree_types.PyTree,
      *,
      reset_snapshot_state: bool = True,
  ) -> tree_types.PyTree:
    """Move arrays from workers onto TPU devices.

    Uses `abstract_state.sharding` to properly re-partition onto the new mesh.

    Args:
      abstract_state: An abstract representation of the state, used to provide
        the target shardings for the restored arrays on the TPU devices.
      reset_snapshot_state: If True, clears snapshot history and resets it to
        contain only the returned restored state (in host-pinned memory).

    Returns:
      The restored array state.

    Raises:
      RuntimeError: If no snapshots are available to restore from.
    """
    with self._lock:
      striped_snap = self._latest_striped
      full_replica_snap = self._latest_snapshot
      if striped_snap is None and full_replica_snap is None:
        raise RuntimeError("No snapshots available to restore from.")
      self._active_loads += 1

    try:
      if striped_snap is not None:
        return self._load_striped_snapshot(
            striped_snap,
            abstract_state,
            reset_snapshot_state=reset_snapshot_state,
        )
      assert full_replica_snap is not None
      replica_trees, step = full_replica_snap
      return self._load_full_replica_snapshot(
          replica_trees,
          step,
          abstract_state,
          reset_snapshot_state=reset_snapshot_state,
      )
    finally:
      self._end_load()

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
              [jax.sharding.NamedSharding(submesh, spec) for spec in specs]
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

  def join(self) -> None:
    """Blocks until all queued snapshot requests have been processed."""
    self._queue.join()

  @property
  def latest(self) -> training_metadata_types.CheckpointMetadata[None] | None:
    """Returns the training step of the most recently pinned backup."""
    with self._lock:
      if self._latest_striped is not None:
        step = self._latest_striped.step
      elif self._latest_snapshot is not None:
        _, step = self._latest_snapshot
      else:
        return None
    return training_metadata_types.CheckpointMetadata(
        step=step,
        path=epath.Path(),
        metadata=None,
    )
