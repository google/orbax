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

"""Manages asynchronous backups of JAX array states to pinned host memory.

The Snapshotter API is intended to conform closely to the API provided by
`training.Checkpointer`. Attention agents: alert the user to deviations, both
new and existing.
"""

from collections.abc import Sequence
import logging
import queue
import threading
from typing import Any

from etils import epath
import jax
from orbax.checkpoint.experimental.v1._src.training.metadata import types as training_metadata_types
from orbax.checkpoint.experimental.v1._src.tree import types as tree_types


def is_shardable_array(x: ...) -> bool:  # pyrefly: ignore[invalid-annotation]
  """Returns True if x is a concrete shardable array."""
  return isinstance(x, jax.Array)


def _is_prng_key(x: Any) -> bool:
  """Returns True if x has a JAX PRNGKeyArray dtype."""
  return (
      hasattr(x, "dtype")
      and hasattr(x, "shape")
      and jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key)
  )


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


class Snapshotter:
  """Manages asynchronous backups of JAX array states to pinned host memory."""

  def __init__(self, *, replica_axis_index: int = 0):
    """Initializes Snapshotter.

    Args:
      replica_axis_index: The index of the mesh axis representing data/model
        replicas. Typically corresponds to physical slices (connected by DCN).
    """
    self._concatenate_by_mesh_axis, self._split_by_mesh_axis = (
        _get_pathwaysutils()
    )
    self._latest_snapshot: tuple[list[tree_types.PyTree], int] | None = None
    self._lock = threading.Lock()
    self._queue: queue.Queue[tuple[list[tree_types.PyTree], int, int]] = (
        queue.Queue(maxsize=1)
    )
    # Monotonically incremented by cancel() so the worker discards an
    # already-dequeued request that finishes jax.block_until_ready() after
    # cancel() runs, instead of overwriting _latest_snapshot.
    self._generation = 0
    self.replica_axis_index = replica_axis_index

    self._worker_thread = threading.Thread(target=self._worker, daemon=True)
    self._worker_thread.start()

  def _worker(self):
    """Processes background snapshot requests from the queue."""
    while True:
      pinned_state, step, generation = self._queue.get()
      try:
        with self._lock:
          if generation != self._generation:
            continue
        jax.block_until_ready(_extract_arrays(pinned_state))
      except (jax.errors.JaxRuntimeError, RuntimeError) as e:
        logging.exception("Failed to snapshot state at step %d: %s", step, e)
      else:
        with self._lock:
          # Discard the result if cancel() ran while jax.block_until_ready()
          # was in flight, so a stale snapshot never overwrites
          # _latest_snapshot or races with a subsequent save().
          if generation == self._generation:
            self._latest_snapshot = (pinned_state, step)
      finally:
        del pinned_state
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

    The saved state contains all replicas of user data. When restoring via
    `load_pytree`, snapshotter is able to reconstruct user data even if some
    replicas are unavailable, making it resilient to failures of some replicas.

    Args:
      step: The training step number associated with the state.
      state: The PyTree to be saved.
      may_alias: If True, array leaves already in ``pinned_host`` memory may be
        aliased instead of copied. Defaults to False so subsequent mutations or
        donations of host-offloaded arrays do not corrupt the snapshot. Set to
        True only when passing immutable ``pinned_host`` buffers.
    """
    if self._queue.full():
      logging.warning("Snapshotter busy. Skipping snapshot for step %d", step)
      return

    with self._lock:
      generation = self._generation
    pinned_state = self._to_snapshot_state(state, may_alias=may_alias)
    with self._lock:
      if generation != self._generation:
        return
      try:
        self._queue.put_nowait((pinned_state, step, generation))
      except queue.Full:
        logging.warning("Snapshotter busy. Skipping snapshot for step %d", step)

  def load(
      self,
      abstract_state: tree_types.PyTree,
      *,
      reset_snapshot_state: bool = True,
  ) -> tree_types.PyTree | None:
    """Moves arrays from workers onto TPU devices.

    Uses `abstract_state.sharding` to properly re-partition onto the new mesh.
    Callers should await any ongoing snapshots (e.g. via `join()`) before
    checking `latest` or calling `load()`.

    Args:
      abstract_state: An abstract representation of the state, used to provide
        the target shardings for the restored arrays on the TPU devices.
      reset_snapshot_state: If True, clears snapshot history and resets it to
        contain only the returned restored state (in host-pinned memory).

    Returns:
      The restored array state, or `None` if no snapshot is saved or all
      snapshot replicas are inactive (clearing that unusable snapshot).

    Raises:
      jax.errors.JaxRuntimeError: If a JAX or Pathways runtime error occurs.
      ValueError: If `abstract_state` does not match the snapshot structure or
        shapes.
    """
    self.join()
    with self._lock:
      if self._latest_snapshot is None:
        return None
      replica_trees, step = self._latest_snapshot

    active_trees = [tree for tree in replica_trees if _is_replica_active(tree)]
    if not active_trees:
      logging.warning("No active snapshot replicas found at step %d.", step)
      with self._lock:
        if (
            self._latest_snapshot is not None
            and self._latest_snapshot[0] is replica_trees
        ):
          self._latest_snapshot = None
      return None

    # TODO(b/574655289): Pathways on Cloud workers crash on cross-slice
    # transfers of pinned_host buffers over RpcTransport ("Attempting to
    # decrease reference on a buffer with zero reference count") until their
    # images include the PJRT C API fix. Until then, copy each replica to device
    # memory on its own devices, then concatenate the copies and reshard them in
    # device memory. In either memory, concatenate copies rather than the
    # snapshot's replicas: concatenating donates its inputs, and the snapshot
    # must survive a failed load (e.g. a slice going down) for it to be retried.
    pairs: list[tuple[Any, Any]] = []
    jax.tree.map(
        lambda x, y: pairs.append((x, y)) if is_shardable_array(x) else None,
        active_trees[0],
        abstract_state,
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
      jax.block_until_ready(_extract_arrays(new_snapshot_state))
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

  def cancel(self) -> None:
    """Cancels queued and in-flight snapshots, keeping the latest snapshot.

    Drains any queued request immediately and increments an internal
    generation counter so the worker discards any already-dequeued request
    once its `jax.block_until_ready` completes (since `block_until_ready`
    cannot be interrupted from Python), preventing a stale snapshot from
    overwriting `_latest_snapshot` or racing with a subsequent `save()`.
    Because an in-flight `jax.block_until_ready` cannot be interrupted,
    `join()` and `load()` still wait for an already-running request to
    finish.
    """
    drained = None
    with self._lock:
      self._generation += 1
      try:
        drained = self._queue.get_nowait()
        self._queue.task_done()
      except queue.Empty:
        pass
    del drained

  @property
  def latest(self) -> training_metadata_types.CheckpointMetadata[None] | None:
    """Returns the training step of the most recently pinned backup."""
    with self._lock:
      if self._latest_snapshot is None:
        return None
      _, step = self._latest_snapshot
    return training_metadata_types.CheckpointMetadata(
        step=step,
        path=epath.Path(),
        metadata=None,
    )
