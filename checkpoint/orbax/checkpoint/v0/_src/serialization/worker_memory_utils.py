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

"""Utilities for managing worker memory usage."""

import collections
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import functools
import math

from absl import logging
import humanize
import jax
import numpy as np
from orbax.checkpoint.v0._src.multihost import dispatchers
from orbax.checkpoint.v0._src.multihost import multihost
from orbax.checkpoint._src.serialization import types


@functools.lru_cache(maxsize=4)
def _device_to_worker_ids(
    dispatcher: dispatchers.Dispatcher,
    devices: tuple[jax.Device, ...] | None = None,
) -> dict[int, int]:
  """Returns a mapping from device ID to worker ID.

  Works by using a remote Python function to obtain `multihost.process_index()`
  on
  each worker. This is then returned as a sharded array, where shard `i`,
  located on device `i`, contains the worker ID for which device `i` is local
  (`jax.local_devices()`).

  These contortions are necessary because there is not a straightforward API to
  obtain the mapping on Pathways.

  Args:
    dispatcher: The dispatcher instance to use.
    devices: Optional devices to query. Defaults to `jax.devices()`.

  Returns:
    A mapping from device ID to worker ID.
  """
  if devices is None:
    devices = tuple(jax.devices())
  fully_sharded_sharding = jax.sharding.NamedSharding(
      jax.sharding.Mesh(devices, 'x'),
      jax.sharding.PartitionSpec(
          'x',
      ),
  )

  def _get_worker_ids_impl(device_ids: jax.Array) -> jax.Array:
    return jax.make_array_from_callback(
        device_ids.shape,
        device_ids.sharding,
        lambda _: np.array(multihost.process_index(), dtype=np.int32).reshape(
            1,
        ),
        dtype=np.int32,
    )

  device_ids = jax.device_put(
      np.asarray([d.id for d in devices]),
      device=fully_sharded_sharding,
  )
  result_specs = jax.ShapeDtypeStruct(
      device_ids.shape, dtype=np.int32, sharding=fully_sharded_sharding
  )
  worker_ids = dispatcher.dispatch(
      _get_worker_ids_impl, input_arrays=device_ids, result_specs=result_specs
  )
  jax.block_until_ready(worker_ids)
  return {
      int(device_id): int(worker_id)
      for device_id, worker_id in zip(
          np.asarray(device_ids), np.asarray(worker_ids)
      )
  }


def _estimate_worker_memory_usage(
    arr: jax.Array | jax.ShapeDtypeStruct,
    *,
    replica_id: int | None,
    device_to_worker_ids_map: dict[int, int],
) -> dict[int, int]:
  """Estimates memory used by the array on each worker after transfer.

  Args:
    arr: The array or array spec to estimate memory usage for.
    replica_id: The replica id to use for estimation. If None, all replicas are
      used. Must be None when `arr` is a `jax.ShapeDtypeStruct`.
    device_to_worker_ids_map: A mapping from device ID to worker ID.

  Returns:
    A mapping from worker ID to estimated memory usage.
  """
  worker_memory_usage = dict.fromkeys(device_to_worker_ids_map.values(), 0)
  shard_memory_size = (
      int(np.prod(arr.sharding.shard_shape(arr.shape))) * arr.dtype.itemsize
  )
  if replica_id is None:
    devices = arr.sharding.device_set
  else:
    if not isinstance(arr, jax.Array):
      raise ValueError(
          'Filtering by `replica_id` requires a materialized `jax.Array`.'
      )
    devices = [
        shard.device
        for shard in arr.global_shards
        if shard.replica_id == replica_id
    ]
  for device in devices:
    worker_memory_usage[device_to_worker_ids_map[device.id]] += (
        shard_memory_size
    )
  return worker_memory_usage


def _device_set_cache_key(sharding: jax.sharding.Sharding) -> object:
  """Returns a cache key for `sharding.device_set`.

  Callers use this key to avoid repeated O(#devices) scans of `device_set`
  across arrays sharing a mesh or sharding. For an exact `NamedSharding` on an
  exact `Mesh`, `device_set` depends only on `mesh`, so distinct
  `PartitionSpec`s share one entry. `Mesh` is interned and hashable in O(1)
  (object identity on current JAX; cached hash on older releases). Built-in JAX
  shardings are also hashable and cache their hash, so hashing is O(1) once
  computed (`GSPMDSharding` hashes its device list once). Custom shardings may
  be unhashable, so callers catch `TypeError` and skip caching.

  Args:
    sharding: Array sharding whose `device_set` will be queried.
  """
  # Use exact type checks instead of `isinstance()`: a `NamedSharding` or `Mesh`
  # subclass (or `MagicMock(spec=NamedSharding)`) may override `device_set` and
  # must not share the `mesh` cache entry.
  # pylint: disable=unidiomatic-typecheck
  if (
      type(sharding) is jax.sharding.NamedSharding
      and type(sharding.mesh) is jax.sharding.Mesh
  ):
    return sharding.mesh
  # pylint: enable=unidiomatic-typecheck
  # Include `type(sharding)` because JAX sharding `__eq__` accepts subclasses,
  # which would otherwise let subclasses overriding `device_set` collide with
  # their base class or sibling subclasses.
  return (type(sharding), sharding)


class _WorkerMemoryEstimator:
  """Estimates per-worker memory usage as dense 1D `int64` vectors.

  Call-local helper scoped to one `device_to_worker_ids_map`. Caches worker
  counts separately for physical device sets (`replica_id is None`) and
  selected replica shards (`replica_id is not None`) to avoid repeated
  O(#arrays * #devices) scans and per-array dict allocations.
  """

  def __init__(self, device_to_worker_ids_map: Mapping[int, int]):
    self._device_to_worker_ids_map = device_to_worker_ids_map
    # Map possibly non-contiguous worker IDs to dense indices for 1D vectors.
    self._worker_ids = tuple(dict.fromkeys(device_to_worker_ids_map.values()))
    self._worker_index_by_id = {
        worker_id: i for i, worker_id in enumerate(self._worker_ids)
    }
    # Physical property: devices per worker for a mesh or sharding device_set.
    self._device_counts_cache: dict[object, np.ndarray] = {}
    # Transfer intent: shards per worker for a selected replica_id.
    self._replica_shard_counts_cache: dict[object, np.ndarray] = {}

  def _count_per_worker(self, devices: Iterable[jax.Device]) -> np.ndarray:
    # Count in a Python list to avoid per-device NumPy scalar indexing overhead
    # on cache misses, then convert once to an `int64` vector.
    raw_counts = [0] * len(self._worker_ids)
    for device in devices:
      worker_id = self._device_to_worker_ids_map[device.id]
      raw_counts[self._worker_index_by_id[worker_id]] += 1
    return np.asarray(raw_counts, dtype=np.int64)

  def _get_or_count(
      self,
      cache: dict[object, np.ndarray],
      key: object,
      get_devices: Callable[[], Iterable[jax.Device]],
  ) -> np.ndarray:
    """Returns cached counts, or computes uncached if `key` is unhashable."""
    try:
      counts = cache.get(key)
    except TypeError:
      # Unhashable custom sharding; compute counts without caching.
      return self._count_per_worker(get_devices())
    if counts is None:
      counts = self._count_per_worker(get_devices())
      cache[key] = counts
    return counts

  def _device_counts(self, sharding: jax.sharding.Sharding) -> np.ndarray:
    return self._get_or_count(
        self._device_counts_cache,
        _device_set_cache_key(sharding),
        lambda: sharding.device_set,
    )

  def _replica_shard_counts(
      self, arr: jax.Array, replica_id: int
  ) -> np.ndarray:
    sharding = arr.sharding
    # Key on the full sharding and `arr.shape`: JAX derives `replica_id` from
    # `devices_indices_map(shape)` (e.g. size-0 sharded dims collapse slices).
    key = (type(sharding), sharding, arr.shape, replica_id)
    return self._get_or_count(
        self._replica_shard_counts_cache,
        key,
        lambda: (
            shard.device
            for shard in arr.global_shards
            if shard.replica_id == replica_id
        ),
    )

  def estimate(
      self,
      arr: jax.Array | jax.ShapeDtypeStruct,
      *,
      replica_id: int | None,
  ) -> np.ndarray:
    """Returns estimated bytes per worker for `arr` as a 1D `int64` vector."""
    sharding = arr.sharding
    # Convert dims to Python `int` so NumPy scalar dims (e.g. `np.int32` or
    # `np.uint64`) in `ShapeDtypeStruct` do not overflow or promote to float64.
    shard_size = (
        math.prod(map(int, sharding.shard_shape(arr.shape)))
        * arr.dtype.itemsize
    )
    if replica_id is None:
      counts = self._device_counts(sharding)
    elif isinstance(arr, jax.Array):
      counts = self._replica_shard_counts(arr, replica_id)
    else:
      # Check before the cache lookup so an earlier `jax.Array` hit cannot mask
      # an invalid `ShapeDtypeStruct`.
      raise ValueError(
          'Filtering by `replica_id` requires a materialized `jax.Array`.'
      )
    return counts * shard_size

  def to_dict(self, worker_memory_usage: np.ndarray) -> dict[int, int]:
    """Converts a dense per-worker byte vector to `{worker_id: bytes}`."""
    return {
        worker_id: int(num_bytes)
        for worker_id, num_bytes in zip(
            self._worker_ids, worker_memory_usage, strict=True
        )
    }


def _is_array_under_memory_budget(
    worker_memory_budget: int,
    incremented_worker_memory_usage: np.ndarray,
) -> bool:
  # Guard empty arrays since `.max()` raises on them; compare as Python `int`
  # so budgets exceeding `int64` do not overflow.
  if incremented_worker_memory_usage.size == 0:
    return True
  return int(incremented_worker_memory_usage.max()) < worker_memory_budget


def _humanize_worker_memory_usage(
    worker_memory_usage: dict[int, int],
) -> dict[str, str]:
  return {
      f'worker_{worker_id}': humanize.naturalsize(memory_usage, binary=True)
      for worker_id, memory_usage in worker_memory_usage.items()
  }


def _batch_indices_with_memory_usage(
    item_usages: Iterable[np.ndarray],
    worker_memory_budget: int,
) -> Iterator[tuple[list[int], np.ndarray]]:
  """Groups items into consecutive batches that fit `worker_memory_budget`.

  An item that alone reaches or exceeds `worker_memory_budget` gets its own
  batch. Per-worker byte totals are accumulated in `int64` (up to ~8 EiB per
  worker).

  Args:
    item_usages: Dense 1D `int64` per-worker byte estimates for each item, all
      sharing the same worker ordering and length.
    worker_memory_budget: Maximum bytes allowed on any worker in a batch.

  Yields:
    `(indices, worker_memory_usage)` for each batch.
  """
  current_batch: list[int] = []
  current_worker_memory_usage: np.ndarray | None = None
  for i, item_usage in enumerate(item_usages):
    if current_worker_memory_usage is None:
      current_batch.append(i)
      current_worker_memory_usage = item_usage
      continue
    incremented_worker_memory_usage = current_worker_memory_usage + item_usage
    if _is_array_under_memory_budget(
        worker_memory_budget, incremented_worker_memory_usage
    ):
      current_batch.append(i)
      current_worker_memory_usage = incremented_worker_memory_usage
    else:
      # Assumes the previous batch completes and frees worker memory before the
      # next batch starts.
      yield current_batch, current_worker_memory_usage
      current_batch = [i]
      current_worker_memory_usage = item_usage
  if current_worker_memory_usage is not None:
    yield current_batch, current_worker_memory_usage


def _active_devices(
    arrays: Iterable[jax.Array | jax.ShapeDtypeStruct],
) -> tuple[jax.Device, ...]:
  """Returns the sorted unique devices referenced by `arrays`."""
  active_devices: set[jax.Device] = set()
  seen_keys: set[object] = set()
  for arr in arrays:
    sharding = arr.sharding
    # Skip shardings already scanned to avoid O(#arrays * #devices) overhead
    # when many arrays share the same mesh or sharding (and thus device set).
    key = _device_set_cache_key(sharding)
    try:
      if key in seen_keys:
        continue
      seen_keys.add(key)
    except TypeError:
      # Unhashable custom sharding; scan device_set without deduplicating.
      pass
    active_devices.update(sharding.device_set)
  return tuple(sorted(active_devices, key=lambda d: d.id))


def next_memory_budgeted_batch(
    params: Sequence[tuple[jax.Array, types.ParamInfo, types.SaveArgs]],
    worker_memory_budget: int,
    *,
    replica_ids: Sequence[int | None],
    dispatcher: dispatchers.Dispatcher | None,
):
  """Yields batches of info, args, and arrays that fit within the memory budget.

  Args:
    params: A sequence of (array, info, args) tuples.
    worker_memory_budget: The maximum amount of memory that can be used on any
      worker.
    replica_ids: The replica id to use for estimation for each array. If an
      element is None, all replicas are used for that array.
    dispatcher: The dispatcher instance to use. If None, the default dispatcher
      is used.
  """
  if len(replica_ids) != len(params):
    raise ValueError(
        f'Expected {len(params)} replica_ids, got {len(replica_ids)}'
    )
  if not params:
    return
  if dispatcher is None:
    device_to_worker_ids_map = {
        d.id: multihost.process_index_from_device(d) for d in jax.devices()
    }
  else:
    devices = _active_devices(arr for arr, _, _ in params)
    device_to_worker_ids_map = _device_to_worker_ids(dispatcher, devices)
    # NOTE: We only transfer save shards with replica_id == replica_id, but we
    # are actually redundantly transferring all shards, thanks to remote python
    # / colocated python. So we set replica_ids to None, to estimate memory
    # usage for all replicas.
    replica_ids = [None] * len(params)

  estimator = _WorkerMemoryEstimator(device_to_worker_ids_map)
  item_usages = (
      estimator.estimate(arr, replica_id=replica_id)
      for (arr, _, _), replica_id in zip(params, replica_ids, strict=True)
  )
  for indices, batch_worker_memory_usage in _batch_indices_with_memory_usage(
      item_usages, worker_memory_budget
  ):
    logging.info(
        '[process=%d] Obtained a memory-limited batch (replica_ids=%s) with %d'
        ' arrays. Per-worker, projected to cost: %s',
        multihost.process_index(),
        collections.Counter(replica_ids[i] for i in indices),
        len(indices),
        _humanize_worker_memory_usage(
            estimator.to_dict(batch_worker_memory_usage)
        ),
    )
    yield [params[i] for i in indices]


def next_memory_budgeted_batch_indices(
    specs: Sequence[jax.ShapeDtypeStruct],
    worker_memory_budget: int,
    *,
    dispatcher: dispatchers.Dispatcher,
) -> Iterator[list[int]]:
  """Yields consecutive batches of `specs` that fit the worker memory budget.

  Like `next_memory_budgeted_batch`, but for arrays that are yet to be
  materialized by `dispatcher`, e.g. when restoring. A spec that alone exceeds
  the budget gets its own batch.

  Args:
    specs: The arrays to materialize, with shardings.
    worker_memory_budget: The maximum amount of memory to use on any worker.
    dispatcher: The dispatcher that materializes the arrays.

  Yields:
    Batches of indices into `specs`.
  """
  if not specs:
    return
  device_to_worker_ids_map = _device_to_worker_ids(
      dispatcher, _active_devices(specs)
  )
  estimator = _WorkerMemoryEstimator(device_to_worker_ids_map)
  item_usages = (estimator.estimate(spec, replica_id=None) for spec in specs)
  for indices, _ in _batch_indices_with_memory_usage(
      item_usages, worker_memory_budget
  ):
    yield indices
