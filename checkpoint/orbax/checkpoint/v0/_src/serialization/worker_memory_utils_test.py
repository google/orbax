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

"""Tests for splitting arrays into batches that fit a worker memory budget."""

from collections.abc import Callable, Iterable, Mapping, Sequence
import os
import re
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.extend import backend as jax_backend
import numpy as np
from orbax.checkpoint.v0._src.multihost import dispatchers
from orbax.checkpoint.v0._src.serialization import worker_memory_utils

P = jax.sharding.PartitionSpec

_KIB = 1024
_NUM_WORKERS = 2
_DEVICES_PER_WORKER = 4
_REQUIRED_CPU_DEVICES = _NUM_WORKERS * _DEVICES_PER_WORKER
_PREV_NUM_CPU_DEVICES: int | None = None
_PREV_XLA_FLAGS: str | None = None
_HAD_XLA_FLAGS: bool = False


def setUpModule():
  global _PREV_NUM_CPU_DEVICES, _PREV_XLA_FLAGS, _HAD_XLA_FLAGS
  if jax.default_backend() != 'cpu':
    return
  if jax.device_count() >= _REQUIRED_CPU_DEVICES:
    return
  prev = int(getattr(jax.config, 'jax_num_cpu_devices'))
  if '--xla_force_host_platform_device_count' in os.environ.get(
      'XLA_FLAGS', ''
  ):
    _HAD_XLA_FLAGS = True
    _PREV_XLA_FLAGS = os.environ.get('XLA_FLAGS')
    cleaned = re.sub(
        r'--xla_force_host_platform_device_count=\S+',
        '',
        _PREV_XLA_FLAGS or '',
    ).strip()
    if cleaned:
      os.environ['XLA_FLAGS'] = cleaned
    else:
      os.environ.pop('XLA_FLAGS', None)
  jax_backend.clear_backends()
  jax.config.update('jax_num_cpu_devices', _REQUIRED_CPU_DEVICES)
  _PREV_NUM_CPU_DEVICES = prev
  worker_memory_utils._device_to_worker_ids.cache_clear()  # pylint: disable=protected-access


def tearDownModule():
  global _PREV_NUM_CPU_DEVICES, _PREV_XLA_FLAGS, _HAD_XLA_FLAGS
  if _PREV_NUM_CPU_DEVICES is not None:
    jax_backend.clear_backends()
    jax.config.update('jax_num_cpu_devices', _PREV_NUM_CPU_DEVICES)
    worker_memory_utils._device_to_worker_ids.cache_clear()  # pylint: disable=protected-access
    _PREV_NUM_CPU_DEVICES = None
  if _HAD_XLA_FLAGS:
    if _PREV_XLA_FLAGS is None:
      os.environ.pop('XLA_FLAGS', None)
    else:
      os.environ['XLA_FLAGS'] = _PREV_XLA_FLAGS
    _PREV_XLA_FLAGS = None
    _HAD_XLA_FLAGS = False


def _worker_devices(worker_id: int) -> list[jax.Device]:
  """Returns the devices that `_TwoWorkerDispatcher` places on `worker_id`."""
  start = worker_id * _DEVICES_PER_WORKER
  return jax.devices()[start : start + _DEVICES_PER_WORKER]


class _TwoWorkerDispatcher(dispatchers.Dispatcher):
  """Fake dispatcher for 8 devices on 2 workers, 4 consecutive devices each.

  Batching dispatches one function, which maps an array of device IDs to the
  IDs of the workers that the devices are local to. This fake computes that
  mapping directly instead of running the function on each worker.
  """

  def name(self) -> str:
    return 'two_worker'

  def device_to_host(self, arrays: Any) -> Any:
    return arrays

  def dispatch(
      self,
      func: Callable[..., Any],
      *,
      input_arrays: Any = None,
      result_specs: Any = None,
      func_args: tuple[Any, ...] = (),
      func_kwargs: dict[str, Any] | None = None,
  ) -> Any:
    del func, func_args, func_kwargs
    worker_id_by_device_id = {
        device.id: i // _DEVICES_PER_WORKER
        for i, device in enumerate(jax.devices())
    }
    worker_ids = np.asarray(
        [worker_id_by_device_id[int(i)] for i in np.asarray(input_arrays)],
        dtype=np.int32,
    )
    return jax.device_put(worker_ids, result_specs.sharding)


def _spec(
    num_bytes: int,
    partition_spec: jax.sharding.PartitionSpec,
    devices: Sequence[jax.Device] | None = None,
) -> jax.ShapeDtypeStruct:
  """Returns a spec for a float32 vector of `num_bytes` on `devices`."""
  mesh = jax.sharding.Mesh(np.asarray(devices or jax.devices()), ('x',))
  return jax.ShapeDtypeStruct(
      (num_bytes // 4,),
      np.float32,
      sharding=jax.sharding.NamedSharding(mesh, partition_spec),
  )


def _sharded_spec(worker_bytes: int) -> jax.ShapeDtypeStruct:
  """Returns a spec sharded over all devices, using `worker_bytes` per worker.

  Each worker holds 4 of the 8 shards, i.e. half of the array.

  Args:
    worker_bytes: The memory that the spec uses on each worker.
  """
  return _spec(2 * worker_bytes, P('x'))


def _batches(
    specs: Sequence[jax.ShapeDtypeStruct], worker_memory_budget: int
) -> list[list[int]]:
  return list(
      worker_memory_utils.next_memory_budgeted_batch_indices(
          specs, worker_memory_budget, dispatcher=_TwoWorkerDispatcher()
      )
  )


class NextMemoryBudgetedBatchIndicesTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.device_count() != _NUM_WORKERS * _DEVICES_PER_WORKER:
      self.skipTest('Requires 8 devices.')

  def test_mixed_sharded_and_replicated_specs(self):
    # 2 KiB arrays. Each worker holds 4 of the 8 shards of a sharded array
    # (1 KiB), and 4 copies of a replicated array (8 KiB).
    sharded = _spec(2 * _KIB, P('x'))
    replicated = _spec(2 * _KIB, P())
    specs = [replicated, sharded, sharded, replicated]

    batches = _batches(specs, worker_memory_budget=12 * _KIB)

    # 8 + 1 + 1 = 10 KiB per worker fits the budget, another 8 KiB does not.
    self.assertEqual(batches, [[0, 1, 2], [3]])

  def test_budget_applies_to_each_worker(self):
    # Replicated over the 4 devices of one worker: 4 KiB on that worker only.
    on_worker_0 = _spec(_KIB, P(), _worker_devices(0))
    on_worker_1 = _spec(_KIB, P(), _worker_devices(1))
    specs = [on_worker_0, on_worker_1, on_worker_0]

    batches = _batches(specs, worker_memory_budget=6 * _KIB)

    # The first two specs use 4 KiB on different workers. The third would bring
    # worker 0 to 8 KiB.
    self.assertEqual(batches, [[0, 1], [2]])

  @parameterized.named_parameters(
      dict(
          testcase_name='first',
          worker_kib=[5, 1, 1],
          expected_batches=[[0], [1, 2]],
      ),
      dict(
          testcase_name='middle',
          worker_kib=[1, 5, 1],
          expected_batches=[[0], [1], [2]],
      ),
      dict(
          testcase_name='last',
          worker_kib=[1, 1, 5],
          expected_batches=[[0, 1], [2]],
      ),
  )
  def test_spec_over_budget_gets_own_batch(self, worker_kib, expected_batches):
    specs = [_sharded_spec(kib * _KIB) for kib in worker_kib]

    batches = _batches(specs, worker_memory_budget=4 * _KIB)

    self.assertEqual(batches, expected_batches)

  def test_usage_resets_after_split(self):
    specs = [_sharded_spec(_KIB)] * 5

    # Fits 2 specs (2 KiB per worker), but not 3 (3 KiB).
    batches = _batches(specs, worker_memory_budget=int(2.5 * _KIB))

    # If usage carried over after the first split, every later spec would get
    # its own batch.
    self.assertEqual(batches, [[0, 1], [2, 3], [4]])

  @parameterized.named_parameters(
      dict(
          testcase_name='usage_equals_budget',
          worker_memory_budget=2 * _KIB,
          expected_batches=[[0], [1]],
      ),
      dict(
          testcase_name='usage_below_budget',
          worker_memory_budget=2 * _KIB + 1,
          expected_batches=[[0, 1]],
      ),
  )
  def test_usage_must_stay_below_budget(
      self, worker_memory_budget, expected_batches
  ):
    # Together, the specs use 2 KiB per worker.
    specs = [_sharded_spec(_KIB), _sharded_spec(_KIB)]

    batches = _batches(specs, worker_memory_budget)

    self.assertEqual(batches, expected_batches)


def _batch_with_usage(
    arrays: Iterable[jax.Array | jax.ShapeDtypeStruct],
    replica_ids: Sequence[int | None],
    worker_memory_budget: int,
    device_to_worker_ids_map: Mapping[int, int],
) -> list[tuple[list[int], dict[int, int]]]:
  estimator = worker_memory_utils._WorkerMemoryEstimator(
      device_to_worker_ids_map
  )
  item_usages = (
      estimator.estimate(arr, replica_id=replica_id)
      for arr, replica_id in zip(arrays, replica_ids, strict=True)
  )
  batches = worker_memory_utils._batch_indices_with_memory_usage(
      item_usages, worker_memory_budget
  )
  return [(indices, estimator.to_dict(usage)) for indices, usage in batches]


class WorkerMemoryUtilsCachingTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    if jax.device_count() != _NUM_WORKERS * _DEVICES_PER_WORKER:
      self.skipTest('Requires 8 devices.')
    self.device_to_worker = {
        device.id: i // _DEVICES_PER_WORKER
        for i, device in enumerate(jax.devices())
    }

  def test_active_devices_and_batching_deduplicate_shardings_sharing_mesh(self):
    specs = [
        _spec(_KIB, P('x')),
        _spec(_KIB, P()),
        _spec(2 * _KIB, P('x')),
    ]
    orig_device_set = jax.sharding.NamedSharding.device_set
    calls = 0

    def _counting_device_set(
        sharding: jax.sharding.NamedSharding,
    ) -> set[jax.Device]:
      nonlocal calls
      calls += 1
      return orig_device_set.__get__(sharding, jax.sharding.NamedSharding)

    with mock.patch.object(
        jax.sharding.NamedSharding,
        'device_set',
        property(_counting_device_set),
    ):
      active = worker_memory_utils._active_devices(specs)
      self.assertLen(active, 8)
      self.assertEqual(calls, 1)

      batches = _batch_with_usage(
          specs, [None] * len(specs), 12 * _KIB, self.device_to_worker
      )
      self.assertEqual([indices for indices, _ in batches], [[0, 1, 2]])
      self.assertEqual(calls, 2)

  def test_named_sharding_subclasses_do_not_collide_in_cache(self):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    worker0_subset = set(_worker_devices(0)[:2])
    worker1_subset = set(_worker_devices(1)[:3])

    class _Worker0SubsetSharding(jax.sharding.NamedSharding):

      @property
      def device_set(self) -> set[jax.Device]:
        return worker0_subset

    class _Worker1SubsetSharding(jax.sharding.NamedSharding):

      @property
      def device_set(self) -> set[jax.Device]:
        return worker1_subset

    full_spec = jax.ShapeDtypeStruct(
        (256,), np.float32, sharding=jax.sharding.NamedSharding(mesh, P())
    )
    sub0_spec = jax.ShapeDtypeStruct(
        (256,), np.float32, sharding=_Worker0SubsetSharding(mesh, P())
    )
    sub1_spec = jax.ShapeDtypeStruct(
        (256,), np.float32, sharding=_Worker1SubsetSharding(mesh, P())
    )

    self.assertEqual(
        worker_memory_utils._active_devices([sub0_spec, sub1_spec]),
        tuple(sorted(worker0_subset | worker1_subset, key=lambda d: d.id)),
    )
    self.assertEqual(
        worker_memory_utils._active_devices([sub0_spec, full_spec]),
        tuple(sorted(jax.devices(), key=lambda d: d.id)),
    )
    batches = _batch_with_usage(
        [full_spec, sub0_spec, sub1_spec],
        [None, None, None],
        16 * _KIB,
        self.device_to_worker,
    )
    self.assertEqual(batches, [([0, 1, 2], {0: 6 * _KIB, 1: 7 * _KIB})])

  def test_unhashable_sharding_skips_cache(self):
    class _UnhashableNamedSharding(jax.sharding.NamedSharding):
      __hash__ = None  # type: ignore[assignment]

      def shard_shape(self, global_shape):
        # Bypass JAX's cached `NamedSharding.shard_shape`, which hashes `self`.
        return tuple(global_shape)

    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    spec = jax.ShapeDtypeStruct(
        (256,), np.float32, sharding=_UnhashableNamedSharding(mesh, P())
    )

    self.assertEqual(
        worker_memory_utils._active_devices([spec, spec]),
        tuple(sorted(jax.devices(), key=lambda d: d.id)),
    )
    batches = _batch_with_usage(
        [spec, spec], [None, None], 16 * _KIB, self.device_to_worker
    )
    self.assertEqual(batches, [([0, 1], {0: 8 * _KIB, 1: 8 * _KIB})])

  def test_vectorized_batching_matches_estimate_worker_memory_usage(self):
    device_to_worker = {
        device.id: 10 if i < _DEVICES_PER_WORKER else 20
        for i, device in enumerate(jax.devices())
    }
    specs = [
        _spec(2 * _KIB, P()),
        _spec(_KIB, P(), _worker_devices(0)),
        _spec(_KIB, P(), _worker_devices(1)),
        _spec(2 * _KIB, P('x')),
    ]

    batches = _batch_with_usage(
        specs, [None] * len(specs), 13 * _KIB, device_to_worker
    )

    self.assertEqual([indices for indices, _ in batches], [[0, 1, 2], [3]])
    for indices, usage in batches:
      expected = {10: 0, 20: 0}
      for i in indices:
        estimate = worker_memory_utils._estimate_worker_memory_usage(
            specs[i],
            replica_id=None,
            device_to_worker_ids_map=device_to_worker,
        )
        for worker_id, num_bytes in estimate.items():
          expected[worker_id] += num_bytes
      self.assertEqual(usage, expected)
      for value in usage.values():
        self.assertIs(type(value), int)

  def test_batch_indices_filters_by_replica_id_and_rejects_specs(self):
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape((2, 4)), ('r', 'm')
    )
    sharding = jax.sharding.NamedSharding(mesh, P(None, 'm'))
    arr = jax.device_put(np.zeros((1, 1024), dtype=np.float32), sharding)

    batches = _batch_with_usage(
        [arr, arr, arr], [0, 1, 0], 10 * _KIB, self.device_to_worker
    )
    self.assertEqual(batches, [([0, 1, 2], {0: 8 * _KIB, 1: 4 * _KIB})])

    spec = jax.ShapeDtypeStruct(arr.shape, arr.dtype, sharding=sharding)
    # Pass `arr` first so `spec` is checked even when its key is cached.
    with self.assertRaisesRegex(ValueError, r'materialized `jax\.Array`'):
      _batch_with_usage([arr, spec], [0, 0], 10 * _KIB, self.device_to_worker)

  def test_device_and_replica_shard_caches_are_separate(self):
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape((2, 4)), ('r', 'm')
    )
    sharding = jax.sharding.NamedSharding(mesh, P(None, 'm'))
    arr = jax.device_put(np.zeros((1, 1024), dtype=np.float32), sharding)
    arr2 = jax.device_put(np.ones((1, 1024), dtype=np.float32), sharding)
    # Materialize outside the patch so JAX internals do not skew call counts.
    devices = sharding.device_set
    shards = list(arr.global_shards)
    for shard in shards:
      _ = shard.replica_id
    estimator = worker_memory_utils._WorkerMemoryEstimator(
        self.device_to_worker
    )

    with (
        mock.patch.object(
            jax.sharding.NamedSharding,
            'device_set',
            new_callable=mock.PropertyMock,
            return_value=devices,
        ) as device_set_mock,
        mock.patch.object(
            type(arr),
            'global_shards',
            new_callable=mock.PropertyMock,
            return_value=shards,
        ) as global_shards_mock,
    ):
      self.assertEqual(
          estimator.to_dict(estimator.estimate(arr, replica_id=0)),
          {0: 4 * _KIB, 1: 0},
      )
      self.assertEqual(
          estimator.to_dict(estimator.estimate(arr2, replica_id=0)),
          {0: 4 * _KIB, 1: 0},
      )
      self.assertEqual(global_shards_mock.call_count, 1)
      self.assertEqual(device_set_mock.call_count, 0)
      self.assertEmpty(estimator._device_counts_cache)
      self.assertLen(estimator._replica_shard_counts_cache, 1)

      self.assertEqual(
          estimator.to_dict(estimator.estimate(arr, replica_id=None)),
          {0: 4 * _KIB, 1: 4 * _KIB},
      )
      self.assertEqual(global_shards_mock.call_count, 1)
      self.assertEqual(device_set_mock.call_count, 1)
      self.assertLen(estimator._device_counts_cache, 1)
      self.assertLen(estimator._replica_shard_counts_cache, 1)

  def test_numpy_scalar_shape_dims_do_not_overflow_or_promote(self):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    sharding = jax.sharding.NamedSharding(mesh, P())
    # `np.int32(2**29) * 4` would overflow int32 to -2 GiB; `np.uint64` would
    # promote `int64` counts to float64 and round `2**53 + 1` down to `2**53`.
    specs = [
        jax.ShapeDtypeStruct((np.int32(2**29),), np.float32, sharding=sharding),
        jax.ShapeDtypeStruct(
            (np.uint64(2**53 + 1),), np.uint8, sharding=sharding
        ),
    ]

    batches = _batch_with_usage(
        specs, [None, None], 8 * 2**30 + 1, self.device_to_worker
    )

    expected_uint64_bytes = 4 * (2**53 + 1)
    self.assertEqual(
        batches,
        [
            ([0], {0: 8 * 2**30, 1: 8 * 2**30}),
            ([1], {0: expected_uint64_bytes, 1: expected_uint64_bytes}),
        ],
    )
    for _, usage in batches:
      for value in usage.values():
        self.assertIs(type(value), int)

  def test_empty_worker_map_and_empty_device_set(self):
    class _EmptyDeviceSetSharding(jax.sharding.NamedSharding):

      @property
      def device_set(self) -> set[jax.Device]:
        return set()

    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    spec = jax.ShapeDtypeStruct(
        (256,), np.float32, sharding=_EmptyDeviceSetSharding(mesh, P())
    )

    batches = _batch_with_usage([spec, spec], [None, None], 0, {})
    self.assertEqual(batches, [([0, 1], {})])
    self.assertEmpty(_batch_with_usage([], [], 0, {}))


if __name__ == '__main__':
  absltest.main()
