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

from typing import cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import numpy as np
from orbax.checkpoint.v0._src.serialization import replica_slices


def is_pow_of_two(n):
  while n > 1:
    n, rem = divmod(n, 2)
    if rem == 1:
      return False
  return True


def make_multi_device_array(shape, partitioned, pinned_host=False):
  """Creates a partially- or fully-replicated array."""
  num_devices = len(jax.devices())
  assert is_pow_of_two(num_devices)
  mesh = jax.sharding.Mesh(
      np.asarray(jax.devices()).reshape((2, num_devices // 2)),
      ('x', 'y'),
  )
  if partitioned:
    # partially-replicated (partitioned dimension 0 along mesh axis x)
    spec = jax.sharding.PartitionSpec('x')
    num_partitions = 2
    num_replicas = num_devices // 2
  else:
    # fully-replicated
    spec = jax.sharding.PartitionSpec()
    num_partitions = 1
    num_replicas = num_devices
  sharding = jax.sharding.NamedSharding(mesh, spec)
  if pinned_host:
    sharding = sharding.with_memory_kind('pinned_host')

  x = jax.random.normal(jax.random.PRNGKey(0), shape)
  data = jax.device_put(x, sharding)

  return data, num_partitions, num_replicas


def make_replicated_array(shape, num_replicas, dtype=np.float32, offset=0):
  """Returns an array sharded within, and replicated across, replicas."""
  num_data = jax.device_count() // num_replicas
  devices = np.asarray(jax.devices()[: num_replicas * num_data])
  mesh = jax.sharding.Mesh(
      devices.reshape(num_replicas, num_data), ('replica', 'data')
  )
  sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec('data')
  )
  x = np.arange(np.prod(shape), dtype=dtype).reshape(shape) + offset
  return jax.device_put(x, sharding)


class _NoAddressableShards:
  """An array as seen by a process that holds none of its shards."""

  def __init__(self, arr):
    self._arr = arr
    self.addressable_shards = ()

  def __getattr__(self, name):
    return getattr(self._arr, name)


class ReplicaSlicesTest(parameterized.TestCase):

  @parameterized.product(partitioned=[False, True])
  def test_get_replica_slices_single_replica(self, partitioned):
    if jax.device_count() < 4:
      self.skipTest('Not enough devices to test.')
    arr, num_partitions, num_replicas = make_multi_device_array(
        (64, 64),
        partitioned=partitioned,
    )

    # Using an addressable replica_id yields that replica.
    for replica_id in range(num_replicas):
      rslices = replica_slices.get_replica_slices(
          arr,
          replica_id=replica_id,
          use_replica_parallel=False,
      )
      self.assertLen(rslices.replica_slices, num_partitions)

    # Omitting replica_id yields _some_ replica.
    rslices = replica_slices.get_replica_slices(
        arr,
        replica_id=None,
        use_replica_parallel=False,
    )
    self.assertLen(rslices.replica_slices, num_partitions)

    # Using an unaddressable replica_id yields nothing.
    rslices = replica_slices.get_replica_slices(
        arr,
        replica_id=-1,
        use_replica_parallel=False,
    ).replica_slices
    self.assertEmpty(rslices)

  @parameterized.parameters([
      ((64, 64), 0),
      ((13, 64), 1),
      ((13, 11), None),
  ])
  def test_get_replica_slices_replica_parallel(self, shape, expected_axis):
    if len(jax.devices()) < 4:
      self.skipTest('Test requires multiple devices.')
    arr, _, num_replicas = make_multi_device_array(shape, partitioned=False)

    rslices = replica_slices.get_replica_slices(
        arr, replica_id=0, use_replica_parallel=True
    ).replica_slices
    if expected_axis is None:
      # Replica-parallel expected to fail. Fall back to a single replica owning
      # the entire shard.
      self.assertLen(rslices, 1)
      self.assertIsNone(rslices[0].slice_args)
    else:
      # Replica-parallel expected to succeed. Every replica owns some data.
      # We're running on a single host, so all replicas' shards are addressable.
      self.assertLen(rslices, num_replicas)
      for rslice in rslices:
        self.assertTrue(rslice.slice_args)
        self.assertEqual(rslice.slice_args.axis, expected_axis)

  @parameterized.product(
      shape=[2 * 768, 2 * 1024,],
      partitioned=[False, True],
  )
  def test_get_replica_slices_pinned_host_passes(self, shape, partitioned):
    if len(jax.devices()) < 4:
      self.skipTest('Test requires multiple devices.')
    arr, _, _ = make_multi_device_array(
        shape, partitioned=partitioned, pinned_host=True
    )
    rslices = replica_slices.get_replica_slices(
        arr, replica_id=0, use_replica_parallel=True
    ).replica_slices
    for rslice in rslices:
      _ = np.array(rslice.data())  # check this does not hang

  @parameterized.parameters([False, True])
  def test_get_replica_slices_above_max_replicas_successful(
      self, halve_num_replicas
  ):
    # If we don't have at least 4 devices, then for
    # max_num_replicas_factor = 0.5, max_num_replicas becomes = 1,
    # causing replica parallel saving to fail.
    if len(jax.devices()) < 4:
      self.skipTest('Test requires >= 4 devices.')

    arr, _, num_replicas = make_multi_device_array(
        (64, 64),
        partitioned=False,
    )

    max_num_replicas = num_replicas
    if halve_num_replicas:
      max_num_replicas = max_num_replicas // 2

    rslices = replica_slices.get_replica_slices(
        arr,
        replica_id=0,
        use_replica_parallel=True,
        min_slice_bytes_for_replica_parallel=None,
        max_replicas_for_replica_parallel=max_num_replicas,
    ).replica_slices

    # Replica-parallel expected to succeed.
    self.assertLen(rslices, max_num_replicas)

    for rslice in rslices:
      self.assertTrue(rslice.slice_args)

  @parameterized.product(
      shape=[(64, 64), (32, 16), (8, 8)], partitioned=[False, True]
  )
  def test_get_replica_slices_above_max_replicas_unsuccessful(
      self, shape, partitioned
  ):
    # If we don't have at least 4 devices, then for
    # max_num_replicas_factor = 0.5, max_num_replicas becomes = 1,
    # causing replica parallel saving to fail.
    if len(jax.devices()) < 4:
      self.skipTest('Test requires >= 4 devices.')
    arr, num_partitions, num_replicas = make_multi_device_array(
        shape,
        partitioned=partitioned,
    )

    # make_multi_device_array guarantees that num_replicas is a power of
    # 2, so max_num_replicas computed below will either be 0 or odd. In
    # either case, we expect replica parallel saving to fail.
    max_num_replicas = (num_replicas // 2) - 1

    rslices = replica_slices.get_replica_slices(
        arr,
        replica_id=0,
        use_replica_parallel=True,
        min_slice_bytes_for_replica_parallel=None,
        max_replicas_for_replica_parallel=max_num_replicas,
    ).replica_slices

    # Replica-parallel expected to fail.
    self.assertLen(rslices, num_partitions * 1)
    for rslice in rslices:
      self.assertIsNone(rslice.slice_args)

  def test_get_replica_slices_large_max_replicas_successful(self):
    # If we don't have at least 4 devices, then for
    # max_num_replicas_factor = 0.5, max_num_replicas becomes = 1,
    # causing replica parallel saving to fail.
    if len(jax.devices()) < 4:
      self.skipTest('Test requires >= 4 devices.')

    arr, _, num_replicas = make_multi_device_array(
        (64, 64),
        partitioned=False,
    )

    max_num_replicas = 2 * num_replicas

    rslices = replica_slices.get_replica_slices(
        arr,
        replica_id=0,
        use_replica_parallel=True,
        min_slice_bytes_for_replica_parallel=None,
        max_replicas_for_replica_parallel=max_num_replicas,
    ).replica_slices

    # Replica-parallel expected to succeed.
    self.assertLen(rslices, num_replicas)
    for rslice in rslices:
      self.assertTrue(rslice.slice_args)

  @parameterized.parameters([0, 1])
  def test_get_replica_slices_above_min_bytes(self, min_bytes_decrement):
    # If we don't have at least 4 devices, then for
    # max_num_replicas_factor = 0.5, max_num_replicas becomes = 1,
    # causing replica parallel saving to fail.
    if len(jax.devices()) < 4:
      self.skipTest('Test requires >= 4 devices.')

    arr, _, num_replicas = make_multi_device_array(
        (64, 64),
        partitioned=False,
    )

    max_num_replicas = 2
    assert max_num_replicas <= num_replicas

    expected_bytes_per_slice = (
        arr.addressable_shards[0].data.nbytes // max_num_replicas
    )
    min_bytes_per_slice = expected_bytes_per_slice - min_bytes_decrement
    assert min_bytes_per_slice <= expected_bytes_per_slice

    rslices = replica_slices.get_replica_slices(
        arr,
        replica_id=0,
        use_replica_parallel=True,
        min_slice_bytes_for_replica_parallel=min_bytes_per_slice,
        max_replicas_for_replica_parallel=max_num_replicas,
    ).replica_slices

    # Replica-parallel expected to succeed.
    self.assertLen(rslices, max_num_replicas)
    for rslice in rslices:
      self.assertTrue(rslice.slice_args)
      self.assertEqual(rslice.data().nbytes, expected_bytes_per_slice)

  def test_get_replica_slices_below_min_bytes(self):
    # If we don't have at least 4 devices, then for
    # max_num_replicas_factor = 0.5, max_num_replicas becomes = 1,
    # causing replica parallel saving to fail.
    if len(jax.devices()) < 4:
      self.skipTest('Test requires >= 4 devices.')

    arr, _, num_replicas = make_multi_device_array(
        (64, 64),
        partitioned=False,
    )

    max_num_replicas = 2
    assert max_num_replicas <= num_replicas

    expected_bytes_per_slice = (
        arr.addressable_shards[0].data.nbytes // max_num_replicas
    )
    min_bytes_per_slice = expected_bytes_per_slice + 1
    assert min_bytes_per_slice > expected_bytes_per_slice

    rslices = replica_slices.get_replica_slices(
        arr,
        replica_id=0,
        use_replica_parallel=True,
        min_slice_bytes_for_replica_parallel=min_bytes_per_slice,
        max_replicas_for_replica_parallel=max_num_replicas,
    ).replica_slices

    # Replica-parallel expected to fail.
    self.assertLen(rslices, 1)
    for rslice in rslices:
      self.assertIsNone(rslice.slice_args)

  @parameterized.product(
      partitioned=[False, True],
      use_replica_parallel=[False, True],
  )
  def test_transfer(self, partitioned, use_replica_parallel):
    if jax.device_count() < 4:
      self.skipTest('Not enough devices to test.')
    arr, num_partitions, num_replicas = make_multi_device_array(
        (64, 64),
        partitioned=partitioned,
    )

    rslices = replica_slices.transfer_arrays_to_host(
        [arr],
        replica_ids=[0],
        use_replica_parallel=use_replica_parallel,
    )[0]

    # Replica slices cover every element of the original array exactly once, and
    # combining all the replica slices is equivalent to the original array.
    combined_rslices = np.zeros(arr.shape) * np.nan
    for rslice in rslices.replica_slices:
      self.assertTrue(rslice.is_on_host)
      self.assertTrue(np.all(np.isnan(combined_rslices[rslice.index])))
      combined_rslices[rslice.index] = rslice.data()
    self.assertFalse(np.any(np.isnan(arr)))
    self.assertFalse(np.any(np.isnan(combined_rslices)))
    np.testing.assert_array_equal(combined_rslices, arr)

    if use_replica_parallel:
      # With replica-parallel we transfer each of the `num_partitions` shards
      # as `num_replicas` slices.
      self.assertLen(rslices.replica_slices, num_partitions * num_replicas)
    else:
      # With single-replica we transfer a single slice for each shard.
      self.assertLen(rslices.replica_slices, num_partitions)

  def test_nbytes_no_slicing(self):
    rslice = replica_slices.ReplicaSlice(
        index=(slice(None),),
        unsliced_data=np.zeros((2, 3), dtype=np.float32),
        slice_args=None,
    )
    rslices = replica_slices.ReplicaSlices(
        global_shape=(2, 3),
        local_shape=(2, 3),
        sharding=jax.sharding.NamedSharding(
            jax.sharding.Mesh(np.array(jax.devices()), ('x',)),
            jax.sharding.PartitionSpec(),
        ),
        dtype=np.dtype(np.float32),
        is_on_host=True,
        replica_slices=[rslice],
    )
    expected_nbytes = 2 * 3 * np.dtype(np.float32).itemsize
    self.assertEqual(rslices.nbytes, expected_nbytes)

  def test_nbytes_with_slicing(self):
    rslice = replica_slices.ReplicaSlice(
        index=(slice(None),),
        unsliced_data=jax.numpy.zeros((4, 5), dtype=np.int16),
        slice_args=replica_slices.SliceArgs(
            start_index=1, limit_index=3, axis=0
        ),
    )
    rslices = replica_slices.ReplicaSlices(
        global_shape=(4, 5),
        local_shape=(4, 5),
        sharding=jax.sharding.NamedSharding(
            jax.sharding.Mesh(np.array(jax.devices()), ('x',)),
            jax.sharding.PartitionSpec(),
        ),
        dtype=np.dtype(np.int16),
        is_on_host=False,  # Set to False to allow slice_args
        replica_slices=[rslice],
    )
    # Shape of the slice is (2, 5)
    expected_nbytes = 2 * 5 * np.dtype(np.int16).itemsize
    self.assertEqual(rslices.nbytes, expected_nbytes)

  def test_nbytes_multiple_slices(self):
    rslice1 = replica_slices.ReplicaSlice(
        index=(slice(None),),
        unsliced_data=jax.numpy.zeros((4, 5), dtype=np.int16),
        slice_args=replica_slices.SliceArgs(
            start_index=0, limit_index=2, axis=0
        ),
    )
    rslice2 = replica_slices.ReplicaSlice(
        index=(slice(None),),
        unsliced_data=jax.numpy.zeros((4, 5), dtype=np.int16),
        slice_args=replica_slices.SliceArgs(
            start_index=2, limit_index=4, axis=0
        ),
    )
    rslices = replica_slices.ReplicaSlices(
        global_shape=(4, 5),
        local_shape=(4, 5),
        sharding=jax.sharding.NamedSharding(
            jax.sharding.Mesh(np.array(jax.devices()), ('x',)),
            jax.sharding.PartitionSpec(),
        ),
        dtype=np.dtype(np.int16),
        is_on_host=False,  # Set to False to allow slice_args
        replica_slices=[rslice1, rslice2],
    )
    # Shape of each slice is (2, 5)
    expected_nbytes = (2 * 5 * np.dtype(np.int16).itemsize) * 2
    self.assertEqual(rslices.nbytes, expected_nbytes)

  def test_nbytes_mixed_slicing(self):
    rslice1 = replica_slices.ReplicaSlice(
        index=(slice(None),),
        unsliced_data=jax.numpy.zeros((4, 5), dtype=np.int16),  # jax.Array
        slice_args=None,
    )
    rslice2 = replica_slices.ReplicaSlice(
        index=(slice(None),),
        unsliced_data=jax.numpy.zeros((4, 5), dtype=np.int16),  # jax.Array
        slice_args=replica_slices.SliceArgs(
            start_index=0, limit_index=2, axis=1
        ),
    )
    rslices = replica_slices.ReplicaSlices(
        global_shape=(4, 5),
        local_shape=(4, 5),
        sharding=jax.sharding.NamedSharding(
            jax.sharding.Mesh(np.array(jax.devices()), ('x',)),
            jax.sharding.PartitionSpec(),
        ),
        dtype=np.dtype(np.int16),
        is_on_host=False,  # Set to False to allow slice_args
        replica_slices=[rslice1, rslice2],
    )
    # bytes for rslice1: (4 * 5)
    # bytes for rslice2: (4 * 2)
    expected_nbytes = (4 * 5 * np.dtype(np.int16).itemsize) + (
        4 * 2 * np.dtype(np.int16).itemsize
    )
    self.assertEqual(rslices.nbytes, expected_nbytes)

  @parameterized.parameters((2, 7), (3, 5), (4, 4))
  def test_get_balanced_replica_ids(self, num_replicas, expected_max):
    if jax.device_count() < num_replicas:
      self.skipTest(f'Test requires at least {num_replicas} devices.')
    num_data = jax.device_count() // num_replicas
    sizes = (4, 4, 2, 2, 1, 1)
    arrays = [
        make_replicated_array((num_data * size, 8), num_replicas)
        for size in sizes
    ]

    replica_ids = replica_slices.get_balanced_replica_ids(arrays, False)

    group_sizes = [0] * num_replicas
    for size, replica_id in zip(sizes, replica_ids):
      group_sizes[replica_id] += size
    # The largest group is as small as possible.
    self.assertEqual(max(group_sizes), expected_max)

  def test_get_balanced_replica_ids_with_replica_parallel(self):
    if jax.device_count() < 3:
      self.skipTest('Test requires at least 3 devices.')
    num_data = jax.device_count() // 3
    arrays = [
        # Shards of shape (8, 8) are saved replica-parallel by replicas 0, 1
        # when max_replicas_for_replica_parallel=2 (8 is not divisible by 3,
        # so uncapped they cannot be split across all 3 replicas).
        make_replicated_array((num_data * 8, 8), 3),
        # Shards of shape (1, 3) cannot be split across 2 replicas.
        make_replicated_array((num_data, 3), 3),
        make_replicated_array((num_data, 3), 3),
    ]
    # With max_replicas_for_replica_parallel=2, replicas 0 and 1 split arrays[0]
    # equally and also bucket the two indivisible arrays across replicas 0 and 1
    # without using replica 2.
    self.assertEqual(
        replica_slices.get_balanced_replica_ids(
            arrays, True, max_replicas_for_replica_parallel=2
        ),
        [0, 0, 1],
    )
    # When min_slice_bytes_for_replica_parallel prevents replica-parallel
    # saving of the first array, it is balanced as a whole array on replica 0
    # and the two smaller arrays go to replica 1 (still capped to 2 replicas).
    self.assertEqual(
        replica_slices.get_balanced_replica_ids(
            arrays,
            True,
            min_slice_bytes_for_replica_parallel=arrays[0].nbytes + 1,
            max_replicas_for_replica_parallel=2,
        ),
        [0, 1, 1],
    )
    # Without a cap, min_slice_bytes_for_replica_parallel balances across all 3
    # replicas.
    self.assertEqual(
        replica_slices.get_balanced_replica_ids(
            arrays,
            True,
            min_slice_bytes_for_replica_parallel=arrays[0].nbytes + 1,
        ),
        [0, 1, 2],
    )

  def test_get_balanced_replica_ids_with_max_replicas_cap(self):
    num_replicas = jax.device_count()
    if num_replicas < 4:
      self.skipTest('Test requires at least 4 devices.')
    num_data = num_replicas // 2
    full_arrays = [
        make_replicated_array((8, 8), num_replicas) for _ in range(5)
    ]
    slice_array = make_replicated_array((num_data * 8, 8), 2)
    arrays = [*full_arrays, slice_array]

    replica_ids = replica_slices.get_balanced_replica_ids(
        arrays,
        use_replica_parallel=False,
        max_replicas_for_replica_parallel=2,
    )

    # Capping to 2 buckets strides across the major replica axis: 0 and
    # num_replicas // 2 (first replica of each half), never intermediate ICI
    # replicas within the first half.
    self.assertEqual(set(replica_ids[:-1]), {0, num_replicas // 2})
    # Joint bytes across full_arrays and slice_array are balanced across the two
    # halves. Each replica id is relative to the replica count of its array, so
    # slice_array's replica id is the half that saves it.
    replica_counts = [num_replicas] * len(full_arrays) + [2]
    bytes_per_half = [0, 0]
    for arr, replica_count, replica_id in zip(
        arrays, replica_counts, replica_ids, strict=True
    ):
      bytes_per_half[replica_id * 2 // replica_count] += arr.nbytes
    self.assertLessEqual(
        abs(bytes_per_half[0] - bytes_per_half[1]),
        max(full_arrays[0].nbytes, slice_array.nbytes),
    )

    # Degenerate caps <= 1 assign everything to replica 0.
    for cap in (0, 1):
      self.assertEqual(
          replica_slices.get_balanced_replica_ids(
              arrays,
              use_replica_parallel=False,
              max_replicas_for_replica_parallel=cap,
          ),
          [0] * len(arrays),
      )

  def test_get_balanced_replica_ids_skips_unsafe_pinned_host_slicing(self):
    if jax.device_count() < 4:
      self.skipTest('Test requires at least 4 devices.')
    # Small 1D pinned_host arrays are not safe to slice for replica-parallel,
    # so get_balanced_replica_ids must treat them as whole-array saves.
    arrays = [
        make_multi_device_array(2 * 768, partitioned=False, pinned_host=True)[0]
        for _ in range(2)
    ]
    self.assertEqual(
        replica_slices.get_balanced_replica_ids(
            arrays, use_replica_parallel=True
        ),
        [0, 1],
    )

  def test_get_balanced_replica_ids_with_mixed_replica_counts(self):
    num_replicas = jax.device_count()
    if num_replicas < 4:
      self.skipTest('Test requires at least 4 devices.')
    num_data = num_replicas // 2
    arrays = [
        # One more fully replicated array than there are replicas.
        *[
            make_replicated_array((8, 8), num_replicas)
            for _ in range(num_replicas + 1)
        ],
        # Replicated across the two halves of the devices (e.g. slices).
        make_replicated_array((num_data * 8, 8), 2),
    ]

    replica_ids = replica_slices.get_balanced_replica_ids(arrays, False)

    # The fully replicated arrays use every replica, not just the first replica
    # of each half.
    self.assertCountEqual(set(replica_ids[:-1]), range(num_replicas))
    # The last array goes to the half saving fewer fully replicated arrays.
    arrays_per_half = [0, 0]
    for replica_id in replica_ids[:-1]:
      arrays_per_half[replica_id * 2 // num_replicas] += 1
    self.assertEqual(
        replica_ids[-1], arrays_per_half.index(min(arrays_per_half))
    )

  def test_get_balanced_replica_ids_without_addressable_shards(self):
    if jax.device_count() < 2:
      self.skipTest('Test requires at least 2 devices.')
    num_data = jax.device_count() // 2
    arrays = [
        # Shards of shape (8, 8) are saved replica-parallel.
        make_replicated_array((num_data * 8, 8), 2),
        # Shards of shape (1, 3) cannot be split, so are saved whole.
        make_replicated_array((num_data, 3), 2),
        make_replicated_array((num_data, 3), 2),
    ]

    # Every process must agree on the replica ids, including processes that
    # hold no shards of some arrays (e.g. arrays on a submesh).
    self.assertEqual(
        replica_slices.get_balanced_replica_ids(
            [cast(jax.Array, _NoAddressableShards(arr)) for arr in arrays],
            use_replica_parallel=True,
        ),
        replica_slices.get_balanced_replica_ids(
            arrays, use_replica_parallel=True
        ),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='single_replica',
          replica_id=0,
          use_replica_parallel=False,
      ),
      dict(
          testcase_name='local_checkpointing',
          replica_id=None,
          use_replica_parallel=False,
      ),
      dict(
          testcase_name='replica_parallel_fallback',
          replica_id=0,
          use_replica_parallel=True,
      ),
  )
  def test_transfer_without_addressable_shards(
      self, replica_id, use_replica_parallel
  ):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x'))
    arr = jax.device_put(
        np.arange(4 * jax.device_count(), dtype=np.float32), sharding
    )
    stub = cast(jax.Array, _NoAddressableShards(arr))

    rslices = replica_slices.transfer_arrays_to_host(
        [stub],
        replica_ids=[replica_id],
        use_replica_parallel=use_replica_parallel,
    )

    self.assertLen(rslices, 1)
    self.assertTrue(rslices[0].is_on_host)
    self.assertEmpty(rslices[0].replica_slices)
    self.assertEqual(rslices[0].local_shape, (4,))
    self.assertEmpty(rslices[0].to_fragments().fragments)

  @parameterized.named_parameters(
      dict(
          testcase_name='single_replica',
          replica_id=0,
          use_replica_parallel=False,
          expected_local_shape=(4, 4),
      ),
      dict(
          testcase_name='local_checkpointing',
          replica_id=None,
          use_replica_parallel=False,
          expected_local_shape=(4, 4),
      ),
      dict(
          testcase_name='replica_parallel',
          replica_id=0,
          use_replica_parallel=True,
          expected_local_shape=(2, 4),
      ),
  )
  def test_transfer_replicated_without_addressable_shards(
      self, replica_id, use_replica_parallel, expected_local_shape
  ):
    if jax.device_count() < 2:
      self.skipTest('Test requires at least 2 devices.')
    num_data = jax.device_count() // 2
    arr = make_replicated_array((4 * num_data, 4), 2)
    stub = cast(jax.Array, _NoAddressableShards(arr))

    rslices = replica_slices.transfer_arrays_to_host(
        [stub],
        replica_ids=[replica_id],
        use_replica_parallel=use_replica_parallel,
    )

    self.assertLen(rslices, 1)
    self.assertTrue(rslices[0].is_on_host)
    self.assertEmpty(rslices[0].replica_slices)
    self.assertEqual(rslices[0].local_shape, expected_local_shape)
    self.assertEmpty(rslices[0].to_fragments().fragments)

  @parameterized.named_parameters(
      dict(testcase_name='device_memory', pinned_host=False),
      dict(testcase_name='small_pinned_host', pinned_host=True),
  )
  def test_without_addressable_shards_rejects_local_replica_parallel(
      self, pinned_host: bool
  ):
    if jax.device_count() < 4:
      self.skipTest('Test requires at least 4 devices.')
    # Shape 2 * 768 on pinned_host has `_is_safe_to_slice(arr) == False`, which
    # must still reject `replica_id=None` with `use_replica_parallel=True`.
    arr, _, _ = make_multi_device_array(
        2 * 768, partitioned=False, pinned_host=pinned_host
    )
    stub = cast(jax.Array, _NoAddressableShards(arr))

    with self.assertRaisesRegex(
        ValueError, 'incompatible with local checkpointing'
    ):
      replica_slices.get_replica_slices(
          stub, replica_id=None, use_replica_parallel=True
      )
    with self.assertRaisesRegex(
        ValueError, 'incompatible with local checkpointing'
    ):
      replica_slices.transfer_arrays_to_host(
          [stub], replica_ids=[None], use_replica_parallel=True
      )

  def test_partition_into_k_groups_returns_sums(self):
    values = [5, 4, 3, 3, 1]
    initial_sums = [2, 0, 1]
    subsets, sums = replica_slices.partition_into_k_groups(
        values, 3, initial_sums=initial_sums
    )
    self.assertCountEqual(sum(subsets, []), range(len(values)))
    self.assertEqual(
        sums,
        [
            initial_sum + sum(values[i] for i in subset)
            for initial_sum, subset in zip(initial_sums, subsets)
        ],
    )

  @parameterized.product(
      num_replicas=[2, 3], use_replica_parallel=[False, True]
  )
  def test_transfer_balanced(self, num_replicas, use_replica_parallel):
    if jax.device_count() < num_replicas:
      self.skipTest(f'Test requires at least {num_replicas} devices.')
    num_data = jax.device_count() // num_replicas
    arrays = [
        make_replicated_array((num_data * size, 8), num_replicas)
        for size in (4, 3, 2, 1)
    ]

    replica_ids = replica_slices.get_balanced_replica_ids(
        arrays, use_replica_parallel=use_replica_parallel
    )
    rslices_per_array = replica_slices.transfer_arrays_to_host(
        arrays,
        replica_ids,
        use_replica_parallel=use_replica_parallel,
    )

    # Every array is still saved exactly once.
    for arr, rslices in zip(arrays, rslices_per_array):
      combined = np.full(arr.shape, np.nan)
      for rslice in rslices.replica_slices:
        self.assertTrue(np.all(np.isnan(combined[rslice.index])))
        combined[rslice.index] = rslice.data()
      np.testing.assert_array_equal(combined, arr)

  def test_transfer_balanced_saves_arrays_whole_regardless_of_divisibility(
      self,
  ):
    if jax.device_count() < 2:
      self.skipTest('Test requires at least 2 devices.')
    num_data = jax.device_count() // 2
    # Shards of 4 and 2 rows (by 5 columns) could be split across 2 replicas;
    # shards of 3 and 1 rows could not.
    arrays = [
        make_replicated_array((num_data * rows, 5), 2) for rows in (4, 3, 2, 1)
    ]

    replica_ids = replica_slices.get_balanced_replica_ids(
        arrays, use_replica_parallel=False
    )
    rslices_per_array = replica_slices.transfer_arrays_to_host(
        arrays,
        replica_ids,
        use_replica_parallel=False,
    )

    # Replica 0 saves the 4- and 1-row arrays and replica 1 saves the 3- and
    # 2-row arrays, so each saves 5 rows per shard.
    self.assertEqual(replica_ids, [0, 1, 1, 0])
    # No array is split across replicas, so the saved layout is unchanged.
    self.assertEqual(
        [rslices.local_shape for rslices in rslices_per_array],
        [(4, 5), (3, 5), (2, 5), (1, 5)],
    )

  def test_transfer_with_explicit_replica_ids(self):
    if jax.device_count() < 2:
      self.skipTest('Test requires at least 2 devices.')
    num_data = jax.device_count() // 2
    arrays = [
        make_replicated_array((num_data * size, 8), 2)
        for size in (4, 3, 2, 1)
    ]
    expected_by_replica = [
        {
            r: replica_slices.get_replica_slices(
                arr, r, use_replica_parallel=False
            )
            for r in (0, 1)
        }
        for arr in arrays
    ]
    explicit_ids = [0, 1, 0, 1]
    rslices_per_array = replica_slices.transfer_arrays_to_host(
        arrays,
        explicit_ids,
        use_replica_parallel=False,
    )
    for i, (rslices, r) in enumerate(zip(rslices_per_array, explicit_ids)):
      expected = expected_by_replica[i][r].replica_slices
      self.assertLen(rslices.replica_slices, len(expected))
      for actual_slice, expected_slice in zip(rslices.replica_slices, expected):
        self.assertEqual(actual_slice.index, expected_slice.index)
        np.testing.assert_array_equal(
            actual_slice.data(), np.asarray(expected_slice.data())
        )

  def test_transfer_replica_ids_invalid(self):
    if jax.device_count() < 2:
      self.skipTest('Test requires at least 2 devices.')
    num_data = jax.device_count() // 2
    arrays = [make_replicated_array((num_data, 8), 2)]
    with self.assertRaisesRegex(ValueError, 'Expected 1 replica_ids, got 2'):
      replica_slices.transfer_arrays_to_host(
          arrays,
          [0, 1],
          use_replica_parallel=False,
      )

  def test_transfer_with_none_replica_ids(self):
    if jax.device_count() < 2:
      self.skipTest('Test requires at least 2 devices.')
    num_data = jax.device_count() // 2
    arrays = [make_replicated_array((num_data, 8), 2)]
    # A None replica id saves the array as `replica_id=None` does (as for local
    # checkpointing).
    rslices = replica_slices.transfer_arrays_to_host(
        arrays, [None], use_replica_parallel=False
    )[0]
    expected = replica_slices.get_replica_slices(
        arrays[0], None, use_replica_parallel=False
    )
    self.assertEqual(
        [rslice.index for rslice in rslices.replica_slices],
        [rslice.index for rslice in expected.replica_slices],
    )

  @parameterized.product(partitioned=[False, True])
  def test_select_single_replicas_on_device(self, partitioned):
    if jax.device_count() < 4:
      self.skipTest('Not enough devices to test.')
    arr, num_partitions, num_replicas = make_multi_device_array(
        (64, 64),
        partitioned=partitioned,
    )
    jax.block_until_ready(arr)
    stats_before = [d.memory_stats() for d in jax.local_devices()]

    for replica_id in range(num_replicas):
      sharding = replica_slices.get_single_replica_sharding(
          arr, replica_id=replica_id, use_replica_parallel=False
      )
      self.assertIsNotNone(sharding)
      selected = replica_slices.select_single_replicas_on_device(
          [arr], [sharding]
      )[0]
      jax.block_until_ready(selected)

      self.assertEqual(selected.sharding, sharding)
      self.assertLen(selected.addressable_shards, num_partitions)
      expected_indices = [
          shard.index
          for shard in arr.addressable_shards
          if shard.replica_id == replica_id
      ]
      self.assertEqual(
          [shard.index for shard in selected.addressable_shards],
          expected_indices,
      )
      for shard in selected.addressable_shards:
        self.assertEqual(shard.replica_id, 0)
      expected_buffers = {
          shard.device: shard.data.unsafe_buffer_pointer()
          for shard in arr.addressable_shards
          if shard.replica_id == replica_id
      }
      self.assertEqual(
          {
              shard.device: shard.data.unsafe_buffer_pointer()
              for shard in selected.addressable_shards
          },
          expected_buffers,
      )
      np.testing.assert_array_equal(selected, arr)

    stats_after = [d.memory_stats() for d in jax.local_devices()]
    if all(s is not None for s in stats_before + stats_after):
      for before, after in zip(stats_before, stats_after):
        self.assertLessEqual(after['bytes_in_use'], before['bytes_in_use'])

  def test_select_single_replicas_on_device_keeps_64bit_dtype_without_x64(self):
    if jax.device_count() < 2:
      self.skipTest('Test requires at least 2 devices.')
    num_data = jax.device_count() // 2
    # A 64-bit array can outlive the x64 configuration it was created under.
    with jax.enable_x64(True):
      arr = make_replicated_array((num_data * 4, 5), 2, dtype=np.int64)
    self.assertEqual(arr.dtype, np.int64)

    with jax.enable_x64(False):
      sharding = replica_slices.get_single_replica_sharding(
          arr, replica_id=1, use_replica_parallel=False
      )
      self.assertIsNotNone(sharding)
      selected = replica_slices.select_single_replicas_on_device(
          [arr], [sharding]
      )[0]

    self.assertEqual(selected.dtype, np.int64)
    self.assertEqual(selected.sharding, sharding)
    np.testing.assert_array_equal(selected, arr)

  def test_get_single_replica_sharding_skips_ineligible_arrays(self):
    if jax.device_count() < 4:
      self.skipTest('Not enough devices to test.')
    arr, _, num_replicas = make_multi_device_array((64, 64), partitioned=False)
    self.assertIsNone(
        replica_slices.get_single_replica_sharding(
            arr, replica_id=None, use_replica_parallel=False
        )
    )
    self.assertIsNone(
        replica_slices.get_single_replica_sharding(
            arr, replica_id=-1, use_replica_parallel=False
        )
    )
    self.assertIsNone(
        replica_slices.get_single_replica_sharding(
            arr, replica_id=num_replicas, use_replica_parallel=False
        )
    )
    self.assertIsNone(
        replica_slices.get_single_replica_sharding(
            arr, replica_id=0, use_replica_parallel=True
        )
    )
    # When min_slice_bytes_for_replica_parallel prevents replica-parallel
    # slicing, single-replica sharding is returned.
    self.assertIsNotNone(
        replica_slices.get_single_replica_sharding(
            arr,
            replica_id=0,
            use_replica_parallel=True,
            min_slice_bytes_for_replica_parallel=arr.nbytes + 1,
        )
    )
    pinned_arr, _, _ = make_multi_device_array(
        (64, 64), partitioned=False, pinned_host=True
    )
    self.assertIsNone(
        replica_slices.get_single_replica_sharding(
            pinned_arr, replica_id=0, use_replica_parallel=False
        )
    )
    fully_sharded = make_replicated_array((64, 64), 1)
    self.assertIsNone(
        replica_slices.get_single_replica_sharding(
            fully_sharded, replica_id=0, use_replica_parallel=False
        )
    )
    abstract_sharding = jax.sharding.NamedSharding(
        jax.sharding.AbstractMesh((2, 2), ('x', 'y')),
        jax.sharding.PartitionSpec('x', None),
    )
    self.assertIsNone(
        replica_slices._get_single_replica_sharding(
            abstract_sharding, (64, 64), 0
        )
    )

  def test_get_local_shape_matches_get_replica_slices(self):
    if jax.device_count() < 4:
      self.skipTest('Not enough devices to test.')
    replicated, _, _ = make_multi_device_array((64, 64), partitioned=False)
    partitioned, _, _ = make_multi_device_array((64, 64), partitioned=True)
    fully_sharded = make_replicated_array((64, 64), 1)
    pinned_small, _, _ = make_multi_device_array(
        (16, 16), partitioned=False, pinned_host=True
    )
    pinned_large, _, _ = make_multi_device_array(
        (64, 128), partitioned=False, pinned_host=True
    )
    single_replica_sharding = replica_slices.get_single_replica_sharding(
        replicated, replica_id=0, use_replica_parallel=False
    )
    self.assertIsNotNone(single_replica_sharding)
    restricted = replica_slices.select_single_replicas_on_device(
        [replicated], [single_replica_sharding]
    )[0]

    for arr in (
        replicated,
        partitioned,
        fully_sharded,
        restricted,
        pinned_small,
        pinned_large,
    ):
      for kwargs in (
          {'use_replica_parallel': False},
          {'use_replica_parallel': True},
          {
              'use_replica_parallel': True,
              'min_slice_bytes_for_replica_parallel': arr.nbytes + 1,
          },
          {
              'use_replica_parallel': True,
              'max_replicas_for_replica_parallel': 2,
          },
      ):
        expected = replica_slices.get_replica_slices(
            arr, replica_id=0, **kwargs
        ).local_shape
        self.assertEqual(
            replica_slices.get_local_shape(arr, **kwargs), expected
        )

  def test_get_local_shape_with_sharding_of_saving_workers(self):
    if jax.device_count() < 4:
      self.skipTest('Not enough devices to test.')
    # Shards of shape (16, 16) are too small to slice in `pinned_host` memory,
    # but workers that receive the array in device memory slice them.
    pinned, _, num_replicas = make_multi_device_array(
        (16, 16), partitioned=False, pinned_host=True
    )
    on_workers = jax.device_put(
        pinned, pinned.sharding.with_memory_kind('device')
    )
    sliced_shape = (16 // num_replicas, 16)
    self.assertEqual(
        replica_slices.get_replica_slices(
            on_workers, replica_id=0, use_replica_parallel=True
        ).local_shape,
        sliced_shape,
    )

    self.assertEqual(
        replica_slices.get_local_shape(pinned, use_replica_parallel=True),
        (16, 16),
    )
    self.assertEqual(
        replica_slices.get_local_shape(
            pinned, use_replica_parallel=True, sharding=on_workers.sharding
        ),
        sliced_shape,
    )

  def test_select_single_replicas_on_device_balanced(self):
    if jax.device_count() < 2:
      self.skipTest('Test requires at least 2 devices.')
    num_data = jax.device_count() // 2
    arrays = [
        make_replicated_array((num_data * rows, 5), 2) for rows in (4, 3, 2, 1)
    ]
    replica_ids = replica_slices.get_balanced_replica_ids(
        arrays, use_replica_parallel=False
    )
    shardings = [
        replica_slices.get_single_replica_sharding(
            arr, replica_id=r, use_replica_parallel=False
        )
        for arr, r in zip(arrays, replica_ids)
    ]
    selected_arrays = replica_slices.select_single_replicas_on_device(
        arrays, shardings
    )
    for arr, selected in zip(arrays, selected_arrays):
      self.assertLen(selected.sharding.device_set, num_data)
      np.testing.assert_array_equal(selected, arr)

    selected_replica_ids = replica_slices.get_balanced_replica_ids(
        selected_arrays, use_replica_parallel=False
    )
    rslices_per_array = replica_slices.transfer_arrays_to_host(
        selected_arrays,
        selected_replica_ids,
        use_replica_parallel=False,
    )
    for arr, rslices in zip(arrays, rslices_per_array):
      combined = np.full(arr.shape, np.nan)
      for rslice in rslices.replica_slices:
        self.assertTrue(np.all(np.isnan(combined[rslice.index])))
        combined[rslice.index] = rslice.data()
      np.testing.assert_array_equal(combined, arr)

  def test_transfer_caches_mesh_and_hoists_set_mesh_per_device(self):
    if jax.device_count() < 2:
      self.skipTest('Test requires at least 2 devices.')
    num_arrays = 6
    arrays = [
        make_replicated_array(
            (jax.device_count(), 4), jax.device_count(), offset=i * 1000
        )
        for i in range(num_arrays)
    ]
    replica_slices._get_device_mesh.cache_clear()  # pylint: disable=protected-access
    mesh_calls = 0
    set_mesh_calls = 0
    orig_mesh = jax.sharding.Mesh
    orig_set_mesh = jax.sharding.set_mesh

    def counting_mesh(*args, **kwargs):
      nonlocal mesh_calls
      mesh_calls += 1
      return orig_mesh(*args, **kwargs)

    def counting_set_mesh(*args, **kwargs):
      nonlocal set_mesh_calls
      set_mesh_calls += 1
      return orig_set_mesh(*args, **kwargs)

    global_mesh = orig_mesh(np.asarray(jax.devices()), ('global_data',))
    with orig_set_mesh(global_mesh):
      with (
          mock.patch.object(jax.sharding, 'Mesh', side_effect=counting_mesh),
          mock.patch.object(
              jax.sharding, 'set_mesh', side_effect=counting_set_mesh
          ),
      ):
        out1 = replica_slices.transfer_arrays_to_host(
            arrays, [0] * num_arrays, use_replica_parallel=True
        )
        out2 = replica_slices.transfer_arrays_to_host(
            arrays, [0] * num_arrays, use_replica_parallel=True
        )

    # Mesh is constructed once per local device across both calls; set_mesh is
    # entered once per device per transfer call (not once per leaf/slice).
    local_dev_count = jax.local_device_count()
    self.assertEqual(mesh_calls, local_dev_count)
    self.assertEqual(set_mesh_calls, 2 * local_dev_count)
    for out in (out1, out2):
      for arr, rslices in zip(arrays, out):
        combined = np.full(arr.shape, np.nan)
        for rslice in rslices.replica_slices:
          self.assertTrue(np.all(np.isnan(combined[rslice.index])))
          combined[rslice.index] = rslice.data()
        np.testing.assert_array_equal(combined, arr)

  def test_replica_slice_data_caches_mesh_under_global_mesh(self):
    if jax.device_count() < 2:
      self.skipTest('Test requires at least 2 devices.')
    num_arrays = 4
    arrays = [
        make_replicated_array(
            (jax.device_count(), 4), jax.device_count(), offset=i * 1000
        )
        for i in range(num_arrays)
    ]
    rslices_list = [
        replica_slices.get_replica_slices(arr, 0, use_replica_parallel=True)
        for arr in arrays
    ]
    replica_slices._get_device_mesh.cache_clear()  # pylint: disable=protected-access
    mesh_calls = 0
    orig_mesh = jax.sharding.Mesh
    orig_set_mesh = jax.sharding.set_mesh

    def counting_mesh(*args, **kwargs):
      nonlocal mesh_calls
      mesh_calls += 1
      return orig_mesh(*args, **kwargs)

    global_mesh = orig_mesh(np.asarray(jax.devices()), ('global_data',))
    reconstructed = []
    with orig_set_mesh(global_mesh):
      with mock.patch.object(jax.sharding, 'Mesh', side_effect=counting_mesh):
        for arr, rslices in zip(arrays, rslices_list):
          combined = np.full(arr.shape, np.nan)
          for rslice in rslices.replica_slices:
            self.assertTrue(np.all(np.isnan(combined[rslice.index])))
            combined[rslice.index] = np.asarray(rslice.data())
          reconstructed.append(combined)

    self.assertEqual(mesh_calls, jax.local_device_count())
    for arr, combined in zip(arrays, reconstructed):
      np.testing.assert_array_equal(combined, arr)


if __name__ == '__main__':
  absltest.main()
