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

import functools
import string
from typing import Optional, Sequence, Tuple, cast
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
import jax
import numpy as np
from orbax.checkpoint import test_utils
from orbax.checkpoint._src.multihost import multihost
from orbax.checkpoint._src.multihost import multislice

FLAGS = flags.FLAGS
jax.config.update('jax_enable_x64', True)


class MockDevice:

  def __init__(self, process_index, device_id):
    self.process_index = process_index
    self.id = device_id


def setup_pytree(mesh):
  """Creates a numpy PyTree for testing."""
  dtype = jax.numpy.bfloat16
  bytes_per_type = 2
  leaf_sizes = (64, 512)
  pytree = {
      'c': {
          'a': jax.numpy.array(
              np.arange(leaf_sizes[0]).reshape((leaf_sizes[0] // 8, 8)),
              dtype=dtype,
          ),
          'e': jax.numpy.array(
              np.arange(leaf_sizes[1]).reshape((leaf_sizes[1] // 32, 32)),
              dtype=dtype,
          ),
      },
  }

  mesh_tree = {
      'c': {
          'a': mesh,
          'e': mesh,
      },
  }
  mesh_axes = jax.sharding.PartitionSpec('axis1', 'axis2')
  axes_tree = {
      'c': {
          'a': mesh_axes,
          'e': mesh_axes,
      },
  }

  pytree = jax.tree.map(
      test_utils.create_sharded_array, pytree, mesh_tree, axes_tree
  )
  memory = bytes_per_type * sum(leaf_sizes) // len(jax.devices())
  return pytree, memory


def setup_replica_sharded_arrays(
    arrays: Sequence[np.ndarray | jax.Array],
    mesh_shape: Tuple[int, ...],
    is_replica_first: Optional[bool] = True,
):
  """Creates a tuple of sharded arrays for testing."""
  devices = jax.devices()
  devices = np.asarray(devices)

  dim = len(mesh_shape)
  axis_names = list(string.ascii_lowercase)
  mesh = jax.sharding.Mesh(devices.reshape(mesh_shape), axis_names[-dim:])
  if is_replica_first:
    mesh_axes = jax.sharding.PartitionSpec(None, axis_names[-dim + 1 :])
  else:
    mesh_axes = jax.sharding.PartitionSpec(axis_names[-dim:-1], None)

  sharded_arrs = [
      test_utils.create_sharded_array(arr, mesh, mesh_axes) for arr in arrays
  ]
  return sharded_arrs, mesh, mesh_axes


class UtilsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.directory = epath.Path(
        self.create_tempdir(name='checkpointing_test').full_path
    )

  def tearDown(self):
    test_utils.sync_global_processes(
        'SingleReplicaArrayHandlerTest:tests_complete'
    )
    super().tearDown()

  def test_tree_memory_per_device(self):
    mesh = jax.sharding.Mesh(
        np.reshape(jax.devices(), (len(jax.devices()) // 2, 2)),  # pyrefly: ignore[no-matching-overload]
        ('axis1', 'axis2'),
    )
    tree, expected_tree_memory = setup_pytree(mesh)
    tree_memory = multislice.tree_memory_per_device(tree)
    self.assertEqual(expected_tree_memory, tree_memory)

  def test_get_leaf_memory_per_device(self):
    """Test get_leaf_memory_per_device from utils.py."""
    key = jax.random.PRNGKey(0)
    shape = (100, 100)
    dtype = jax.numpy.bfloat16
    arr = jax.random.uniform(key, shape, dtype=dtype)
    mesh = jax.sharding.Mesh(
        np.reshape(jax.devices(), (len(jax.devices()) // 2, 2)),  # pyrefly: ignore[no-matching-overload]
        ('axis1', 'axis2'),
    )
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec('axis1', 'axis2')
    )
    arr = jax.device_put(arr, sharding)
    expected_size = arr.size // jax.device_count() * arr.itemsize
    self.assertEqual(expected_size, multislice.get_leaf_memory_per_device(arr))

  def test_get_device_memory_real_hardware(self):
    if jax.device_count() > 0 and jax.devices()[0].platform == 'tpu':
      memory = multislice.get_device_memory()
      self.assertIsInstance(memory, int)
      self.assertGreater(memory, 0)

  def test_get_device_memory_tpuv3(self):
    if jax.device_count() > 0 and jax.devices()[0].device_kind == 'TPU v3':
      memory = multislice.get_device_memory()
      self.assertIsInstance(memory, int)
      self.assertEqual(memory, 16624107520)

  @parameterized.parameters((1, 96 * 2**30), (2, 16 * 2**30 // 8))
  def test_get_available_memory(self, num_slices, expected_memory):
    with mock.patch.object(
        multislice, 'slice_count', return_value=num_slices
    ), mock.patch.object(
        multislice, 'get_device_memory', return_value=96 * 2**30
    ), mock.patch.object(
        multislice, 'tree_memory_per_device', return_value=0
    ), mock.patch.object(
        jax, 'local_device_count', return_value=8
    ):
      self.assertEqual(
          multislice.get_available_memory((), 0.75),
          int(expected_memory * 0.75 / multislice.MEMORY_FACTOR),
      )

  def test_number_of_broadcasts(self):
    array_size = 16000
    arr = [
        np.arange(array_size * 8).reshape((8, array_size)) * 1,
        np.arange(array_size * 16).reshape((16, array_size)) * 2,
        np.arange(2 * array_size * 8).reshape((8 * 2, array_size)) * 3,
        np.arange(3 * array_size * 16).reshape((16, 3 * array_size)) * 4,
    ]
    arrays, mesh, mesh_axes = setup_replica_sharded_arrays(
        arr, (2, len(jax.devices()) // 2)
    )
    replica_axis_index = 0

    mem_per_leafs = [multislice.get_leaf_memory_per_device(a) for a in arrays]
    # Slightly increase the memory limit for the edge case of when the
    # subtree has exactly the half of the total memory.
    memory_offset = 10
    broadcast_memory_limit_bytes = sum(mem_per_leafs) // 2 + memory_offset

    args = [
        test_utils.create_single_replica_restore_args(
            arr,
            mesh,
            mesh_axes,
        )
        for arr in arrays
    ]

    shardings = [arg.sharding for arg in args]
    single_replica_shardings = [arg.single_replica_sharding for arg in args]

    @functools.partial(
        jax.jit, static_argnums=0, out_shardings=tuple(single_replica_shardings)
    )
    def create_zeros(shape_dtype_tup):
      return jax.tree.map(
          lambda sd: jax.numpy.zeros(sd.shape, dtype=sd.dtype), shape_dtype_tup
      )

    _, primary_replica_pids = multislice.get_primary_replica_ids_and_pids(
        replica_axis_idx=replica_axis_index,
        mesh=shardings[0].mesh,
        primary_replica_id=0,
    )
    is_in_primary_replica = multihost.process_index() in primary_replica_pids
    if is_in_primary_replica:
      deserialized = arrays
    else:
      shape_dtype = [
          jax.ShapeDtypeStruct(arg.global_shape, arg.dtype) for arg in args
      ]
      deserialized = create_zeros(tuple(shape_dtype))

    deserialized = tuple(deserialized)
    global_mesh = cast(jax.sharding.NamedSharding, shardings[0])
    _, num_broadcasts = multislice.broadcast_one_replica_to_all(
        deserialized,
        global_mesh.mesh,  # pyrefly: ignore[bad-argument-type]
        replica_axis_index,
        is_in_primary_replica,
        memory_limit_bytes=broadcast_memory_limit_bytes,
    )
    self.assertEqual(num_broadcasts, 2)

  def test_precompile_broadcast_warms_cache(self):
    # Arrange
    jax.config.update('jax_log_compiles', True)
    self.addCleanup(jax.config.update, 'jax_log_compiles', False)
    compile_log = 'Compiling jit(_sum_over_replica_axis)'
    arrays, mesh, _ = setup_replica_sharded_arrays(
        [np.arange(8 * 16000).reshape((8, 16000))],
        (2, len(jax.devices()) // 2),
    )
    abstract_arrays = tuple(
        jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=a.sharding)
        for a in arrays
    )
    with self.assertLogs(level='INFO') as precompile_logs:
      multislice.precompile_broadcast(
          abstract_arrays, mesh, replica_axis_index=0
      )

    # Act
    with self.assertLogs(level='INFO') as broadcast_logs:
      multislice.broadcast_one_replica_to_all(
          tuple(arrays), mesh, replica_axis_index=0, is_source=True
      )

    # Assert
    self.assertIn(compile_log, '\n'.join(precompile_logs.output))
    self.assertNotIn(compile_log, '\n'.join(broadcast_logs.output))

  @parameterized.parameters(True, False)
  def test_broadcast_deletes_globalized_arrays_each_chunk(
      self, is_source: bool
  ):
    expected_arrays = [
        np.arange(32).reshape((4, 8)),
        np.arange(32).reshape((4, 8)) * 2,
        np.arange(32).reshape((4, 8)) * 3,
    ]
    devices = np.asarray(jax.devices()).reshape((2, len(jax.devices()) // 2))
    mesh = jax.sharding.Mesh(devices, ('a', 'b'))
    mesh_axes = jax.sharding.PartitionSpec(None, 'b')
    single_replica_mesh = jax.sharding.Mesh(mesh.devices[:1], mesh.axis_names)
    single_replica_sharding = jax.sharding.NamedSharding(
        single_replica_mesh, mesh_axes
    )
    if is_source:
      arrays = [
          test_utils.create_sharded_array(arr, single_replica_mesh, mesh_axes)
          for arr in expected_arrays
      ]
      in_tree = tuple(arrays)
    else:
      arrays = []
      in_tree = tuple(
          jax.ShapeDtypeStruct(
              arr.shape, arr.dtype, sharding=single_replica_sharding
          )
          for arr in expected_arrays
      )
    memory_limit_bytes = 2 * multislice.get_leaf_memory_per_device(in_tree[0])
    real_globalize = multislice._globalize_single_replica_arrays
    globalized_arrays = []
    deleted_states_at_globalize = []

    def tracking_globalize(*args, **kwargs):
      deleted_states_at_globalize.append(
          [arr.is_deleted() for arr in globalized_arrays]
      )
      result = real_globalize(*args, **kwargs)
      globalized_arrays.append(result)
      return result

    self.enter_context(
        mock.patch.object(
            multislice,
            '_globalize_single_replica_arrays',
            autospec=True,
            side_effect=tracking_globalize,
        )
    )

    out_tree, num_broadcasts = multislice.broadcast_one_replica_to_all(
        in_tree,
        mesh,
        replica_axis_index=0,
        is_source=is_source,
        memory_limit_bytes=memory_limit_bytes,
    )

    self.assertEqual(num_broadcasts, 2)
    self.assertLen(globalized_arrays, 3)
    self.assertEqual(
        deleted_states_at_globalize,
        [[], [False], [True, True]],
    )
    self.assertTrue(all(arr.is_deleted() for arr in globalized_arrays))
    if is_source:
      self.assertTrue(all(arr.is_deleted() for arr in arrays))
    self.assertFalse(any(arr.is_deleted() for arr in out_tree))
    for out_arr, expected_arr in zip(out_tree, expected_arrays, strict=True):
      expected = expected_arr if is_source else np.zeros_like(expected_arr)
      np.testing.assert_array_equal(np.asarray(out_arr), expected)

  def test_globalize_single_replica_arrays_under_active_mesh(self):
    if len(jax.devices()) < 2:
      self.skipTest('Need at least 2 devices for this test')

    num_devices_per_replica = len(jax.devices()) // 2
    arr = [
        np.arange(2 * num_devices_per_replica).reshape(
            (2, num_devices_per_replica)
        )
    ]
    arrays, mesh, _ = setup_replica_sharded_arrays(
        arr, (2, num_devices_per_replica)
    )
    sharded_arr = arrays[0]
    replica_axis_index = 0

    _, primary_replica_pids = multislice.get_primary_replica_ids_and_pids(
        replica_axis_idx=replica_axis_index,
        mesh=mesh,
        primary_replica_id=0,
    )
    is_source = multihost.process_index() in primary_replica_pids

    with mesh:
      result = multislice._globalize_single_replica_arrays(
          inp=sharded_arr,
          replica_axis_index=replica_axis_index,
          global_mesh=mesh,
          is_source=is_source,
      )
      expected_shape = (2,) + sharded_arr.shape
      self.assertEqual(result.shape, expected_shape)

  def test_broadcast_preserves_bool_and_narrow_int_dtypes(self):
    if len(jax.devices()) < 2:
      self.skipTest('Need at least 2 devices for this test')

    num_devices_per_replica = len(jax.devices()) // 2
    shape = (2, num_devices_per_replica)
    raw_arrays = [
        np.array([[True, False] * (num_devices_per_replica // 2 or 1)] * 2)[
            :, :num_devices_per_replica
        ].astype(np.bool_),
        np.arange(np.prod(shape), dtype=np.int8).reshape(shape),
        np.arange(np.prod(shape), dtype=np.int16).reshape(shape),
        np.arange(np.prod(shape), dtype=np.int32).reshape(shape),
        np.arange(np.prod(shape), dtype=np.uint8).reshape(shape),
        np.arange(np.prod(shape), dtype=np.uint16).reshape(shape),
        np.arange(np.prod(shape), dtype=np.uint32).reshape(shape),
    ]
    arrays, mesh, mesh_axes = setup_replica_sharded_arrays(
        raw_arrays, (2, num_devices_per_replica)
    )
    replica_axis_index = 0
    single_replica_mesh = jax.sharding.Mesh(mesh.devices[:1], mesh.axis_names)
    single_replica_sharding = jax.sharding.NamedSharding(
        single_replica_mesh, mesh_axes
    )
    _, primary_replica_pids = multislice.get_primary_replica_ids_and_pids(
        replica_axis_idx=replica_axis_index,
        mesh=mesh,
        primary_replica_id=0,
    )
    is_source = multihost.process_index() in primary_replica_pids
    if is_source:
      in_tree = tuple(
          jax.device_put(raw, single_replica_sharding) for raw in raw_arrays
      )
    else:
      in_tree = tuple(
          jax.ShapeDtypeStruct(
              raw.shape, raw.dtype, sharding=single_replica_sharding
          )
          for raw in raw_arrays
      )

    broadcasted, _ = multislice.broadcast_one_replica_to_all(
        in_tree,
        mesh,
        replica_axis_index=replica_axis_index,
        is_source=is_source,
    )
    for out_arr, expected_arr in zip(broadcasted, arrays):
      self.assertEqual(out_arr.dtype, expected_arr.dtype)
      test_utils.assert_array_equal(self, expected_arr, out_arr)


  def _typed_key_broadcast_inputs(self, impl, batched, primary_replica_id=0):
    num_devices = len(jax.devices())
    if num_devices < 2 or num_devices % 2:
      self.skipTest('Need an even number of devices, at least two')
    devices_per_replica = num_devices // 2
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape(2, devices_per_replica),
        ('replica', 'data'),
    )
    source_mesh = jax.sharding.Mesh(
        mesh.devices[primary_replica_id : primary_replica_id + 1],
        mesh.axis_names,
    )
    key_shape = (2 * devices_per_replica,) if batched else ()
    key_axes = jax.sharding.PartitionSpec('data') if batched else (
        jax.sharding.PartitionSpec()
    )
    physical_key_axes = jax.sharding.PartitionSpec(*key_axes, None)
    words_per_key = 2 if impl == 'threefry2x32' else 4
    raw_shape = (*key_shape, words_per_key)
    raw_key = (
        np.arange(np.prod(raw_shape), dtype=np.uint32).reshape(raw_shape) + 7
    )
    numeric = np.arange(
        2 * devices_per_replica, dtype=np.float32
    ).reshape(2, devices_per_replica)
    numeric_axes = jax.sharding.PartitionSpec(None, 'data')

    def make_arrays(array_mesh):
      return (
          test_utils.create_sharded_array(numeric, array_mesh, numeric_axes),
          jax.random.wrap_key_data(
              test_utils.create_sharded_array(
                  raw_key, array_mesh, physical_key_axes
              ),
              impl=impl,
          ),
      )

    expected = make_arrays(mesh)
    _, source_processes = multislice.get_primary_replica_ids_and_pids(
        replica_axis_idx=0,
        mesh=mesh,
        primary_replica_id=primary_replica_id,
    )
    is_source = multihost.process_index() in source_processes
    if is_source:
      inputs = make_arrays(source_mesh)
    else:
      inputs = tuple(
          jax.ShapeDtypeStruct(
              x.shape,
              x.dtype,
              sharding=jax.sharding.NamedSharding(
                  source_mesh, x.sharding.spec
              ),
          )
          for x in expected
      )
    return inputs, expected, mesh, is_source

  @parameterized.product(
      impl=('threefry2x32', 'rbg', 'unsafe_rbg'),
      batched=(False, True),
      primary_replica_id=(0, 1),
  )
  def test_broadcast_preserves_typed_prng_keys(
      self, impl, batched, primary_replica_id
  ):
    inputs, expected, mesh, is_source = self._typed_key_broadcast_inputs(
        impl, batched, primary_replica_id
    )
    actual, _ = multislice.broadcast_one_replica_to_all(
        inputs,
        mesh,
        replica_axis_index=0,
        is_source=is_source,
        memory_limit_bytes=1024 * 1024,
    )
    for actual_leaf, expected_leaf in zip(actual, expected):
      self.assertEqual(actual_leaf.shape, expected_leaf.shape)
      self.assertEqual(actual_leaf.dtype, expected_leaf.dtype)
      self.assertEqual(actual_leaf.sharding, expected_leaf.sharding)
      test_utils.assert_array_equal(self, expected_leaf, actual_leaf)
    self.assertEqual(str(jax.random.key_impl(actual[1])), impl)

  @parameterized.parameters('threefry2x32', 'rbg', 'unsafe_rbg')
  def test_precompile_typed_key_broadcast_warms_cache(self, impl):
    inputs, expected, mesh, is_source = self._typed_key_broadcast_inputs(
        impl, batched=True
    )
    abstract_inputs = tuple(
        jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding)
        for x in inputs
    )
    jax.clear_caches()
    previous_log_compiles = jax.config.jax_log_compiles
    jax.config.update('jax_log_compiles', True)
    self.addCleanup(
        jax.config.update, 'jax_log_compiles', previous_log_compiles
    )
    compile_log = 'Compiling jit(_sum_over_replica_axis)'
    with self.assertLogs(level='INFO') as precompile_logs:
      multislice.precompile_broadcast(
          abstract_inputs,
          mesh,
          replica_axis_index=0,
          memory_limit_bytes=1024 * 1024,
      )
    self.assertIn(compile_log, '\n'.join(precompile_logs.output))

    for attempt in range(2):
      if attempt:
        # Broadcasting deletes its inputs, so recreate the same signatures.
        inputs, expected, _, _ = self._typed_key_broadcast_inputs(
            impl, batched=True
        )
      with self.assertLogs(level='INFO') as broadcast_logs:
        actual, _ = multislice.broadcast_one_replica_to_all(
            inputs,
            mesh,
            replica_axis_index=0,
            is_source=is_source,
            memory_limit_bytes=1024 * 1024,
        )
      self.assertNotIn(compile_log, '\n'.join(broadcast_logs.output))
      for actual_leaf, expected_leaf in zip(actual, expected):
        test_utils.assert_array_equal(self, expected_leaf, actual_leaf)


class ProcessReplicaAssignmentTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.mock_jax_process_count = self.enter_context(
        mock.patch.object(jax, 'process_count', autospec=True)
    )
    self.mock_jax_device_count = self.enter_context(
        mock.patch.object(jax, 'device_count', autospec=True)
    )
    self.mock_jax_local_device_count = self.enter_context(
        mock.patch.object(jax, 'local_device_count', autospec=True)
    )
    self.mock_jax_devices = self.enter_context(
        mock.patch.object(jax, 'devices', autospec=True)
    )
    self.mock_unique_processes = self.enter_context(
        mock.patch.object(
            multihost, 'unique_processes_from_devices', autospec=True
        )
    )

    def side_effect(devices):
      return set([d.process_index for d in devices])

    self.mock_unique_processes.side_effect = side_effect

  def test_process_spans_multiple_replicas_returns_false(
      self,
  ):
    self.mock_jax_process_count.return_value = 2
    self.mock_jax_device_count.return_value = 4
    self.mock_jax_local_device_count.return_value = 2
    mock_devices = [
        MockDevice(0, 0),
        MockDevice(0, 1),
        MockDevice(1, 2),
        MockDevice(1, 3),
    ]
    self.mock_jax_devices.return_value = mock_devices
    devices = np.asarray(mock_devices, dtype=object)
    mesh = jax.sharding.Mesh(devices.reshape((2, 2)), ('replica', 'data'))

    self.assertFalse(
        multislice.process_spans_multiple_replicas(mesh, replica_axis_index=0)
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='replica_axis_0',
          replica_axis_index=0,
          axis_names=('replica', 'data'),
      ),
      dict(
          testcase_name='replica_axis_1',
          replica_axis_index=1,
          axis_names=('data', 'replica'),
      ),
  )
  def test_process_spans_multiple_replicas_returns_true(
      self,
      replica_axis_index,
      axis_names,
  ):
    self.mock_jax_process_count.return_value = 1
    self.mock_jax_device_count.return_value = 4
    self.mock_jax_local_device_count.return_value = 4
    mock_devices = [
        MockDevice(0, 0),
        MockDevice(0, 1),
        MockDevice(0, 2),
        MockDevice(0, 3),
    ]
    self.mock_jax_devices.return_value = mock_devices
    devices = np.asarray(mock_devices, dtype=object)
    mesh = jax.sharding.Mesh(devices.reshape((2, 2)), axis_names)

    self.assertTrue(
        multislice.process_spans_multiple_replicas(
            mesh, replica_axis_index=replica_axis_index
        )
    )


if __name__ == '__main__':
  absltest.main()
