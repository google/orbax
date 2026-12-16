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

import asyncio
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.experimental.colocated_python as cp
import jax.numpy as jnp
import numpy as np
from orbax.checkpoint.v0._src.metadata import sharding as sharding_metadata
from orbax.checkpoint.v0._src.multihost import dispatchers
from orbax.checkpoint.v0._src.serialization import jax_array_handlers
from orbax.checkpoint.v0._src.serialization import type_handlers
from orbax.checkpoint.v0._src.sharding_utils import make_single_device_sharding



def _get_mock_dispatcher_array():
  mesh = jax.sharding.Mesh(np.array(jax.devices()), ('d',))
  sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('d'))
  return jax.device_put(np.arange(jax.device_count()), sharding)


class DispatchersTest(parameterized.TestCase):

  def test_get_dummy_input_array(self):
    devices = jax.devices()
    arr = dispatchers.get_dummy_input_array(devices)
    self.assertEqual(arr.shape, ())
    self.assertEqual(arr.dtype, jnp.bool)
    self.assertTrue(arr.sharding.is_fully_replicated)
    self.assertCountEqual(list(arr.devices()), devices)

  def test_get_dummy_input_array_from_result_specs(self):
    arr = _get_mock_dispatcher_array()
    result_specs = jax.ShapeDtypeStruct(
        arr.shape, arr.dtype, sharding=arr.sharding
    )
    dummy = dispatchers._get_dummy_input_array_from_result_specs(result_specs)
    self.assertEqual(dummy.shape, ())
    self.assertEqual(dummy.dtype, jnp.bool)
    self.assertTrue(dummy.sharding.is_fully_replicated)
    self.assertCountEqual(list(dummy.devices()), arr.devices())

  def test_make_dummy_result_array(self):
    arr = _get_mock_dispatcher_array()
    dummy = dispatchers._make_dummy_result_array(arr)
    self.assertIsInstance(dummy, jax.Array)
    self.assertEqual(dummy.shape, ())
    self.assertEqual(dummy.dtype, jnp.bool)
    self.assertTrue(dummy.sharding.is_fully_replicated)
    self.assertCountEqual(list(dummy.devices()), arr.devices())

  def test_make_dummy_result_array_abstract(self):
    arr = _get_mock_dispatcher_array()
    dummy = dispatchers._make_dummy_result_array(arr, abstract=True)
    self.assertIsInstance(dummy, jax.ShapeDtypeStruct)
    self.assertEqual(dummy.shape, ())
    self.assertEqual(dummy.dtype, jnp.bool)
    self.assertTrue(dummy.sharding.is_fully_replicated)
    self.assertCountEqual(list(dummy.sharding.device_set), arr.devices())

  def test_get_dummy_input_array_from_result_specs_no_mesh(self):
    devices = jax.devices()
    sharding = jax.sharding.SingleDeviceSharding(devices[0])
    result_specs = jax.ShapeDtypeStruct((), jnp.float32, sharding=sharding)

    with self.assertLogs(level='WARNING') as cm:
      dummy = dispatchers._get_dummy_input_array_from_result_specs(result_specs)

    self.assertEqual(dummy.shape, ())
    self.assertEqual(dummy.dtype, jnp.bool)
    self.assertTrue(dummy.sharding.is_fully_replicated)
    self.assertCountEqual(list(dummy.devices()), [devices[0]])
    self.assertIn('No mesh found in result_specs', cm.output[0])

  def test_get_dummy_input_array_from_result_specs_deduplicates_meshes(self):
    devices = jax.devices()
    mesh = jax.sharding.Mesh(np.array(devices), ('d',))
    sharded = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('d'))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    single = jax.sharding.SingleDeviceSharding(devices[0])
    result_specs = [
        jax.ShapeDtypeStruct((len(devices),), jnp.float32, sharding=sharded),
        jax.ShapeDtypeStruct((), jnp.float32, sharding=replicated),
        jax.ShapeDtypeStruct((), jnp.float32, sharding=replicated),
        jax.ShapeDtypeStruct((), jnp.float32, sharding=single),
    ]

    with (
        mock.patch.object(
            jax.sharding.Mesh,
            'devices',
            new_callable=mock.PropertyMock,
            create=True,
            return_value=np.array(devices),
        ) as mock_mesh_devices,
        mock.patch.object(
            jax.sharding.NamedSharding,
            'device_set',
            new_callable=mock.PropertyMock,
        ) as mock_named_device_set,
        mock.patch.object(
            jax.sharding.SingleDeviceSharding,
            'device_set',
            new_callable=mock.PropertyMock,
        ) as mock_single_device_set,
        mock.patch.object(
            dispatchers,
            'get_dummy_input_array',
            autospec=True,
            return_value=mock.sentinel.dummy,
        ) as mock_get_dummy,
    ):
      dummy = dispatchers._get_dummy_input_array_from_result_specs(result_specs)

    self.assertIs(dummy, mock.sentinel.dummy)
    mock_mesh_devices.assert_called_once_with()
    mock_named_device_set.assert_not_called()
    mock_single_device_set.assert_not_called()
    mock_get_dummy.assert_called_once_with(tuple(devices))

  def test_get_dummy_input_array_from_result_specs_no_mesh_deduplicates(self):
    device = jax.devices()[0]
    sharding = jax.sharding.SingleDeviceSharding(device)
    result_specs = [
        jax.ShapeDtypeStruct((), jnp.float32, sharding=sharding),
        jax.ShapeDtypeStruct(
            (), jnp.float32, sharding=jax.sharding.SingleDeviceSharding(device)
        ),
    ]

    with (
        self.assertLogs(level='WARNING') as cm,
        mock.patch.object(
            jax.sharding.SingleDeviceSharding,
            'device_set',
            new_callable=mock.PropertyMock,
            return_value={device},
        ) as mock_device_set,
        mock.patch.object(
            dispatchers,
            'get_dummy_input_array',
            autospec=True,
            return_value=mock.sentinel.dummy,
        ) as mock_get_dummy,
    ):
      dummy = dispatchers._get_dummy_input_array_from_result_specs(result_specs)

    self.assertIs(dummy, mock.sentinel.dummy)
    mock_device_set.assert_called_once_with()
    mock_get_dummy.assert_called_once_with([device])
    self.assertIn('No mesh found in result_specs', cm.output[0])

  def test_get_dummy_input_array_from_result_specs_no_shardings(self):
    result_specs = [jax.ShapeDtypeStruct((), jnp.float32), 1]

    with self.assertLogs(level='WARNING') as cm:
      dummy = dispatchers._get_dummy_input_array_from_result_specs(result_specs)

    self.assertCountEqual(list(dummy.devices()), jax.devices())
    self.assertIn('No mesh found in result_specs', cm.output[0])

  def test_get_dummy_input_array_from_result_specs_same_device_order(self):
    devices = jax.devices()
    mesh_a = jax.sharding.Mesh(np.array(devices), ('x',))
    mesh_b = jax.sharding.Mesh(
        np.array(devices).reshape(1, len(devices)), ('x', 'y')
    )
    self.assertNotEqual(mesh_a, mesh_b)
    result_specs = [
        jax.ShapeDtypeStruct(
            (),
            jnp.float32,
            sharding=jax.sharding.NamedSharding(
                mesh_a, jax.sharding.PartitionSpec()
            ),
        ),
        jax.ShapeDtypeStruct(
            (),
            jnp.float32,
            sharding=jax.sharding.NamedSharding(
                mesh_b, jax.sharding.PartitionSpec()
            ),
        ),
    ]

    dummy = dispatchers._get_dummy_input_array_from_result_specs(result_specs)

    self.assertCountEqual(list(dummy.devices()), devices)

  def test_get_dummy_input_array_from_result_specs_multiple_meshes(self):
    dev0 = mock.Mock(id=0)
    dev1 = mock.Mock(id=1)
    mesh_a = mock.create_autospec(jax.sharding.Mesh, instance=True)
    mesh_a.devices = np.array([dev0, dev1], dtype=object)
    mesh_b = mock.create_autospec(jax.sharding.Mesh, instance=True)
    mesh_b.devices = np.array([dev1, dev0], dtype=object)
    sharding_a = mock.create_autospec(jax.sharding.NamedSharding, instance=True)
    sharding_a.mesh = mesh_a
    sharding_b = mock.create_autospec(jax.sharding.NamedSharding, instance=True)
    sharding_b.mesh = mesh_b
    result_specs = [
        mock.Mock(sharding=sharding_a),
        mock.Mock(sharding=sharding_b),
    ]

    with self.assertRaisesRegex(ValueError, 'Multiple meshes found'):
      dispatchers._get_dummy_input_array_from_result_specs(result_specs)


class ColocatedPythonDispatcherTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.arr = _get_mock_dispatcher_array()

    self.mock_block_until_ready = self.enter_context(
        mock.patch('jax.block_until_ready')
    )
    self.mock_device_put = self.enter_context(
        mock.patch(
            'jax.device_put', side_effect=lambda x, d, may_alias=False: x
        )
    )

    self.mock_cp_colocated_python = self.enter_context(
        mock.patch.object(cp, 'colocated_python', autospec=True)
    )
    self.mock_cp_devices = self.enter_context(
        mock.patch.object(cp, 'colocated_cpu_devices', autospec=True)
    )

    self.mock_specialize = mock.MagicMock()

    def cp_decorator(f):

      def unspecialized_wrapper(*_args, **_kwargs):
        raise RuntimeError(
            'Unspecialized wrapper called. Make sure to call the result of'
            ' .specialize()'
        )

      def specialized_wrapper(*args, **kwargs):
        return f(*args, **kwargs)

      self.mock_specialize.return_value = specialized_wrapper
      unspecialized_wrapper.specialize = self.mock_specialize  # pyrefly: ignore[missing-attribute]
      return unspecialized_wrapper

    self.mock_cp_colocated_python.side_effect = cp_decorator

    def colocated_cpu_devices_side_effect(arg):
      if isinstance(arg, jax.sharding.Mesh):
        return jax.sharding.Mesh(np.array(jax.devices()), arg.axis_names)
      else:
        return list(arg)

    self.mock_cp_devices.side_effect = colocated_cpu_devices_side_effect

  def test_device_to_host(self):
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    cpu_arr = dispatcher.device_to_host(self.arr)

    self.assertIs(cpu_arr, self.arr)
    self.mock_cp_devices.assert_called_once_with(self.arr.sharding.mesh)
    self.mock_device_put.assert_called_once_with(
        self.arr, mock.ANY, may_alias=True
    )

  def test_to_colocated_python_copies_array(self):
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    cpu_arr = dispatcher.to_colocated_python(self.arr)

    self.assertIs(cpu_arr, self.arr)
    self.mock_cp_devices.assert_called_once_with(self.arr.sharding.mesh)
    self.mock_device_put.assert_called_once_with(
        self.arr, mock.ANY, may_alias=True
    )

  def test_colocated_cpu_sharding_single_device_sharding(self):
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    sharding = make_single_device_sharding(jax.devices()[0])
    cpu_sharding = dispatcher._colocated_cpu_sharding(sharding)
    self.assertIsInstance(cpu_sharding, jax.sharding.SingleDeviceSharding)
    self.mock_cp_devices.assert_called_once_with(list(sharding.device_set))

  def test_colocated_cpu_sharding_named_sharding(self):
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    sharding = self.arr.sharding
    cpu_sharding = dispatcher._colocated_cpu_sharding(sharding)
    self.assertIsInstance(cpu_sharding, jax.sharding.NamedSharding)
    self.mock_cp_devices.assert_called_once_with(sharding.mesh)

  def test_colocated_cpu_sharding_unsupported_sharding(self):
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    sharding = mock.Mock()
    del sharding.mesh
    with self.assertRaisesRegex(TypeError, 'Sharding type'):
      dispatcher._colocated_cpu_sharding(sharding)

  def test_convert_array_restore_args_with_mesh(self):
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    args = type_handlers.ArrayRestoreArgs(mesh=self.arr.sharding.mesh)
    converted_args = dispatcher._convert_array_restore_args(args)
    self.assertIsInstance(converted_args.mesh, jax.sharding.Mesh)
    self.mock_cp_devices.assert_called_once_with(args.mesh)

  def test_convert_array_restore_args_with_sharding(self):
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    args = type_handlers.ArrayRestoreArgs(sharding=self.arr.sharding)
    converted_args = dispatcher._convert_array_restore_args(args)
    self.assertIsInstance(converted_args.sharding, jax.sharding.NamedSharding)
    self.mock_cp_devices.assert_called_once_with(args.sharding.mesh)  # pyrefly: ignore[missing-attribute]

  def test_convert_array_restore_args_with_sharding_metadata(self):
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    sharding_meta = sharding_metadata.NamedShardingMetadata.from_jax_sharding(
        self.arr.sharding
    )
    args = type_handlers.ArrayRestoreArgs(sharding=sharding_meta)
    converted_args = dispatcher._convert_array_restore_args(args)
    self.assertIsInstance(
        converted_args.sharding, sharding_metadata.ShardingMetadata
    )
    self.mock_cp_devices.assert_called_once_with(self.arr.sharding.mesh)

  def test_convert_single_replica_restore_args(self):
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    args = type_handlers.SingleReplicaArrayRestoreArgs(
        single_replica_sharding=self.arr.sharding
    )
    converted_args = dispatcher._convert_single_replica_restore_args(args)
    self.assertIsInstance(
        converted_args.single_replica_sharding, jax.sharding.NamedSharding
    )
    assert args.single_replica_sharding is not None
    self.mock_cp_devices.assert_called_once_with(
        args.single_replica_sharding.mesh
    )

  def test_transform_pytree_shardings(self):
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    restore_args = type_handlers.ArrayRestoreArgs(sharding=self.arr.sharding)
    sds = jax.ShapeDtypeStruct(
        self.arr.shape, self.arr.dtype, sharding=self.arr.sharding
    )
    pytree = {
        'a': self.arr.sharding,
        'b': sds,
        'c': restore_args,
        'd': self.arr,
        'e': 1,
    }
    transformed_pytree = dispatcher._transform_pytree_shardings(pytree)
    self.assertIsInstance(transformed_pytree['a'], jax.sharding.NamedSharding)
    self.assertIsInstance(transformed_pytree['b'], jax.ShapeDtypeStruct)
    self.assertIsInstance(
        transformed_pytree['b'].sharding, jax.sharding.NamedSharding
    )
    self.assertIsInstance(
        transformed_pytree['c'], type_handlers.ArrayRestoreArgs
    )
    self.assertIsInstance(
        transformed_pytree['c'].sharding, jax.sharding.NamedSharding
    )
    self.assertIs(transformed_pytree['d'], self.arr)
    self.assertEqual(transformed_pytree['e'], 1)

  def test_to_final_specs(self):
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    specs = jax.ShapeDtypeStruct(
        self.arr.shape, self.arr.dtype, sharding=self.arr.sharding
    )
    result = dispatcher._to_final_specs(self.arr, specs)
    self.assertIs(result, self.arr)
    self.mock_device_put.assert_called_once_with(
        self.arr, specs.sharding, may_alias=True
    )

  def test_dispatch_without_result_specs_discards_result(self):
    fn = mock.MagicMock(return_value=self.arr + 1)
    dispatcher = dispatchers.ColocatedPythonDispatcher()

    result = dispatcher.dispatch(
        fn, input_arrays=self.arr, func_kwargs={'a': 1}
    )

    fn.assert_called_once_with(self.arr, a=1)
    self.mock_cp_colocated_python.assert_called_once()
    self.mock_specialize.assert_called_once()
    self.assertIn('out_specs_fn', self.mock_specialize.call_args.kwargs)

    self.assertEqual(self.mock_device_put.call_count, 2)
    self.assertEqual(result.shape, ())
    self.assertEqual(result.dtype, jnp.bool)
    self.assertTrue(result.sharding.is_fully_replicated)
    self.assertCountEqual(list(result.devices()), self.arr.devices())

  def test_dispatch_with_result_specs_returns_result(self):
    fn = mock.MagicMock(return_value=self.arr)
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    specs = jax.ShapeDtypeStruct(
        self.arr.shape, self.arr.dtype, sharding=self.arr.sharding
    )

    result = dispatcher.dispatch(
        fn, input_arrays=self.arr, result_specs=specs, func_args=(1,)
    )

    fn.assert_called_once_with(self.arr, 1)
    self.mock_cp_colocated_python.assert_called_once()
    self.mock_specialize.assert_called_once()
    self.assertIn('out_specs_fn', self.mock_specialize.call_args.kwargs)

    self.assertEqual(self.mock_device_put.call_count, 2)
    self.assertIs(result, self.arr)

  def test_dispatch_no_input(self):
    fn = mock.MagicMock()
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    dispatcher.dispatch(fn)

    fn.assert_called_once_with()
    self.mock_cp_colocated_python.assert_called_once()
    self.mock_specialize.assert_called_once()
    self.assertIn('out_specs_fn', self.mock_specialize.call_args.kwargs)

    self.assertEqual(self.mock_device_put.call_count, 3)


class PrngKeyDispatchTest(parameterized.TestCase):
  """Tests that PRNG key arrays are handled correctly through the dispatch path.

  With colocated_python PRNG key support, result_specs can use PRNG key dtypes.
  The colocated_python framework handles the conversion between PRNG key arrays
  and their physical representation at the IFRT boundary transparently.

  When no array_metadata_store is provided, _get_abstract_arrays produces
  result_specs with whatever dtype the args have (physical or PRNG key).
  When array_metadata_store IS provided and contains PRNG key impl metadata,
  _get_abstract_arrays produces result_specs with PRNG key dtypes and
  logical shapes.
  """

  @parameterized.parameters('threefry2x32', 'rbg')
  def test_result_specs_use_physical_dtype_without_metadata(self, key_impl):
    """Without array_metadata_store, result_specs use whatever dtype args have.

    When args have physical dtype (e.g. uint32), specs should also be physical.

    Args:
      key_impl: The PRNG implementation name.
    """
    key = jax.random.key(0, impl=key_impl)
    key_data = jax.random.key_data(key)

    sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(np.array(jax.devices()[:1]), ('x',)),
        jax.sharding.PartitionSpec(),
    )

    # Args with physical dtype (no metadata store to detect PRNG key).
    args = [
        type_handlers.ArrayRestoreArgs(
            global_shape=key_data.shape,
            dtype=key_data.dtype,
            sharding=sharding,
        ),
    ]
    shardings = [sharding]

    result_specs = asyncio.run(
        jax_array_handlers._get_abstract_arrays(args, shardings)
    )

    # Without metadata, specs should use the physical dtype from args.
    self.assertEqual(result_specs[0].dtype, key_data.dtype)
    self.assertFalse(
        jax.dtypes.issubdtype(result_specs[0].dtype, jax.dtypes.prng_key)
    )

  @parameterized.parameters('threefry2x32', 'rbg')
  def test_result_specs_preserve_prng_dtype_from_args(self, key_impl):
    """When args already have PRNG key dtype, specs preserve logical shape.

    This tests the case where _maybe_read_metadata_and_update_restore_args
    has already set the PRNG key dtype on the args. _get_abstract_arrays
    should detect this and NOT strip trailing dimensions (avoiding the
    double-conversion bug).

    Args:
      key_impl: The PRNG implementation name.
    """
    key = jax.random.key(0, impl=key_impl)

    sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(np.array(jax.devices()[:1]), ('x',)),
        jax.sharding.PartitionSpec(),
    )

    # Args with PRNG key dtype and logical shape (already converted).
    args = [
        type_handlers.ArrayRestoreArgs(
            global_shape=key.shape,
            dtype=key.dtype,
            sharding=sharding,
        ),
    ]
    shardings = [sharding]

    result_specs = asyncio.run(
        jax_array_handlers._get_abstract_arrays(args, shardings)
    )

    # Specs should preserve PRNG dtype and logical shape.
    self.assertTrue(
        jax.dtypes.issubdtype(result_specs[0].dtype, jax.dtypes.prng_key),
        f'Expected prng_key dtype, got {result_specs[0].dtype}',
    )
    self.assertEqual(result_specs[0].shape, key.shape)

  @parameterized.parameters('threefry2x32', 'rbg')
  def test_dispatch_result_dtype_matches_result_specs(self, key_impl):
    """Verifies that dispatch result dtypes match the provided result_specs.

    With PRNG key support in colocated_python (cl/907183304), result_specs
    can use PRNG key dtypes. The worker wraps physical data into PRNG keys,
    and colocated_python handles the transport transparently.

    Args:
      key_impl: The PRNG implementation name.
    """
    arr = _get_mock_dispatcher_array()
    key = jax.random.key(42, impl=key_impl)

    # Worker wraps physical data into PRNG keys and returns them.
    fn = mock.MagicMock(return_value=[key])

    with mock.patch('jax.block_until_ready'), mock.patch(
        'jax.device_put', side_effect=lambda x, d, may_alias=False: x
    ), mock.patch.object(
        cp, 'colocated_python', autospec=True
    ) as mock_cp, mock.patch.object(
        cp, 'colocated_cpu_devices', autospec=True
    ) as mock_devices:

      mock_specialize = mock.MagicMock()

      def cp_decorator(f):
        def unspecialized_wrapper(*_a, **_kw):
          raise RuntimeError('Unspecialized wrapper called.')

        def specialized_wrapper(*a, **kw):
          return f(*a, **kw)

        mock_specialize.return_value = specialized_wrapper
        unspecialized_wrapper.specialize = mock_specialize  # pyrefly: ignore[missing-attribute]
        return unspecialized_wrapper

      mock_cp.side_effect = cp_decorator

      def colocated_cpu_devices_side_effect(arg):
        if isinstance(arg, jax.sharding.Mesh):
          return jax.sharding.Mesh(np.array(jax.devices()), arg.axis_names)
        return list(arg)

      mock_devices.side_effect = colocated_cpu_devices_side_effect

      dispatcher = dispatchers.ColocatedPythonDispatcher()

      # result_specs use PRNG key dtype (matching worker output).
      # Scalar keys need replicated sharding.
      key_sharding = jax.sharding.NamedSharding(
          arr.sharding.mesh, jax.sharding.PartitionSpec()
      )
      prng_specs = [
          jax.ShapeDtypeStruct(
              shape=key.shape,
              dtype=key.dtype,
              sharding=key_sharding,
          )
      ]

      result = dispatcher.dispatch(
          fn, input_arrays=arr, result_specs=prng_specs
      )

    # Result dtype must match specs — PRNG key dtype.
    self.assertTrue(
        jax.dtypes.issubdtype(result[0].dtype, jax.dtypes.prng_key),
        'Dispatch result should be a PRNGKeyArray when result_specs'
        f' use PRNG key dtype. Got dtype={result[0].dtype}.',
    )

  @parameterized.parameters('threefry2x32', 'rbg')
  def test_dispatch_mixed_tree_dtypes_match_result_specs(self, key_impl):
    """Tests the common case: a mixed tree of regular arrays and PRNG keys.

    This mirrors the actual orbax restore path where _sync_deserialize_arrays
    returns a list containing both bfloat16 model arrays and PRNG key arrays.
    All result dtypes must match their corresponding result_specs.

    Args:
      key_impl: The PRNG implementation name.
    """
    arr = _get_mock_dispatcher_array()
    key = jax.random.key(42, impl=key_impl)

    # Worker returns wrapped PRNG key arrays (the desired behavior).
    fn = mock.MagicMock(return_value=[arr, key])

    with mock.patch('jax.block_until_ready'), mock.patch(
        'jax.device_put', side_effect=lambda x, d, may_alias=False: x
    ), mock.patch.object(
        cp, 'colocated_python', autospec=True
    ) as mock_cp, mock.patch.object(
        cp, 'colocated_cpu_devices', autospec=True
    ) as mock_devices:

      mock_specialize = mock.MagicMock()

      def cp_decorator(f):
        def unspecialized_wrapper(*_a, **_kw):
          raise RuntimeError('Unspecialized wrapper called.')

        def specialized_wrapper(*a, **kw):
          return f(*a, **kw)

        mock_specialize.return_value = specialized_wrapper
        unspecialized_wrapper.specialize = mock_specialize  # pyrefly: ignore[missing-attribute]
        return unspecialized_wrapper

      mock_cp.side_effect = cp_decorator

      def colocated_cpu_devices_side_effect(arg):
        if isinstance(arg, jax.sharding.Mesh):
          return jax.sharding.Mesh(np.array(jax.devices()), arg.axis_names)
        return list(arg)

      mock_devices.side_effect = colocated_cpu_devices_side_effect

      dispatcher = dispatchers.ColocatedPythonDispatcher()

      # Mixed result_specs: regular array + PRNG key (PRNG key dtype).
      # Scalar keys need replicated sharding.
      key_sharding = jax.sharding.NamedSharding(
          arr.sharding.mesh, jax.sharding.PartitionSpec()
      )
      result_specs = [
          jax.ShapeDtypeStruct(
              shape=arr.shape,
              dtype=arr.dtype,
              sharding=arr.sharding,
          ),
          jax.ShapeDtypeStruct(
              shape=key.shape,
              dtype=key.dtype,
              sharding=key_sharding,
          ),
      ]

      result = dispatcher.dispatch(
          fn, input_arrays=arr, result_specs=result_specs
      )

    # All result dtypes must match their corresponding specs.
    self.assertEqual(
        result[0].dtype,
        result_specs[0].dtype,
        'Regular array dtype mismatch.',
    )
    # PRNG key element should be a PRNGKeyArray.
    self.assertTrue(
        jax.dtypes.issubdtype(result[1].dtype, jax.dtypes.prng_key),
        'PRNG key result should be a PRNGKeyArray when result_specs'
        f' use PRNG key dtype. Got dtype={result[1].dtype}.',
    )




if __name__ == '__main__':
  absltest.main()
