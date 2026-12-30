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

"""Tests for ArrayHandler device list validation and dispatcher restores."""

import asyncio
import base64
from collections.abc import Sequence
import dataclasses
import json
import os
import re
import threading
from typing import Any
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
import jax
from jax.extend import backend as jax_backend
import numpy as np
from orbax.checkpoint._src.serialization import tensorstore_utils as ts_utils
from orbax.checkpoint._src.serialization import types
from orbax.checkpoint.experimental.v1._src.serialization import compatibility
from orbax.checkpoint.v0 import options as options_lib
from orbax.checkpoint.v0 import pathways as ocp_pathways
from orbax.checkpoint.v0 import test_utils
from orbax.checkpoint.v0._src.handlers import base_pytree_checkpoint_handler
from orbax.checkpoint.v0._src.handlers import pytree_checkpoint_handler
from orbax.checkpoint.v0._src.metadata import array_metadata_store as array_metadata_store_lib
from orbax.checkpoint.v0._src.metadata import sharding as sharding_metadata
from orbax.checkpoint.v0._src.multihost import colocated_transport
from orbax.checkpoint.v0._src.multihost import dispatchers
from orbax.checkpoint.v0._src.multihost import multihost
from orbax.checkpoint.v0._src.serialization import jax_array_handlers
from orbax.checkpoint.v0._src.serialization import limits
from orbax.checkpoint.v0._src.serialization import ocdbt_utils
from orbax.checkpoint.v0._src.serialization import serialization
from orbax.checkpoint.v0._src.serialization import type_handler_registry
from orbax.checkpoint.v0._src.serialization import worker_memory_utils
import tensorstore as ts

ArrayRestoreArgs = jax_array_handlers.ArrayRestoreArgs

_REQUIRED_CPU_DEVICES = 8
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
  colocated_transport._get_cpu_device_map.cache_clear()  # pylint: disable=protected-access


def tearDownModule():
  global _PREV_NUM_CPU_DEVICES, _PREV_XLA_FLAGS, _HAD_XLA_FLAGS
  if _PREV_NUM_CPU_DEVICES is not None:
    jax_backend.clear_backends()
    jax.config.update('jax_num_cpu_devices', _PREV_NUM_CPU_DEVICES)
    worker_memory_utils._device_to_worker_ids.cache_clear()  # pylint: disable=protected-access
    colocated_transport._get_cpu_device_map.cache_clear()  # pylint: disable=protected-access
    _PREV_NUM_CPU_DEVICES = None
  if _HAD_XLA_FLAGS:
    if _PREV_XLA_FLAGS is None:
      os.environ.pop('XLA_FLAGS', None)
    else:
      os.environ['XLA_FLAGS'] = _PREV_XLA_FLAGS
    _PREV_XLA_FLAGS = None
    _HAD_XLA_FLAGS = False

# Each test array has 256 float32 values (1 KiB) and is evenly sharded over
# all devices. The local dispatcher runs everything in this process, so all
# devices belong to a single worker, which then holds 1 KiB per array.
_ARRAY_SIZE = 256
_ARRAY_BYTES = _ARRAY_SIZE * 4


@dataclasses.dataclass(frozen=True)
class _DispatchCall:
  """A call recorded by `_LocalDispatcher`."""

  func_name: str
  result_specs: Any
  func_kwargs: dict[str, Any]


class _LocalDispatcher(dispatchers.Dispatcher):
  """Runs dispatched functions in-process and records each call."""

  def __init__(self):
    self.calls: list[_DispatchCall] = []

  def name(self) -> str:
    return 'local'

  def device_to_host(self, arrays: Any) -> Any:
    return arrays

  def dispatch(
      self,
      func,
      *,
      input_arrays=None,
      result_specs=None,
      func_args=(),
      func_kwargs=None,
  ):
    func_kwargs = func_kwargs or {}
    self.calls.append(_DispatchCall(func.__name__, result_specs, func_kwargs))
    if input_arrays is not None:
      func_args = (input_arrays, *func_args)
    return func(*func_args, **func_kwargs)

  def calls_to(self, func_name: str) -> list[_DispatchCall]:
    """Returns the calls that dispatched `func_name`, in order."""
    return [call for call in self.calls if call.func_name == func_name]

  def batches(self, func_name: str) -> list[list[str]]:
    """Returns the parameter names passed to each call of `func_name`."""
    return [
        [info.name for info in call.func_kwargs['infos']]
        for call in self.calls_to(func_name)
    ]


class _LocalColocatedDispatcher(
    _LocalDispatcher, dispatchers.ColocatedPythonDispatcher
):
  """ColocatedPythonDispatcher that runs dispatched functions in-process."""


class _StagingColocatedDispatcher(_LocalColocatedDispatcher):
  """In-process dispatcher that stages arrays as colocated Python does."""

  def device_to_host(self, arrays: Any) -> Any:
    return dispatchers.ColocatedPythonDispatcher.device_to_host(self, arrays)


def _param_info(
    name: str, directory: epath.Path, **kwargs: Any
) -> types.ParamInfo:
  return types.ParamInfo(
      name=name,
      parent_dir=directory,
      keypath=(jax.tree_util.DictKey(name),),
      is_ocdbt_checkpoint=False,
      **kwargs,
  )


def _sharded_arrays(num_arrays: int) -> list[jax.Array]:
  sharding = jax.sharding.NamedSharding(
      jax.sharding.Mesh(np.asarray(jax.devices()), ('x',)),
      jax.sharding.PartitionSpec('x'),
  )
  return [
      jax.device_put(np.arange(_ARRAY_SIZE, dtype=np.float32) + i, sharding)
      for i in range(num_arrays)
  ]


def _distinct_arrays(num_arrays: int) -> list[jax.Array]:
  """Returns test arrays that differ in values, shape and sharding.

  Array `i` has shape `(256 / 2**i, 2**i)` and is split along its first axis
  over all devices, with the device order rotated by `i`.

  Args:
    num_arrays: The number of arrays to return.
  """
  arrays = []
  for i in range(num_arrays):
    mesh = jax.sharding.Mesh(np.roll(np.asarray(jax.devices()), i), ('x',))
    value = np.arange(_ARRAY_SIZE, dtype=np.float32) + i
    arrays.append(
        jax.device_put(
            value.reshape(_ARRAY_SIZE // 2**i, 2**i),
            jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x')),
        )
    )
  return arrays


def _restore_args(arrays: Sequence[jax.Array]) -> list[ArrayRestoreArgs]:
  return [
      ArrayRestoreArgs(sharding=a.sharding, global_shape=a.shape, dtype=a.dtype)
      for a in arrays
  ]


class _StepPriorityCallback(types.DefaultSerializationStatusCallback):
  """Gives 'step' `step_priority` and every other array ASYNC_DEPRIORITIZED."""

  def __init__(self, step_priority: types.TransferPriority):
    self._step_priority = step_priority

  def key_priority(self, keypath: Any) -> types.TransferPriority:
    if keypath[-1].key == 'step':
      return self._step_priority
    return types.TransferPriority.ASYNCHRONOUS_DEPRIORITIZED


class DeviceListValidationTest(
    parameterized.TestCase, unittest.IsolatedAsyncioTestCase
):

  def setUp(self):
    super().setUp()
    test_utils.set_tensorstore_driver_for_test()
    self.directory = epath.Path(self.create_tempdir().full_path)

  @parameterized.named_parameters(
      dict(testcase_name='no_limit', device_host_max_bytes=None),
      dict(
          testcase_name='limit_default_callback',
          device_host_max_bytes=10 * _ARRAY_BYTES,
      ),
      # Even when save priority or async-copy settings would split `params` and
      # `step` into separate dispatches, colocated saves must reject the mixed
      # device lists upfront so they cannot write an unrestorable checkpoint.
      dict(
          testcase_name='limit_separate_priority_batches',
          device_host_max_bytes=_ARRAY_BYTES,
          step_priority=types.TransferPriority.SYNCHRONOUS,
      ),
      dict(
          testcase_name='limit_deprioritized_batches',
          device_host_max_bytes=_ARRAY_BYTES,
          step_priority=types.TransferPriority.ASYNCHRONOUS_DEPRIORITIZED,
      ),
      dict(
          testcase_name='copy_device_arrays_for_async_transfer',
          device_host_max_bytes=None,
          copy_device_arrays=True,
      ),
  )
  async def test_colocated_save_fails_before_dispatching(
      self,
      device_host_max_bytes,
      step_priority=None,
      copy_device_arrays=False,
  ):
    if jax.device_count() < 2:
      self.skipTest('Requires at least 2 devices.')
    params = _sharded_arrays(1)[0]
    step = jax.device_put(
        np.int32(1), jax.sharding.SingleDeviceSharding(jax.devices()[1])
    )
    limiter = limits.get_byte_limiter(device_host_max_bytes)
    infos = [
        _param_info(
            'params',
            self.directory,
            device_host_byte_limiter=limiter,
            copy_device_arrays_for_async_transfer=copy_device_arrays,
        ),
        _param_info(
            'step',
            self.directory,
            device_host_byte_limiter=limiter,
            copy_device_arrays_for_async_transfer=copy_device_arrays,
        ),
    ]
    callback = (
        _StepPriorityCallback(step_priority)
        if step_priority is not None
        else None
    )
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    handler = jax_array_handlers.ArrayHandler(
        dispatcher=dispatcher, callback=callback
    )

    with mock.patch.object(
        dispatcher, 'dispatch', autospec=True, spec_set=True
    ) as mock_dispatch, mock.patch.object(
        dispatcher, 'device_to_host', autospec=True, spec_set=True
    ) as mock_device_to_host:
      with self.assertRaises(ValueError) as cm:
        await handler.serialize([params, step], infos)

    message = str(cm.exception)
    self.assertIn(f'{jax.device_count()} device(s): params', message)
    self.assertIn('1 device(s): step', message)
    mock_dispatch.assert_not_called()
    mock_device_to_host.assert_not_called()
    self.assertFalse((self.directory / '_sharding').exists())

  async def test_colocated_save_allows_replicated_scalar_on_same_mesh(self):
    if jax.device_count() < 2:
      self.skipTest('Requires at least 2 devices.')
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    params = jax.device_put(
        np.arange(_ARRAY_SIZE, dtype=np.float32),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x')),
    )
    step = jax.device_put(
        np.int32(1),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )
    infos = [
        _param_info('params', self.directory),
        _param_info('step', self.directory),
    ]
    dispatcher = _LocalColocatedDispatcher()
    handler = jax_array_handlers.ArrayHandler(dispatcher=dispatcher)

    futures = await handler.serialize([params, step], infos)
    for f in futures:
      f.result()

    self.assertEqual(
        dispatcher.batches('_worker_serialize_arrays'), [['params', 'step']]
    )

  async def test_colocated_save_fails_on_different_mesh_device_order(self):
    if jax.device_count() < 2:
      self.skipTest('Requires at least 2 devices.')
    forward_mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    reverse_mesh = jax.sharding.Mesh(np.asarray(jax.devices()[::-1]), ('x',))
    a = jax.device_put(
        np.arange(_ARRAY_SIZE, dtype=np.float32),
        jax.sharding.NamedSharding(
            forward_mesh, jax.sharding.PartitionSpec('x')
        ),
    )
    b = jax.device_put(
        np.arange(_ARRAY_SIZE, dtype=np.float32),
        jax.sharding.NamedSharding(
            reverse_mesh, jax.sharding.PartitionSpec('x')
        ),
    )
    infos = [
        _param_info('a', self.directory),
        _param_info('b', self.directory),
    ]
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    handler = jax_array_handlers.ArrayHandler(dispatcher=dispatcher)

    with mock.patch.object(
        dispatcher, 'dispatch', autospec=True, spec_set=True
    ) as mock_dispatch, mock.patch.object(
        dispatcher, 'device_to_host', autospec=True, spec_set=True
    ) as mock_device_to_host:
      with self.assertRaises(ValueError) as cm:
        await handler.serialize([a, b], infos)

    message = str(cm.exception)
    self.assertIn('found 2 device lists', message)
    self.assertIn(f'{jax.device_count()} device(s): a', message)
    self.assertIn(f'{jax.device_count()} device(s): b', message)
    mock_dispatch.assert_not_called()
    mock_device_to_host.assert_not_called()

  async def test_non_colocated_dispatcher_skips_validation(self):
    if jax.device_count() < 2:
      self.skipTest('Requires at least 2 devices.')
    params = _sharded_arrays(1)[0]
    step = jax.device_put(
        np.int32(1), jax.sharding.SingleDeviceSharding(jax.devices()[1])
    )
    infos = [
        _param_info('params', self.directory),
        _param_info('step', self.directory),
    ]
    dispatcher = _LocalDispatcher()
    handler = jax_array_handlers.ArrayHandler(dispatcher=dispatcher)

    futures = await handler.serialize([params, step], infos)
    for f in futures:
      f.result()

    self.assertEqual(
        dispatcher.batches('_worker_serialize_arrays'), [['params', 'step']]
    )

  async def test_colocated_restore_fails_before_batching_or_dispatching(self):
    if jax.device_count() < 2:
      self.skipTest('Requires at least 2 devices.')
    params = _sharded_arrays(1)[0]
    step = jax.device_put(
        np.int32(1), jax.sharding.SingleDeviceSharding(jax.devices()[0])
    )
    infos = [
        _param_info('params', self.directory),
        _param_info('step', self.directory),
    ]
    restore_args = [
        ArrayRestoreArgs(
            sharding=params.sharding,
            global_shape=params.shape,
            dtype=params.dtype,
        ),
        ArrayRestoreArgs(
            sharding=step.sharding, global_shape=step.shape, dtype=step.dtype
        ),
    ]
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    # Limit is tight enough that params and step would fall in separate batches
    # if batching ran before validation.
    handler = jax_array_handlers.ArrayHandler(
        dispatcher=dispatcher,
        dispatcher_restore_concurrent_bytes=_ARRAY_BYTES,
    )

    with mock.patch.object(
        dispatcher, 'dispatch', autospec=True, spec_set=True
    ) as mock_dispatch:
      with self.assertRaises(ValueError) as cm:
        await handler.deserialize(infos, restore_args)

    message = str(cm.exception)
    self.assertIn(f'{jax.device_count()} device(s): params', message)
    self.assertIn('1 device(s): step', message)
    mock_dispatch.assert_not_called()

  async def test_colocated_restore_fails_on_different_mesh_device_order(self):
    if jax.device_count() < 2:
      self.skipTest('Requires at least 2 devices.')
    forward_mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    reverse_mesh = jax.sharding.Mesh(np.asarray(jax.devices()[::-1]), ('x',))
    infos = [
        _param_info('a', self.directory),
        _param_info('b', self.directory),
    ]
    restore_args = [
        ArrayRestoreArgs(
            sharding=jax.sharding.NamedSharding(
                forward_mesh, jax.sharding.PartitionSpec('x')
            ),
            global_shape=(_ARRAY_SIZE,),
            dtype=np.dtype(np.float32),
        ),
        ArrayRestoreArgs(
            sharding=jax.sharding.NamedSharding(
                reverse_mesh, jax.sharding.PartitionSpec('x')
            ),
            global_shape=(_ARRAY_SIZE,),
            dtype=np.dtype(np.float32),
        ),
    ]
    dispatcher = dispatchers.ColocatedPythonDispatcher()
    handler = jax_array_handlers.ArrayHandler(dispatcher=dispatcher)

    with mock.patch.object(
        dispatcher, 'dispatch', autospec=True, spec_set=True
    ) as mock_dispatch:
      with self.assertRaises(ValueError) as cm:
        await handler.deserialize(infos, restore_args)

    message = str(cm.exception)
    self.assertIn('found 2 device lists', message)
    self.assertIn(f'{jax.device_count()} device(s): a', message)
    self.assertIn(f'{jax.device_count()} device(s): b', message)
    mock_dispatch.assert_not_called()


class DispatcherRestoreBatchingTest(
    parameterized.TestCase, unittest.IsolatedAsyncioTestCase
):

  def setUp(self):
    super().setUp()
    test_utils.set_tensorstore_driver_for_test()
    self.directory = epath.Path(self.create_tempdir().full_path)

  def _infos(self, names: list[str]) -> list[types.ParamInfo]:
    return [_param_info(name, self.directory) for name in names]

  @parameterized.named_parameters(
      dict(
          testcase_name='no_limit',
          restore_concurrent_bytes=None,
          expected_batches=[['a0', 'a1', 'a2', 'a3']],
      ),
      dict(
          testcase_name='two_arrays_per_batch',
          restore_concurrent_bytes=int(2.5 * _ARRAY_BYTES),
          expected_batches=[['a0', 'a1'], ['a2', 'a3']],
      ),
      dict(
          testcase_name='array_larger_than_limit',
          restore_concurrent_bytes=_ARRAY_BYTES // 2,
          expected_batches=[['a0'], ['a1'], ['a2'], ['a3']],
      ),
  )
  async def test_restore_is_batched_by_dispatcher_limit(
      self, restore_concurrent_bytes, expected_batches
  ):
    names = ['a0', 'a1', 'a2', 'a3']
    arrays = _distinct_arrays(len(names))
    futures = await jax_array_handlers.ArrayHandler().serialize(
        arrays, self._infos(names)
    )
    for f in futures:
      f.result()
    dispatcher = _LocalDispatcher()
    handler = jax_array_handlers.ArrayHandler(
        dispatcher=dispatcher,
        dispatcher_restore_concurrent_bytes=restore_concurrent_bytes,
    )
    restore_args = _restore_args(arrays)

    restored = await handler.deserialize(self._infos(names), restore_args)

    calls = dispatcher.calls_to('_sync_deserialize_arrays')
    self.assertEqual(
        [[info.name for info in call.func_kwargs['infos']] for call in calls],
        expected_batches,
    )
    # Each call gets the same slice of every per-parameter argument. The arrays
    # differ in shape and sharding, so misaligned slices would not match.
    args_by_name = dict(zip(names, restore_args))
    expected_args = [
        [args_by_name[name] for name in batch] for batch in expected_batches
    ]
    self.assertEqual(
        [call.func_kwargs['args'] for call in calls], expected_args
    )
    self.assertEqual(
        [call.func_kwargs['shardings'] for call in calls],
        [[arg.sharding for arg in batch] for batch in expected_args],
    )
    self.assertEqual(
        [[(s.shape, s.sharding) for s in call.result_specs] for call in calls],
        [
            [(arg.global_shape, arg.sharding) for arg in batch]
            for batch in expected_args
        ],
    )
    # Restored arrays are returned in their original order.
    test_utils.assert_tree_equal(self, arrays, list(restored))

  async def test_batched_restore_preserves_typed_prng_keys(self):
    names = ['k0', 'k1', 'k2']
    sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(np.asarray(jax.devices()), ('x',)),
        jax.sharding.PartitionSpec('x'),
    )
    keys = [
        jax.device_put(
            jax.random.split(
                jax.random.key(i, impl='threefry2x32'), _ARRAY_SIZE
            ),
            sharding,
        )
        for i in range(len(names))
    ]
    key_bytes = _ARRAY_SIZE * keys[0].dtype.itemsize
    metadata_store = array_metadata_store_lib.Store()
    save_handler = jax_array_handlers.ArrayHandler(
        array_metadata_store=metadata_store
    )
    futures = await save_handler.serialize(keys, self._infos(names))
    for f in futures:
      f.result()

    dispatcher = _LocalDispatcher()
    handler = jax_array_handlers.ArrayHandler(
        array_metadata_store=metadata_store,
        dispatcher=dispatcher,
        dispatcher_restore_concurrent_bytes=int(2.5 * key_bytes),
    )

    restored = await handler.deserialize(
        self._infos(names), _restore_args(keys)
    )

    self.assertEqual(
        dispatcher.batches('_sync_deserialize_arrays'),
        [['k0', 'k1'], ['k2']],
    )
    for r in restored:
      self.assertTrue(jax.dtypes.issubdtype(r.dtype, jax.dtypes.prng_key))
    test_utils.assert_tree_equal(self, keys, list(restored))

  @parameterized.parameters('threefry2x32', 'rbg')
  async def test_dispatcher_restore_prng_key_without_global_shape(
      self, key_impl
  ):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    keys = [
        jax.device_put(
            jax.random.key(0, impl=key_impl),
            jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
        ),
        jax.device_put(
            jax.random.split(jax.random.key(1, impl=key_impl), _ARRAY_SIZE),
            jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x')),
        ),
    ]
    infos = self._infos(['scalar', 'sharded'])
    metadata_store = array_metadata_store_lib.Store()
    save_handler = jax_array_handlers.ArrayHandler(
        array_metadata_store=metadata_store
    )
    for f in await save_handler.serialize(keys, infos):
      f.result()

    dispatcher = _LocalDispatcher()
    handler = jax_array_handlers.ArrayHandler(
        array_metadata_store=metadata_store, dispatcher=dispatcher
    )
    restore_args = [
        ArrayRestoreArgs(sharding=k.sharding, dtype=k.dtype) for k in keys
    ]
    restored = await handler.deserialize(infos, restore_args)

    [call] = dispatcher.calls_to('_sync_deserialize_arrays')
    self.assertEqual(
        [(s.shape, s.dtype, s.sharding) for s in call.result_specs],
        [(k.shape, k.dtype, k.sharding) for k in keys],
    )
    test_utils.assert_tree_equal(self, keys, list(restored))

  @parameterized.named_parameters(
      dict(
          testcase_name='colocated_pinned_host_without_limit',
          dispatcher_cls=_LocalColocatedDispatcher,
          memory_kind='pinned_host',
          restore_concurrent_bytes=None,
          expect_warning=True,
      ),
      dict(
          testcase_name='colocated_pinned_host_with_limit',
          dispatcher_cls=_LocalColocatedDispatcher,
          memory_kind='pinned_host',
          restore_concurrent_bytes=int(2.5 * _ARRAY_BYTES),
          expect_warning=False,
      ),
      dict(
          testcase_name='colocated_unpinned_host_without_limit',
          dispatcher_cls=_LocalColocatedDispatcher,
          memory_kind='unpinned_host',
          restore_concurrent_bytes=None,
          expect_warning=True,
      ),
      dict(
          testcase_name='colocated_unpinned_host_with_limit',
          dispatcher_cls=_LocalColocatedDispatcher,
          memory_kind='unpinned_host',
          restore_concurrent_bytes=int(2.5 * _ARRAY_BYTES),
          expect_warning=False,
      ),
      dict(
          testcase_name='colocated_device_without_limit',
          dispatcher_cls=_LocalColocatedDispatcher,
          memory_kind='device',
          restore_concurrent_bytes=None,
          expect_warning=False,
      ),
      dict(
          testcase_name='non_colocated_host_offloaded_without_limit',
          dispatcher_cls=_LocalDispatcher,
          memory_kind='pinned_host',
          restore_concurrent_bytes=None,
          expect_warning=False,
      ),
  )
  async def test_warns_about_unbounded_host_offloaded_restore(
      self,
      dispatcher_cls,
      memory_kind,
      restore_concurrent_bytes,
      expect_warning,
  ):
    names = ['a0', 'a1']
    arrays = _sharded_arrays(len(names))
    futures = await jax_array_handlers.ArrayHandler().serialize(
        arrays, self._infos(names)
    )
    for f in futures:
      f.result()
    handler = jax_array_handlers.ArrayHandler(
        dispatcher=dispatcher_cls(),
        dispatcher_restore_concurrent_bytes=restore_concurrent_bytes,
    )
    restore_args = [
        ArrayRestoreArgs(
            sharding=a.sharding.with_memory_kind(memory_kind),
            global_shape=a.shape,
            dtype=a.dtype,
        )
        for a in arrays
    ]

    with mock.patch.object(
        jax_array_handlers.logging, 'warning', autospec=True
    ) as mock_warning:
      restored = await handler.deserialize(self._infos(names), restore_args)

    warned = any(
        'dispatcher_restore_concurrent_bytes' in call.args[0]
        for call in mock_warning.call_args_list
    )
    self.assertEqual(warned, expect_warning)
    test_utils.assert_tree_equal(self, arrays, list(restored))


class ArrayHandlerRestoreLimitTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    test_utils.set_tensorstore_driver_for_test()
    self.directory = epath.Path(self.create_tempdir().full_path)

  @parameterized.named_parameters(
      dict(
          testcase_name='restore_limit_only',
          save_gb=None,
          restore_bytes=int(2.5 * _ARRAY_BYTES),
          expected_batches=[['a0', 'a1'], ['a2', 'a3']],
      ),
      dict(
          testcase_name='save_limit_does_not_bound_restore',
          save_gb=1,
          restore_bytes=None,
          expected_batches=[['a0', 'a1', 'a2', 'a3']],
      ),
      dict(
          testcase_name='explicit_restore_limit_with_save_limit',
          save_gb=2,
          restore_bytes=int(2.5 * _ARRAY_BYTES),
          expected_batches=[['a0', 'a1'], ['a2', 'a3']],
      ),
      dict(
          testcase_name='auto_save_limit_does_not_bound_restore',
          save_gb='auto',
          restore_bytes=None,
          expected_batches=[['a0', 'a1', 'a2', 'a3']],
      ),
      # `transforms` restores through a separate code path.
      dict(
          testcase_name='transforms_restore_limit',
          save_gb=None,
          restore_bytes=int(2.5 * _ARRAY_BYTES),
          expected_batches=[['a0', 'a1'], ['a2', 'a3']],
          transforms={},
      ),
      dict(
          testcase_name='transforms_no_limit',
          save_gb=None,
          restore_bytes=None,
          expected_batches=[['a0', 'a1', 'a2', 'a3']],
          transforms={},
      ),
  )
  def test_pytree_restore_uses_array_handler_limit(
      self, save_gb, restore_bytes, expected_batches, transforms=None
  ):
    names = ['a0', 'a1', 'a2', 'a3']
    tree = dict(zip(names, _sharded_arrays(len(names))))
    save_handler = pytree_checkpoint_handler.PyTreeCheckpointHandler(
        use_ocdbt=False
    )
    self.addCleanup(save_handler.close)
    save_handler.save(
        self.directory, args=pytree_checkpoint_handler.PyTreeSaveArgs(tree)
    )
    dispatcher = _LocalDispatcher()
    registry = type_handler_registry.create_type_handler_registry((
        jax.Array,
        jax_array_handlers.ArrayHandler(
            dispatcher=dispatcher,
            dispatcher_restore_concurrent_bytes=restore_bytes,
        ),
    ))
    handler = pytree_checkpoint_handler.PyTreeCheckpointHandler(
        save_device_host_concurrent_gb=save_gb,
        # Required when save_device_host_concurrent_gb is "auto".
        memory_limit_options=options_lib.MemoryLimitOptions(
            max_transfer_concurrent_gb=80
        ),
        type_handler_registry=registry,
    )
    self.addCleanup(handler.close)
    restore_args = jax.tree.map(
        lambda a: ArrayRestoreArgs(
            sharding=a.sharding, global_shape=a.shape, dtype=a.dtype
        ),
        tree,
    )

    restored = handler.restore(
        self.directory,
        args=pytree_checkpoint_handler.PyTreeRestoreArgs(
            item=tree, restore_args=restore_args, transforms=transforms
        ),
    )

    self.assertEqual(
        dispatcher.batches('_sync_deserialize_arrays'), expected_batches
    )
    test_utils.assert_tree_equal(self, tree, restored)

  def test_register_type_handlers_plumbs_restore_limit(self):
    names = ['a0', 'a1', 'a2', 'a3']
    tree = dict(zip(names, _sharded_arrays(len(names))))
    save_handler = pytree_checkpoint_handler.PyTreeCheckpointHandler(
        use_ocdbt=False
    )
    self.addCleanup(save_handler.close)
    save_handler.save(
        self.directory, args=pytree_checkpoint_handler.PyTreeSaveArgs(tree)
    )
    saved_handlers = [
        (ty, type_handler_registry.get_type_handler(ty))
        for ty in (int, float, bytes, np.number, np.ndarray, jax.Array)
    ]

    def _restore_global_handlers():
      for ty, h in saved_handlers:
        type_handler_registry.register_type_handler(ty, h, override=True)

    self.addCleanup(_restore_global_handlers)
    created_dispatchers: list[_LocalColocatedDispatcher] = []

    class _CapturedColocatedDispatcher(_LocalColocatedDispatcher):

      def __init__(self):
        super().__init__()
        created_dispatchers.append(self)

    with mock.patch.object(
        dispatchers, 'ColocatedPythonDispatcher', _CapturedColocatedDispatcher
    ):
      ocp_pathways.register_type_handlers(
          checkpointing_impl=ocp_pathways.CheckpointingImpl.COLOCATED_PYTHON,
          dispatcher_restore_concurrent_bytes=int(2.5 * _ARRAY_BYTES),
      )
      handler = pytree_checkpoint_handler.PyTreeCheckpointHandler(
          use_ocdbt=False
      )
      self.addCleanup(handler.close)
      restore_args = jax.tree.map(
          lambda a: ArrayRestoreArgs(
              sharding=a.sharding, global_shape=a.shape, dtype=a.dtype
          ),
          tree,
      )
      restored = handler.restore(
          self.directory,
          args=pytree_checkpoint_handler.PyTreeRestoreArgs(
              item=tree, restore_args=restore_args
          ),
      )

    self.assertLen(created_dispatchers, 1)
    dispatcher = created_dispatchers[0]
    self.assertEqual(
        dispatcher.batches('_sync_deserialize_arrays'),
        [['a0', 'a1'], ['a2', 'a3']],
    )
    test_utils.assert_tree_equal(self, tree, restored)

  @parameterized.parameters(0, -1, 1.5, True, 'auto')
  def test_invalid_restore_limit_raises(self, restore_bytes):
    with self.assertRaisesRegex(
        ValueError,
        'dispatcher_restore_concurrent_bytes must be a positive int or None',
    ):
      jax_array_handlers.ArrayHandler(
          dispatcher_restore_concurrent_bytes=restore_bytes
      )


class _WorkerIdentity(threading.local):
  """Process index of the worker a thread runs dispatched work for, if any."""

  process_index: int | None = None


_WORKER_IDENTITY = _WorkerIdentity()
_ORIGINAL_THREAD_START = threading.Thread.start


def _fake_process_index() -> int:
  """Returns the worker's process index on worker threads, else 0."""
  process_index = _WORKER_IDENTITY.process_index
  return 0 if process_index is None else process_index


def _start_with_worker_identity(thread: threading.Thread) -> None:
  """Starts `thread`, inheriting the starting thread's worker identity."""
  process_index = _WORKER_IDENTITY.process_index
  if process_index is not None:
    run = thread.run

    def _run_as_worker():
      _WORKER_IDENTITY.process_index = process_index
      run()

    thread.run = _run_as_worker
  _ORIGINAL_THREAD_START(thread)


class _Worker1ColocatedDispatcher(_LocalColocatedDispatcher):
  """Runs dispatched functions as worker process 1, e.g. with slice 0 down.

  Only threads running dispatched work (and threads they start) see process
  index 1, so concurrent controller threads still see process index 0.
  """

  def dispatch(self, func, *, input_arrays=None, result_specs=None, **kwargs):
    previous = _WORKER_IDENTITY.process_index
    _WORKER_IDENTITY.process_index = 1
    try:
      return super().dispatch(
          func,
          input_arrays=input_arrays,
          result_specs=result_specs,
          **kwargs,
      )
    finally:
      _WORKER_IDENTITY.process_index = previous


def _worker_of(device: jax.Device) -> int:
  """Returns the worker of `device` under `_PerWorkerColocatedDispatcher`."""
  return device.id // 2


class _PerWorkerColocatedDispatcher(_LocalColocatedDispatcher):
  """Runs dispatched functions as each worker that holds the input arrays.

  Devices `2 * i` and `2 * i + 1` belong to worker process `i`. As with
  `_Worker1ColocatedDispatcher`, only threads running dispatched work see the
  process index of a worker.
  """

  def dispatch(self, func, *, input_arrays=None, result_specs=None, **kwargs):
    worker_ids = set()
    for array in jax.tree.leaves(input_arrays):
      worker_ids.update(_worker_of(d) for d in array.sharding.device_set)
    previous = _WORKER_IDENTITY.process_index
    result = None
    try:
      # Without input arrays, runs once as the caller.
      for worker_id in sorted(worker_ids) or [previous]:
        _WORKER_IDENTITY.process_index = worker_id
        result = super().dispatch(
            func,
            input_arrays=input_arrays,
            result_specs=result_specs,
            **kwargs,
        )
    finally:
      _WORKER_IDENTITY.process_index = previous
    return result


class WorkerPrimaryHostTest(
    parameterized.TestCase, unittest.IsolatedAsyncioTestCase
):
  """Tests electing a live worker as primary host for dispatched saves."""

  def setUp(self):
    super().setUp()
    test_utils.set_tensorstore_driver_for_test()
    self.directory = epath.Path(self.create_tempdir().full_path)
    worker_memory_utils._device_to_worker_ids.cache_clear()  # pylint: disable=protected-access
    self.addCleanup(worker_memory_utils._device_to_worker_ids.cache_clear)  # pylint: disable=protected-access
    for target, attribute, new in (
        (multihost, 'process_index', _fake_process_index),
        (threading.Thread, 'start', _start_with_worker_identity),
    ):
      patcher = mock.patch.object(target, attribute, new)
      patcher.start()
      self.addCleanup(patcher.stop)

  def _register_colocated_handlers(self, dispatcher_cls):
    saved_handlers = [
        (ty, type_handler_registry.get_type_handler(ty))
        for ty in (int, float, bytes, np.number, np.ndarray, jax.Array)
    ]

    def _restore_global_handlers():
      for ty, h in saved_handlers:
        type_handler_registry.register_type_handler(ty, h, override=True)

    self.addCleanup(_restore_global_handlers)
    with mock.patch.object(
        dispatchers, 'ColocatedPythonDispatcher', dispatcher_cls
    ):
      ocp_pathways.register_type_handlers(
          checkpointing_impl=ocp_pathways.CheckpointingImpl.COLOCATED_PYTHON,
      )

  def _spy_write_shape_reader(self, handler):
    """Records kwargs of `get_param_infos_with_write_shape` calls."""
    metadata_manager = handler._handler_impl._metadata_manager  # pylint: disable=protected-access
    original = metadata_manager.get_param_infos_with_write_shape
    calls = []

    async def _spy(*args, **kwargs):
      calls.append(kwargs)
      return await original(*args, **kwargs)

    patcher = mock.patch.object(
        metadata_manager, 'get_param_infos_with_write_shape', _spy
    )
    patcher.start()
    self.addCleanup(patcher.stop)
    return calls

  @parameterized.parameters(True, False)
  def test_pytree_save_with_worker_0_absent(self, use_ocdbt):
    # Every live worker is process 1 (e.g. slice 0 is down during replica
    # resize). The ArrayHandler elects worker 1 during the save, and the
    # pytree handler's MetadataManager must read worker 1's ArrayMetadata.
    self._register_colocated_handlers(_Worker1ColocatedDispatcher)
    tree = dict(zip(['a0', 'a1'], _sharded_arrays(2)))
    handler = pytree_checkpoint_handler.PyTreeCheckpointHandler(
        use_ocdbt=use_ocdbt
    )
    self.addCleanup(handler.close)
    reader_calls = self._spy_write_shape_reader(handler)

    handler.save(
        self.directory, args=pytree_checkpoint_handler.PyTreeSaveArgs(tree)
    )
    handler.finalize(self.directory)

    # The reader resolves the worker primary host from the same dispatcher and
    # devices that the ArrayHandler elected it from.
    self.assertLen(reader_calls, 1)
    self.assertIsInstance(
        reader_calls[0]['dispatcher'], _Worker1ColocatedDispatcher
    )
    self.assertEqual(
        reader_calls[0]['devices'],
        tuple(sorted(tree['a0'].sharding.device_set, key=lambda d: d.id)),
    )
    self.assertEqual(
        sorted(p.name for p in (self.directory / 'array_metadatas').iterdir()),
        ['process_1'],
    )
    self.assertTrue((self.directory / '_METADATA').exists())
    restore_args = jax.tree.map(
        lambda a: ArrayRestoreArgs(
            sharding=a.sharding, global_shape=a.shape, dtype=a.dtype
        ),
        tree,
    )
    restored = handler.restore(
        self.directory,
        args=pytree_checkpoint_handler.PyTreeRestoreArgs(
            item=tree, restore_args=restore_args
        ),
    )
    test_utils.assert_tree_equal(self, tree, restored)

  def test_pytree_save_fails_if_reader_cannot_find_dispatcher(self):
    # Regression guard: if the pytree handler cannot resolve the jax.Array
    # handler's dispatcher (e.g. a wrapper that does not forward it), it reads
    # worker 0's ArrayMetadata, which does not exist when worker 0 is absent.
    self._register_colocated_handlers(_Worker1ColocatedDispatcher)
    with mock.patch.object(
        base_pytree_checkpoint_handler,
        '_resolve_array_dispatcher',
        return_value=None,
    ):
      handler = pytree_checkpoint_handler.PyTreeCheckpointHandler(
          use_ocdbt=False
      )
    self.addCleanup(handler.close)
    reader_calls = self._spy_write_shape_reader(handler)

    with self.assertRaisesRegex(
        ValueError, 'No ArrayMetadata found for process_index=0'
    ):
      handler.save(
          self.directory,
          args=pytree_checkpoint_handler.PyTreeSaveArgs(
              {'a0': _sharded_arrays(1)[0]}
          ),
      )

    self.assertLen(reader_calls, 1)
    self.assertIsNone(reader_calls[0]['dispatcher'])
    self.assertEqual(reader_calls[0]['devices'], ())

  def test_v1_compatible_type_handler_forwards_dispatcher(self):
    dispatcher = _LocalColocatedDispatcher()
    leaf_handler = mock.Mock(spec=['_handler_impl'])
    leaf_handler._handler_impl = jax_array_handlers.ArrayHandler(
        dispatcher=dispatcher
    )
    wrapped = compatibility.CompatibleTypeHandler(leaf_handler, 'jax.Array')
    self.assertIs(wrapped.dispatcher, dispatcher)
    registry = type_handler_registry.create_type_handler_registry(
        (jax.Array, wrapped)
    )
    self.assertIs(
        base_pytree_checkpoint_handler._resolve_array_dispatcher(registry),  # pylint: disable=protected-access
        dispatcher,
    )
    # Leaf handlers that are not based on the V0 ArrayHandler have none.
    self.assertIsNone(
        compatibility.CompatibleTypeHandler(
            mock.Mock(spec=[]), 'jax.Array'
        ).dispatcher
    )

  def test_resolve_worker_primary_host(self):
    if jax.device_count() < 2:
      self.skipTest('Requires at least 2 devices.')
    devices = tuple(jax.devices()[:2])
    colocated_dispatcher = _LocalColocatedDispatcher()
    generic_dispatcher = mock.create_autospec(dispatchers.Dispatcher)

    with mock.patch.object(
        worker_memory_utils,
        '_device_to_worker_ids',
        return_value={devices[0].id: 1, devices[1].id: 2},
    ):
      self.assertEqual(
          jax_array_handlers._resolve_worker_primary_host(
              colocated_dispatcher, devices, 0
          ),
          1,
      )
      self.assertEqual(
          jax_array_handlers._resolve_worker_primary_host(
              colocated_dispatcher, devices, 2
          ),
          2,
      )
      self.assertIsNone(
          jax_array_handlers._resolve_worker_primary_host(
              colocated_dispatcher, devices, None
          )
      )
      self.assertEqual(
          jax_array_handlers._resolve_worker_primary_host(
              generic_dispatcher, devices, 0
          ),
          0,
      )

    with mock.patch.object(
        worker_memory_utils,
        '_device_to_worker_ids',
        return_value={devices[0].id: 0, devices[1].id: 1},
    ):
      self.assertEqual(
          jax_array_handlers._resolve_worker_primary_host(
              colocated_dispatcher, devices, 0
          ),
          0,
      )

  async def test_colocated_save_elects_live_worker_primary_host(self):
    dispatcher = _Worker1ColocatedDispatcher()
    # primary_host=0 reflects controller, while only worker 1 is alive.
    store = array_metadata_store_lib.Store(primary_host=0)
    handler = jax_array_handlers.ArrayHandler(
        dispatcher=dispatcher,
        array_metadata_store=store,
        primary_host=0,
    )
    arr = _sharded_arrays(1)[0]
    info = jax_array_handlers.types.ParamInfo(
        name='a',
        parent_dir=self.directory,
        is_ocdbt_checkpoint=False,
    )
    futures = await handler.serialize([arr], [info])
    for f in futures:
      f.result()

    self.assertTrue((self.directory / 'a').exists())
    self.assertTrue((self.directory / 'array_metadatas' / 'process_1').exists())
    self.assertFalse(
        (self.directory / 'array_metadatas' / 'process_0').exists()
    )
    # Workers get a copy of the store; the shared store is unchanged.
    self.assertEqual(store.primary_host, 0)

  async def test_colocated_save_keeps_primary_host_when_present(self):
    # Non-elastic case: worker 0 takes part in the save, so every batch is
    # dispatched with the unchanged primary host.
    dispatcher = _LocalColocatedDispatcher()
    store = array_metadata_store_lib.Store(primary_host=0)
    limiter = limits.get_byte_limiter(_ARRAY_BYTES)
    infos = [
        _param_info('params', self.directory, device_host_byte_limiter=limiter),
        _param_info('step', self.directory, device_host_byte_limiter=limiter),
    ]
    handler = jax_array_handlers.ArrayHandler(
        dispatcher=dispatcher,
        array_metadata_store=store,
        primary_host=0,
        callback=_StepPriorityCallback(types.TransferPriority.SYNCHRONOUS),
    )

    futures = await handler.serialize(_sharded_arrays(2), infos)
    for f in futures:
      f.result()

    calls = dispatcher.calls_to('_worker_serialize_arrays')
    self.assertEqual(
        [[info.name for info in call.func_kwargs['infos']] for call in calls],
        [['step'], ['params']],
    )
    self.assertEqual(
        [call.func_kwargs['primary_host'] for call in calls], [0, 0]
    )
    # Workers get the caller's store itself, not a copy.
    self.assertEqual(
        [call.func_kwargs['array_metadata_store'] for call in calls],
        [store, store],
    )
    self.assertTrue((self.directory / 'array_metadatas' / 'process_0').exists())

  @parameterized.named_parameters(
      # Worker 0 is among the workers of the first replica (0 and 1), but not
      # among those of the second (2 and 3).
      dict(
          testcase_name='worker_0_present',
          mesh_device_ids=[[0, 1, 2, 3], [4, 5, 6, 7]],
          num_arrays=2,
          expected_primary_hosts=[0, 2],
          expected_array_metadata_file='process_0',
      ),
      # Worker 0 holds none of the devices: worker 2 holds the first replica
      # and worker 3 the second.
      dict(
          testcase_name='worker_0_absent',
          mesh_device_ids=[[4, 5], [6, 7]],
          num_arrays=2,
          expected_primary_hosts=[2, 3],
          expected_array_metadata_file='process_2',
      ),
      # The only array is saved by the first replica, which worker 3 holds.
      # Worker 2 saves nothing, but is the worker primary host of the save:
      # it is the lowest worker that holds devices of the array being saved.
      dict(
          testcase_name='worker_primary_host_of_save_saves_nothing',
          mesh_device_ids=[[6, 7], [4, 5]],
          num_arrays=1,
          expected_primary_hosts=[3],
          expected_array_metadata_file='process_2',
      ),
  )
  def test_balanced_pytree_save_elects_worker_primary_host_per_replica(
      self,
      mesh_device_ids,
      num_arrays,
      expected_primary_hosts,
      expected_array_metadata_file,
  ):
    self.enter_context(
        mock.patch.object(
            worker_memory_utils,
            '_device_to_worker_ids',
            lambda _, devices: {d.id: _worker_of(d) for d in devices},
        )
    )
    sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(
            np.asarray(jax.devices())[np.asarray(mesh_device_ids)],
            ('replica', 'data'),
        ),
        jax.sharding.PartitionSpec(None, 'data'),
    )
    tree = {
        f'a{i}': jax.device_put(
            np.arange(32, dtype=np.float32).reshape((4, 8)) + i, sharding
        )
        for i in range(num_arrays)
    }
    dispatcher = _PerWorkerColocatedDispatcher()
    registry = type_handler_registry.create_type_handler_registry((
        jax.Array,
        jax_array_handlers.ArrayHandler(
            dispatcher=dispatcher,
            use_replica_parallel=False,
            balance_arrays_across_replicas=True,
            array_metadata_store=array_metadata_store_lib.Store(),
        ),
    ))
    handler = pytree_checkpoint_handler.PyTreeCheckpointHandler(
        use_ocdbt=False, type_handler_registry=registry
    )
    self.addCleanup(handler.close)

    handler.save(
        self.directory, args=pytree_checkpoint_handler.PyTreeSaveArgs(tree)
    )
    handler.finalize(self.directory)

    # Each array is saved whole by the workers of one replica, one of which
    # creates it as the worker primary host of that dispatch.
    primary_hosts = {
        call.func_kwargs['infos'][0].name: call.func_kwargs['primary_host']
        for call in dispatcher.calls_to('_worker_serialize_arrays')
    }
    self.assertEqual(sorted(primary_hosts.values()), expected_primary_hosts)
    # The controller writes the ArrayMetadata of all arrays where the
    # MetadataManager reads it: under the worker primary host of the save.
    self.assertEqual(
        sorted(p.name for p in (self.directory / 'array_metadatas').iterdir()),
        [expected_array_metadata_file],
    )
    self.assertTrue((self.directory / '_METADATA').exists())
    restore_args = jax.tree.map(
        lambda a: ArrayRestoreArgs(
            sharding=a.sharding, global_shape=a.shape, dtype=a.dtype
        ),
        tree,
    )
    restored = handler.restore(
        self.directory,
        args=pytree_checkpoint_handler.PyTreeRestoreArgs(
            item=tree, restore_args=restore_args
        ),
    )
    test_utils.assert_tree_equal(self, tree, restored)


class ControllerArrayMetadataTest(
    parameterized.TestCase, unittest.IsolatedAsyncioTestCase
):

  def setUp(self):
    super().setUp()
    test_utils.set_tensorstore_driver_for_test()
    self.directory = epath.Path(self.create_tempdir().full_path)

  @parameterized.named_parameters(
      # Colocated Python hands arrays to workers in default memory, where the
      # shards of `pinned` are safe to slice across the 2 replicas.
      dict(
          testcase_name='colocated',
          dispatcher_cls=_StagingColocatedDispatcher,
          expected_pinned_write_shape=(8, 4),
      ),
      # Workers that receive `pinned` in `pinned_host` memory save whole shards.
      dict(
          testcase_name='memory_kind_preserving',
          dispatcher_cls=_LocalDispatcher,
          expected_pinned_write_shape=(16, 4),
      ),
  )
  async def test_write_shape_matches_chunks_of_small_pinned_host_array(
      self, dispatcher_cls, expected_pinned_write_shape
  ):
    if jax.device_count() < 8:
      self.skipTest('Requires at least 8 devices.')
    sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(
            np.asarray(jax.devices()[:8]).reshape((2, 4)), ('replica', 'data')
        ),
        jax.sharding.PartitionSpec(None, 'data'),
    )
    # Shards of shape (3, 3) cannot be split across the 2 replicas, so `whole`
    # is restricted to one replica on device, which makes the controller write
    # the `ArrayMetadata` of both arrays.
    whole = jax.device_put(
        np.arange(36, dtype=np.float32).reshape((3, 12)), sharding
    )
    # Shards of shape (16, 4) are too small to slice in `pinned_host` memory.
    pinned = jax.device_put(
        np.arange(256, dtype=np.float32).reshape((16, 16)),
        sharding.with_memory_kind('pinned_host'),
    )
    infos = [
        _param_info('whole', self.directory),
        _param_info('pinned', self.directory),
    ]
    store = array_metadata_store_lib.Store()
    dispatcher = dispatcher_cls()
    handler = jax_array_handlers.ArrayHandler(
        dispatcher=dispatcher,
        use_replica_parallel=True,
        min_slice_bytes_for_replica_parallel=None,
        balance_arrays_across_replicas=True,
        array_metadata_store=store,
    )

    futures = await handler.serialize([whole, pinned], infos)
    for f in futures:
      f.result()

    for call in dispatcher.calls_to('_worker_serialize_arrays'):
      self.assertIsNone(call.func_kwargs['array_metadata_store'])
    array_metadatas = await store.read(self.directory, process_index=0)
    assert isinstance(array_metadatas, list)
    self.assertEqual(
        [(m.param_name, m.write_shape) for m in array_metadatas],
        [('whole', (3, 3)), ('pinned', expected_pinned_write_shape)],
    )
    # The chunks that the workers wrote have the shapes that the controller
    # recorded.
    written_chunk_shapes = []
    for metadata in await handler.metadata(infos):
      assert metadata.storage is not None
      written_chunk_shapes.append(metadata.storage.chunk_shape)
    self.assertEqual(
        written_chunk_shapes, [m.chunk_shape for m in array_metadatas]
    )
    restored = await handler.deserialize(infos, _restore_args([whole, pinned]))
    test_utils.assert_tree_equal(self, [whole, pinned], list(restored))


class _RecordingPriorityCallback(types.DefaultSerializationStatusCallback):
  """Returns configured priorities per array name and records events."""

  def __init__(self, priorities: dict[str, types.TransferPriority | None]):
    self._priorities = priorities
    self._lock = threading.Lock()
    self.events: list[tuple[str, str]] = []

  def key_priority(self, keypath: Any) -> types.TransferPriority | None:
    return self._priorities[keypath[-1].key]

  def on_transfer_end(self, keypath: Any) -> None:
    with self._lock:
      self.events.append(('transfer_end', keypath[-1].key))

  def on_write_end(self, keypath: Any) -> None:
    with self._lock:
      self.events.append(('write_end', keypath[-1].key))


_SYNC = types.TransferPriority.SYNCHRONOUS
_ASYNC_PRIORITIZED = types.TransferPriority.ASYNCHRONOUS_PRIORITIZED
_DEPRIORITIZED = types.TransferPriority.ASYNCHRONOUS_DEPRIORITIZED


class KeyPriorityTest(
    parameterized.TestCase, unittest.IsolatedAsyncioTestCase
):

  def setUp(self):
    super().setUp()
    test_utils.set_tensorstore_driver_for_test()
    self.directory = epath.Path(self.create_tempdir().full_path)

  def _infos(
      self, names: Sequence[str], *, arrays_per_batch: int | None
  ) -> list[types.ParamInfo]:
    limiter = (
        None
        if arrays_per_batch is None
        else limits.get_byte_limiter(arrays_per_batch * _ARRAY_BYTES)
    )
    return [
        _param_info(name, self.directory, device_host_byte_limiter=limiter)
        for name in names
    ]

  @parameterized.named_parameters(
      dict(testcase_name='abstain', priority=None),
      dict(testcase_name='synchronous', priority=_SYNC),
      dict(testcase_name='prioritized', priority=_ASYNC_PRIORITIZED),
      dict(testcase_name='deprioritized', priority=_DEPRIORITIZED),
  )
  def test_validate_returns_valid_priority(self, priority):
    self.assertIs(types.validate_transfer_priority(priority), priority)

  @parameterized.named_parameters(
      dict(testcase_name='unknown', priority=types.TransferPriority.UNKNOWN),
      dict(testcase_name='tuple', priority=(_ASYNC_PRIORITIZED, 0)),
      dict(testcase_name='int', priority=1),
      dict(testcase_name='str', priority='SYNCHRONOUS'),
  )
  def test_validate_rejects_invalid_priority(self, priority):
    with self.assertRaises(ValueError):
      types.validate_transfer_priority(priority)

  async def test_abstained_key_is_transferred_synchronously(self):
    callback = _RecordingPriorityCallback({
        'opt': _DEPRIORITIZED,
        'params': _ASYNC_PRIORITIZED,
        'step': _SYNC,
        'rng': None,
    })
    handler = jax_array_handlers.ArrayHandler(callback=callback)
    names = ['opt', 'params', 'step', 'rng']

    futures = await handler.serialize(
        _sharded_arrays(len(names)), self._infos(names, arrays_per_batch=1)
    )
    for f in futures:
      f.result()

    # `rng` joins the SYNCHRONOUS arrays, which keep their input order.
    self.assertEqual(
        [name for event, name in callback.events if event == 'transfer_end'],
        ['step', 'rng', 'params', 'opt'],
    )

  async def test_abstained_key_is_dispatched_with_synchronous_arrays(self):
    dispatcher = _LocalDispatcher()
    callback = _RecordingPriorityCallback({
        'opt': _DEPRIORITIZED,
        'params': _ASYNC_PRIORITIZED,
        'step': _SYNC,
        'rng': None,
    })
    handler = jax_array_handlers.ArrayHandler(
        dispatcher=dispatcher, callback=callback
    )

    futures = await handler.serialize(
        _sharded_arrays(4),
        self._infos(['opt', 'params', 'step', 'rng'], arrays_per_batch=1),
    )
    for f in futures:
      f.result()

    self.assertEqual(
        dispatcher.batches('_worker_serialize_arrays'),
        [['step', 'rng'], ['params'], ['opt']],
    )

  async def test_without_limit_key_priority_is_not_consulted(self):
    callback = _RecordingPriorityCallback({'a': _DEPRIORITIZED, 'b': _SYNC})
    handler = jax_array_handlers.ArrayHandler(callback=callback)

    futures = await handler.serialize(
        _sharded_arrays(2), self._infos(['a', 'b'], arrays_per_batch=None)
    )
    for f in futures:
      f.result()

    self.assertEqual(
        [name for event, name in callback.events if event == 'transfer_end'],
        ['a', 'b'],
    )


class AsyncSerializeShardingsTest(
    parameterized.TestCase, unittest.IsolatedAsyncioTestCase
):

  def setUp(self):
    super().setUp()
    test_utils.set_tensorstore_driver_for_test()
    self.directory = epath.Path(
        self.create_tempdir(name='async_serialize_shardings_test').full_path
    )
    self.ts_context = ts.Context()

  async def test_caches_unique_shardings_and_writes_sharding_file(self):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    # Distinct equal NamedSharding instances must share a single cache entry.
    sharded_a = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec('x')
    )
    sharded_b = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec('x')
    )
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    shardings = [sharded_a, sharded_b, replicated, None, sharded_a]
    names = ['p0', 'p1', 'p2', 'p3', 'p4']
    infos = [
        _param_info(name, self.directory, ts_context=self.ts_context)
        for name in names
    ]

    with mock.patch.object(
        sharding_metadata,
        'from_jax_sharding',
        autospec=True,
        wraps=sharding_metadata.from_jax_sharding,
    ) as mock_from_sharding:
      await jax_array_handlers._async_serialize_shardings(
          shardings, infos, primary_host=multihost.process_index()
      )

    # Only 2 unique non-None shardings (sharded + replicated) should be encoded.
    self.assertEqual(mock_from_sharding.call_count, 2)

    sharding_file = self.directory / '_sharding'
    self.assertTrue(sharding_file.exists())
    data = json.loads(sharding_file.read_text())
    sharded_meta = sharding_metadata.from_jax_sharding(sharded_a)
    if sharded_meta is None:
      raise AssertionError('Expected NamedShardingMetadata for sharded_a.')
    expected_sharded = sharded_meta.to_serialized_string()
    replicated_meta = sharding_metadata.from_jax_sharding(replicated)
    if replicated_meta is None:
      raise AssertionError('Expected NamedShardingMetadata for replicated.')
    expected_replicated = replicated_meta.to_serialized_string()
    expected = {
        base64.urlsafe_b64encode(b'p0').decode('utf-8'): expected_sharded,
        base64.urlsafe_b64encode(b'p1').decode('utf-8'): expected_sharded,
        base64.urlsafe_b64encode(b'p2').decode('utf-8'): expected_replicated,
        base64.urlsafe_b64encode(b'p4').decode('utf-8'): expected_sharded,
    }
    self.assertEqual(data, expected)

  async def test_raises_when_parent_dir_is_none_on_non_primary_host(self):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x'))
    non_primary_host = multihost.process_index() + 1

    invalid_info = mock.create_autospec(types.ParamInfo, instance=True)
    invalid_info.parent_dir = None
    with self.assertRaisesRegex(ValueError, 'parent_dir cannot be None'):
      await jax_array_handlers._async_serialize_shardings(
          [sharding], [invalid_info], primary_host=non_primary_host
      )
    invalid_info.await_path_creation.assert_awaited_once()

  async def test_skips_write_on_non_primary_host(self):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x'))
    non_primary_host = multihost.process_index() + 1

    await jax_array_handlers._async_serialize_shardings(
        [sharding],
        [_param_info('p0', self.directory, ts_context=self.ts_context)],
        primary_host=non_primary_host,
    )
    self.assertFalse((self.directory / '_sharding').exists())

  async def test_caches_unsupported_sharding_and_skips_file_when_empty(self):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x'))
    infos = [
        _param_info('p0', self.directory, ts_context=self.ts_context),
        _param_info('p1', self.directory, ts_context=self.ts_context),
    ]

    with mock.patch.object(
        sharding_metadata,
        'from_jax_sharding',
        autospec=True,
        return_value=None,
    ) as mock_from_sharding:
      await jax_array_handlers._async_serialize_shardings(
          [sharding, sharding], infos, primary_host=multihost.process_index()
      )

    self.assertEqual(mock_from_sharding.call_count, 1)
    self.assertFalse((self.directory / '_sharding').exists())

  async def test_unhashable_sharding_bypasses_cache(self):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))

    class _UnhashableNamedSharding(jax.sharding.NamedSharding):
      __hash__ = None  # type: ignore[assignment]

    unhashable = _UnhashableNamedSharding(mesh, jax.sharding.PartitionSpec('x'))
    infos = [
        _param_info('p0', self.directory, ts_context=self.ts_context),
        _param_info('p1', self.directory, ts_context=self.ts_context),
    ]
    with mock.patch.object(
        sharding_metadata,
        'from_jax_sharding',
        autospec=True,
        wraps=sharding_metadata.from_jax_sharding,
    ) as mock_from_sharding:
      await jax_array_handlers._async_serialize_shardings(
          [unhashable, unhashable],
          infos,
          primary_host=multihost.process_index(),
      )

    self.assertEqual(mock_from_sharding.call_count, 2)
    data = json.loads((self.directory / '_sharding').read_text())
    self.assertEqual(
        set(data.keys()),
        {
            base64.urlsafe_b64encode(b'p0').decode('utf-8'),
            base64.urlsafe_b64encode(b'p1').decode('utf-8'),
        },
    )

  async def test_all_none_shardings_returns_early(self):
    info = mock.create_autospec(types.ParamInfo, instance=True)
    info.parent_dir = None
    await jax_array_handlers._async_serialize_shardings(
        [None, None],
        [info, info],
        primary_host=multihost.process_index(),
    )
    info.await_path_creation.assert_not_called()
    self.assertFalse((self.directory / '_sharding').exists())


class _OutputRecordingLocalDispatcher(_LocalDispatcher):
  """`_LocalDispatcher` that records `(result_specs, result)` per dispatch."""

  def __init__(self):
    super().__init__()
    self.dispatched_outputs: list[
        tuple[Sequence[jax.ShapeDtypeStruct], Sequence[jax.Array]]
    ] = []

  def dispatch(
      self,
      func,
      *,
      input_arrays=None,
      result_specs=None,
      func_args=(),
      func_kwargs=None,
  ):
    result = super().dispatch(
        func,
        input_arrays=input_arrays,
        result_specs=result_specs,
        func_args=func_args,
        func_kwargs=func_kwargs,
    )
    if isinstance(result_specs, Sequence):
      self.dispatched_outputs.append((list(result_specs), list(result)))
    return result


class PrngKeyRestoreFallbackTest(
    parameterized.TestCase, unittest.IsolatedAsyncioTestCase
):

  def setUp(self):
    super().setUp()
    test_utils.set_tensorstore_driver_for_test()
    self.directory = epath.Path(self.create_tempdir().full_path)

  def _infos(self, names: Sequence[str]) -> list[types.ParamInfo]:
    return [_param_info(name, self.directory) for name in names]

  def _assert_restored_matches(
      self,
      expected: Sequence[jax.Array],
      actual: Sequence[jax.Array],
  ):
    for exp, act in zip(expected, actual, strict=True):
      self.assertEqual(act.shape, exp.shape)
      self.assertEqual(act.dtype, exp.dtype)
      self.assertEqual(act.sharding, exp.sharding)
    test_utils.assert_tree_equal(self, list(expected), list(actual))

  def _assert_worker_outputs_match_specs(
      self,
      dispatcher: _OutputRecordingLocalDispatcher,
      *,
      expected_batches: int,
      expected_logical: Sequence[jax.Array] | None = None,
  ):
    self.assertLen(dispatcher.dispatched_outputs, expected_batches)
    all_specs = []
    for specs, worker_arrays in dispatcher.dispatched_outputs:
      self.assertEqual(
          [(arr.shape, arr.dtype, arr.sharding) for arr in worker_arrays],
          [(spec.shape, spec.dtype, spec.sharding) for spec in specs],
      )
      all_specs.extend(specs)
    if expected_logical is not None:
      self.assertEqual(
          [(spec.shape, spec.dtype) for spec in all_specs],
          [(arr.shape, arr.dtype) for arr in expected_logical],
      )

  @parameterized.product(
      use_dispatcher=[False, True],
      provide_global_shape=[True, False],
      use_restore_store=[False, True],
  )
  async def test_restores_prng_keys_from_restore_args_without_array_metadata(
      self,
      use_dispatcher: bool,
      provide_global_shape: bool,
      use_restore_store: bool,
  ):
    if jax.device_count() < 8:
      self.skipTest('Requires at least 8 devices.')
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()[:8]).reshape(2, 4), ('x', 'y')
    )
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    sharded_1d = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec('x')
    )
    sharded_2d = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec('x', 'y')
    )
    arrays = [
        jax.device_put(jax.random.key(0, impl='threefry2x32'), replicated),
        jax.device_put(
            jax.random.split(jax.random.key(1, impl='rbg'), 16), sharded_1d
        ),
        jax.device_put(
            jax.random.split(jax.random.key(2, impl='unsafe_rbg'), (4, 8)),
            sharded_2d,
        ),
        jax.device_put(jax.random.PRNGKey(3), replicated),
        jax.device_put(np.arange(_ARRAY_SIZE, dtype=np.float32), sharded_1d),
    ]
    infos = self._infos(
        ['scalar_fry', 'sharded_rbg', 'sharded_2d_unsafe', 'legacy', 'regular']
    )

    # Save without `array_metadata_store` so no `array_metadatas/` is written.
    save_handler = jax_array_handlers.ArrayHandler(array_metadata_store=None)
    for save_future in await save_handler.serialize(arrays, infos):
      save_future.result()
    self.assertFalse((self.directory / 'array_metadatas').exists())

    dispatcher = _OutputRecordingLocalDispatcher() if use_dispatcher else None
    restore_store = (
        array_metadata_store_lib.Store() if use_restore_store else None
    )
    restore_handler = jax_array_handlers.ArrayHandler(
        array_metadata_store=restore_store,
        dispatcher=dispatcher,
    )
    restore_args = [
        ArrayRestoreArgs(
            sharding=arr.sharding,
            global_shape=arr.shape if provide_global_shape else None,
            dtype=arr.dtype,
        )
        for arr in arrays
    ]
    restored = await restore_handler.deserialize(infos, restore_args)

    self._assert_restored_matches(arrays, restored)
    if dispatcher is not None:
      self._assert_worker_outputs_match_specs(
          dispatcher,
          expected_batches=1,
          expected_logical=arrays if provide_global_shape else None,
      )

  @parameterized.parameters(True, False)
  async def test_batched_dispatcher_restore_without_array_metadata(
      self, provide_global_shape: bool
  ):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    sharded = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x'))
    arrays = [
        jax.device_put(jax.random.key(0, impl='rbg'), replicated),
        jax.device_put(np.arange(_ARRAY_SIZE, dtype=np.float32), sharded),
        jax.device_put(
            jax.random.split(
                jax.random.key(1, impl='threefry2x32'), _ARRAY_SIZE
            ),
            sharded,
        ),
    ]
    infos = self._infos(['key_0', 'regular', 'key_1'])

    save_handler = jax_array_handlers.ArrayHandler(array_metadata_store=None)
    for save_future in await save_handler.serialize(arrays, infos):
      save_future.result()

    dispatcher = _OutputRecordingLocalDispatcher()
    restore_handler = jax_array_handlers.ArrayHandler(
        array_metadata_store=None,
        dispatcher=dispatcher,
        dispatcher_restore_concurrent_bytes=1,
    )
    restore_args = [
        ArrayRestoreArgs(
            sharding=arr.sharding,
            global_shape=arr.shape if provide_global_shape else None,
            dtype=arr.dtype,
        )
        for arr in arrays
    ]
    restored = await restore_handler.deserialize(infos, restore_args)

    self._assert_restored_matches(arrays, restored)
    self._assert_worker_outputs_match_specs(
        dispatcher,
        expected_batches=len(arrays),
        expected_logical=arrays if provide_global_shape else None,
    )

  @parameterized.product(
      use_dispatcher=[False, True],
      provide_global_shape=[False, True],
  )
  async def test_array_metadata_store_takes_precedence_over_restore_args(
      self, use_dispatcher: bool, provide_global_shape: bool
  ):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    rbg_key = jax.device_put(jax.random.key(0, impl='rbg'), replicated)
    infos = self._infos(['key'])
    metadata_store = array_metadata_store_lib.Store()

    save_handler = jax_array_handlers.ArrayHandler(
        array_metadata_store=metadata_store
    )
    for save_future in await save_handler.serialize([rbg_key], infos):
      save_future.result()

    dispatcher = _OutputRecordingLocalDispatcher() if use_dispatcher else None
    restore_handler = jax_array_handlers.ArrayHandler(
        array_metadata_store=metadata_store,
        dispatcher=dispatcher,
    )
    # Caller requests a different key impl: `threefry2x32` (different physical
    # shape) when `global_shape=None`, or `unsafe_rbg` (same `uint32[4]`
    # physical shape) when `global_shape` is explicit. In both cases the
    # persisted `array_metadata_store` (`rbg`) must remain authoritative.
    other_impl = 'unsafe_rbg' if provide_global_shape else 'threefry2x32'
    restore_args = [
        ArrayRestoreArgs(
            sharding=replicated,
            global_shape=rbg_key.shape if provide_global_shape else None,
            dtype=jax.random.key(0, impl=other_impl).dtype,
        )
    ]
    restored = await restore_handler.deserialize(infos, restore_args)
    self._assert_restored_matches([rbg_key], restored)
    if dispatcher is not None:
      self._assert_worker_outputs_match_specs(
          dispatcher, expected_batches=1, expected_logical=[rbg_key]
      )

  @parameterized.parameters(False, True)
  async def test_single_replica_restores_prng_keys_without_array_metadata(
      self, use_dispatcher: bool
  ):
    if jax.device_count() < 8:
      self.skipTest('Requires at least 8 devices.')
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()[:8]).reshape(2, 4), ('replica', 'data')
    )
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    data_sharded = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(None, 'data')
    )
    arrays = [
        jax.device_put(jax.random.key(0, impl='rbg'), replicated),
        jax.device_put(
            jax.random.split(jax.random.key(1, impl='threefry2x32'), (2, 8)),
            data_sharded,
        ),
        jax.device_put(
            np.arange(32, dtype=np.float32).reshape(4, 8), data_sharded
        ),
    ]
    infos = self._infos(['scalar_rbg', 'sharded_fry', 'regular'])

    save_handler = jax_array_handlers.ArrayHandler(array_metadata_store=None)
    for save_future in await save_handler.serialize(arrays, infos):
      save_future.result()

    dispatcher = _OutputRecordingLocalDispatcher() if use_dispatcher else None
    restore_handler = jax_array_handlers.SingleReplicaArrayHandler(
        replica_axis_index=0,
        primary_replica_id=0,
        array_metadata_store=None,
        dispatcher=dispatcher,
    )
    restore_args = [
        jax_array_handlers.SingleReplicaArrayRestoreArgs(
            sharding=arr.sharding,
            global_shape=arr.shape,
            dtype=arr.dtype,
        )
        for arr in arrays
    ]
    restored = await restore_handler.deserialize(infos, restore_args)

    self._assert_restored_matches(arrays, restored)
    if dispatcher is not None:
      self._assert_worker_outputs_match_specs(dispatcher, expected_batches=1)

  def test_wrap_key_data_with_dtype_legacy_jax_fallback(self):
    key = jax.random.key(42, impl='rbg')
    key_dtype: Any = key.dtype
    raw_data = jax.random.key_data(key)
    with (
        mock.patch.object(jax, '__version_info__', (0, 6, 0)),
        mock.patch.object(
            jax.random, 'wrap_key_data', wraps=jax.random.wrap_key_data
        ) as mock_wrap,
    ):
      wrapped = jax_array_handlers._wrap_key_data_with_dtype(
          raw_data, key_dtype
      )
    mock_wrap.assert_called_once_with(raw_data, impl=key_dtype._impl)
    self.assertEqual(wrapped.dtype, key.dtype)
    test_utils.assert_tree_equal(self, key, wrapped)


class DispatcherArrayMetadataPrefetchTest(
    parameterized.TestCase, unittest.IsolatedAsyncioTestCase
):

  def setUp(self):
    super().setUp()
    test_utils.set_tensorstore_driver_for_test()
    self.directory = epath.Path(self.create_tempdir().full_path)

  def _replicate_array_metadata(self, process_indices: Sequence[int]) -> None:
    metadata_dir = self.directory / 'array_metadatas'
    payload = (metadata_dir / 'process_0').read_text()
    for idx in process_indices:
      if idx != 0:
        (metadata_dir / f'process_{idx}').write_text(payload)
    if 0 not in process_indices:
      (metadata_dir / 'process_0').unlink()

  @parameterized.parameters(False, True)
  async def test_dispatcher_restore_prefetches_primary_host_metadata_once(
      self, provide_global_shape: bool
  ):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    sharded = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x'))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    compressed = jax.device_put(
        np.arange(_ARRAY_SIZE, dtype=np.float32), sharded
    )
    uncompressed = jax.device_put(
        np.arange(_ARRAY_SIZE, dtype=np.float32) + 100.0, sharded
    )
    rbg_key = jax.device_put(jax.random.key(7, impl='rbg'), replicated)
    arrays = [compressed, uncompressed, rbg_key]
    infos = [
        _param_info(
            'compressed',
            self.directory,
            compression_spec=types.ZstdCompression(level=3),
        ),
        _param_info(
            'uncompressed',
            self.directory,
            compression_spec=types.NoCompression(),
        ),
        _param_info('rng', self.directory),
    ]
    store = array_metadata_store_lib.Store()
    save_handler = jax_array_handlers.ArrayHandler(array_metadata_store=store)
    for save_future in await save_handler.serialize(arrays, infos):
      save_future.result()
    self._replicate_array_metadata(range(8))

    dispatcher = _OutputRecordingLocalDispatcher()
    restore_handler = jax_array_handlers.ArrayHandler(
        array_metadata_store=store,
        dispatcher=dispatcher,
        dispatcher_restore_concurrent_bytes=1,
    )
    other_impl = 'unsafe_rbg' if provide_global_shape else 'threefry2x32'
    restore_args = [
        ArrayRestoreArgs(
            sharding=sharded,
            global_shape=compressed.shape if provide_global_shape else None,
            dtype=compressed.dtype,
        ),
        ArrayRestoreArgs(
            sharding=sharded,
            global_shape=uncompressed.shape if provide_global_shape else None,
            dtype=uncompressed.dtype,
        ),
        ArrayRestoreArgs(
            sharding=replicated,
            global_shape=rbg_key.shape if provide_global_shape else None,
            dtype=jax.random.key(0, impl=other_impl).dtype,
        ),
    ]

    compression_tags: list[tuple[str | None, str | None]] = []

    def _capture_scalar(name: str, value: Any, *_args: Any, **kwargs: Any):
      del value
      if name == '/jax/orbax/read/worker/io/raw/gbytes':
        compression_tags.append((
            kwargs.get('compression_algorithm'),
            kwargs.get('compression_level'),
        ))

    with (
        mock.patch.object(store, 'read', wraps=store.read) as spy_read,
        mock.patch.object(
            array_metadata_store_lib.async_path,
            'read_text',
            wraps=array_metadata_store_lib.async_path.read_text,
        ) as spy_read_text,
        mock.patch.object(
            array_metadata_store_lib.async_path,
            'glob',
            wraps=array_metadata_store_lib.async_path.glob,
        ) as spy_glob,
        mock.patch.object(
            jax.monitoring, 'record_scalar', side_effect=_capture_scalar
        ),
    ):
      restored = await restore_handler.deserialize(infos, restore_args)

    test_utils.assert_tree_equal(self, arrays, list(restored))
    self.assertEqual(restored[2].dtype, rbg_key.dtype)
    spy_read.assert_awaited_once_with(
        checkpoint_dir=self.directory,
        process_index=0,
    )
    self.assertEqual(
        [
            c.args[0]
            for c in spy_read_text.call_args_list
            if c.args[0].parent == self.directory / 'array_metadatas'
        ],
        [self.directory / 'array_metadatas' / 'process_0'],
    )
    spy_glob.assert_not_awaited()
    calls = dispatcher.calls_to('_sync_deserialize_arrays')
    self.assertLen(calls, 3)
    for call, info in zip(calls, infos, strict=True):
      self.assertIsNone(call.func_kwargs['array_metadata_store'])
      self.assertEqual(
          [m.param_name for m in call.func_kwargs['array_metadatas']],
          [info.name],
      )
    self.assertEqual(calls[2].result_specs[0].dtype, rbg_key.dtype)
    self.assertEqual(calls[2].result_specs[0].shape, rbg_key.shape)
    self.assertEqual(compression_tags[:2], [('zstd', '3'), ('none', 'None')])

  @parameterized.parameters(2, None)
  async def test_dispatcher_restore_uses_configured_primary_host(
      self, primary_host: int | None
  ):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    rbg_key = jax.device_put(jax.random.key(11, impl='rbg'), replicated)
    infos = [_param_info('rng', self.directory)]
    save_handler = jax_array_handlers.ArrayHandler(
        array_metadata_store=array_metadata_store_lib.Store()
    )
    for save_future in await save_handler.serialize([rbg_key], infos):
      save_future.result()
    self._replicate_array_metadata([1, 2, 5])

    store = array_metadata_store_lib.Store(primary_host=primary_host)
    dispatcher = _OutputRecordingLocalDispatcher()
    restore_handler = jax_array_handlers.ArrayHandler(
        array_metadata_store=store,
        dispatcher=dispatcher,
        primary_host=primary_host,
    )
    restore_args = [
        ArrayRestoreArgs(
            sharding=replicated,
            global_shape=rbg_key.shape,
            dtype=jax.random.key(0, impl='unsafe_rbg').dtype,
        )
    ]
    with (
        mock.patch.object(store, 'read', wraps=store.read) as spy_read,
        mock.patch.object(
            array_metadata_store_lib.async_path,
            'read_text',
            wraps=array_metadata_store_lib.async_path.read_text,
        ) as spy_read_text,
        mock.patch.object(
            array_metadata_store_lib.async_path,
            'glob',
            wraps=array_metadata_store_lib.async_path.glob,
        ) as spy_glob,
    ):
      [restored] = await restore_handler.deserialize(infos, restore_args)

    test_utils.assert_tree_equal(self, rbg_key, restored)
    self.assertEqual(restored.dtype, rbg_key.dtype)
    spy_read.assert_awaited_once_with(
        checkpoint_dir=self.directory,
        process_index=primary_host,
    )
    read_metadata_paths = [
        c.args[0]
        for c in spy_read_text.call_args_list
        if c.args[0].parent == self.directory / 'array_metadatas'
    ]
    if primary_host is not None:
      self.assertEqual(
          read_metadata_paths,
          [self.directory / 'array_metadatas' / f'process_{primary_host}'],
      )
      spy_glob.assert_not_awaited()
    else:
      self.assertCountEqual(
          read_metadata_paths,
          [
              self.directory / 'array_metadatas' / f'process_{idx}'
              for idx in (1, 2, 5)
          ],
      )
      spy_glob.assert_awaited_once()
    [call] = dispatcher.calls_to('_sync_deserialize_arrays')
    self.assertIsNone(call.func_kwargs['array_metadata_store'])
    self.assertEqual(
        [m.param_name for m in call.func_kwargs['array_metadatas']],
        ['rng'],
    )

  @parameterized.parameters(False, True)
  async def test_dispatcher_restore_when_primary_host_metadata_missing(
      self, provide_global_shape: bool
  ):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    sharded = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x'))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    arr = jax.device_put(np.arange(_ARRAY_SIZE, dtype=np.float32), sharded)
    rbg_key = jax.device_put(jax.random.key(23, impl='rbg'), replicated)
    infos = [
        _param_info(
            'arr',
            self.directory,
            compression_spec=types.ZstdCompression(level=3),
        ),
        _param_info('rng', self.directory),
    ]
    store = array_metadata_store_lib.Store(primary_host=0)
    save_handler = jax_array_handlers.ArrayHandler(array_metadata_store=store)
    for save_future in await save_handler.serialize([arr, rbg_key], infos):
      save_future.result()
    self._replicate_array_metadata([2, 5])

    dispatcher = _OutputRecordingLocalDispatcher()
    restore_handler = jax_array_handlers.ArrayHandler(
        array_metadata_store=store,
        dispatcher=dispatcher,
        primary_host=0,
    )
    restore_args = [
        ArrayRestoreArgs(
            sharding=sharded,
            global_shape=arr.shape if provide_global_shape else None,
            dtype=arr.dtype if provide_global_shape else None,
        ),
        ArrayRestoreArgs(
            sharding=replicated,
            global_shape=rbg_key.shape if provide_global_shape else None,
            dtype=(
                jax.random.key(0, impl='unsafe_rbg').dtype
                if provide_global_shape
                else None
            ),
        ),
    ]
    compression_tags: list[tuple[str | None, str | None]] = []

    def _capture_scalar(name: str, value: Any, *_args: Any, **kwargs: Any):
      del value
      if name == '/jax/orbax/read/worker/io/raw/gbytes':
        compression_tags.append((
            kwargs.get('compression_algorithm'),
            kwargs.get('compression_level'),
        ))

    with (
        mock.patch.object(store, 'read', wraps=store.read) as spy_read,
        mock.patch.object(
            array_metadata_store_lib.async_path,
            'glob',
            wraps=array_metadata_store_lib.async_path.glob,
        ) as spy_glob,
        mock.patch.object(
            jax.monitoring, 'record_scalar', side_effect=_capture_scalar
        ),
    ):
      restored = await restore_handler.deserialize(infos, restore_args)

    test_utils.assert_tree_equal(self, [arr, rbg_key], list(restored))
    self.assertEqual(restored[1].dtype, rbg_key.dtype)
    self.assertEqual(
        spy_read.await_args_list,
        [
            mock.call(checkpoint_dir=self.directory, process_index=0),
            mock.call(checkpoint_dir=self.directory),
        ],
    )
    spy_glob.assert_awaited_once()
    [call] = dispatcher.calls_to('_sync_deserialize_arrays')
    self.assertIsNone(call.func_kwargs['array_metadata_store'])
    self.assertEqual(
        [m.param_name for m in call.func_kwargs['array_metadatas']],
        ['arr', 'rng'],
    )
    self.assertEqual(call.result_specs[1].dtype, rbg_key.dtype)
    self.assertEqual(call.result_specs[1].shape, rbg_key.shape)
    # One compressed (`arr`) and one uncompressed (`rng`) array in the batch;
    # without prefetched metadata this would default to `('none', 'None')`.
    self.assertEqual(compression_tags[0], ('mixed', 'mixed'))


class _CustomByteLimiter(limits.ByteLimiter):
  """Custom ByteLimiter without a max_bytes attribute."""

  async def wait_for_bytes(self, requested_bytes: int):
    del requested_bytes

  async def release_bytes(self, requested_bytes: int):
    del requested_bytes


class OcdbtTransactionByteLimiterTest(
    parameterized.TestCase, unittest.IsolatedAsyncioTestCase
):

  def setUp(self):
    super().setUp()
    test_utils.set_tensorstore_driver_for_test()
    self.directory = epath.Path(self.create_tempdir().full_path)

  def _ocdbt_infos(
      self,
      names: Sequence[str],
      *,
      byte_limiter: limits.ByteLimiter | None,
      ts_context: ts.Context,
  ) -> list[types.ParamInfo]:
    return [
        _param_info(
            name,
            self.directory,
            byte_limiter=byte_limiter,
            ts_context=ts_context,
        ).replace(is_ocdbt_checkpoint=True)
        for name in names
    ]

  async def _manifest_version_count(
      self, subdir: str, ts_context: ts.Context
  ) -> int:
    base_tspec = ts_utils.build_kvstore_tspec(
        (self.directory / subdir).as_posix(), use_ocdbt=False
    )
    base_kv = await ts_utils.open_kv_store(base_tspec, ts_context)
    manifest = await ts.ocdbt.dump(base_kv, context=ts_context)
    return len(manifest.get('versions') or ())

  @parameterized.named_parameters(
      dict(
          testcase_name='fits_in_single_txn',
          max_bytes=_ARRAY_BYTES * 3 + 1,
          expected_txn_groups=[[0, 1, 2]],
      ),
      dict(
          testcase_name='two_arrays_then_one',
          max_bytes=_ARRAY_BYTES * 2 + 1,
          expected_txn_groups=[[0, 1], [2]],
      ),
      dict(
          testcase_name='exact_boundary_splits_strict_lt',
          max_bytes=_ARRAY_BYTES * 2,
          expected_txn_groups=[[0], [1], [2]],
      ),
  )
  async def test_bounded_transactions_partition_and_manifest_generations(
      self, max_bytes: int, expected_txn_groups: list[list[int]]
  ):
    arrays = _sharded_arrays(3)
    ts_context = ts_utils.get_ts_context(use_ocdbt=True)
    limiter = limits.LimitInFlightBytes(max_bytes)
    infos = self._ocdbt_infos(
        ['p0', 'p1', 'p2'], byte_limiter=limiter, ts_context=ts_context
    )
    seen_txns: list[ts.Transaction | None] = []
    orig_serialize = serialization.async_serialize_from_host

    async def _spy_serialize(*args, **kwargs):
      seen_txns.append(kwargs.get('transaction'))
      return await orig_serialize(*args, **kwargs)

    handler = jax_array_handlers.ArrayHandler()
    with mock.patch.object(
        serialization,
        'async_serialize_from_host',
        autospec=True,
        side_effect=_spy_serialize,
    ):
      futures = await handler.serialize(arrays, infos)
      for f in futures:
        f.result()

    self.assertLen(seen_txns, 3)
    self.assertTrue(all(t is not None for t in seen_txns))
    txn_ids: dict[int, list[int]] = {}
    for idx, txn in enumerate(seen_txns):
      txn_ids.setdefault(id(txn), []).append(idx)
    self.assertEqual(list(txn_ids.values()), expected_txn_groups)
    expected_txn_count = len(expected_txn_groups)
    self.assertEqual(
        await self._manifest_version_count('ocdbt.process_0', ts_context),
        expected_txn_count,
    )

    await ocdbt_utils.merge_ocdbt_per_process_files(
        self.directory, ts_context=ts_context, use_zarr3=False
    )
    restore_infos = self._ocdbt_infos(
        ['p0', 'p1', 'p2'], byte_limiter=None, ts_context=ts_context
    )
    restored = await handler.deserialize(restore_infos, _restore_args(arrays))
    test_utils.assert_tree_equal(self, arrays, list(restored))

  async def test_single_array_larger_than_max_bytes_with_smaller_shards(self):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x'))
    small_a = jax.device_put(np.arange(_ARRAY_SIZE, dtype=np.float32), sharding)
    # 8 shards of 256 B each = 2048 B total, while max_bytes is 1500 B.
    large = jax.device_put(
        np.arange(_ARRAY_SIZE * 2, dtype=np.float32), sharding
    )
    small_b = jax.device_put(
        np.arange(_ARRAY_SIZE, dtype=np.float32) + 1.0, sharding
    )
    arrays = [small_a, large, small_b]
    ts_context = ts_utils.get_ts_context(use_ocdbt=True)
    limiter = limits.LimitInFlightBytes(_ARRAY_BYTES + 500)
    infos = self._ocdbt_infos(
        ['small_a', 'large', 'small_b'],
        byte_limiter=limiter,
        ts_context=ts_context,
    )
    seen_txns: list[ts.Transaction | None] = []
    orig_serialize = serialization.async_serialize_from_host

    async def _spy_serialize(*args, **kwargs):
      seen_txns.append(kwargs.get('transaction'))
      return await orig_serialize(*args, **kwargs)

    handler = jax_array_handlers.ArrayHandler()
    with mock.patch.object(
        serialization,
        'async_serialize_from_host',
        autospec=True,
        side_effect=_spy_serialize,
    ):
      futures = await handler.serialize(arrays, infos)
      for f in futures:
        f.result()

    self.assertLen(seen_txns, 3)
    self.assertIsNotNone(seen_txns[0])
    self.assertIsNone(seen_txns[1])
    self.assertIsNotNone(seen_txns[2])
    self.assertIsNot(seen_txns[0], seen_txns[2])

    await ocdbt_utils.merge_ocdbt_per_process_files(
        self.directory, ts_context=ts_context, use_zarr3=False
    )
    restore_infos = self._ocdbt_infos(
        ['small_a', 'large', 'small_b'],
        byte_limiter=None,
        ts_context=ts_context,
    )
    restored = await handler.deserialize(restore_infos, _restore_args(arrays))
    test_utils.assert_tree_equal(self, arrays, list(restored))

  async def test_single_fragment_exceeding_max_bytes_raises_without_txn(self):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    # Single replicated shard is _ARRAY_BYTES (1024 B), exceeding max_bytes.
    arr = jax.device_put(np.arange(_ARRAY_SIZE, dtype=np.float32), replicated)
    ts_context = ts_utils.get_ts_context(use_ocdbt=True)
    limiter = limits.LimitInFlightBytes(_ARRAY_BYTES // 2)
    infos = self._ocdbt_infos(
        ['oversized_fragment'], byte_limiter=limiter, ts_context=ts_context
    )
    created_txns: list[ts.Transaction] = []
    orig_txn_cls = ts.Transaction

    def _recording_txn(*args, **kwargs):
      txn = orig_txn_cls(*args, **kwargs)
      if kwargs.get('atomic'):
        created_txns.append(txn)
      return txn

    handler = jax_array_handlers.ArrayHandler(use_replica_parallel=False)
    with mock.patch.object(
        jax_array_handlers.ts, 'Transaction', side_effect=_recording_txn
    ):
      with self.assertRaisesRegex(ValueError, 'Requested more bytes'):
        futures = await handler.serialize([arr], infos)
        for f in futures:
          f.result()

    self.assertEmpty(created_txns)

  async def test_write_error_aborts_open_transaction(self):
    arrays = _sharded_arrays(2)
    ts_context = ts_utils.get_ts_context(use_ocdbt=True)
    limiter = limits.LimitInFlightBytes(_ARRAY_BYTES * 3)
    infos = self._ocdbt_infos(
        ['p0', 'p1'], byte_limiter=limiter, ts_context=ts_context
    )
    created_txns: list[ts.Transaction] = []
    orig_txn_cls = ts.Transaction

    def _recording_txn(*args, **kwargs):
      txn = orig_txn_cls(*args, **kwargs)
      if kwargs.get('atomic'):
        created_txns.append(txn)
      return txn

    async def _failing_serialize(*args, **kwargs):
      del args, kwargs
      raise RuntimeError('simulated write failure')

    handler = jax_array_handlers.ArrayHandler()
    with (
        mock.patch.object(
            jax_array_handlers.ts, 'Transaction', side_effect=_recording_txn
        ),
        mock.patch.object(
            serialization,
            'async_serialize_from_host',
            autospec=True,
            side_effect=_failing_serialize,
        ),
    ):
      with self.assertRaisesRegex(RuntimeError, 'simulated write failure'):
        futures = await handler.serialize(arrays, infos)
        for f in futures:
          f.result()

    self.assertLen(created_txns, 1)
    self.assertTrue(created_txns[0].aborted)

  @parameterized.named_parameters(
      dict(testcase_name='during_write', cancel_phase='write'),
      dict(testcase_name='during_commit', cancel_phase='commit'),
  )
  async def test_cancellation_aborts_open_transaction(self, cancel_phase: str):
    arrays = _sharded_arrays(2)
    ts_context = ts_utils.get_ts_context(use_ocdbt=True)
    limiter = limits.LimitInFlightBytes(_ARRAY_BYTES * 3)
    infos = self._ocdbt_infos(
        ['p0', 'p1'], byte_limiter=limiter, ts_context=ts_context
    )
    rslices = [
        jax_array_handlers.replica_slices.transfer_arrays_to_host(
            [a], [0], use_replica_parallel=False
        )[0]
        for a in arrays
    ]
    entered = asyncio.Event()
    aborted = False

    class _FakeTxn:

      def commit_async(self):
        async def _commit():
          if cancel_phase == 'commit':
            entered.set()
            await asyncio.Future()

        return asyncio.create_task(_commit())

      def abort(self):
        nonlocal aborted
        aborted = True

    async def _fake_serialize(*args, **kwargs):
      del args, kwargs
      if cancel_phase == 'write':
        entered.set()
        await asyncio.Future()

    with (
        mock.patch.object(
            jax_array_handlers.ts, 'Transaction', return_value=_FakeTxn()
        ),
        mock.patch.object(
            serialization,
            'async_serialize_from_host',
            autospec=True,
            side_effect=_fake_serialize,
        ),
    ):
      task = asyncio.create_task(
          jax_array_handlers._async_serialize_replica_slices(
              rslices,
              infos,
              [types.SaveArgs(), types.SaveArgs()],
              primary_host=0,
              metadata_key=None,
              array_metadata_store=None,
              enable_replica_parallel_separate_folder=False,
              use_replica_parallel=False,
              ext_metadata={},
          )
      )
      await entered.wait()
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task

    self.assertTrue(aborted)

  async def test_custom_byte_limiter_stays_non_transactional(self):
    arrays = _sharded_arrays(2)
    ts_context = ts_utils.get_ts_context(use_ocdbt=True)
    infos = [
        _param_info(
            'p0',
            self.directory,
            byte_limiter=limits.UnlimitedInFlightBytes(),
            ts_context=ts_context,
        ).replace(is_ocdbt_checkpoint=True),
        _param_info(
            'p1',
            self.directory,
            byte_limiter=_CustomByteLimiter(),
            ts_context=ts_context,
        ).replace(is_ocdbt_checkpoint=True),
    ]
    seen_txns: list[ts.Transaction | None] = []
    orig_serialize = serialization.async_serialize_from_host

    async def _spy_serialize(*args, **kwargs):
      seen_txns.append(kwargs.get('transaction'))
      return await orig_serialize(*args, **kwargs)

    handler = jax_array_handlers.ArrayHandler()
    with mock.patch.object(
        serialization,
        'async_serialize_from_host',
        autospec=True,
        side_effect=_spy_serialize,
    ):
      futures = await handler.serialize(arrays, infos)
      for f in futures:
        f.result()

    self.assertEqual(seen_txns, [None, None])

  async def test_heterogeneous_limiters_use_strictest_max_bytes(self):
    arrays = _sharded_arrays(2)
    ts_context = ts_utils.get_ts_context(use_ocdbt=True)
    infos = [
        _param_info(
            'p0',
            self.directory,
            byte_limiter=limits.UnlimitedInFlightBytes(),
            ts_context=ts_context,
        ).replace(is_ocdbt_checkpoint=True),
        _param_info(
            'p1',
            self.directory,
            byte_limiter=limits.LimitInFlightBytes(_ARRAY_BYTES * 2),
            ts_context=ts_context,
        ).replace(is_ocdbt_checkpoint=True),
    ]
    seen_txns: list[ts.Transaction | None] = []
    orig_serialize = serialization.async_serialize_from_host

    async def _spy_serialize(*args, **kwargs):
      seen_txns.append(kwargs.get('transaction'))
      return await orig_serialize(*args, **kwargs)

    handler = jax_array_handlers.ArrayHandler()
    with mock.patch.object(
        serialization,
        'async_serialize_from_host',
        autospec=True,
        side_effect=_spy_serialize,
    ):
      futures = await handler.serialize(arrays, infos)
      for f in futures:
        f.result()

    self.assertLen(seen_txns, 2)
    self.assertIsNotNone(seen_txns[0])
    self.assertIsNotNone(seen_txns[1])
    self.assertIsNot(seen_txns[0], seen_txns[1])

  async def test_replica_separate_folder_with_byte_limiter(self):
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape((2, 4)), ('x', 'y')
    )
    replicated = jax.device_put(
        np.arange(_ARRAY_SIZE, dtype=np.float32).reshape((16, 16)),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )
    sharded = jax.device_put(
        np.arange(_ARRAY_SIZE, dtype=np.float32).reshape((16, 16)) + 10.0,
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x', 'y')),
    )
    arrays = [replicated, sharded]
    ts_context = ts_utils.get_ts_context(use_ocdbt=True)
    limiter = limits.LimitInFlightBytes(_ARRAY_BYTES * 10)
    infos = self._ocdbt_infos(
        ['replicated', 'sharded'], byte_limiter=limiter, ts_context=ts_context
    )
    handler = jax_array_handlers.ArrayHandler(
        use_replica_parallel=True,
        min_slice_bytes_for_replica_parallel=None,
        enable_replica_parallel_separate_folder=True,
    )

    futures = await handler.serialize(arrays, infos)
    for f in futures:
      f.result()

    self.assertEqual(
        await self._manifest_version_count('ocdbt.process_0', ts_context), 1
    )
    self.assertEqual(
        await self._manifest_version_count(
            'ocdbt.process_replica_0', ts_context
        ),
        1,
    )
    await ocdbt_utils.merge_ocdbt_per_process_files(
        self.directory, ts_context=ts_context, use_zarr3=False
    )
    restore_infos = self._ocdbt_infos(
        ['replicated', 'sharded'], byte_limiter=None, ts_context=ts_context
    )
    restored = await handler.deserialize(restore_infos, _restore_args(arrays))
    test_utils.assert_tree_equal(self, arrays, list(restored))

  async def test_memory_bound_respected_across_sequential_transactions(self):
    arrays = _sharded_arrays(4)
    ts_context = ts_utils.get_ts_context(use_ocdbt=True)
    max_bytes = _ARRAY_BYTES * 2 + 1
    limiter = limits.LimitInFlightBytes(max_bytes)
    infos = self._ocdbt_infos(
        [f'p{i}' for i in range(4)], byte_limiter=limiter, ts_context=ts_context
    )
    bytes_by_txn: dict[int, int] = {}
    next_txn_id = 0
    active_txns = 0
    max_concurrent_txns = 0
    orig_serialize = serialization.async_serialize_from_host
    orig_txn_cls = ts.Transaction

    class _TrackingTxn:

      def __init__(self, inner: ts.Transaction, txn_id: int):
        self._inner = inner
        self.txn_id = txn_id

      def commit_async(self):
        nonlocal active_txns
        future = self._inner.commit_async()

        async def _await_commit():
          nonlocal active_txns
          try:
            await future
          finally:
            active_txns -= 1

        return asyncio.create_task(_await_commit())

      def abort(self):
        nonlocal active_txns
        active_txns -= 1
        self._inner.abort()

    def _make_txn(*args, **kwargs):
      nonlocal active_txns, max_concurrent_txns, next_txn_id
      txn = orig_txn_cls(*args, **kwargs)
      if not kwargs.get('atomic'):
        return txn
      txn_id = next_txn_id
      next_txn_id += 1
      active_txns += 1
      max_concurrent_txns = max(max_concurrent_txns, active_txns)
      return _TrackingTxn(txn, txn_id)

    async def _spy_serialize(value, *args, **kwargs):
      txn = kwargs['transaction']
      bytes_by_txn[txn.txn_id] = bytes_by_txn.get(txn.txn_id, 0) + value.nbytes
      kwargs['transaction'] = txn._inner  # pylint: disable=protected-access
      return await orig_serialize(value, *args, **kwargs)

    handler = jax_array_handlers.ArrayHandler()
    with (
        mock.patch.object(
            jax_array_handlers.ts, 'Transaction', side_effect=_make_txn
        ),
        mock.patch.object(
            serialization,
            'async_serialize_from_host',
            autospec=True,
            side_effect=_spy_serialize,
        ),
    ):
      futures = await handler.serialize(arrays, infos)
      for f in futures:
        f.result()

    self.assertEqual(max_concurrent_txns, 1)
    self.assertLen(bytes_by_txn, 2)
    for txn_bytes in bytes_by_txn.values():
      self.assertLess(txn_bytes, max_bytes)


if __name__ == '__main__':
  absltest.main()
