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
import collections
import contextlib
import dataclasses
import os
import threading
import tracemalloc
from typing import Any, Optional, Sequence
import unittest
import warnings

from absl import flags
from absl.testing import parameterized
from etils import epath
import jax
from jax.experimental import layout
from jax.experimental import mesh_utils
import jax.numpy as jnp
import numpy as np
from orbax.checkpoint.v0 import test_utils
from orbax.checkpoint.v0._src.arrays import sharding as arrays_sharding_lib
from orbax.checkpoint.v0._src.metadata import array_metadata_store as array_metadata_store_lib
from orbax.checkpoint.v0._src.multihost import dispatchers
from orbax.checkpoint.v0._src.multihost import multihost
from orbax.checkpoint.v0._src.multihost import multislice
from orbax.checkpoint.v0._src.path import async_path
from orbax.checkpoint.v0._src.path import atomicity
from orbax.checkpoint.v0._src.serialization import jax_array_handlers
from orbax.checkpoint.v0._src.serialization import limits
from orbax.checkpoint.v0._src.serialization import ocdbt_utils
from orbax.checkpoint.v0._src.serialization import replica_slices
from orbax.checkpoint.v0._src.serialization import serialization
from orbax.checkpoint._src.serialization import tensorstore_utils as ts_utils
from orbax.checkpoint.v0._src.serialization import type_handler_registry
from orbax.checkpoint.v0._src.serialization import type_handlers
from orbax.checkpoint._src.serialization import types
from orbax.checkpoint.v0._src.serialization import worker_memory_utils
from orbax.checkpoint.v0._src.sharding_utils import make_single_device_sharding
from orbax.checkpoint.v0._src.testing import multiprocess_test
from orbax.checkpoint.v0._src.tree import utils as tree_utils

import tensorstore as ts

mock = unittest.mock
PyTree = Any
ParamInfo = type_handlers.ParamInfo
SaveArgs = type_handlers.SaveArgs
SingleReplicaArrayRestoreArgs = type_handlers.SingleReplicaArrayRestoreArgs
ArrayRestoreArgs = type_handlers.ArrayRestoreArgs
if jax.__version_info__ >= (0, 6, 2):
  Format = layout.Format
else:
  Format = layout.Layout
if jax.__version_info__ >= (0, 6, 3):
  DLL = layout.Layout
else:
  DLL = layout.DeviceLocalLayout  # type: ignore
PLACEHOLDER = type_handlers.PLACEHOLDER


FLAGS = flags.FLAGS

jax.config.update('jax_enable_x64', True)


@contextlib.contextmanager
def _x64_disabled(explicit_x64_dtypes: str):
  """Disables x64 under the given `jax_explicit_x64_dtypes` mode."""
  previous_mode = jax.config.jax_explicit_x64_dtypes
  jax.config.update('jax_explicit_x64_dtypes', explicit_x64_dtypes)
  try:
    with jax.enable_x64(False):
      yield
  finally:
    jax.config.update('jax_explicit_x64_dtypes', previous_mode)


async def _create_param_save_dir(param_info: ParamInfo):
  path = param_info.parent_dir / param_info.name
  if path is None or param_info.is_ocdbt_checkpoint:
    return
  if jax.process_index() == 0:
    await async_path.mkdir(path, parents=True)


async def _create_param_save_dirs(param_infos):
  await asyncio.gather(
      *jax.tree.flatten(
          jax.tree.map(
              _create_param_save_dir,
              param_infos,
          )
      )[0]
  )
  test_utils.sync_global_processes(
      'SingleReplicaArrayHandlerTest:create_param_save_dirs'
  )


def get_param_info(
    name: str,
    path: epath.Path,
    is_ocdbt: Optional[bool] = False,
    ts_context: Optional[ts.Context] = None,
    raise_array_data_missing_error: bool = True,
):
  return type_handlers.ParamInfo(
      name=name,
      parent_dir=path,
      is_ocdbt_checkpoint=is_ocdbt,
      ts_context=ts_context,
      raise_array_data_missing_error=raise_array_data_missing_error,
  )


def get_replica_pids(rep_id: int, mesh: jax.sharding.Mesh):
  """Return host and device IDs from specified replica from the mesh."""
  replica_devices = np.take(mesh.devices, rep_id, axis=0).flatten()
  pids = set([d.process_index for d in replica_devices])
  ids = set([d.id for d in replica_devices])
  return ids, pids


class _DeprioritizedCallback(types.DefaultSerializationStatusCallback):
  """Saves every array in memory-limited batches."""

  def key_priority(self, keypath) -> types.TransferPriority:
    del keypath  # Unused.
    return types.TransferPriority.ASYNCHRONOUS_DEPRIORITIZED


class SerializationTest(
    unittest.IsolatedAsyncioTestCase,
    multiprocess_test.MultiProcessTest,
    parameterized.TestCase,
):
  """Captures aspects of serialization relevant to type_handlers."""

  def setUp(self):
    super().setUp()
    self.directory = epath.Path(
        self.multiprocess_create_tempdir(name='serialization_test')
    )
    assert jax.device_count() == 8
    assert jax.process_count() == 2

    test_utils.set_tensorstore_driver_for_test()

    test_utils.sync_global_processes('SerializationTest:setup_complete')

  def tearDown(self):
    test_utils.sync_global_processes('SerializationTest:tests_complete')
    super().tearDown()

  @parameterized.parameters(
      (0,),
      (1,),
  )
  async def test_array_serialization(self, primary_host):
    handler = type_handlers.ArrayHandler(primary_host=primary_host)
    sharding = jax.sharding.NamedSharding(
        mesh=jax.sharding.Mesh(
            devices=np.asarray(jax.devices()).reshape(2, 4),
            axis_names=('x', 'y'),
        ),
        spec=jax.sharding.PartitionSpec('y'),
    )
    # Array has 4 unique shards (A, B, C, D), each with 2 replicas. Importantly,
    # each host has all shards A, B, C, and D, but host 0 will have all shards
    # with replica_id=0, and host 1 will have all shards with replica_id=1. We
    # must ensure that the array is correctly saved even when the primary
    # host is selected as 1 (with all the non-primary shards).
    arr = jax.device_put(np.arange(32), sharding)
    info = get_param_info('a', self.directory)
    futures = await handler.serialize([arr], [info])
    for f in futures:
      f.result()
    test_utils.sync_global_processes('test_array_serialization:serialized')

    restored = await handler.deserialize(
        [info], [ArrayRestoreArgs(sharding=sharding)]
    )
    test_utils.assert_array_equal(self, arr, restored[0])

  @parameterized.parameters((True,), (False,))
  async def test_array_serialized_with_transaction(self, use_ocdbt: bool):
    handler = type_handlers.ArrayHandler()
    sharding = jax.sharding.NamedSharding(
        mesh=jax.sharding.Mesh(
            devices=np.asarray(jax.devices()).reshape(2, 4),
            axis_names=('x', 'y'),
        ),
        spec=jax.sharding.PartitionSpec('y'),
    )
    arr = jax.device_put(np.arange(32), sharding)
    info = get_param_info('a', self.directory, is_ocdbt=use_ocdbt).replace(
        byte_limiter=limits.get_byte_limiter(None)
    )

    with mock.patch.object(
        serialization,
        'async_serialize_from_host',
        autospec=True,
        spec_set=True,
    ) as mock_async_serialize:
      mock_async_serialize.return_value = [asyncio.Future()]
      futures = await handler.serialize([arr], [info])
      for f in futures:
        f.result()

    mock_async_serialize.assert_called_once()
    called_kwargs = mock_async_serialize.call_args.kwargs
    self.assertIsInstance(
        called_kwargs['byte_limiter'], limits.UnlimitedInFlightBytes
    )
    if use_ocdbt:
      self.assertIsNotNone(called_kwargs['transaction'])
    else:
      self.assertIsNone(called_kwargs['transaction'])

  @parameterized.product(
      enable_replica_parallel_separate_folder=(True, False),
      use_ocdbt=(True, False),
  )
  async def test_array_serialization_replicated_folder(
      self, enable_replica_parallel_separate_folder, use_ocdbt
  ):
    handler = type_handlers.ArrayHandler(
        primary_host=0,
        use_replica_parallel=True,
        enable_replica_parallel_separate_folder=enable_replica_parallel_separate_folder,
    )

    # build shardings
    mesh = jax.sharding.Mesh(
        devices=np.asarray(jax.devices()).reshape(2, 4),
        axis_names=('x', 'y'),
    )
    full_replicated_sharding = jax.sharding.NamedSharding(
        mesh=mesh,
        spec=jax.sharding.PartitionSpec(),  # Fully replicated
    )
    partial_replicated_sharding = jax.sharding.NamedSharding(
        mesh=mesh,
        spec=jax.sharding.PartitionSpec('x'),  # Fully replicated
    )
    sharded_sharding = jax.sharding.NamedSharding(
        mesh=mesh,
        spec=jax.sharding.PartitionSpec('x', 'y'),  # Fully replicated
    )

    # build arrays
    full_replicated_arr = jax.device_put(
        np.arange(32).reshape(4, 8), full_replicated_sharding
    )
    partial_replicated_arr = jax.device_put(
        np.arange(32).reshape(4, 8), partial_replicated_sharding
    )
    sharded_arr = jax.device_put(np.arange(32).reshape(4, 8), sharded_sharding)

    if use_ocdbt:
      ts_context = ts_utils.get_ts_context(use_ocdbt=use_ocdbt)
    else:
      ts_context = None

    # build ParamInfos
    full_replicated_info = get_param_info(
        'full_replicated',
        self.directory,
        is_ocdbt=use_ocdbt,
        ts_context=ts_context,
    )
    partial_replicated_info = get_param_info(
        'partial_replicated',
        self.directory,
        is_ocdbt=use_ocdbt,
        ts_context=ts_context,
    )
    sharded_replicated_info = get_param_info(
        'sharded_replicated',
        self.directory,
        is_ocdbt=use_ocdbt,
        ts_context=ts_context,
    )

    futures = await handler.serialize(
        [full_replicated_arr, partial_replicated_arr, sharded_arr],
        [
            full_replicated_info,
            partial_replicated_info,
            sharded_replicated_info,
        ],
    )

    for f in futures:
      f.result()
    test_utils.sync_global_processes(
        'test_array_serialization_replicated_folder:serialized'
    )

    if use_ocdbt:
      await ocdbt_utils.merge_ocdbt_per_process_files(
          self.directory,
          ts_context=ts_utils.get_ts_context(use_ocdbt=use_ocdbt),
          use_zarr3=False,
      )
      test_utils.sync_global_processes(
          'local_serialization:merge_ocdbt_complete'
      )

    replicated_dirs = list(
        self.directory.glob('*' + ts_utils.REPLICA_SUBDIR_SUFFIX + '*')
    )
    if enable_replica_parallel_separate_folder and use_ocdbt:
      self.assertNotEmpty(replicated_dirs)
    else:
      self.assertEmpty(replicated_dirs)

    restored = await handler.deserialize(
        [
            full_replicated_info,
            partial_replicated_info,
            sharded_replicated_info,
        ],
        [
            ArrayRestoreArgs(sharding=full_replicated_sharding),
            ArrayRestoreArgs(sharding=partial_replicated_sharding),
            ArrayRestoreArgs(sharding=sharded_sharding),
        ],
    )

    test_utils.assert_array_equal(self, full_replicated_arr, restored[0])
    test_utils.assert_array_equal(self, partial_replicated_arr, restored[1])
    test_utils.assert_array_equal(self, sharded_arr, restored[2])

  def _make_arrays_with_one_replica_per_process(self):
    # Replica 0 is on process 0 and replica 1 is on process 1. Within a
    # replica, each array is sharded 4 ways, so a replica holds whole arrays of
    # 512, 384, 256 and 128 bytes.
    sharding = jax.sharding.NamedSharding(
        mesh=jax.sharding.Mesh(
            devices=np.asarray(jax.devices()).reshape(2, 4),
            axis_names=('x', 'y'),
        ),
        spec=jax.sharding.PartitionSpec('y'),
    )
    arrays = [
        jax.device_put(
            np.arange(rows * 8, dtype=np.float32).reshape(rows, 8), sharding
        )
        for rows in (16, 12, 8, 4)
    ]
    return arrays, sharding

  async def _serialize_and_record_bytes_written(self, handler, arrays, infos):
    """Serializes `arrays` and returns the bytes this process wrote for each."""
    bytes_written = {}
    real_serialize = serialization.async_serialize_from_host

    async def record_serialize(rslices_on_host, *args, **kwargs):
      bytes_written[rslices_on_host.global_shape] = rslices_on_host.nbytes
      return await real_serialize(rslices_on_host, *args, **kwargs)

    with mock.patch.object(
        serialization, 'async_serialize_from_host', side_effect=record_serialize
    ):
      futures = await handler.serialize(arrays, infos)
      for f in futures:
        f.result()
    return [bytes_written[arr.shape] for arr in arrays]

  async def _merge_ocdbt_files(self, ts_context):
    if multihost.process_index() == 0:
      await ocdbt_utils.merge_ocdbt_per_process_files(
          self.directory, ts_context=ts_context, use_zarr3=False
      )
    test_utils.sync_global_processes('merge_ocdbt_complete')

  @parameterized.named_parameters(
      dict(
          testcase_name='unbalanced_ocdbt',
          balance_arrays_across_replicas=False,
          use_ocdbt=True,
          # Replica 0 saves every array.
          expected_bytes_by_process=((512, 384, 256, 128), (0, 0, 0, 0)),
      ),
      dict(
          testcase_name='unbalanced_no_ocdbt',
          balance_arrays_across_replicas=False,
          use_ocdbt=False,
          expected_bytes_by_process=((512, 384, 256, 128), (0, 0, 0, 0)),
      ),
      dict(
          testcase_name='balanced_ocdbt',
          balance_arrays_across_replicas=True,
          use_ocdbt=True,
          # Each replica saves different whole arrays, 640 bytes each.
          expected_bytes_by_process=((512, 0, 0, 128), (0, 384, 256, 0)),
      ),
      dict(
          testcase_name='balanced_no_ocdbt',
          balance_arrays_across_replicas=True,
          use_ocdbt=False,
          expected_bytes_by_process=((512, 0, 0, 128), (0, 384, 256, 0)),
      ),
  )
  async def test_serialization_without_replica_parallel(
      self, balance_arrays_across_replicas, use_ocdbt, expected_bytes_by_process
  ):
    handler = type_handlers.ArrayHandler(
        primary_host=0,
        replica_id=0,
        use_replica_parallel=False,
        balance_arrays_across_replicas=balance_arrays_across_replicas,
    )
    arrays, sharding = self._make_arrays_with_one_replica_per_process()
    ts_context = ts_utils.get_ts_context(use_ocdbt=use_ocdbt)
    infos = [
        get_param_info(
            f'array_{i}',
            self.directory,
            is_ocdbt=use_ocdbt,
            ts_context=ts_context,
        )
        for i in range(len(arrays))
    ]
    await _create_param_save_dirs(infos)

    bytes_written = await self._serialize_and_record_bytes_written(
        handler, arrays, infos
    )
    test_utils.sync_global_processes(
        'test_serialization_without_replica_parallel:serialized'
    )
    if use_ocdbt:
      await self._merge_ocdbt_files(ts_context)
    restored = await handler.deserialize(
        infos, [ArrayRestoreArgs(sharding=sharding)] * len(arrays)
    )
    metadatas = await handler.metadata(infos)

    self.assertSequenceEqual(
        bytes_written, expected_bytes_by_process[multihost.process_index()]
    )
    test_utils.assert_tree_equal(self, arrays, restored)
    # Arrays are saved as whole shards either way, so the stored layout is the
    # same with and without balancing.
    self.assertSequenceEqual(
        [m.storage.chunk_shape for m in metadatas],
        [(4, 8), (3, 8), (2, 8), (1, 8)],
    )

  async def test_default_handler_balances_small_replicated_arrays(self):
    handler = type_handlers.ArrayHandler()
    arrays, sharding = self._make_arrays_with_one_replica_per_process()
    ts_context = ts_utils.get_ts_context(use_ocdbt=True)
    infos = [
        get_param_info(
            f'array_{i}',
            self.directory,
            is_ocdbt=True,
            ts_context=ts_context,
        )
        for i in range(len(arrays))
    ]
    await _create_param_save_dirs(infos)

    bytes_written = await self._serialize_and_record_bytes_written(
        handler, arrays, infos
    )
    test_utils.sync_global_processes(
        'test_default_handler_balances_small_replicated_arrays:serialized'
    )
    await self._merge_ocdbt_files(ts_context)
    restored = await handler.deserialize(
        infos, [ArrayRestoreArgs(sharding=sharding)] * len(arrays)
    )
    metadatas = await handler.metadata(infos)

    # With default 1 MiB slice threshold and balanced whole-array assignment,
    # each process saves 640 bytes as whole shards rather than slicing.
    expected_bytes_by_process = ((512, 0, 0, 128), (0, 384, 256, 0))
    self.assertSequenceEqual(
        bytes_written, expected_bytes_by_process[multihost.process_index()]
    )
    test_utils.assert_tree_equal(self, arrays, restored)
    self.assertSequenceEqual(
        [m.storage.chunk_shape for m in metadatas],
        [(4, 8), (3, 8), (2, 8), (1, 8)],
    )

  async def test_balanced_serialization_in_memory_limited_batches(self):
    handler = type_handlers.ArrayHandler(
        primary_host=0,
        replica_id=0,
        use_replica_parallel=False,
        balance_arrays_across_replicas=True,
        callback=_DeprioritizedCallback(),
    )
    arrays, sharding = self._make_arrays_with_one_replica_per_process()
    ts_context = ts_utils.get_ts_context(use_ocdbt=True)
    infos = [
        get_param_info(
            f'array_{i}', self.directory, is_ocdbt=True, ts_context=ts_context
        ).replace(
            keypath=(jax.tree_util.DictKey(f'array_{i}'),),
            # Each process holds a whole replica (512, 384, 256, 128 bytes),
            # and each array is counted against the process hosting its
            # assigned replica. The first three arrays exceed the 129-byte
            # per-worker budget on their own, and the 128-byte array on
            # process 0 cannot join batch 3 because process 1 already holds
            # 256 >= 129 bytes, so each batch fits a single array.
            device_host_byte_limiter=limits.LimitInFlightBytes(129),
        )
        for i in range(len(arrays))
    ]

    bytes_written = await self._serialize_and_record_bytes_written(
        handler, arrays, infos
    )
    test_utils.sync_global_processes(
        'test_balanced_serialization_in_memory_limited_batches:serialized'
    )
    await self._merge_ocdbt_files(ts_context)
    restored = await handler.deserialize(
        infos, [ArrayRestoreArgs(sharding=sharding)] * len(arrays)
    )

    # Replicas are assigned over all arrays before they are split into
    # memory-limited batches, so each replica still saves different whole
    # arrays even though every batch holds a single array.
    expected_bytes_by_process = ((512, 0, 0, 128), (0, 384, 256, 0))
    self.assertSequenceEqual(
        bytes_written, expected_bytes_by_process[multihost.process_index()]
    )
    test_utils.assert_tree_equal(self, arrays, restored)

  @parameterized.named_parameters(
      dict(
          testcase_name='sharded_single_replica',
          num_replicas=1,
          replica_id=0,
          use_replica_parallel=False,
          expected_local_shape=(4, 4),
          expect_sliced=False,
      ),
      dict(
          testcase_name='sharded_local_checkpointing',
          num_replicas=1,
          replica_id=None,
          use_replica_parallel=False,
          expected_local_shape=(4, 4),
          expect_sliced=False,
      ),
      dict(
          testcase_name='sharded_replica_parallel_fallback',
          num_replicas=1,
          replica_id=0,
          use_replica_parallel=True,
          expected_local_shape=(4, 4),
          expect_sliced=False,
      ),
      dict(
          testcase_name='replicated_single_replica',
          num_replicas=2,
          replica_id=0,
          use_replica_parallel=False,
          expected_local_shape=(4, 4),
          expect_sliced=False,
      ),
      dict(
          testcase_name='replicated_local_checkpointing',
          num_replicas=2,
          replica_id=None,
          use_replica_parallel=False,
          expected_local_shape=(4, 4),
          expect_sliced=False,
      ),
      dict(
          testcase_name='replicated_replica_parallel',
          num_replicas=2,
          replica_id=0,
          use_replica_parallel=True,
          expected_local_shape=(2, 4),
          expect_sliced=True,
      ),
  )
  def test_get_replica_slices_without_addressable_shards(
      self,
      num_replicas: int,
      replica_id: Optional[int],
      use_replica_parallel: bool,
      expected_local_shape: tuple[int, ...],
      expect_sliced: bool,
  ):
    if jax.process_count() < 2:
      self.skipTest('Test requires at least 2 processes.')
    other_devices = [d for d in jax.devices() if d.process_index == 1]
    if len(other_devices) < num_replicas or len(other_devices) % num_replicas:
      self.skipTest(
          f'Test requires process 1 device count ({len(other_devices)}) to be'
          f' divisible by {num_replicas}.'
      )
    num_partitions = len(other_devices) // num_replicas
    mesh = jax.sharding.Mesh(
        np.asarray(other_devices).reshape(num_partitions, num_replicas),
        ('x', 'y'),
    )
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec('x', None)
    )
    global_shape = (4 * num_partitions, 4)
    inp = np.arange(np.prod(global_shape), dtype=np.float32).reshape(
        global_shape
    )
    local_shards = [
        jax.device_put(inp[index], d)
        for d, index in sharding.devices_indices_map(global_shape).items()
        if d.process_index == multihost.process_index()
    ]
    arr = jax.make_array_from_single_device_arrays(
        global_shape, sharding, local_shards, dtype=np.float32
    )
    rslices = replica_slices.get_replica_slices(
        arr, replica_id=replica_id, use_replica_parallel=use_replica_parallel
    )
    on_host = replica_slices.transfer_arrays_to_host(
        [arr],
        replica_ids=[replica_id],
        use_replica_parallel=use_replica_parallel,
    )[0]
    self.assertEqual(rslices.local_shape, expected_local_shape)
    self.assertEqual(on_host.local_shape, expected_local_shape)
    self.assertTrue(on_host.is_on_host)
    if multihost.process_index() != 1:
      self.assertEmpty(arr.addressable_shards)
      self.assertEmpty(rslices.replica_slices)
      self.assertEmpty(on_host.replica_slices)
    else:
      expected_num_slices = (
          len(other_devices) if expect_sliced else num_partitions
      )
      self.assertLen(rslices.replica_slices, expected_num_slices)
      self.assertLen(on_host.replica_slices, expected_num_slices)
      for rslice in rslices.replica_slices:
        self.assertEqual(rslice.slice_args is not None, expect_sliced)
      combined = np.full(global_shape, np.nan, dtype=np.float32)
      for rslice in on_host.replica_slices:
        self.assertTrue(np.all(np.isnan(combined[rslice.index])))
        combined[rslice.index] = rslice.data()
      np.testing.assert_array_equal(combined, inp)

  @parameterized.named_parameters(
      dict(
          testcase_name='single_replica_no_ocdbt',
          use_ocdbt=False,
          use_replica_parallel=False,
          expected_local_shape=(4, 4),
      ),
      dict(
          testcase_name='single_replica_ocdbt',
          use_ocdbt=True,
          use_replica_parallel=False,
          expected_local_shape=(4, 4),
      ),
      dict(
          testcase_name='replica_parallel_no_ocdbt',
          use_ocdbt=False,
          use_replica_parallel=True,
          expected_local_shape=(2, 4),
      ),
      dict(
          testcase_name='replica_parallel_ocdbt',
          use_ocdbt=True,
          use_replica_parallel=True,
          expected_local_shape=(2, 4),
      ),
      dict(
          testcase_name='cast_dtype_ocdbt',
          use_ocdbt=True,
          use_replica_parallel=True,
          expected_local_shape=(2, 4),
          restore_dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name='int64_x64_disabled_warn',
          use_ocdbt=True,
          use_replica_parallel=True,
          expected_local_shape=(2, 4),
          save_dtype=np.int64,
          explicit_x64_dtypes='warn',
      ),
      dict(
          testcase_name='int64_x64_disabled_allow',
          use_ocdbt=True,
          use_replica_parallel=True,
          expected_local_shape=(2, 4),
          save_dtype=np.int64,
          restore_dtype=np.int64,
          explicit_x64_dtypes='allow',
      ),
  )
  async def test_serialize_and_deserialize_without_addressable_shards(
      self,
      use_ocdbt: bool,
      use_replica_parallel: bool,
      expected_local_shape: tuple[int, ...],
      restore_dtype: Optional[jnp.dtype] = None,
      save_dtype: type[np.generic] = np.float32,
      explicit_x64_dtypes: Optional[str] = None,
  ):
    if jax.process_count() < 2:
      self.skipTest('Test requires at least 2 processes.')
    num_replicas = 2
    other_devices = [d for d in jax.devices() if d.process_index == 1]
    if len(other_devices) < num_replicas or len(other_devices) % num_replicas:
      self.skipTest(
          f'Test requires process 1 device count ({len(other_devices)}) to be'
          f' divisible by {num_replicas}.'
      )
    num_partitions = len(other_devices) // num_replicas
    mesh = jax.sharding.Mesh(
        np.asarray(other_devices).reshape(num_partitions, num_replicas),
        ('x', 'y'),
    )
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec('x', None)
    )
    global_shape = (4 * num_partitions, 4)
    inp = np.arange(np.prod(global_shape), dtype=save_dtype).reshape(
        global_shape
    )
    local_shards = [
        jax.device_put(inp[index], d)
        for d, index in sharding.devices_indices_map(global_shape).items()
        if d.process_index == multihost.process_index()
    ]
    arr = jax.make_array_from_single_device_arrays(
        global_shape, sharding, local_shards, dtype=save_dtype
    )

    store = array_metadata_store_lib.Store(
        primary_host=0, write_timeout_secs=60
    )
    handler = type_handlers.ArrayHandler(
        primary_host=0,
        replica_id=0,
        use_replica_parallel=use_replica_parallel,
        array_metadata_store=store,
    )
    ts_context = ts_utils.get_ts_context(use_ocdbt=use_ocdbt)
    info = get_param_info(
        'submesh_arr', self.directory, is_ocdbt=use_ocdbt, ts_context=ts_context
    )
    await _create_param_save_dirs([info])

    # With 2 processes, a sub-mesh excluding process 0 lives solely on process 1
    # (`arr.is_fully_addressable == True` on process 1), which
    # `ArrayHandler.serialize` rejects as host-local; sub-meshes spanning >= 2
    # of >= 3 processes reach `_serialize_arrays` directly.
    commit_future = jax_array_handlers._serialize_arrays(
        arrays=[arr],
        infos=[info],
        args=[SaveArgs()],
        dispatcher=None,
        replica_id=0,
        use_replica_parallel=use_replica_parallel,
        min_slice_bytes_for_replica_parallel=None,
        max_replicas_for_replica_parallel=None,
        primary_host=0,
        metadata_key=None,
        array_metadata_store=store,
        enable_replica_parallel_separate_folder=False,
        ext_metadata={},
        callback=types.DefaultSerializationStatusCallback(),
    )
    commit_future.result()
    test_utils.sync_global_processes(
        'test_serialize_and_deserialize_without_addressable_shards:serialized'
    )
    if use_ocdbt:
      await self._merge_ocdbt_files(ts_context)

    restore_args = [ArrayRestoreArgs(sharding=sharding, dtype=restore_dtype)]
    if explicit_x64_dtypes is None:
      restored = await handler.deserialize([info], restore_args)
      expected_dtype = (
          jnp.dtype(restore_dtype) if restore_dtype is not None else arr.dtype
      )
    else:
      # Without x64, `jax.device_put` narrows the int64 shards that process 1
      # reads to int32. Process 0 holds no shards and must restore the same
      # dtype, and neither process may request a 64-bit dtype from JAX, which
      # warns about, rejects or keeps it depending on `jax_explicit_x64_dtypes`.
      with _x64_disabled(explicit_x64_dtypes), warnings.catch_warnings():
        warnings.filterwarnings('error', message='Explicitly requested dtype')
        restored = await handler.deserialize([info], restore_args)
      expected_dtype = jnp.dtype(jnp.int32)
    metadatas = await handler.metadata([info])
    stored_array_metadatas = await store.read(self.directory)

    self.assertEqual(restored[0].dtype, expected_dtype)
    if multihost.process_index() != 1:
      self.assertEmpty(arr.addressable_shards)
      self.assertEmpty(restored[0].addressable_shards)
    elif expected_dtype != arr.dtype:
      for shard_expected, shard_actual in zip(
          arr.addressable_shards, restored[0].addressable_shards, strict=True
      ):
        np.testing.assert_array_equal(
            shard_actual.data, shard_expected.data.astype(expected_dtype)
        )
    else:
      test_utils.assert_array_equal(self, arr, restored[0])
    self.assertEqual(metadatas[0].storage.chunk_shape, expected_local_shape)
    self.assertIsInstance(stored_array_metadatas, dict)
    assert isinstance(stored_array_metadatas, dict)
    self.assertEqual(set(stored_array_metadatas.keys()), {0, 1})
    for proc_metas in stored_array_metadatas.values():
      self.assertEqual(proc_metas[0].write_shape, expected_local_shape)
      self.assertEqual(proc_metas[0].chunk_shape, expected_local_shape)

  async def test_array_deserialization_with_custom_layout(self):
    handler = type_handlers.ArrayHandler()
    mesh = jax.sharding.Mesh(
        devices=np.asarray(jax.devices()).reshape(4, 2),
        axis_names=('x', 'y'),
    )
    np_inp = np.arange(32).reshape(8, 4)
    s = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x', 'y'))
    arr = jax.device_put(np_inp, s)

    info = get_param_info('a', self.directory)
    futures = await handler.serialize([arr], [info])
    for f in futures:
      f.result()
    test_utils.sync_global_processes('test_array_serialization:serialized')

    arr_layout = arrays_sharding_lib.get_device_local_layout(arr)
    in_layout = Format(arr_layout, sharding=s)
    restored = await handler.deserialize(
        [info], [ArrayRestoreArgs(sharding=in_layout)]
    )
    self.assertEqual(restored[0].format, arr.format)

    # flip the layout
    custom_layout = Format(
        DLL(
            arr_layout.major_to_minor[::-1],
            arr_layout.tiling,
        ),
        sharding=arr.sharding,
    )
    restored = await handler.deserialize(
        [info], [ArrayRestoreArgs(sharding=custom_layout)]
    )

    self.assertEqual(restored[0].format, custom_layout)
    self.assertEqual(
        arr_layout.major_to_minor,
        arrays_sharding_lib.get_device_local_layout(restored[0]).major_to_minor[
            ::-1
        ],
    )

  @parameterized.product(
      use_ocdbt=(True, False),
      raise_array_data_missing_error=(True, False),
      use_zarr3=(True, False),
  )
  async def test_local_serialization(
      self, use_ocdbt, raise_array_data_missing_error, use_zarr3
  ):
    self.assertEqual(multihost.process_count(), 2)
    directory = self.directory / f'process_{multihost.process_index()}'
    directory.mkdir(parents=False, exist_ok=False)

    handler = type_handlers.ArrayHandler(
        primary_host=None, replica_id=None, use_replica_parallel=False
    )
    sharding = jax.sharding.NamedSharding(
        mesh=jax.sharding.Mesh(
            devices=np.asarray(jax.devices()),
            axis_names=('x',),
        ),
        spec=jax.sharding.PartitionSpec('x'),
    )
    # 8 shards, each of length 4.
    arr = jax.device_put(np.arange(32, dtype=np.int32), sharding)
    zeros_arr = jax.device_put(np.zeros((32,), dtype=np.int32), sharding)
    ts_context = ts_utils.get_ts_context(use_ocdbt=use_ocdbt)
    info = get_param_info(
        'a',
        directory,
        is_ocdbt=use_ocdbt,
        ts_context=ts_context,
        raise_array_data_missing_error=raise_array_data_missing_error,
    )
    futures = await handler.serialize([arr], [info])
    for f in futures:
      f.result()
    test_utils.sync_global_processes('test_array_serialization:serialized')
    if use_ocdbt:
      await ocdbt_utils.merge_ocdbt_per_process_files(
          directory, ts_context=ts_context, use_zarr3=use_zarr3
      )
      test_utils.sync_global_processes(
          'local_serialization:merge_ocdbt_complete'
      )

    restored = await handler.deserialize(
        [info], [ArrayRestoreArgs(sharding=sharding)]
    )
    test_utils.assert_array_equal(self, arr, restored[0])

    def shuffled_get_device_to_index_map(global_shape, sharding):
      device_to_index_map = sharding.devices_indices_map(global_shape)
      processes = [d.process_index for d in device_to_index_map.keys()]
      assert processes == sorted(processes)
      devices = list(device_to_index_map.keys())
      devices.reverse()
      addressable_devices = sharding.addressable_devices
      return {
          d: idx
          for d, idx in zip(devices, device_to_index_map.values())
          if d in addressable_devices
      }

    with mock.patch.object(
        serialization,
        '_get_device_to_index_map',
        new=shuffled_get_device_to_index_map,
    ):
      if raise_array_data_missing_error:
        with self.assertRaisesRegex(
            Exception, 'Encountered error while reading array index'
        ):
          await handler.deserialize(
              [info], [ArrayRestoreArgs(sharding=sharding)]
          )
      else:
        restored = await handler.deserialize(
            [info], [ArrayRestoreArgs(sharding=sharding)]
        )
        test_utils.assert_array_equal(self, zeros_arr, restored[0])

  async def test_array_serialization_with_random_key(self):
    """Tests that JAX random keys are serialized and deserialized correctly."""
    store = array_metadata_store_lib.Store()
    handler = type_handlers.ArrayHandler(array_metadata_store=store)

    full_sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(
            devices=jax.devices(),
            axis_names=('x',),
        ),
        jax.sharding.PartitionSpec('x'),
    )

    duplicated_sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(
            devices=jax.devices(),
            axis_names=('x',),
        ),
        jax.sharding.PartitionSpec(),
    )

    arr = test_utils.create_sharded_array(
        np.arange(32),
        full_sharding.mesh,
        full_sharding.spec,
    )

    keys = [
        # new style JAX random keys
        jax.random.key(jnp.array(1, device=duplicated_sharding)),
        jax.random.key(jnp.array(2, device=duplicated_sharding), impl='rbg'),
        jax.random.key(
            jnp.array(3, device=duplicated_sharding), impl='unsafe_rbg'
        ),
        jax.random.key(
            jnp.array(4, device=duplicated_sharding), impl='threefry2x32'
        ),
        # legacy PRNG keys
        jax.random.PRNGKey(jnp.array(5, device=duplicated_sharding)),
        jax.random.PRNGKey(
            jnp.array(6, device=duplicated_sharding), impl='rbg'
        ),
        jax.random.PRNGKey(
            jnp.array(7, device=duplicated_sharding), impl='unsafe_rbg'
        ),
        jax.random.PRNGKey(
            jnp.array(8, device=duplicated_sharding), impl='threefry2x32'
        ),
    ] + [
        jax.random.split(
            jax.random.key(jnp.array(10, device=duplicated_sharding))
        )
    ]

    values = [
        arr,
    ] + keys
    infos = [
        get_param_info(f'item{i}', self.directory) for i in range(len(values))
    ]

    futures = await handler.serialize(values, infos)
    for f in futures:
      f.result()
    test_utils.sync_global_processes('test_array_serialization:serialized')

    restored = await handler.deserialize(
        infos,
        [ArrayRestoreArgs(sharding=full_sharding)]
        + [ArrayRestoreArgs(sharding=duplicated_sharding)] * len(keys),
    )

    test_utils.assert_array_equal(self, arr, restored[0])


class UtilsTest(
    unittest.IsolatedAsyncioTestCase,
    multiprocess_test.MultiProcessTest,
    parameterized.TestCase,
):

  @parameterized.named_parameters(
      dict(
          testcase_name='empty_kv_store_zarr',
          ts_params=[],
          use_zarr3=False,
          expected_error=None,
      ),
      dict(
          testcase_name='missing_zarray',
          ts_params=['a/0'],
          use_zarr3=False,
          expected_error=r'1\/1 params are missing \.zarray',
      ),
      dict(
          testcase_name='missing_zarray_shards',
          ts_params=['a/0.1.1.1', 'a/0.0.0.0'],
          use_zarr3=False,
          expected_error=r'1\/1 params are missing \.zarray',
      ),
      dict(
          testcase_name='missing_zarray_mixed',
          ts_params=['a/0.1.1.1', 'a/0.0.0.0', 'b/0', 'b/.zarray'],
          use_zarr3=False,
          expected_error=r'1\/2 params are missing \.zarray',
      ),
      dict(
          testcase_name='missing_param',
          ts_params=['a/.zarray'],
          use_zarr3=False,
          expected_error=r'1\/1 params are missing in checkpoint',
      ),
      dict(
          testcase_name='missing_param_mixed',
          ts_params=['a/.zarray', 'b/.zarray', 'b/0', 'b/1', 'c/1.1', 'c/0.0'],
          use_zarr3=False,
          expected_error=r'1\/3 params are missing in checkpoint',
      ),
      dict(
          testcase_name='empty_kv_store_zarr3',
          ts_params=[],
          use_zarr3=True,
          expected_error=None,
      ),
      dict(
          testcase_name='missing_zarray_zarr3',
          ts_params=['a/0'],
          use_zarr3=True,
          expected_error=None,  # zarr3 not yet implemented.
      ),
      dict(
          testcase_name='missing_param_zarr3',
          ts_params=['a/.zarray'],
          use_zarr3=True,
          expected_error=None,  # zarr3 not yet implemented.
      ),
      # Bare top-level leaf: empty param name '' -> prefix-less keys.
      dict(
          testcase_name='bare_leaf_valid',
          ts_params=['.zarray', '0'],
          use_zarr3=False,
          expected_error=None,
      ),
      dict(
          testcase_name='bare_leaf_sharded_valid',
          ts_params=['.zarray', '0.0', '0.1', '1.0'],
          use_zarr3=False,
          expected_error=None,
      ),
      dict(
          testcase_name='bare_leaf_missing_zarray',
          ts_params=['0'],
          use_zarr3=False,
          expected_error=r'1\/1 params are missing \.zarray',
      ),
      dict(
          testcase_name='bare_leaf_missing_data',
          ts_params=['.zarray'],
          use_zarr3=False,
          expected_error=r'1\/1 params are missing in checkpoint',
      ),
      # A param literally named `.zarray` (dict key '.zarray') must NOT be
      # confused with the bare leaf zarray (classify-by-ending, not strip).
      dict(
          testcase_name='param_named_dot_zarray_valid',
          ts_params=['.zarray/.zarray', '.zarray/0'],
          use_zarr3=False,
          expected_error=None,
      ),
      # Adversarial: a list-index param '0' (keys 0/.zarray, 0/0) must not
      # collide with the bare leaf's '' name.
      dict(
          testcase_name='param_named_0_valid',
          ts_params=['0/.zarray', '0/0'],
          use_zarr3=False,
          expected_error=None,
      ),
  )
  async def test_validate_params(
      self, ts_params: list[str], use_zarr3: bool, expected_error: Optional[str]
  ):
    ts_kv_store = mock.create_autospec(ts.KvStore)
    ts_kv_store.list = mock.AsyncMock(
        return_value=[t.encode('utf-8') for t in ts_params]
    )
    if expected_error is not None:
      with self.assertRaisesRegex(ValueError, expected_error):
        await ocdbt_utils._validate_params(ts_kv_store, use_zarr3)
    else:
      await ocdbt_utils._validate_params(ts_kv_store, use_zarr3)


class NumpyHandlerTest(
    unittest.IsolatedAsyncioTestCase,
    multiprocess_test.MultiProcessTest,
    parameterized.TestCase,
):
  """Test class."""

  def setUp(self):
    super().setUp()
    self.directory = epath.Path(
        self.multiprocess_create_tempdir(name='numpy_handler_test')
    )

  async def test_metadata(self):
    if multihost.process_index() != 0:
      self.skipTest('Only run on host 0')

    handler = type_handlers.NumpyHandler()
    values = [
        np.arange(8, dtype=np.int32),
        np.arange(12, dtype=np.float32).reshape((3, 4)),
    ]
    path = self.directory / 'metadata'
    ts_context = ts_utils.get_ts_context()
    param_infos = [
        get_param_info(
            str(i),
            path,
            is_ocdbt=True,
            ts_context=ts_context,
        )
        for i in range(len(values))
    ]
    commit_futures = await handler.serialize(values, param_infos)
    for f in commit_futures:
      f.result()
    await ocdbt_utils.merge_ocdbt_per_process_files(
        path, ts_context=ts_context, use_zarr3=False
    )

    metadatas = await handler.metadata(param_infos)
    self.assertListEqual(
        [m.shape for m in metadatas], [a.shape for a in values]
    )
    self.assertListEqual(
        [m.dtype for m in metadatas], [a.dtype for a in values]
    )
    # Storage metadata.
    chunk_shapes = []
    for m in metadatas:
      assert m.storage is not None
      chunk_shapes.append(m.storage.chunk_shape)
    self.assertListEqual(chunk_shapes, [v.shape for v in values])

  async def test_deepcopy_host_arrays_memory_consumption(self):
    if multihost.process_index() != 0:
      self.skipTest('Only run on host 0')

    # 20MB array: 5,000,000 float32 elements * 4 bytes = 20 MB.
    value = np.ones((5000, 1000), dtype=np.float32)

    async def _measure_memory(deepcopy_host_arrays: bool) -> int:
      path = self.directory / f'test_deepcopy_{deepcopy_host_arrays}'
      ts_context = ts_utils.get_ts_context()
      param_info = get_param_info(
          'arr',
          path,
          is_ocdbt=True,
          ts_context=ts_context,
      )
      handler = type_handlers.NumpyHandler(
          deepcopy_host_arrays=deepcopy_host_arrays
      )
      tracemalloc.start()
      commit_futures = await handler.serialize([value], [param_info])
      _, peak = tracemalloc.get_traced_memory()
      for f in commit_futures:
        f.result()
      tracemalloc.stop()
      return peak

    peak_true = await _measure_memory(deepcopy_host_arrays=True)
    peak_false = await _measure_memory(deepcopy_host_arrays=False)

    self.assertGreater(peak_true, peak_false)
    self.assertGreaterEqual(peak_true - peak_false, int(value.nbytes * 0.9))


class ScalarHandlerTest(parameterized.TestCase):
  """Test class."""

  def test_deepcopy_host_arrays_always_false(self):
    handler = type_handlers.ScalarHandler()
    self.assertFalse(handler._deepcopy_host_arrays)


class StringHandlerTest(parameterized.TestCase):
  """Test class."""


class ArrayHandlerTest(parameterized.TestCase):
  """Test class."""

  def setUp(self):
    super().setUp()
    self.pytree, _, _ = test_utils.setup_sharded_pytree()

  def test_balance_arrays_across_replicas_rejects_local_checkpointing(self):
    with self.assertRaisesRegex(
        ValueError, '`balance_arrays_across_replicas` is incompatible'
    ):
      type_handlers.ArrayHandler(
          primary_host=None,
          replica_id=None,
          use_replica_parallel=False,
          balance_arrays_across_replicas=True,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='default_tpu_cpu',
          use_replica_parallel=None,
          replica_id=0,
          balance_arrays_across_replicas=None,
          jax_platforms='',
          expected_balance=True,
      ),
      dict(
          testcase_name='use_replica_parallel_false',
          use_replica_parallel=False,
          replica_id=0,
          balance_arrays_across_replicas=None,
          jax_platforms='',
          expected_balance=False,
      ),
      dict(
          testcase_name='cuda_platform',
          use_replica_parallel=None,
          replica_id=0,
          balance_arrays_across_replicas=None,
          jax_platforms='cuda',
          expected_balance=False,
      ),
      dict(
          testcase_name='local_checkpointing_replica_id_none',
          use_replica_parallel=None,
          replica_id=None,
          balance_arrays_across_replicas=None,
          jax_platforms='',
          expected_balance=False,
      ),
      dict(
          testcase_name='explicit_true_with_rp_false',
          use_replica_parallel=False,
          replica_id=0,
          balance_arrays_across_replicas=True,
          jax_platforms='',
          expected_balance=True,
      ),
      dict(
          testcase_name='explicit_false_with_rp_true',
          use_replica_parallel=True,
          replica_id=0,
          balance_arrays_across_replicas=False,
          jax_platforms='',
          with_dispatcher=False,
          expected_balance=False,
      ),
      dict(
          testcase_name='dispatcher_provided',
          use_replica_parallel=None,
          replica_id=0,
          balance_arrays_across_replicas=None,
          jax_platforms='',
          with_dispatcher=True,
          expected_balance=False,
      ),
      dict(
          testcase_name='explicit_true_with_dispatcher',
          use_replica_parallel=None,
          replica_id=0,
          balance_arrays_across_replicas=True,
          jax_platforms='',
          with_dispatcher=True,
          expected_balance=True,
      ),
  )
  def test_balance_arrays_across_replicas_default_resolution(
      self,
      use_replica_parallel,
      replica_id,
      balance_arrays_across_replicas,
      jax_platforms,
      expected_balance,
      with_dispatcher=False,
  ):
    with mock.patch.dict(
        os.environ, {'JAX_PLATFORMS': jax_platforms}, clear=False
    ):
      handler = type_handlers.ArrayHandler(
          use_replica_parallel=use_replica_parallel,
          replica_id=replica_id,
          balance_arrays_across_replicas=balance_arrays_across_replicas,
          dispatcher=mock.MagicMock() if with_dispatcher else None,
      )
    self.assertEqual(
        handler._balance_arrays_across_replicas, expected_balance
    )
    self.assertEqual(
        handler._min_slice_bytes_for_replica_parallel,
        replica_slices.DEFAULT_MIN_SLICE_BYTES_FOR_REPLICA_PARALLEL,
    )


class ArrayHandlerCallbackTest(
    parameterized.TestCase, unittest.IsolatedAsyncioTestCase
):

  def setUp(self):
    super().setUp()
    self.pytree, _, _ = test_utils.setup_sharded_pytree()

  class TestCallback(types.DefaultSerializationStatusCallback):

    def __init__(self, priority: types.TransferPriority):
      self.priority = priority
      self.events = []

    def key_priority(self, keypath) -> types.TransferPriority:
      self.events.append(('register', tree_utils.str_keypath(keypath)))
      return self.priority

    def on_transfer_end(self, keypath) -> None:
      self.events.append(('on_transfer_end', tree_utils.str_keypath(keypath)))

    def on_write_end(self, keypath) -> None:
      self.events.append(('on_write_end', tree_utils.str_keypath(keypath)))

  def _setup_serialize_args(self):
    directory = epath.Path(self.create_tempdir().full_path)
    arr = jax.tree.leaves(self.pytree)[0]
    info = get_param_info('a', directory)
    info = info.replace(
        keypath=(jax.tree_util.DictKey('params'), jax.tree_util.DictKey('a')),
        device_host_byte_limiter=limits.LimitInFlightBytes(16),
    )
    return arr, info

  @parameterized.parameters(
      types.TransferPriority.SYNCHRONOUS,
      types.TransferPriority.ASYNCHRONOUS_DEPRIORITIZED,
  )
  async def test_callback_traversal(self, priority):
    cb = self.TestCallback(priority)
    handler = type_handlers.ArrayHandler(
        callback=cb, use_replica_parallel=False
    )
    arr, info = self._setup_serialize_args()

    futures = await handler.serialize([arr], [info])
    for f in futures:
      f.result()

    self.assertEqual(
        cb.events,
        [
            ('register', ('params', 'a')),
            ('on_transfer_end', ('params', 'a')),
            ('on_write_end', ('params', 'a')),
        ],
    )

  @parameterized.parameters(
      types.TransferPriority.SYNCHRONOUS,
      types.TransferPriority.ASYNCHRONOUS_DEPRIORITIZED,
  )
  async def test_callback_traversal_without_dispatcher(self, priority):
    cb = self.TestCallback(priority)
    handler = type_handlers.ArrayHandler(
        callback=cb, use_replica_parallel=False
    )
    arr, info = self._setup_serialize_args()

    real_transfer = replica_slices.transfer_arrays_to_host
    real_serialize = serialization.async_serialize_from_host

    def mock_transfer(*args, **kwargs):
      cb.events.append(('transfer_call', ('params', 'a')))
      return real_transfer(*args, **kwargs)

    async def mock_serialize(*args, **kwargs):
      cb.events.append(('write_call', ('params', 'a')))
      return await real_serialize(*args, **kwargs)

    with mock.patch.object(
        replica_slices, 'transfer_arrays_to_host', side_effect=mock_transfer
    ), mock.patch.object(
        serialization, 'async_serialize_from_host', side_effect=mock_serialize
    ):
      futures = await handler.serialize([arr], [info])
      for f in futures:
        f.result()

    expected_events = [
        ('register', ('params', 'a')),
        ('transfer_call', ('params', 'a')),
        ('on_transfer_end', ('params', 'a')),
        ('write_call', ('params', 'a')),
        ('on_write_end', ('params', 'a')),
    ]
    self.assertEqual(cb.events, expected_events)

  @parameterized.parameters(
      types.TransferPriority.SYNCHRONOUS,
      types.TransferPriority.ASYNCHRONOUS_DEPRIORITIZED,
  )
  async def test_callback_traversal_with_dispatcher(self, priority):
    cb = self.TestCallback(priority)
    mock_dispatcher = mock.create_autospec(dispatchers.Dispatcher)
    mock_dispatcher.device_to_host.side_effect = lambda x: x

    def mock_dispatch(*args, **kwargs):
      del args, kwargs  # Unused.
      cb.events.append(('transfer_call', ('params', 'a')))
      cb.events.append(('write_call', ('params', 'a')))
      return jnp.array([1.0])

    def mock_batches(deprioritized_params, **kwargs):
      del kwargs  # Unused.
      arrays, infos, args = zip(*deprioritized_params)
      yield list(arrays), list(infos), list(args)

    mock_dispatcher.dispatch.side_effect = mock_dispatch
    handler = type_handlers.ArrayHandler(
        dispatcher=mock_dispatcher, callback=cb
    )
    arr, info = self._setup_serialize_args()

    # Mock _get_deprioritized_batches_to_serialize to avoid the memory budget
    # calculation, which attempts to calculate distributed mem usage
    with mock.patch.object(
        jax_array_handlers,
        '_get_deprioritized_batches_to_serialize',
        side_effect=mock_batches,
    ):
      futures = await handler.serialize([arr], [info])
      for f in futures:
        f.result()

    # Note: 'write_call' appears before 'on_transfer_end' because fake_dispatch
    # mock executes fully in a single synchronous step before returning.
    # In reality, on_transfer_end would execute after the
    # host initiates the operation but before the remote write completes.
    self.assertEqual(
        cb.events,
        [
            ('register', ('params', 'a')),
            ('transfer_call', ('params', 'a')),
            ('write_call', ('params', 'a')),
            ('on_transfer_end', ('params', 'a')),
            ('on_write_end', ('params', 'a')),
        ],
    )
    self.assertNotIn(
        'replica_ids',
        mock_dispatcher.dispatch.call_args.kwargs['func_kwargs'],
    )

  async def test_balance_arrays_across_batches(self):
    cb = self.TestCallback(types.TransferPriority.ASYNCHRONOUS_DEPRIORITIZED)
    handler = type_handlers.ArrayHandler(
        callback=cb,
        use_replica_parallel=False,
        balance_arrays_across_replicas=True,
        replica_id=0,
    )
    directory = epath.Path(self.create_tempdir().full_path)
    leaves = jax.tree.leaves(self.pytree)
    num_replicas = replica_slices._sharding_num_replicas(
        leaves[0].sharding, leaves[0].shape
    )
    self.assertGreaterEqual(num_replicas, 4)
    arrays = [leaves[0] for _ in range(4)]
    infos = [
        get_param_info(f'a_{i}', directory).replace(
            keypath=(
                jax.tree_util.DictKey('params'),
                jax.tree_util.DictKey(f'a_{i}'),
            ),
            device_host_byte_limiter=limits.LimitInFlightBytes(16),
        )
        for i in range(4)
    ]

    recorded_replica_ids = []
    real_transfer = replica_slices.transfer_arrays_to_host

    def mock_transfer(transferred_arrays, replica_ids, *args, **kwargs):
      recorded_replica_ids.append(replica_ids)
      return real_transfer(transferred_arrays, replica_ids, *args, **kwargs)

    def mock_batches(deprioritized_params, **kwargs):
      del kwargs  # Unused.
      # Yield 4 separate batches of 1 array each.
      for p in deprioritized_params:
        yield [p[0]], [p[1]], [p[2]]

    with mock.patch.object(
        replica_slices, 'transfer_arrays_to_host', side_effect=mock_transfer
    ), mock.patch.object(
        jax_array_handlers,
        '_get_deprioritized_batches_to_serialize',
        side_effect=mock_batches,
    ):
      futures = await handler.serialize(arrays, infos)
      for f in futures:
        f.result()

    # The 4 equal-sized arrays are assigned to the first 4 of the num_replicas
    # replicas: [0, 1, 2, 3]. Each batch of 1 array receives its precomputed
    # slice of replica_ids.
    self.assertLen(recorded_replica_ids, 4)
    self.assertEqual(
        [r[0] for r in recorded_replica_ids],
        [0, 1, 2, 3],
    )

  async def test_balance_arrays_across_batches_with_dispatcher(self):
    class MixedPriorityCallback(types.DefaultSerializationStatusCallback):

      def key_priority(self, keypath) -> types.TransferPriority:
        name = tree_utils.str_keypath(keypath)[-1]
        if name in ('a_0', 'a_1'):
          return types.TransferPriority.SYNCHRONOUS
        return types.TransferPriority.ASYNCHRONOUS_DEPRIORITIZED

    mock_dispatcher = mock.create_autospec(dispatchers.Dispatcher)
    mock_dispatcher.device_to_host.side_effect = lambda x: x
    dispatched_replica_ids = []

    def mock_dispatch(*args, **kwargs):
      del args  # Unused.
      dispatched_replica_ids.append(kwargs['func_kwargs'].get('replica_ids'))
      return jnp.array([1.0])

    def mock_batches(deprioritized_params, **kwargs):
      del kwargs  # Unused.
      for p in deprioritized_params:
        yield [p[0]], [p[1]], [p[2]]

    mock_dispatcher.dispatch.side_effect = mock_dispatch
    handler = type_handlers.ArrayHandler(
        dispatcher=mock_dispatcher,
        callback=MixedPriorityCallback(),
        use_replica_parallel=False,
        balance_arrays_across_replicas=True,
        replica_id=0,
    )
    directory = epath.Path(self.create_tempdir().full_path)
    leaves = jax.tree.leaves(self.pytree)
    num_replicas = replica_slices._sharding_num_replicas(
        leaves[0].sharding, leaves[0].shape
    )
    self.assertGreaterEqual(num_replicas, 4)
    host_arr = jax.device_put(
        leaves[0], leaves[0].sharding.with_memory_kind('pinned_host')
    )
    # Mix device arrays (restricted on device to their single replica, so worker
    # replica_id becomes 0 on the 1-replica sub-mesh) and pinned_host arrays
    # (kept on the full mesh with their balanced replica_id).
    arrays = [leaves[0], host_arr, leaves[0], host_arr]
    infos = [
        get_param_info(f'a_{i}', directory).replace(
            keypath=(
                jax.tree_util.DictKey('params'),
                jax.tree_util.DictKey(f'a_{i}'),
            ),
            device_host_byte_limiter=limits.LimitInFlightBytes(16),
        )
        for i in range(4)
    ]

    with mock.patch.object(
        jax_array_handlers,
        '_get_deprioritized_batches_to_serialize',
        side_effect=mock_batches,
    ):
      futures = await handler.serialize(arrays, infos)
      for f in futures:
        f.result()

    # Balanced replica assignments before on-device restriction are
    # [0, 1, 2, 3]. a_0 and a_2 (device) are restricted to 1-replica sub-meshes
    # (worker replica_id 0, so `replica_ids` is omitted as None), while a_1 and
    # a_3 (pinned_host) retain non-default replica_ids [1] and [3] on the full
    # mesh. Because a_0 (1-device sub-mesh) and a_1 (full mesh) have different
    # device sets, the prioritized batch is dispatched in 2 groups (None and
    # [1]), followed by the 2 deprioritized batches (None and [3]).
    self.assertEqual(dispatched_replica_ids, [None, [1], None, [3]])

  async def test_balance_arrays_across_batches_replica_parallel(self):
    cb = self.TestCallback(types.TransferPriority.ASYNCHRONOUS_DEPRIORITIZED)
    handler = type_handlers.ArrayHandler(
        callback=cb,
        use_replica_parallel=True,
        balance_arrays_across_replicas=True,
        replica_id=0,
    )
    directory = epath.Path(self.create_tempdir().full_path)
    leaves = jax.tree.leaves(self.pytree)
    arrays = [leaves[0] for _ in range(4)]
    infos = [
        get_param_info(f'a_{i}', directory).replace(
            keypath=(
                jax.tree_util.DictKey('params'),
                jax.tree_util.DictKey(f'a_{i}'),
            ),
            device_host_byte_limiter=limits.LimitInFlightBytes(16),
        )
        for i in range(4)
    ]

    recorded_kwargs = []
    real_get_batches = (
        jax_array_handlers._get_deprioritized_batches_to_serialize
    )

    def mock_get_batches(deprioritized_params, **kwargs):
      recorded_kwargs.append(kwargs)
      return real_get_batches(deprioritized_params, **kwargs)

    with mock.patch.object(
        jax_array_handlers,
        '_get_deprioritized_batches_to_serialize',
        side_effect=mock_get_batches,
    ):
      futures = await handler.serialize(arrays, infos)
      for f in futures:
        f.result()

    self.assertNotEmpty(recorded_kwargs)
    # Memory usage is estimated across all replicas, as for replica-parallel
    # saving without balancing.
    self.assertEqual(recorded_kwargs[0]['replica_ids'], [None] * len(arrays))


class WorkerMemoryUtilsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.pytree, _, _ = test_utils.setup_sharded_pytree()

  def test_next_memory_budgeted_batch_with_replica_ids(self):
    directory = epath.Path(self.create_tempdir().full_path)
    leaves = jax.tree.leaves(self.pytree)
    arr = leaves[0]
    arrays = [arr for _ in range(4)]
    infos = [
        get_param_info(f'a_{i}', directory).replace(
            keypath=(
                jax.tree_util.DictKey('params'),
                jax.tree_util.DictKey(f'a_{i}'),
            ),
        )
        for i in range(4)
    ]
    args = [types.SaveArgs() for _ in range(4)]
    params = list(zip(arrays, infos, args))

    # Mismatched length raises ValueError.
    with self.assertRaisesRegex(ValueError, 'Expected 4 replica_ids, got 2'):
      list(
          worker_memory_utils.next_memory_budgeted_batch(
              params,
              worker_memory_budget=1024 * 1024,
              replica_ids=[0, 1],
              dispatcher=None,
          )
      )

    # Empty params returns empty generator.
    self.assertEmpty(
        list(
            worker_memory_utils.next_memory_budgeted_batch(
                [],
                worker_memory_budget=1024,
                replica_ids=[],
                dispatcher=None,
            )
        )
    )

    # Budget is sized to allow exactly 1 array per worker, but not 2.
    shard_size = (
        np.prod(arr.sharding.shard_shape(arr.shape)) * arr.dtype.itemsize
    )
    budget = int(shard_size + 1)

    # In a multi-worker environment where each device is on a different worker:
    with mock.patch.object(
        multihost, 'process_index_from_device', side_effect=lambda d: d.id
    ):
      # With replica_ids=[None, None, None, None], memory is estimated across
      # all replicas for each array, so each array takes memory on every worker.
      # Therefore, each batch can only fit 1 array (4 batches total).
      batches_without_ids = list(
          worker_memory_utils.next_memory_budgeted_batch(
              params,
              worker_memory_budget=budget,
              replica_ids=[None] * len(params),
              dispatcher=None,
          )
      )
      self.assertLen(batches_without_ids, 4)

      # With replica_ids=[0, 1, 2, 3], each array only consumes memory on the
      # worker hosting that replica. Each worker gets 1 array <= budget, so
      # all 4 arrays fit into a single batch.
      batches_with_ids = list(
          worker_memory_utils.next_memory_budgeted_batch(
              params,
              worker_memory_budget=budget,
              replica_ids=[0, 1, 2, 3],
              dispatcher=None,
          )
      )
      self.assertLen(batches_with_ids, 1)
      self.assertLen(batches_with_ids[0], 4)

      # Every worker is checked against the budget, not just those used by the
      # first array in a batch: a_1 and a_2 both consume memory on the worker
      # hosting replica 1, so they cannot share a batch.
      batches_with_repeated_ids = list(
          worker_memory_utils.next_memory_budgeted_batch(
              params,
              worker_memory_budget=budget,
              replica_ids=[0, 1, 1, 2],
              dispatcher=None,
          )
      )
      self.assertEqual(
          [
              [info.name for _, info, _ in batch]
              for batch in batches_with_repeated_ids
          ],
          [['a_0', 'a_1'], ['a_2', 'a_3']],
      )

  def test_next_memory_budgeted_batch_with_dispatcher_uses_array_devices(self):
    worker_memory_utils._device_to_worker_ids.cache_clear()
    self.addCleanup(worker_memory_utils._device_to_worker_ids.cache_clear)
    directory = epath.Path(self.create_tempdir().full_path)
    active_devices = tuple(jax.local_devices()[1:])
    sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(active_devices, 'x'),
        jax.sharding.PartitionSpec('x'),
    )
    arr = jax.device_put(
        np.arange(len(active_devices), dtype=np.float32),
        device=sharding,
    )
    params = [(arr, get_param_info('a_0', directory), types.SaveArgs())]
    dispatcher = mock.Mock(spec=dispatchers.Dispatcher)
    dispatcher.dispatch.side_effect = (
        lambda fn, *, input_arrays, result_specs: jax.device_put(
            np.arange(result_specs.shape[0], dtype=result_specs.dtype),
            device=result_specs.sharding,
        )
    )

    with mock.patch.object(
        jax,
        'devices',
        side_effect=AssertionError('should not call jax.devices'),
    ):
      batches = list(
          worker_memory_utils.next_memory_budgeted_batch(
              params,
              worker_memory_budget=1024 * 1024,
              replica_ids=[0],
              dispatcher=dispatcher,
          )
      )

    self.assertLen(batches, 1)
    self.assertLen(batches[0], 1)
    dispatcher.dispatch.assert_called_once()
    dispatched_input = dispatcher.dispatch.call_args.kwargs['input_arrays']
    self.assertEqual(
        tuple(dispatched_input.sharding.mesh.devices.flat),
        active_devices,
    )


class CopyDeviceArraysForAsyncTransferTest(
    parameterized.TestCase, unittest.IsolatedAsyncioTestCase
):
  """Tests `ParamInfo.copy_device_arrays_for_async_transfer`."""

  def setUp(self):
    super().setUp()
    self.pytree, _, _ = test_utils.setup_sharded_pytree()
    self.directory = epath.Path(self.create_tempdir().full_path)

  def _get_param_info(
      self, name: str, device_host_max_bytes: int | None = None, **kwargs
  ) -> ParamInfo:
    return get_param_info(name, self.directory).replace(
        keypath=(jax.tree_util.DictKey(name),),
        device_host_byte_limiter=(
            None
            if device_host_max_bytes is None
            else limits.LimitInFlightBytes(device_host_max_bytes)
        ),
        **kwargs,
    )

  async def _serialize_and_record_transfers(
      self, arrays: Sequence[jax.Array] | None = None, **info_kwargs
  ) -> list[tuple[str, str]]:
    """Serializes `arrays` and records how their D2H transfers run.

    Args:
      arrays: The arrays to serialize; defaults to the first leaf of
        `self.pytree`.
      **info_kwargs: Passed to `_get_param_info` for every array.

    Returns:
      One `(thread, arrays)` tuple per D2H transfer, where `thread` is
      'main_thread' (synchronous, before `serialize` returns) or 'background',
      and `arrays` is 'original' or 'copy' (on-device copies of the originals).
    """
    handler = type_handlers.ArrayHandler(use_replica_parallel=False)
    if arrays is None:
      arrays = [jax.tree.leaves(self.pytree)[0]]
    infos = [
        self._get_param_info(f'a{i}', **info_kwargs) for i in range(len(arrays))
    ]
    transfers = []
    real_transfer = replica_slices.transfer_arrays_to_host

    def _recording_transfer(transferred, *args, **kwargs):
      transfers.append((
          'main_thread'
          if threading.current_thread() is threading.main_thread()
          else 'background',
          'original'
          if all(any(a is arr for arr in arrays) for a in transferred)
          else 'copy',
      ))
      return real_transfer(transferred, *args, **kwargs)

    with mock.patch.object(
        replica_slices, 'transfer_arrays_to_host', _recording_transfer
    ):
      futures = await handler.serialize(arrays, infos)
      for f in futures:
        f.result()
    return transfers

  def _make_mock_dispatcher(self) -> mock.MagicMock:
    """Returns a dispatcher that leaves arrays as they are and runs nothing."""
    mock_dispatcher = mock.create_autospec(dispatchers.Dispatcher)
    mock_dispatcher.device_to_host.side_effect = lambda x: x
    mock_dispatcher.dispatch.return_value = jnp.array([1.0])
    return mock_dispatcher

  def _make_arrays_on_two_replicas(
      self, axis_types: tuple[jax.sharding.AxisType, ...] | None = None
  ) -> tuple[jax.sharding.Mesh, list[jax.Array]]:
    """Returns a mesh of 2 replicas and two arrays replicated across them."""
    num_data = jax.device_count() // 2
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape((2, num_data)),
        ('replica', 'data'),
        axis_types=axis_types,
    )
    spec = jax.sharding.PartitionSpec(None, 'data')
    data = np.arange(4 * num_data, dtype=np.float32).reshape((4, num_data))
    arrays = [
        test_utils.create_sharded_array(data, mesh, spec),
        test_utils.create_sharded_array(data + 100, mesh, spec),
    ]
    return mesh, arrays

  async def test_transfers_originals_synchronously_by_default(self):
    self.assertEqual(
        await self._serialize_and_record_transfers(),
        [('main_thread', 'original')],
    )

  async def test_transfers_copies_in_background(self):
    self.assertEqual(
        await self._serialize_and_record_transfers(
            copy_device_arrays_for_async_transfer=True
        ),
        [('background', 'copy')],
    )

  async def test_transfers_copies_in_background_under_byte_limit(self):
    arrays = jax.tree.leaves(self.pytree)[:2]
    # Each array exceeds the limit on its own, so they form two batches.
    self.assertEqual(
        await self._serialize_and_record_transfers(
            arrays,
            device_host_max_bytes=16,
            copy_device_arrays_for_async_transfer=True,
        ),
        [('background', 'copy'), ('background', 'copy')],
    )

  async def test_skips_host_arrays(self):
    arr = jax.tree.leaves(self.pytree)[0]
    arr = jax.device_put(arr, arr.sharding.with_memory_kind('pinned_host'))
    # Copying an array that already resides in host memory would not free any
    # device memory, so it keeps its synchronous transfer.
    self.assertEqual(
        await self._serialize_and_record_transfers(
            [arr], copy_device_arrays_for_async_transfer=True
        ),
        [('main_thread', 'original')],
    )

  async def test_transfers_copies_in_background_with_balancing(self):
    arr = jax.tree.leaves(self.pytree)[0]
    host_arr = jax.device_put(arr, arr.sharding.with_memory_kind('pinned_host'))
    arrays = [arr, host_arr, arr]
    infos = [
        self._get_param_info(
            f'a{i}', copy_device_arrays_for_async_transfer=True
        )
        for i in range(len(arrays))
    ]
    handler = type_handlers.ArrayHandler(
        use_replica_parallel=False,
        balance_arrays_across_replicas=True,
        replica_id=0,
    )
    recorded_transfers = []
    real_transfer = replica_slices.transfer_arrays_to_host

    def _recording_transfer(transferred, replica_ids, *args, **kwargs):
      recorded_transfers.append((
          'main_thread'
          if threading.current_thread() is threading.main_thread()
          else 'background',
          replica_ids,
      ))
      return real_transfer(transferred, replica_ids, *args, **kwargs)

    with mock.patch.object(
        replica_slices, 'transfer_arrays_to_host', _recording_transfer
    ):
      futures = await handler.serialize(arrays, infos)
      for f in futures:
        f.result()

    expected_ids = replica_slices.get_balanced_replica_ids(
        arrays, use_replica_parallel=False
    )
    self.assertLen(set(expected_ids), 3)
    # The host-resident array (index 1) stays in `prioritized` on the main
    # thread, while the two device arrays (indices 0, 2) are copied and
    # transferred in the background with their corresponding balanced replica
    # ids.
    self.assertEqual(
        recorded_transfers,
        [
            ('main_thread', [expected_ids[1]]),
            ('background', [expected_ids[0], expected_ids[2]]),
        ],
    )

  async def test_dispatcher_transfers_background_arrays_before_the_write(
      self,
  ):
    info = self._get_param_info(
        'a', copy_device_arrays_for_async_transfer=True
    )
    arr = jax.tree.leaves(self.pytree)[0]
    arrays_on_host = [jnp.array([1.0])]
    mock_dispatcher = mock.create_autospec(dispatchers.Dispatcher)
    mock_dispatcher.device_to_host.return_value = arrays_on_host
    mock_dispatcher.dispatch.return_value = jnp.array([1.0])

    handler = type_handlers.ArrayHandler(dispatcher=mock_dispatcher)
    with mock.patch.object(jnp, 'copy', wraps=jnp.copy) as mock_copy:
      futures = await handler.serialize([arr], [info])
      for f in futures:
        f.result()

    # The on-device copy is transferred explicitly, so that it can be released
    # before the write completes; only the host arrays are dispatched.
    self.assertEqual(mock_copy.call_count, 1)
    self.assertEqual(mock_dispatcher.device_to_host.call_count, 1)
    (transferred,), _ = mock_dispatcher.device_to_host.call_args
    self.assertLen(transferred, 1)
    self.assertIsNot(transferred[0], arr)
    self.assertIs(
        mock_dispatcher.dispatch.call_args.kwargs['input_arrays'],
        arrays_on_host,
    )

  @parameterized.parameters(False, True)
  async def test_dispatcher_selects_single_replicas_when_balanced(
      self, copy_device_arrays_for_async_transfer: bool
  ):
    mesh, arrays = self._make_arrays_on_two_replicas()
    num_data = mesh.shape['data']
    infos = [
        self._get_param_info(
            f'a{i}',
            copy_device_arrays_for_async_transfer=(
                copy_device_arrays_for_async_transfer
            ),
        )
        for i in range(len(arrays))
    ]
    mock_dispatcher = self._make_mock_dispatcher()

    handler = type_handlers.ArrayHandler(
        dispatcher=mock_dispatcher,
        use_replica_parallel=False,
        balance_arrays_across_replicas=True,
    )
    with mock.patch.object(jnp, 'copy', wraps=jnp.copy) as mock_copy:
      futures = await handler.serialize(arrays, infos)
      for f in futures:
        f.result()

    self.assertEqual(
        mock_copy.call_count,
        len(arrays) if copy_device_arrays_for_async_transfer else 0,
    )
    if copy_device_arrays_for_async_transfer:
      for call in mock_copy.call_args_list:
        copied_arr = call.args[0]
        self.assertLen(copied_arr.sharding.device_set, num_data)

    self.assertEqual(mock_dispatcher.device_to_host.call_count, 1)
    (transferred,), _ = mock_dispatcher.device_to_host.call_args
    self.assertLen(transferred, 2)
    self.assertEqual(
        transferred[0].sharding.device_set,
        set(mesh.devices[0].flatten()),
    )
    self.assertEqual(
        transferred[1].sharding.device_set,
        set(mesh.devices[1].flatten()),
    )
    # The two arrays are on disjoint replica device sets, so they are
    # dispatched in two separate groups.
    self.assertEqual(mock_dispatcher.dispatch.call_count, 2)
    # A worker primary host is only elected for dispatchers that run the save
    # on the TPU workers of a single controller, which this one does not.
    for call in mock_dispatcher.dispatch.call_args_list:
      self.assertEqual(call.kwargs['func_kwargs']['primary_host'], 0)

  async def test_dispatcher_keeps_worker_array_metadata_when_no_replica_selected(
      self,
  ):
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('x',))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x'))
    arr = jax.device_put(
        np.arange(jax.device_count(), dtype=np.float32), sharding
    )
    info = self._get_param_info('a0')
    store = array_metadata_store_lib.Store(primary_host=1)
    mock_dispatcher = self._make_mock_dispatcher()

    handler = type_handlers.ArrayHandler(
        dispatcher=mock_dispatcher,
        primary_host=1,
        use_replica_parallel=False,
        balance_arrays_across_replicas=True,
        array_metadata_store=store,
    )
    futures = await handler.serialize([arr], [info])
    for f in futures:
      f.result()

    self.assertEqual(mock_dispatcher.dispatch.call_count, 1)
    func_kwargs = mock_dispatcher.dispatch.call_args.kwargs['func_kwargs']
    self.assertNotIn('replica_ids', func_kwargs)
    self.assertEqual(func_kwargs['primary_host'], 1)
    self.assertIs(func_kwargs['array_metadata_store'], store)

  @parameterized.parameters(
      jax.sharding.AxisType.Auto,
      jax.sharding.AxisType.Explicit,
  )
  async def test_dispatcher_selects_single_replicas_when_balanced_with_active_mesh(
      self, axis_type: jax.sharding.AxisType
  ):
    mesh, arrays = self._make_arrays_on_two_replicas(
        axis_types=(axis_type, axis_type)
    )
    num_data = mesh.shape['data']
    infos = [
        self._get_param_info(
            f'a{i}', copy_device_arrays_for_async_transfer=True
        )
        for i in range(len(arrays))
    ]
    mock_dispatcher = self._make_mock_dispatcher()

    handler = type_handlers.ArrayHandler(
        dispatcher=mock_dispatcher,
        use_replica_parallel=False,
        balance_arrays_across_replicas=True,
    )
    with jax.set_mesh(mesh):
      with mock.patch.object(jnp, 'copy', wraps=jnp.copy) as mock_copy:
        futures = await handler.serialize(arrays, infos)
        for f in futures:
          f.result()
      self.assertEqual(jax.sharding.get_mesh(), mesh)

    self.assertLen(mock_copy.call_args_list, len(arrays))
    for call in mock_copy.call_args_list:
      self.assertLen(call.args[0].sharding.device_set, num_data)
    self.assertEqual(mock_dispatcher.device_to_host.call_count, 1)
    self.assertEqual(mock_dispatcher.dispatch.call_count, 2)

  @parameterized.parameters(None, 0, 1)
  async def test_dispatcher_writes_array_metadata_on_controller_when_balanced(
      self,
      store_primary_host: int | None,
  ):
    num_data = jax.device_count() // 2
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape((2, num_data)),
        ('replica', 'data'),
    )
    sharded_spec = jax.sharding.PartitionSpec(None, 'data')
    replicated_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec()
    )
    dev_arr_0 = test_utils.create_sharded_array(
        np.arange(4 * num_data, dtype=np.float32).reshape((4, num_data)),
        mesh,
        sharded_spec,
    )
    dev_arr_1 = test_utils.create_sharded_array(
        np.arange(2 * num_data, dtype=np.float32).reshape((2, num_data)) + 10,
        mesh,
        sharded_spec,
    )
    prng_key = jax.random.key(jnp.array(7, device=replicated_sharding))
    pinned_arr = jax.device_put(
        dev_arr_0, dev_arr_0.sharding.with_memory_kind('pinned_host')
    )
    values = [dev_arr_0, dev_arr_1, prng_key, pinned_arr]

    bal_dir = self.directory / f'balanced_with_store_{store_primary_host}'
    ref_dir = self.directory / f'reference_with_store_{store_primary_host}'
    bal_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    bal_infos = [
        get_param_info(f'p{i}', bal_dir).replace(
            keypath=(jax.tree_util.DictKey(f'p{i}'),)
        )
        for i in range(len(values))
    ]
    ref_infos = [
        get_param_info(f'p{i}', ref_dir).replace(
            keypath=(jax.tree_util.DictKey(f'p{i}'),)
        )
        for i in range(len(values))
    ]
    for info in [*bal_infos, *ref_infos]:
      (info.parent_dir / info.name).mkdir(parents=True, exist_ok=True)

    # Workers receive `array_metadata_store=None` when single-replica selection
    # is active, so the controller must create `array_metadatas/` itself even
    # when `store_primary_host` is non-zero (e.g. `1`). Otherwise its write
    # times out waiting for the primary host to create the directory.
    bal_store = array_metadata_store_lib.Store(
        primary_host=store_primary_host, write_timeout_secs=10
    )
    ref_store = array_metadata_store_lib.Store(primary_host=None)
    mock_dispatcher = self._make_mock_dispatcher()

    bal_handler = type_handlers.ArrayHandler(
        dispatcher=mock_dispatcher,
        primary_host=store_primary_host,
        use_replica_parallel=False,
        balance_arrays_across_replicas=True,
        array_metadata_store=bal_store,
    )
    futures = await bal_handler.serialize(values, bal_infos)
    for f in futures:
      f.result()

    self.assertGreaterEqual(mock_dispatcher.dispatch.call_count, 2)
    for call in mock_dispatcher.dispatch.call_args_list:
      self.assertIsNone(call.kwargs['func_kwargs']['array_metadata_store'])

    ref_handler = type_handlers.ArrayHandler(
        use_replica_parallel=False,
        balance_arrays_across_replicas=False,
        array_metadata_store=ref_store,
    )
    ref_futures = await ref_handler.serialize(values, ref_infos)
    for f in ref_futures:
      f.result()

    proc_idx = multihost.process_index()
    bal_metadatas = await bal_store.read(bal_dir, process_index=proc_idx)
    ref_metadatas = await ref_store.read(ref_dir, process_index=proc_idx)
    self.assertIsNotNone(bal_metadatas)
    self.assertIsNotNone(ref_metadatas)
    assert isinstance(bal_metadatas, list)
    assert isinstance(ref_metadatas, list)
    self.assertLen(bal_metadatas, len(values))
    self.assertIsNotNone(bal_metadatas[2].ext_metadata)
    self.assertEqual(
        [
            (m.param_name, m.write_shape, m.chunk_shape, m.ext_metadata)
            for m in bal_metadatas
        ],
        [
            (m.param_name, m.write_shape, m.chunk_shape, m.ext_metadata)
            for m in ref_metadatas
        ],
    )

  def test_group_by_device_list(self):
    devices = jax.devices()[:2]
    d0 = devices[0]
    mesh_fwd = jax.sharding.Mesh(np.asarray(devices), ('x',))
    mesh_rev = jax.sharding.Mesh(np.asarray(list(reversed(devices))), ('x',))
    mesh_single = jax.sharding.Mesh(np.asarray([d0]), ('x',))
    arr_fwd = jax.device_put(
        np.arange(4, dtype=np.float32),
        jax.sharding.NamedSharding(mesh_fwd, jax.sharding.PartitionSpec('x')),
    )
    arr_rev = jax.device_put(
        np.arange(4, dtype=np.float32),
        jax.sharding.NamedSharding(mesh_rev, jax.sharding.PartitionSpec('x')),
    )
    arr_mesh_d0 = jax.device_put(
        np.arange(4, dtype=np.float32),
        jax.sharding.NamedSharding(
            mesh_single, jax.sharding.PartitionSpec('x')
        ),
    )
    arr_single_d0 = jax.device_put(
        np.arange(4, dtype=np.float32), make_single_device_sharding(d0)
    )

    infos = tuple(self._get_param_info(f'p{i}') for i in range(2))
    args = (SaveArgs(), SaveArgs())

    # Single group returns the original sequences without copying.
    single_arrays = (arr_fwd, arr_fwd)
    single_rids = (0, 0)
    single_groups = jax_array_handlers._group_by_device_list(
        infos, args, single_arrays, single_rids
    )
    self.assertLen(single_groups, 1)
    self.assertIs(single_groups[0][0], infos)
    self.assertIs(single_groups[0][1], args)
    self.assertIs(single_groups[0][2], single_arrays)
    self.assertIs(single_groups[0][3], single_rids)

    # Same device set in different mesh orders splits into separate groups.
    split_groups = jax_array_handlers._group_by_device_list(
        infos, args, [arr_fwd, arr_rev], [0, 1]
    )
    self.assertLen(split_groups, 2)
    self.assertEqual([g[3] for g in split_groups], [[0], [1]])

    # SingleDeviceSharding and a 1-device Mesh over the same device share a
    # group.
    merged_groups = jax_array_handlers._group_by_device_list(
        infos, args, [arr_mesh_d0, arr_single_d0], [0, 0]
    )
    self.assertLen(merged_groups, 1)
    self.assertLen(merged_groups[0][2], 2)


class PlaceholderHandlerTest(
    parameterized.TestCase, unittest.IsolatedAsyncioTestCase
):
  """Test class."""

  async def test_deserialize(self):
    handler = type_handlers.PlaceholderHandler()
    values = [PLACEHOLDER, PLACEHOLDER]
    path = epath.Path(self.create_tempdir().full_path)
    param_infos = [
        get_param_info(
            str(i),
            path,
        )
        for i in range(len(values))
    ]
    restored = await handler.deserialize(param_infos)
    self.assertListEqual(restored, values)


class SingleReplicaArrayHandlerArgsTest(
    unittest.IsolatedAsyncioTestCase, parameterized.TestCase
):

  @parameterized.named_parameters(
      ('missing', None, 'Must provide ArrayRestoreArgs'),
      ('empty', [], 'mismatched lengths'),
      (
          'mismatched',
          [ArrayRestoreArgs(), ArrayRestoreArgs()],
          'mismatched lengths',
      ),
      ('unsupported', [types.RestoreArgs()], 'Must provide `ArrayRestoreArgs`'),
      (
          'single_replica_without_sharding',
          [SingleReplicaArrayRestoreArgs()],
          'Must provide `sharding`',
      ),
  )
  async def test_invalid_args(self, args, message):
    handler = type_handlers.SingleReplicaArrayHandler()
    with self.assertRaisesRegex(ValueError, message):
      await handler.deserialize(
          [ParamInfo(name='array', parent_dir=epath.Path('.'))], args
      )

  async def test_empty_batch(self):
    handler = type_handlers.SingleReplicaArrayHandler()
    with self.assertRaisesRegex(ValueError, 'input of length 0'):
      await handler.deserialize([], [])


@dataclasses.dataclass
class SingleReplicaTestConfig:
  mesh: jax.sharding.Mesh
  np_arrays: list[np.ndarray]
  partition_specs: list[jax.sharding.PartitionSpec]
  replica_axis_index: int = 0
  primary_replica_id: int = 0
  is_ocdbt: bool = True
  set_memory_limit: Optional[str] = None
  use_replica_parallel: bool = True
  enable_write_sharding_file: bool = True
  array_metadata_store: array_metadata_store_lib.Store | None = None
  active_mesh_on_restore: bool = False
  standard_array_indices: tuple[int, ...] = ()

  @property
  def arrays(self) -> list[jax.Array]:
    assert len(self.np_arrays) == len(self.partition_specs)
    return [
        test_utils.create_sharded_array(arr, self.mesh, pspec)
        for arr, pspec in zip(self.np_arrays, self.partition_specs)
    ]

  def restore_args(self, arrays: list[jax.Array]) -> list[ArrayRestoreArgs]:
    return [
        ArrayRestoreArgs(sharding=arr.sharding, global_shape=arr.shape)
        if i in self.standard_array_indices
        else test_utils.create_single_replica_restore_args(
            arr, self.mesh, axes
        )
        for i, (arr, axes) in enumerate(zip(arrays, self.partition_specs))
    ]


class SingleReplicaArrayHandlerTest(
    unittest.IsolatedAsyncioTestCase,
    multiprocess_test.MultiProcessTest,
    parameterized.TestCase,
):
  """Test class."""

  def setUp(self):
    super().setUp()

    self.directory = epath.Path(
        self.create_tempdir(name='type_handler_test').full_path
    )
    assert jax.device_count() == 8
    assert jax.process_count() == 2

    test_utils.set_tensorstore_driver_for_test()

    test_utils.sync_global_processes(
        'SingleReplicaArrayHandlerTest:setup_complete'
    )

  def tearDown(self):
    test_utils.sync_global_processes(
        'SingleReplicaArrayHandlerTest:tests_complete'
    )
    super().tearDown()

  def test_physical_read_spec_translates_prng_keys(self):
    # Arrange
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape((2, 4)), ('x', 'y')
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x'))
    key_dtype = jax.random.key(0).dtype
    arg = SingleReplicaArrayRestoreArgs(
        sharding=sharding, global_shape=(4,), dtype=key_dtype
    )
    key_data = jax.eval_shape(
        jax.random.key_data, jax.ShapeDtypeStruct((4,), key_dtype)
    )

    # Act
    shape, dtype, read_sharding = jax_array_handlers._physical_read_spec(
        arg, sharding
    )

    # Assert
    self.assertEqual(shape, key_data.shape)
    self.assertEqual(dtype, key_data.dtype)
    self.assertEqual(
        read_sharding,
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('x', None)),
    )

  def get_2d_arrays(
      self, array_size: int
  ) -> tuple[list[np.ndarray], list[jax.sharding.PartitionSpec]]:
    return [
        np.arange(array_size * 8).reshape((8, array_size)) * 1,
        np.arange(array_size * 16).reshape((16, array_size)) * 2,
        np.arange(2 * array_size * 8).reshape((8 * 2, array_size)) * 3,
        np.arange(3 * array_size * 16).reshape((16, 3 * array_size)) * 4,
    ], [
        jax.sharding.PartitionSpec(None, 'y'),
        jax.sharding.PartitionSpec(None, 'y'),
        jax.sharding.PartitionSpec(None, 'y'),
        jax.sharding.PartitionSpec(None, 'y'),
    ]

  def validate_values(self, restored, values):
    if not isinstance(type(restored), tuple):
      restored = tuple(restored)
    test_utils.assert_tree_equal(self, restored, tuple(values))

  async def single_replica_serialize_deserialize(
      self,
      config: SingleReplicaTestConfig,
  ):
    """Test single replica serialize and deserialize."""
    arrays = config.arrays
    mesh = config.mesh
    replica_axis_index = config.replica_axis_index
    primary_replica_id = config.primary_replica_id
    is_ocdbt = config.is_ocdbt
    set_memory_limit = config.set_memory_limit

    if not (replica_axis_index == 0 or replica_axis_index == 1):
      raise ValueError(
          f'Unsupported replica_axis_index: {replica_axis_index}. '
          'Can be 0 or 1.'
      )
    ts_context = ts_utils.get_ts_context(use_ocdbt=is_ocdbt)

    directory = epath.Path(
        self.multiprocess_create_tempdir(
            name=f'type_handler_test_w_memory_limit_{primary_replica_id}'
        )
    )
    param_infos = [
        get_param_info(
            str(i), directory, is_ocdbt=is_ocdbt, ts_context=ts_context
        )
        for i in range(len(arrays))
    ]
    if set_memory_limit is None:
      broadcast_memory_limit = None
    else:
      mem_per_leafs = [multislice.get_leaf_memory_per_device(a) for a in arrays]
      if set_memory_limit == 'half':
        broadcast_memory_limit = sum(mem_per_leafs) // 2
      elif set_memory_limit == 'leaf':
        mem_per_leafs.sort()
        # pick memory limit between the largest and second largest leaf sizes
        memory_offset = (mem_per_leafs[-1] - mem_per_leafs[-2]) // 2
        broadcast_memory_limit = mem_per_leafs[-1] - memory_offset
      else:
        raise ValueError(
            f'Unknown value for set_memory_limit: {set_memory_limit}. '
            'Can be None, `half` or `leaf`'
        )

    handler = type_handlers.SingleReplicaArrayHandler(
        replica_axis_index=replica_axis_index,
        primary_replica_id=primary_replica_id,
        broadcast_memory_limit_bytes=broadcast_memory_limit,
        use_replica_parallel=config.use_replica_parallel,
        min_slice_bytes_for_replica_parallel=None,
        enable_write_sharding_file=config.enable_write_sharding_file,
        array_metadata_store=config.array_metadata_store,
    )
    await _create_param_save_dirs(param_infos)  # Does nothing if is_ocdbt=True.
    commit_futures = await handler.serialize(arrays, param_infos)

    for f in commit_futures:
      f.result()
    test_utils.sync_global_processes('SingleReplicaArrayHandlerTest:serialized')
    if is_ocdbt:
      if multihost.process_index() == 0:
        await ocdbt_utils.merge_ocdbt_per_process_files(
            directory, ts_context=ts_context, use_zarr3=False
        )
      test_utils.sync_global_processes('merge_ocdbt_complete')

    restore_args = config.restore_args(arrays)
    num_replicas = mesh.devices.shape[replica_axis_index]
    with mock.patch.object(
        multislice, 'slice_count', return_value=num_replicas
    ):
      if config.active_mesh_on_restore:
        if hasattr(jax, 'set_mesh'):
          with jax.set_mesh(mesh):
            restored = await handler.deserialize(param_infos, restore_args)
        else:
          with mesh:
            restored = await handler.deserialize(param_infos, restore_args)
      else:
        restored = await handler.deserialize(param_infos, restore_args)
    test_utils.sync_global_processes(
        'SingleReplicaArrayHandlerTest:deserialization_complete'
    )
    self.validate_values(restored, arrays)

    # Check the metadata reported by the handler is as expected.
    metadatas = await handler.metadata(param_infos)
    self.assertListEqual(
        [m.shape for m in metadatas], [a.shape for a in arrays]
    )
    self.assertListEqual(
        [m.dtype for m in metadatas], [a.dtype for a in arrays]
    )
    # Storage metadata.
    chunk_shapes = []
    for m in metadatas:
      assert m.storage is not None
      chunk_shapes.append(m.storage.chunk_shape)
    expected_chunk_shapes = [
        test_utils.get_expected_chunk_shape(
            a,
            use_replica_parallel=config.use_replica_parallel,
            min_slice_bytes_for_replica_parallel=None,
        )
        for a in arrays
    ]
    self.assertListEqual(
        chunk_shapes,
        expected_chunk_shapes,
    )

    test_utils.sync_global_processes('done with a single test')

  @parameterized.parameters(True, False)
  async def test_single_replica_serialize_deserialize_no_ocdbt(
      self, use_replica_parallel
  ):
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape(2, 4), ('x', 'y')
    )
    arrays = [np.arange(64).reshape(8, 8)]
    mesh_axes = [jax.sharding.PartitionSpec(None, 'y')]
    config = SingleReplicaTestConfig(
        mesh=mesh,
        np_arrays=arrays,
        partition_specs=mesh_axes,
        is_ocdbt=False,
        use_replica_parallel=use_replica_parallel,
    )
    await self.single_replica_serialize_deserialize(config)

  @parameterized.product(
      standard_array_indices=((0, 2), (1, 3), (0, 1, 2, 3)),
      primary_replica_id=(0, 1),
      is_ocdbt=(True, False),
  )
  async def test_mixed_restore_args(
      self, standard_array_indices, primary_replica_id, is_ocdbt
  ):
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape(2, 4), ('x', 'y')
    )
    arrays = [
        np.arange(64, dtype=np.int64).reshape(8, 8),
        np.arange(128, dtype=np.float32).reshape(16, 8) * 2,
        np.arange(128, dtype=np.float32).reshape(8, 16) * 3,
        np.arange(256, dtype=np.float64).reshape(16, 16) * 4,
    ]
    mesh_axes = [
        jax.sharding.PartitionSpec('x', 'y')
        if i in standard_array_indices
        else jax.sharding.PartitionSpec(None, 'y')
        for i in range(len(arrays))
    ]
    config = SingleReplicaTestConfig(
        mesh=mesh,
        np_arrays=arrays,
        partition_specs=mesh_axes,
        primary_replica_id=primary_replica_id,
        is_ocdbt=is_ocdbt,
        standard_array_indices=standard_array_indices,
    )
    await self.single_replica_serialize_deserialize(config)

  @parameterized.product(
      mesh_shape=((2, 4), (2, 2, 2)),
      primary_replica_id=(0, 1),
  )
  async def test_single_replica_serialize_deserialize(
      self,
      mesh_shape,
      primary_replica_id,
  ):
    assert len(mesh_shape) == 2 or len(mesh_shape) == 3
    axis_names = ('x', 'y') if len(mesh_shape) == 2 else ('x', 'y', 'z')
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape(mesh_shape), axis_names
    )
    arrays = [
        np.arange(64).reshape(8, 8),
        np.arange(32),
        np.asarray(42),
    ]
    mesh_axes = [
        jax.sharding.PartitionSpec(None, 'y'),
        jax.sharding.PartitionSpec(None),
        jax.sharding.PartitionSpec(),
    ]
    if len(mesh_shape) == 3:
      arrays.append(np.arange(64).reshape(4, 4, 4))
      mesh_axes.append(jax.sharding.PartitionSpec(None, 'y', 'z'))
    config = SingleReplicaTestConfig(
        mesh=mesh,
        np_arrays=arrays,
        partition_specs=mesh_axes,
        primary_replica_id=primary_replica_id,
    )
    await self.single_replica_serialize_deserialize(config)

  @parameterized.product(
      ici_dcn_mesh_shapes=(((4, 1), (1, 2)), ((2, 1, 2), (1, 2, 1))),
      primary_replica_id=(0, 1),
  )
  async def test_single_replica_serialize_deserialize_replica_axis_one(
      self,
      ici_dcn_mesh_shapes,
      primary_replica_id,
  ):
    ici_mesh_shape, dcn_mesh_shape = ici_dcn_mesh_shapes
    mesh_devices = mesh_utils.create_hybrid_device_mesh(
        ici_mesh_shape, dcn_mesh_shape, process_is_granule=True
    )
    mesh_shape = mesh_devices.shape
    assert len(mesh_shape) == 2 or len(mesh_shape) == 3
    axis_names = ('x', 'y') if len(mesh_shape) == 2 else ('x', 'y', 'z')
    mesh = jax.sharding.Mesh(mesh_devices, axis_names)
    arrays = [
        np.arange(64).reshape(8, 8),
        np.arange(32),
        np.asarray(42),
    ]
    mesh_axes = [
        jax.sharding.PartitionSpec('x', None),
        jax.sharding.PartitionSpec(None),
        jax.sharding.PartitionSpec(),
    ]
    if len(mesh_shape) == 3:
      arrays.append(np.arange(64).reshape(4, 4, 4))
      mesh_axes.append(jax.sharding.PartitionSpec('x', None, 'z'))
    config = SingleReplicaTestConfig(
        mesh=mesh,
        np_arrays=arrays,
        partition_specs=mesh_axes,
        primary_replica_id=primary_replica_id,
        replica_axis_index=1,
    )
    await self.single_replica_serialize_deserialize(config)

  @parameterized.parameters(0, 1)
  async def test_single_replica_deserialize_under_active_mesh(
      self, primary_replica_id
  ):
    if len(jax.devices()) < 2:
      self.skipTest('Need at least 2 devices for this test')

    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape(2, len(jax.devices()) // 2),
        ('x', 'y'),
    )
    arrays = [np.arange(64).reshape(8, 8)]
    mesh_axes = [jax.sharding.PartitionSpec(None, 'y')]
    config = SingleReplicaTestConfig(
        mesh=mesh,
        np_arrays=arrays,
        partition_specs=mesh_axes,
        is_ocdbt=False,
        active_mesh_on_restore=True,
        primary_replica_id=primary_replica_id,
    )
    await self.single_replica_serialize_deserialize(config)

  @parameterized.named_parameters(
      dict(
          testcase_name='four_replicas_2d',
          device_indices=[[0, 1], [2, 3], [4, 5], [6, 7]],
          primary_replica_id=1,
      ),
      dict(
          testcase_name='interleaved_hosts_2x4',
          device_indices=[[0, 2, 4, 6], [1, 3, 5, 7]],
          primary_replica_id=1,
      ),
      dict(
          testcase_name='host0_in_both_host1_in_primary',
          device_indices=[[0, 2], [1, 4]],
          primary_replica_id=1,
      ),
      dict(
          testcase_name='host0_in_both_primary_wholly_on_host0',
          device_indices=[[0, 4], [1, 2]],
          primary_replica_id=1,
      ),
  )
  async def test_single_replica_serialize_deserialize_host_spanning_replicas(
      self,
      device_indices,
      primary_replica_id,
  ):
    devices = jax.devices()
    mesh_devices = np.array(
        [[devices[i] for i in row] for row in device_indices]
    )
    mesh = jax.sharding.Mesh(mesh_devices, ('x', 'y'))
    arrays = [
        np.arange(1, 65).reshape(8, 8),
        np.arange(1, 33),
    ]
    mesh_axes = [
        jax.sharding.PartitionSpec(None, 'y'),
        jax.sharding.PartitionSpec(None),
    ]
    config = SingleReplicaTestConfig(
        mesh=mesh,
        np_arrays=arrays,
        partition_specs=mesh_axes,
        primary_replica_id=primary_replica_id,
    )
    await self.single_replica_serialize_deserialize(config)

  async def test_validate_sharding_not_named_sharding_throws_error(self):
    with self.assertRaisesRegex(
        type_handlers.InvalidShardingError,
        'The provided sharding is not a NamedSharding',
    ):
      jax_array_handlers._validate_sharding_and_get_primary_replica_processes(
          replica_axis_index=0,
          primary_replica_id=0,
          sharding=make_single_device_sharding(jax.devices()[0]),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='full_mesh_axis_0',
          devices_slice=slice(None),
          mesh_shape=(1, 8),
          replica_axis_index=0,
      ),
      dict(
          testcase_name='submesh_axis_0',
          devices_slice=slice(0, 4),
          mesh_shape=(1, 4),
          replica_axis_index=0,
      ),
      dict(
          testcase_name='submesh_axis_1',
          devices_slice=slice(0, 4),
          mesh_shape=(4, 1),
          replica_axis_index=1,
      ),
  )
  async def test_validate_sharding_all_devices_in_primary_replica_throws_error(
      self,
      devices_slice,
      mesh_shape,
      replica_axis_index,
  ):
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()[devices_slice]).reshape(mesh_shape),
        ('x', 'y'),
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    with self.assertRaisesRegex(
        type_handlers.InvalidShardingError,
        'All devices are in the primary replica',
    ):
      jax_array_handlers._validate_sharding_and_get_primary_replica_processes(
          replica_axis_index=replica_axis_index,
          primary_replica_id=0,
          sharding=sharding,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='direct_axis_0',
          replica_axis_index=0,
          spec=jax.sharding.PartitionSpec('x', 'y'),
      ),
      dict(
          testcase_name='tuple_axis_0',
          replica_axis_index=0,
          spec=jax.sharding.PartitionSpec(('x', 'y')),
      ),
      dict(
          testcase_name='direct_axis_1',
          replica_axis_index=1,
          spec=jax.sharding.PartitionSpec('x', 'y'),
      ),
      dict(
          testcase_name='tuple_axis_1',
          replica_axis_index=1,
          spec=jax.sharding.PartitionSpec(None, ('x', 'y')),
      ),
  )
  async def test_validate_sharding_replica_axis_in_spec_throws_error(
      self,
      replica_axis_index,
      spec,
  ):
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape(2, 4), ('x', 'y')
    )
    sharding = jax.sharding.NamedSharding(mesh, spec)
    with self.assertRaisesRegex(
        type_handlers.InvalidShardingError,
        'must not be present in sharding.spec',
    ):
      jax_array_handlers._validate_sharding_and_get_primary_replica_processes(
          replica_axis_index=replica_axis_index,
          primary_replica_id=0,
          sharding=sharding,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='fully_replicated',
          mesh_shape=(2, 4),
          axis_names=('x', 'y'),
          spec=jax.sharding.PartitionSpec(),
      ),
      dict(
          testcase_name='sharded_on_non_replica_axis',
          mesh_shape=(2, 4),
          axis_names=('x', 'y'),
          spec=jax.sharding.PartitionSpec(None, 'y'),
      ),
      dict(
          testcase_name='sharded_on_non_replica_tuple_axes',
          mesh_shape=(2, 2, 2),
          axis_names=('x', 'y', 'z'),
          spec=jax.sharding.PartitionSpec(None, ('y', 'z')),
      ),
  )
  async def test_validate_sharding_success(
      self,
      mesh_shape,
      axis_names,
      spec,
  ):
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape(mesh_shape), axis_names
    )
    sharding = jax.sharding.NamedSharding(mesh, spec)
    pids = (
        jax_array_handlers._validate_sharding_and_get_primary_replica_processes(
            replica_axis_index=0,
            primary_replica_id=0,
            sharding=sharding,
        )
    )
    self.assertEqual(pids, {0})

  async def test_single_replica_half_memory_limit(self):
    """Test setting memory limit for broadcasting to be half of pytree size."""
    array_size = 16000
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape(2, 4), ('x', 'y')
    )
    arrays, mesh_axes = self.get_2d_arrays(array_size)
    config = SingleReplicaTestConfig(
        mesh=mesh,
        np_arrays=arrays,
        partition_specs=mesh_axes,
        set_memory_limit='half',
    )
    await self.single_replica_serialize_deserialize(config)

  async def test_leaf_larger_than_memory_limit(self):
    """Test setting memory limit to be smaller than the largest leaf size."""
    array_size = 16000
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape(2, 4), ('x', 'y')
    )
    arrays, mesh_axes = self.get_2d_arrays(array_size)
    config = SingleReplicaTestConfig(
        mesh=mesh,
        np_arrays=arrays,
        partition_specs=mesh_axes,
        set_memory_limit='leaf',
    )
    await self.single_replica_serialize_deserialize(config)

  @parameterized.product(
      primary_replica_id=(0, 1),
      use_array_metadata_store=(True, False),
      is_ocdbt=(True, False),
  )
  async def test_single_replica_serialize_deserialize_prng_keys(
      self,
      primary_replica_id: int,
      use_array_metadata_store: bool,
      is_ocdbt: bool,
  ):
    mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()).reshape(2, 4), ('x', 'y')
    )

    def _make_sharded_prng_key(
        seed: int,
        shape: tuple[int, ...],
        pspec: jax.sharding.PartitionSpec,
        impl: str,
    ) -> jax.Array:
      key = jax.random.key(seed, impl=impl)
      if shape:
        key = jax.random.split(key, num=shape)
      raw_key_data = np.asarray(jax.random.key_data(key))
      trailing = (None,) * (raw_key_data.ndim - len(shape))
      physical_pspec = jax.sharding.PartitionSpec(*pspec, *trailing)
      sharded_key_data = test_utils.create_sharded_array(
          raw_key_data, mesh, physical_pspec
      )
      return jax.random.wrap_key_data(sharded_key_data, impl=impl)

    regular_pspec = jax.sharding.PartitionSpec(None, 'y')
    regular_arr = test_utils.create_sharded_array(
        np.arange(64, dtype=np.int32).reshape(8, 8), mesh, regular_pspec
    )
    bool_arr = test_utils.create_sharded_array(
        (np.arange(64).reshape(8, 8) % 2 == 0).astype(np.bool_),
        mesh,
        regular_pspec,
    )
    int8_arr = test_utils.create_sharded_array(
        np.arange(64, dtype=np.int8).reshape(8, 8), mesh, regular_pspec
    )
    scalar_threefry_pspec = jax.sharding.PartitionSpec()
    scalar_threefry_key = _make_sharded_prng_key(
        1, (), scalar_threefry_pspec, 'threefry2x32'
    )
    scalar_rbg_pspec = jax.sharding.PartitionSpec()
    scalar_rbg_key = _make_sharded_prng_key(2, (), scalar_rbg_pspec, 'rbg')
    sharded_1d_pspec = jax.sharding.PartitionSpec(None)
    sharded_1d_key = _make_sharded_prng_key(
        3, (4,), sharded_1d_pspec, 'threefry2x32'
    )
    sharded_2d_pspec = jax.sharding.PartitionSpec(None, 'y')
    sharded_2d_key = _make_sharded_prng_key(
        4, (2, 4), sharded_2d_pspec, 'rbg'
    )
    legacy_pspec = jax.sharding.PartitionSpec(None)
    legacy_key = test_utils.create_sharded_array(
        np.asarray(jax.random.PRNGKey(5)), mesh, legacy_pspec
    )

    arrays = [
        regular_arr,
        bool_arr,
        int8_arr,
        scalar_threefry_key,
        scalar_rbg_key,
        sharded_1d_key,
        sharded_2d_key,
        legacy_key,
    ]
    mesh_axes = [
        regular_pspec,
        regular_pspec,
        regular_pspec,
        scalar_threefry_pspec,
        scalar_rbg_pspec,
        sharded_1d_pspec,
        sharded_2d_pspec,
        legacy_pspec,
    ]

    ts_context = ts_utils.get_ts_context(use_ocdbt=is_ocdbt)
    directory = epath.Path(
        self.multiprocess_create_tempdir(
            name=(
                f'prng_key_test_{primary_replica_id}_'
                f'{use_array_metadata_store}_{is_ocdbt}'
            )
        )
    )
    param_infos = [
        get_param_info(
            f'param_{i}', directory, is_ocdbt=is_ocdbt, ts_context=ts_context
        )
        for i in range(len(arrays))
    ]
    store = (
        array_metadata_store_lib.Store() if use_array_metadata_store else None
    )
    handler = type_handlers.SingleReplicaArrayHandler(
        replica_axis_index=0,
        primary_replica_id=primary_replica_id,
        array_metadata_store=store,
    )
    await _create_param_save_dirs(param_infos)
    commit_futures = await handler.serialize(arrays, param_infos)
    for f in commit_futures:
      f.result()
    test_utils.sync_global_processes(
        'SingleReplicaArrayHandlerTest:prng_serialized'
    )
    if is_ocdbt:
      if multihost.process_index() == 0:
        await ocdbt_utils.merge_ocdbt_per_process_files(
            directory, ts_context=ts_context, use_zarr3=False
        )
      test_utils.sync_global_processes(
          'SingleReplicaArrayHandlerTest:prng_merge_ocdbt_complete'
      )

    restore_args = [
        test_utils.create_single_replica_restore_args(arr, mesh, axes)
        for arr, axes in zip(arrays, mesh_axes)
    ]
    num_replicas = mesh.devices.shape[0]
    with mock.patch.object(
        multislice, 'slice_count', return_value=num_replicas
    ):
      restored = await handler.deserialize(param_infos, restore_args)
    test_utils.sync_global_processes(
        'SingleReplicaArrayHandlerTest:prng_deserialized'
    )

    self.validate_values(restored, arrays)
    for restored_arr, expected_arr in zip(restored, arrays):
      self.assertEqual(restored_arr.shape, expected_arr.shape)
      self.assertEqual(restored_arr.dtype, expected_arr.dtype)
      self.assertEqual(restored_arr.sharding, expected_arr.sharding)

  @parameterized.product(
      key_impl=('threefry2x32', 'rbg'),
      use_array_metadata_store=(True, False),
  )
  async def test_single_replica_deserialize_prng_keys_with_dispatcher(
      self,
      key_impl: str,
      use_array_metadata_store: bool,
  ):
    if multihost.process_index() != 0:
      self.skipTest('Single-controller dispatcher test runs on process 0.')

    devices = np.asarray(jax.local_devices()).reshape(2, 2)
    mesh = jax.sharding.Mesh(devices, ('x', 'y'))
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(None, 'y')
    )
    single_replica_mesh = jax.sharding.Mesh(devices[:1], ('x', 'y'))
    single_replica_sharding = jax.sharding.NamedSharding(
        single_replica_mesh, jax.sharding.PartitionSpec(None, 'y')
    )

    key = jax.device_put(
        jax.random.split(jax.random.key(7, impl=key_impl), num=(2, 2)),
        sharding,
    )
    key_data = jax.random.key_data(key)
    single_replica_key_data = jax.device_put(
        key_data,
        jax.sharding.NamedSharding(
            single_replica_mesh,
            jax.sharding.PartitionSpec(None, 'y', None),
        ),
    )

    mock_dispatcher = mock.create_autospec(dispatchers.Dispatcher)
    dispatched_result_specs = []

    def _fake_dispatch(func, *, input_arrays=None, result_specs=None, **kwargs):
      del func, input_arrays, kwargs
      dispatched_result_specs.append(result_specs)
      return [single_replica_key_data]

    mock_dispatcher.dispatch.side_effect = _fake_dispatch

    mock_store = None
    if use_array_metadata_store:
      mock_store = mock.create_autospec(array_metadata_store_lib.Store)
      mock_store.read = mock.AsyncMock(
          return_value={
              0: [
                  ts_utils.SerializedArrayMetadata(
                      param_name='rng',
                      write_shape=key_data.shape,
                      chunk_shape=key_data.shape,
                      ext_metadata={'random_key_impl': key_impl},
                  )
              ]
          }
      )

    handler = type_handlers.SingleReplicaArrayHandler(
        replica_axis_index=0,
        primary_replica_id=0,
        dispatcher=mock_dispatcher,
        array_metadata_store=mock_store,
        thinmint_testing=True,
    )
    info = get_param_info('rng', self.directory)
    restore_arg = SingleReplicaArrayRestoreArgs(
        sharding=sharding,
        single_replica_sharding=single_replica_sharding,
        global_shape=key.shape,
        dtype=key.dtype,
    )

    [restored] = await handler.deserialize([info], [restore_arg])

    self.assertLen(dispatched_result_specs, 1)
    [spec] = dispatched_result_specs[0]
    self.assertEqual(spec.shape, key_data.shape)
    self.assertEqual(spec.dtype, key_data.dtype)
    self.assertEqual(
        spec.sharding,
        jax.sharding.NamedSharding(
            single_replica_mesh, jax.sharding.PartitionSpec(None, 'y', None)
        ),
    )
    test_utils.assert_array_equal(self, key, restored)
    self.assertEqual(restored.shape, key.shape)
    self.assertEqual(restored.dtype, key.dtype)
    self.assertEqual(restored.sharding, sharding)

    with self.assertRaisesRegex(
        ValueError,
        'Restoring with a dispatcher requires `global_shape` and `dtype`',
    ):
      await handler.deserialize(
          [info],
          [SingleReplicaArrayRestoreArgs(sharding=sharding)],
      )


class RegistryTest(parameterized.TestCase):

  def test_type_handler_registration(self):
    type_handler_registry.register_type_handler(
        jax.Array, type_handlers.SingleReplicaArrayHandler(), override=True
    )
    self.assertIsInstance(
        type_handler_registry.get_type_handler(jax.Array),
        type_handlers.SingleReplicaArrayHandler,
    )

  def test_missing_global_type_handler(self):
    self.assertRaises(
        ValueError, type_handler_registry.get_type_handler, 'unknown type'
    )

  def test_local_type_handler_registration(self):
    class TypeA:
      pass

    class TypeB:
      pass

    class MissingType:
      pass

    registry = type_handler_registry.create_type_handler_registry(
        (TypeA, type_handlers.SingleReplicaArrayHandler()),
    )

    registry.add(
        TypeB,
        type_handlers.SingleReplicaArrayHandler(),
        override=True,
    )
    self.assertIsInstance(
        registry.get(TypeA),
        type_handlers.SingleReplicaArrayHandler,
    )
    self.assertIsInstance(
        registry.get(TypeB),
        type_handlers.SingleReplicaArrayHandler,
    )
    self.assertRaises(
        ValueError,
        type_handler_registry.get_type_handler,
        TypeA,
    )
    self.assertRaises(
        ValueError,
        type_handler_registry.get_type_handler,
        TypeB,
    )
    self.assertRaises(
        ValueError,
        registry.get,
        MissingType,
    )


class _TrackedDeferredPath(atomicity.DeferredPath):

  def __init__(self):
    super().__init__()
    self.await_creation_entered = threading.Event()

  async def await_creation(self):
    self.await_creation_entered.set()
    return await super().await_creation()


class DeferredPathResolutionTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    test_utils.set_tensorstore_driver_for_test()
    self.directory = epath.Path(self.create_tempdir().full_path)
    self.param_name = 'a'

  def _make_unresolved_deferred_info(self):
    deferred = _TrackedDeferredPath()
    info = ParamInfo(
        name=self.param_name,
        parent_dir=deferred,
        is_ocdbt_checkpoint=False,
    )
    return info, deferred

  # TODO(nikhilbansall): Open source this test.


class ParamInfoTest(parameterized.TestCase):

  def test_replace_returns_copy_with_updated_field(self):
    path = epath.Path('/tmp/test')
    info = ParamInfo(name='param', parent_dir=path)
    new_info = info.replace(byte_limiter='limiter')
    self.assertEqual(new_info.byte_limiter, 'limiter')
    self.assertIsNone(info.byte_limiter)

  def test_replace_preserves_other_fields(self):
    path = epath.Path('/tmp/test')
    info = ParamInfo(
        name='param',
        parent_dir=path,
        use_compression=False,
        use_zarr3=True,
    )
    new_info = info.replace(byte_limiter='limiter')
    self.assertEqual(new_info.name, 'param')
    self.assertEqual(new_info.parent_dir, path)
    self.assertFalse(new_info.use_compression)
    self.assertEqual(new_info.compression_spec, ts_utils.NoCompression())
    self.assertTrue(new_info.use_zarr3)

  def test_compression_spec_and_use_compression_conflict(self):
    path = epath.Path('/tmp/test')
    with self.assertRaisesRegex(
        ValueError, 'Cannot specify both use_compression and compression_spec'
    ):
      ParamInfo(
          name='param',
          parent_dir=path,
          use_compression=True,
          compression_spec=ts_utils.ZstdCompression(),
      )

  def test_replace_compression_spec_and_use_compression_conflict(self):
    path = epath.Path('/tmp/test')
    info = ParamInfo(name='param', parent_dir=path)
    with self.assertRaisesRegex(
        ValueError, 'Cannot specify both use_compression and compression_spec'
    ):
      info.replace(
          use_compression=False,
          compression_spec=ts_utils.ZstdCompression(),
      )

  def test_replace_compression_spec_none_normalizes_to_default(self):
    path = epath.Path('/tmp/test')
    info = ParamInfo(name='param', parent_dir=path, use_compression=False)
    self.assertEqual(info.compression_spec, ts_utils.NoCompression())

    with self.subTest('compression_spec_none_defaults_to_zstd'):
      replaced = info.replace(compression_spec=None)
      self.assertEqual(replaced.compression_spec, ts_utils.ZstdCompression())
      self.assertTrue(replaced.use_compression)

    with self.subTest('compression_spec_none_with_use_compression_false'):
      replaced_false = info.replace(
          compression_spec=None, use_compression=False
      )
      self.assertEqual(
          replaced_false.compression_spec, ts_utils.NoCompression()
      )
      self.assertFalse(replaced_false.use_compression)

    with self.subTest('explicit_compression_spec_with_use_compression_none'):
      replaced_spec = info.replace(
          compression_spec=ts_utils.ZstdCompression(level=5),
          use_compression=None,
      )
      self.assertEqual(
          replaced_spec.compression_spec, ts_utils.ZstdCompression(level=5)
      )

  def test_replace_preserves_and_overrides_parameterized_compression_spec(self):
    path = epath.Path('/tmp/test')
    info = ParamInfo(
        name='param',
        parent_dir=path,
        compression_spec=ts_utils.ZstdCompression(level=5),
    )

    preserved = info.replace(byte_limiter='limiter')
    self.assertEqual(
        preserved.compression_spec, ts_utils.ZstdCompression(level=5)
    )
    self.assertTrue(preserved.use_compression)

    overridden = info.replace(use_compression=False)
    self.assertEqual(overridden.compression_spec, ts_utils.NoCompression())
    self.assertFalse(overridden.use_compression)
    self.assertEqual(info.compression_spec, ts_utils.ZstdCompression(level=5))

  def test_replace_updates_multiple_fields(self):
    path = epath.Path('/tmp/test')
    new_path = epath.Path('/tmp/new')
    info = ParamInfo(name='param', parent_dir=path)
    new_info = info.replace(parent_dir=new_path, use_zarr3=True)
    self.assertEqual(new_info.parent_dir, new_path)
    self.assertTrue(new_info.use_zarr3)
    self.assertEqual(info.parent_dir, path)


class RecordCompressionMetricsTest(parameterized.TestCase):

  def test_record_compression_metrics_calculation(self):
    recorded_scalars = {}

    def _mock_record_scalar(name: str, value: Any, *_args, **_kwargs):
      recorded_scalars[name] = value

    with mock.patch(
        'jax.monitoring.record_scalar', side_effect=_mock_record_scalar
    ):
      # Canonical ratio: logical / raw = 200 / 100 = 2.0
      jax_array_handlers._record_compression_metrics(
          direction=types.IoDirection.WRITE,
          logical_bytes=200,
          raw_bytes=100,
          storage_type='gcs',
      )
      self.assertEqual(
          recorded_scalars['/jax/orbax/write/worker/io/compression_ratio'], 2.0
      )

      # Read direction canonical ratio: 300 / 150 = 2.0
      recorded_scalars.clear()
      jax_array_handlers._record_compression_metrics(
          direction=types.IoDirection.READ,
          logical_bytes=300,
          raw_bytes=150,
          storage_type='gcs',
      )
      self.assertEqual(
          recorded_scalars['/jax/orbax/read/worker/io/compression_ratio'], 2.0
      )

      # Zero or negative inputs should not record
      recorded_scalars.clear()
      jax_array_handlers._record_compression_metrics(
          direction=types.IoDirection.WRITE,
          logical_bytes=0,
          raw_bytes=100,
          storage_type='gcs',
      )
      self.assertNotIn(
          '/jax/orbax/write/worker/io/compression_ratio', recorded_scalars
      )

      recorded_scalars.clear()
      jax_array_handlers._record_compression_metrics(
          direction=types.IoDirection.WRITE,
          logical_bytes=100,
          raw_bytes=0,
          storage_type='gcs',
      )
      self.assertNotIn(
          '/jax/orbax/write/worker/io/compression_ratio', recorded_scalars
      )

      # Ensure write/worker/io/compressed_gbytes is never recorded
      recorded_scalars.clear()
      jax_array_handlers._record_compression_metrics(
          direction=types.IoDirection.WRITE,
          logical_bytes=200,
          raw_bytes=100,
          storage_type='gcs',
      )
      self.assertNotIn(
          '/jax/orbax/write/worker/io/compressed_gbytes', recorded_scalars
      )

  def test_record_raw_metrics_records_compression_tags(self):
    recorded_scalars = {}
    recorded_kwargs = collections.defaultdict(list)

    def _mock_record_scalar(name: str, value: Any, *_args, **kwargs):
      recorded_scalars[name] = value
      recorded_kwargs[name].append(kwargs)

    with mock.patch(
        'jax.monitoring.record_scalar', side_effect=_mock_record_scalar
    ), mock.patch.object(
        jax_array_handlers.ts_utils,
        'get_tensorstore_raw_bytes',
        return_value=1024**3,
    ):
      # Write direction
      jax_array_handlers._record_raw_metrics(
          direction=types.IoDirection.WRITE,
          logical_bytes=2 * (1024**3),
          duration=1.0,
          storage_type='gcs',
          initial_raw_bytes=0,
      )
      self.assertEqual(
          recorded_scalars['/jax/orbax/write/worker/io/raw/gbytes'], 1.0
      )
      write_raw_kwargs = recorded_kwargs[
          '/jax/orbax/write/worker/io/raw/gbytes'
      ][0]
      self.assertEqual(write_raw_kwargs.get('compression_algorithm'), 'none')
      self.assertEqual(write_raw_kwargs.get('compression_level'), 'None')
      self.assertNotIn(
          '/jax/orbax/write/worker/io/compressed_gbytes', recorded_scalars
      )

      # Read direction
      recorded_scalars.clear()
      recorded_kwargs.clear()
      jax_array_handlers._record_raw_metrics(
          direction=types.IoDirection.READ,
          logical_bytes=2 * (1024**3),
          duration=1.0,
          storage_type='gcs',
          initial_raw_bytes=0,
      )
      self.assertEqual(
          recorded_scalars['/jax/orbax/read/worker/io/raw/gbytes'], 1.0
      )
      read_raw_kwargs = recorded_kwargs[
          '/jax/orbax/read/worker/io/raw/gbytes'
      ][0]
      self.assertEqual(read_raw_kwargs.get('compression_algorithm'), 'none')
      self.assertEqual(read_raw_kwargs.get('compression_level'), 'None')

      # Read direction with metadata
      recorded_scalars.clear()
      recorded_kwargs.clear()
      read_metadatas = [
          ts_utils.SerializedArrayMetadata(
              param_name='p',
              write_shape=(1,),
              chunk_shape=(1,),
              compression_algorithm='zstd',
              compression_level=1,
          )
      ]
      jax_array_handlers._log_io_metrics(
          direction=types.IoDirection.READ,
          logical_bytes=2 * (1024**3),
          start_time=0.0,
          parent_dir=epath.Path('gs://bucket/test'),
          initial_raw_bytes=0,
          metadatas=read_metadatas,
      )
      self.assertEqual(
          recorded_scalars['/jax/orbax/read/worker/io/raw/gbytes'], 1.0
      )
      read_kwargs = recorded_kwargs['/jax/orbax/read/worker/io/raw/gbytes'][0]
      self.assertEqual(read_kwargs.get('compression_algorithm'), 'zstd')
      self.assertEqual(read_kwargs.get('compression_level'), '1')
      self.assertEqual(
          recorded_scalars['/jax/orbax/read/worker/io/compression_ratio'], 2.0
      )
      ratio_kwargs = recorded_kwargs[
          '/jax/orbax/read/worker/io/compression_ratio'
      ][0]
      self.assertEqual(ratio_kwargs.get('compression_algorithm'), 'zstd')
      self.assertEqual(ratio_kwargs.get('compression_level'), '1')


if __name__ == '__main__':
  multiprocess_test.main()
