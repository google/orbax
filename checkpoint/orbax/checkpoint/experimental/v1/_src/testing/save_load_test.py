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

"""Class for save/load tests for V1 API."""

# pylint: disable=missing-class-docstring,protected-access,missing-function-docstring

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import threading
import time
from typing import Awaitable
from unittest import mock

from absl import flags
from absl.testing import parameterized
from etils import epath
import flax
import grain.python as pygrain
import jax
from jax import numpy as jnp
from jax.experimental import multihost_utils
import numpy as np
import optax
from orbax.checkpoint import test_utils
import orbax.checkpoint.experimental.v1 as ocp
from orbax.checkpoint.experimental.v1._src.handlers import registration
from orbax.checkpoint.experimental.v1._src.layout import checkpoint_layout
from orbax.checkpoint.experimental.v1._src.path import async_utils
from orbax.checkpoint.experimental.v1._src.path import types as path_types
from orbax.checkpoint.experimental.v1._src.saving import execution as saving_execution
from orbax.checkpoint.experimental.v1._src.synchronization import multihost
from orbax.checkpoint.experimental.v1._src.synchronization import synchronization
from orbax.checkpoint.experimental.v1._src.testing import array_utils as array_test_utils
from orbax.checkpoint.experimental.v1._src.testing import handler_utils
from orbax.checkpoint.experimental.v1._src.testing import tree_utils as tree_test_utils
from orbax.checkpoint.experimental.v1._src.tree import types as tree_types
from orbax.checkpoint.v0._src.logging import monitoring
from orbax.checkpoint.v0._src.multihost import multihost as multihost_v0
from orbax.checkpoint.v0._src.path import async_path
from orbax.checkpoint.v0._src.path import atomicity
from orbax.checkpoint.v0._src.serialization import serialization as serialization_v0
from orbax.checkpoint.v0._src.testing import multiprocess_test
from orbax.checkpoint.v0._src.tree import utils as tree_utils


FLAGS = flags.FLAGS

jax.config.update('jax_enable_x64', True)

PyTree = tree_types.PyTree
Path = path_types.Path
InvalidLayoutError = checkpoint_layout.InvalidLayoutError

create_sharded_array = array_test_utils.create_sharded_array
create_numpy_pytree = array_test_utils.create_numpy_pytree
create_sharded_pytree = array_test_utils.create_sharded_pytree
as_abstract_type = array_test_utils.as_abstract_type

STATE_CHECKPOINTABLE_KEY = checkpoint_layout.STATE_CHECKPOINTABLE_KEY
PLACEHOLDER = tree_types.PLACEHOLDER

Foo = handler_utils.Foo
Bar = handler_utils.Bar
AbstractFoo = handler_utils.AbstractFoo
AbstractBar = handler_utils.AbstractBar

ocp.handlers.register_handler(handler_utils.BazHandler)

_original_create_paths = async_utils._create_paths


async def _sleep_and_create_paths(*args, **kwargs):
  await asyncio.sleep(2)
  return await _original_create_paths(*args, **kwargs)


def _trace(events: list[tuple[str, str, str]], op: str):
  """Patches `async_path.<op>` to record (op, path, thread name)."""
  orig = getattr(async_path, op)

  async def traced(path, *args, **kwargs):
    events.append((op, str(path), threading.current_thread().name))
    return await orig(path, *args, **kwargs)

  return mock.patch.object(async_path, op, side_effect=traced)


class SaveLoadTestSuite:

  class _TestSetup(parameterized.TestCase):

    def setUp(self):
      super().setUp()

      self.directory = (
          epath.Path(self.create_tempdir(name='saving_test').full_path) / 'ckpt'
      )
      self.pytree, self.abstract_pytree = create_sharded_pytree()
      self.numpy_pytree, self.abstract_numpy_pytree = create_numpy_pytree()

      test_utils.set_tensorstore_driver_for_test()
      test_utils.sync_global_processes('SavingTest:setup_complete')

    def tearDown(self):
      super().tearDown()
      test_utils.sync_global_processes('SavingTest:teardown_complete')

  class SaveLoadTest(_TestSetup):

    def save_and_wait(self, *args, use_async: bool, **kwargs):
      if use_async:
        response = ocp.save_async(*args, **kwargs)
        self.assertIsNotNone(response)
        self.assertIsNone(response.result())
      else:
        self.assertIsNone(ocp.save(*args, **kwargs))

    def load_and_wait(self, *args, use_async: bool, **kwargs):
      del use_async
      return ocp.load(*args, **kwargs)

    @parameterized.product(use_async=[True, False], skip_sync=[False, True])
    def test_save_load(self, use_async, skip_sync):
      ctx = ocp.Context()
      ctx.file.skip_sync_file_validations = skip_sync
      events = []
      with ctx, _trace(events, 'exists'):
        self.save_and_wait(self.directory, self.pytree, use_async=use_async)
      exists_threads = [th for _, p, th in events if p == str(self.directory)]
      self.assertEqual('MainThread' in exists_threads, not skip_sync)
      if multihost.is_primary_host(0):
        self.assertNotEmpty(exists_threads)
      loaded = self.load_and_wait(
          self.directory, self.abstract_pytree, use_async=use_async
      )
      test_utils.assert_tree_equal(self, self.pytree, loaded)

    @parameterized.parameters((True,), (False,))
    def test_load_default(self, use_async):
      if multihost.is_pathways_backend():
        self.skipTest('Must provide abstract_pytree for Pathways.')
      self.save_and_wait(self.directory, self.pytree, use_async=use_async)
      loaded = self.load_and_wait(self.directory, use_async=use_async)
      test_utils.assert_tree_equal(self, self.pytree, loaded)

    @parameterized.parameters((True,), (False,))
    def test_post_finalization_callback(self, use_async):
      committed_when_called = []
      ctx = ocp.Context()
      ctx.async_options.post_finalization_callback = (
          lambda: committed_when_called.append(self.directory.exists())
      )
      with ctx:
        self.save_and_wait(self.directory, self.pytree, use_async=use_async)
      # Like v0, runs once on the primary host, before the atomic commit.
      if multihost.is_primary_host(0):
        self.assertEqual(committed_when_called, [False])
      else:
        self.assertEmpty(committed_when_called)
      self.assertTrue(self.directory.exists())

    @parameterized.parameters(({'loss': 0.5},), ({},))
    def test_internal_metrics_param(self, metrics):
      saving_execution.save_checkpointables_impl(
          self.directory,
          {'state': self.numpy_pytree},
          async_origin=False,
          overwrite=False,
          custom_metadata=None,
          metrics=metrics,
      ).result()
      self.assertEqual(
          json.loads((self.directory / 'metrics' / 'metrics').read_text()),
          metrics,
      )
      self.assertSameElements(
          ocp.load_checkpointables(self.directory).keys(), ['state']
      )

    def test_save_async(self):
      start_serialize = threading.Event()
      original_serialize = serialization_v0.async_serialize_from_host

      def mock_serialize(*args, **kwargs):
        start_serialize.wait()  # Wait for explicit signal before proceeding.
        return original_serialize(*args, **kwargs)

      # serialization to disk does not start until receiving an explicit signal.
      self.enter_context(
          mock.patch.object(
              serialization_v0,
              'async_serialize_from_host',
              new=mock_serialize,
          )
      )

      response = ocp.save_async(self.directory, self.pytree)
      initial_d_files_mtimes = tree_test_utils.get_d_files_mtimes(
          self.directory
      )
      self.assertFalse(
          tree_test_utils.is_pytree_checkpoint_complete(self.directory)
      )
      start_serialize.set()

      response.result()
      final_d_files_mtimes = tree_test_utils.get_d_files_mtimes(self.directory)
      self.assertNotEmpty(final_d_files_mtimes)
      self.assertNotEqual(initial_d_files_mtimes, final_d_files_mtimes)
      self.assertTrue(
          tree_test_utils.is_pytree_checkpoint_complete(self.directory)
      )

      restored = ocp.load(
          self.directory,
          self.abstract_pytree,
      )
      test_utils.assert_tree_equal(self, self.pytree, restored)

    @parameterized.named_parameters(
        dict(
            testcase_name='host_long_finalize',
            stage_to_delay='host_finalize',
            sleep_secs={0: 20, 1: 0},
            expected_msg_primary=(
                r'Timed out while waiting for finalize to complete'
            ),
            expected_msg_non_primary=(
                r'Timeout waiting at barrier .*_finalize_complete'
            ),
        ),
    )
    def test_async_save_overall_timeout(
        self,
        stage_to_delay,
        sleep_secs,
        expected_msg_primary,
        expected_msg_non_primary,
    ):
      timeout_secs = 10

      original_finalize = ocp.handlers.PyTreeHandler._finalize

      async def mock_finalize(self_handler, directory):
        if 'finalize' in stage_to_delay:
          await asyncio.sleep(sleep_secs.get(multihost.process_index(), 0))
        return await original_finalize(self_handler, directory)

      self.enter_context(
          mock.patch.object(
              ocp.handlers.PyTreeHandler,
              '_finalize',
              new=mock_finalize,
          )
      )

      context = ocp.Context()
      context.asynchronous.timeout_secs = timeout_secs
      self.enter_context(context)

      start = time.time()
      response = ocp.save_async(self.directory / 'timeout', self.pytree)

      is_primary = multihost.is_primary_host(0)
      msg = expected_msg_primary if is_primary else expected_msg_non_primary
      with self.assertRaisesRegex(TimeoutError, msg):
        response.result()

      check_elapsed_time = False if is_primary else True
      if check_elapsed_time:
        elapsed = time.time() - start
        self.assertAlmostEqual(elapsed, timeout_secs, delta=1.5)

    @parameterized.parameters(
        (tuple([]),),
        (dict(),),
        (list(),),
        (optax.EmptyState(),),
    )
    def test_empty_tree(self, tree):
      with self.assertRaisesRegex(ValueError, 'Found empty item'):
        ocp.save(self.directory, tree)

    def test_none_tree(self):
      with self.assertRaisesRegex(
          ValueError, 'checkpointable must not be None for saving'
      ):
        ocp.save(self.directory, None)

    # Note the ommission of jax.Array, since this is covered in
    # several other tests.
    @parameterized.parameters(
        (np.arange(8),),
        (2,),
        (2.2,),
        ('foo',),
        (np.asarray(3.14),),
    )
    def test_standard_leaf_types(self, value):
      ocp.save(self.directory, dict(k=value))
      loaded = ocp.load(self.directory)
      if isinstance(value, np.ndarray):
        np.testing.assert_array_equal(loaded['k'], value)
      else:
        self.assertEqual(loaded['k'], value)

    def test_jax_array_leaf_types(self):
      mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('devices',))
      # TODO(cpgaffney): Add support for missing arrays.
      values = {
          # 'simple_array': jnp.arange(16),
          # 'single_device_array': jnp.arange(8, device=jax.local_devices()[0]),
          'replicated_array': jnp.arange(
              12,
              device=jax.sharding.NamedSharding(
                  mesh, jax.sharding.PartitionSpec()
              ),
          ),
          'sharded_array': jnp.arange(
              32,
              device=jax.sharding.NamedSharding(
                  mesh, jax.sharding.PartitionSpec(('devices',))
              ),
          ),
          # 'single_device_cpu_array': jnp.arange(
          #     24, device=jax.local_devices(backend='cpu')[0]
          # ),
      }
      for k, v in values.items():
        with self.subTest(k):
          ocp.save(self.directory / k, [v])
          with self.subTest('with_abstract_pytree'):
            loaded = ocp.load(self.directory / k, [as_abstract_type(v)])
            test_utils.assert_tree_equal(self, [v], loaded)
          with self.subTest('without_abstract_pytree'):
            if multihost.is_pathways_backend():
              self.skipTest('Must provide abstract_pytree for Pathways.')
            loaded = ocp.load(self.directory / k)
            test_utils.assert_tree_equal(self, [v], loaded)

    @parameterized.parameters(
        (np.arange(8),),
        (2,),
        (2.2,),
        ('foo',),
        (np.asarray(3.14),),
    )
    def test_standard_leaf_types_as_checkpointable(self, value):
      with self.subTest('save'):
        ocp.save(self.directory / 'pytree', value, checkpointable_name='leaf')
        loaded = ocp.load(self.directory / 'pytree', checkpointable_name='leaf')
        if isinstance(value, np.ndarray):
          np.testing.assert_array_equal(loaded, value)
        else:
          self.assertEqual(loaded, value)
      with self.subTest('save_checkpointables'):
        ocp.save_checkpointables(
            self.directory / 'checkpointables', {'foo': value}
        )
        loaded = ocp.load_checkpointables(self.directory / 'checkpointables')[
            'foo'
        ]
        if isinstance(value, np.ndarray):
          np.testing.assert_array_equal(loaded, value)
        else:
          self.assertEqual(loaded, value)

    def test_jax_array_as_checkpointable(self):
      value = jnp.arange(
          16,
          device=jax.sharding.NamedSharding(
              jax.sharding.Mesh(np.asarray(jax.devices()), ('devices',)),
              jax.sharding.PartitionSpec(),
          ),
      )
      with self.subTest('save'):
        ocp.save(self.directory / 'pytree', value, checkpointable_name='leaf')
        loaded = ocp.load(self.directory / 'pytree', checkpointable_name='leaf')
        test_utils.assert_tree_equal(self, value, loaded)
      with self.subTest('save_checkpointables'):
        ocp.save_checkpointables(
            self.directory / 'checkpointables', {'foo': value}
        )
        loaded = ocp.load_checkpointables(self.directory / 'checkpointables')[
            'foo'
        ]
        test_utils.assert_tree_equal(self, value, loaded)

    def test_save_unregistered_type(self):
      with self.subTest('state'):
        expected_msg = (
            'Unsupported leaf type for saving:'
            f' `{handler_utils.Foo}`.'
            f' Supported leaf types are: {tree_types.Leaf}.'
        )
        with self.assertRaisesRegex(ValueError, re.escape(expected_msg)):
          ocp.save(self.directory, handler_utils.Foo(1, 'hi'))
      with self.subTest('checkpointables'):
        with self.assertRaises(registration.NoEntryError):
          ocp.save_checkpointables(
              self.directory, {'foo': handler_utils.Foo(1, 'hi')}
          )

    @parameterized.parameters(
        ({},),
        ([],),
        ('hello',),
        (None,),
    )
    def test_save_checkpointables_invalid(self, checkpointables):
      with self.assertRaises(ValueError):
        ocp.save_checkpointables(self.directory, checkpointables)

    def test_leaf_change_type(self):
      mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('devices',))
      sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
      numpy_arr = np.arange(16)
      jax_arr = create_sharded_array(numpy_arr, sharding)

      with self.subTest('numpy_to_jax'):
        subdir = 'numpy'
        ocp.save(self.directory / subdir, [numpy_arr])
        test_utils.assert_tree_equal(
            self,
            [jax_arr],
            ocp.load(self.directory / subdir, [as_abstract_type(jax_arr)]),
        )
        if multihost.is_pathways_backend():
          self.skipTest('Must provide abstract_pytree for Pathways.')
        test_utils.assert_tree_equal(
            self, [numpy_arr], ocp.load(self.directory / subdir)
        )

      with self.subTest('jax_to_numpy'):
        subdir = 'jax'
        ocp.save(self.directory / subdir, [jax_arr])
        test_utils.assert_tree_equal(
            self,
            [numpy_arr],
            ocp.load(self.directory / subdir, [as_abstract_type(numpy_arr)]),
        )
        if multihost.is_pathways_backend():
          self.skipTest('Must provide abstract_pytree for Pathways.')
        test_utils.assert_tree_equal(
            self, [jax_arr], ocp.load(self.directory / subdir)
        )

      with self.subTest('jax_to_numpy_by_value'):
        subdir = 'jax_to_np_by_value'
        ocp.save(self.directory / subdir, [jax_arr])
        test_utils.assert_tree_equal(
            self,
            [numpy_arr],
            ocp.load(self.directory / subdir, [np.array([], dtype=np.int64)]),
        )

    def test_empty_array(self):
      value = np.ones(shape=(0,))
      with self.assertRaisesRegex(ValueError, 'zero size'):
        ocp.save(self.directory, dict(k=value))

    @parameterized.parameters(
        (complex(1.1, 2.2),),
        (2j,),
        # (b'foo',),  # TODO(cpgaffney): Unknown error in multihost.
        # (bytes(12),),  # TODO(cpgaffney): Unknown error in multihost.
    )
    def test_invalid_leaf_types(self, value):
      # TODO(cpgaffney): Consider improving the error message raised.
      with self.assertRaises(ValueError):
        ocp.save(self.directory, dict(k=value))

    # TODO(b/337105122): Add tests passing invalid abstract PyTrees.
    def test_flax_model(self):

      @flax.struct.dataclass
      class Params(flax.struct.PyTreeNode):
        params: PyTree
        opt_state: PyTree

      def make_state_with_optax():
        return Params(
            params=self.numpy_pytree,
            opt_state=(optax.EmptyState(), optax.EmptyState()),
        )

      def make_state_with_nones():
        return Params(
            params=self.numpy_pytree,
            opt_state=(None, None),
        )

      state = make_state_with_optax()
      ocp.save(self.directory, state)

      with self.subTest('with_abstract_state'):
        abstract_state = jax.tree.map(as_abstract_type, state)
        loaded = ocp.load(self.directory, abstract_state)
        test_utils.assert_tree_equal(self, state, loaded)

      with self.subTest('without_abstract_state'):
        if multihost.is_pathways_backend():
          self.skipTest('Must provide abstract_pytree for Pathways.')
        loaded = ocp.load(self.directory)
        expected_tree = tree_utils.serialize_tree(
            make_state_with_nones(),
            keep_empty_nodes=True,
        )
        test_utils.assert_tree_equal(self, expected_tree, loaded)

    @parameterized.parameters(
        (jax.sharding.PartitionSpec(), jax.sharding.PartitionSpec(('x', 'y'))),
        (jax.sharding.PartitionSpec(), jax.sharding.PartitionSpec(('y', 'x'))),
        (jax.sharding.PartitionSpec(), jax.sharding.PartitionSpec(('x',))),
        (jax.sharding.PartitionSpec(), jax.sharding.PartitionSpec(('y',))),
        (jax.sharding.PartitionSpec(('x', 'y')), jax.sharding.PartitionSpec()),
        (
            jax.sharding.PartitionSpec(('x', 'y')),
            jax.sharding.PartitionSpec(('x',)),
        ),
        (
            jax.sharding.PartitionSpec(('x', 'y')),
            jax.sharding.PartitionSpec(('y',)),
        ),
        (
            jax.sharding.PartitionSpec(('x', 'y')),
            jax.sharding.PartitionSpec(('y', 'x')),
        ),
        (
            jax.sharding.PartitionSpec(('x',)),
            jax.sharding.PartitionSpec(('y',)),
        ),
    )
    def test_reshard(self, save_spec, load_spec):
      len_devices = len(jax.devices())
      self.assertGreaterEqual(len_devices, 4)
      mesh = jax.sharding.Mesh(
          np.asarray(jax.devices()).reshape((4, len_devices // 4)), ('x', 'y')
      )
      save_sharding = jax.sharding.NamedSharding(mesh, save_spec)
      tree = {'x': create_sharded_array(np.arange(len_devices), save_sharding)}
      ocp.save(self.directory, tree)

      load_sharding = jax.sharding.NamedSharding(mesh, load_spec)
      expected_tree = {
          'x': create_sharded_array(np.arange(len_devices), load_sharding)
      }
      abstract_tree = {'x': as_abstract_type(expected_tree['x'])}
      loaded = ocp.load(self.directory, abstract_state=abstract_tree)
      test_utils.assert_tree_equal(self, expected_tree, loaded)

    @parameterized.parameters(
        (np.int32, np.int16, np.int64),
        (np.int32, np.int64, np.int16),
        (np.int32, np.float32, np.int64),
        (np.int32, np.float32, np.float64),
        (np.float32, np.int16, np.int64),
        (np.float32, np.int64, np.int16),
        (np.float32, np.float32, np.int64),
        (np.float32, np.int32, np.int64),
        (np.int64, np.float32, jnp.bfloat16),
        (np.int64, jnp.bfloat16, np.int32),
        (jnp.bfloat16, np.int32, jnp.bfloat16),
    )
    def test_casting(self, original_dtype, save_dtype, load_dtype):
      sharding = jax.sharding.NamedSharding(
          jax.sharding.Mesh(np.asarray(jax.devices()), ('devices',)),
          jax.sharding.PartitionSpec(),
      )
      tree = {
          'jax_array': create_sharded_array(
              np.arange(len(jax.devices()), dtype=original_dtype),
              sharding,
          ),
          'numpy_array': np.arange(len(jax.devices()), dtype=original_dtype),
      }
      save_casted_tree = {
          'jax_array': create_sharded_array(
              np.arange(len(jax.devices()), dtype=save_dtype),
              sharding,
          ),
          'numpy_array': np.arange(len(jax.devices()), dtype=save_dtype),
      }
      load_casted_tree = {
          'jax_array': create_sharded_array(
              np.arange(len(jax.devices()), dtype=load_dtype),
              sharding,
          ),
          'numpy_array': np.arange(len(jax.devices()), dtype=load_dtype),
      }

      scoped_storage_options_creator = (
          lambda k, v: ocp.options.ArrayOptions.Saving.StorageOptions(
              dtype=save_dtype
          )
      )
      ctx = ocp.Context()
      ctx.array.saving.scoped_storage_options_creator = (
          scoped_storage_options_creator  # pyrefly: ignore[bad-assignment]
      )
      with ctx:
        ocp.save(self.directory, tree)

      with self.subTest('with_abstract_tree'):
        abstract_tree = jax.tree.map(as_abstract_type, load_casted_tree)
        loaded = ocp.load(self.directory, abstract_tree)
        test_utils.assert_tree_equal(self, load_casted_tree, loaded)

      with self.subTest('without_abstract_tree'):
        if multihost.is_pathways_backend():
          self.skipTest('Must provide abstract_pytree for Pathways.')
        loaded = ocp.load(self.directory)
        test_utils.assert_tree_equal(self, save_casted_tree, loaded)

    # TODO(b/295313820): Improve mismatched-tree error messages.
    def test_mismatched_abstract_tree(self):
      ocp.save(self.directory, self.pytree)

      with self.subTest('subset_of_keys'):
        abstract_pytree = dict(self.abstract_pytree)
        del abstract_pytree['a'], abstract_pytree['b']
        with self.assertRaisesRegex(ValueError, 'User-provided restore item'):
          ocp.load(self.directory, abstract_pytree)

      with self.subTest('superset_of_keys'):
        abstract_pytree = dict(self.abstract_pytree)
        abstract_pytree['z'] = as_abstract_type(np.arange(16))
        with self.assertRaisesRegex(ValueError, 'User-provided restore item'):
          ocp.load(self.directory, abstract_pytree)

      with self.subTest('renamed_key'):
        abstract_pytree = dict(self.abstract_pytree)
        abstract_pytree['z'] = abstract_pytree.pop('a')
        with self.assertRaisesRegex(ValueError, 'User-provided restore item'):
          ocp.load(self.directory, abstract_pytree)

    @parameterized.parameters((False,), (True,))
    def test_overwrites(self, skip_sync):
      ocp.save(self.directory, self.pytree)
      ctx = ocp.Context()
      ctx.file.skip_sync_file_validations = skip_sync
      events = []
      with (
          ctx,
          _trace(events, 'exists'),
          _trace(events, 'rmtree'),
          self.assertLogs(level='INFO') as cm,
          mock.patch.object(
              jax.monitoring, 'record_event_duration_secs', autospec=True
          ) as record,
      ):
        ocp.save(self.directory, self.numpy_pytree, overwrite=True)
        found_log = any(
            'Specified `overwrite`: removing existing path.' in log
            for log in cm.output
        )
        self.assertEqual(found_log, multihost.is_primary_host(0))
      # Exactly one destination preparation metric per save, on primary only.
      prep_metrics = [
          c.args[0]
          for c in record.call_args_list
          if c.args[0].endswith('_prepare_destination_secs')
      ]
      phase = 'background' if skip_sync else 'blocking'
      self.assertEqual(
          prep_metrics,
          [f'/jax/orbax/write/{phase}_prepare_destination_secs']
          if multihost.is_primary_host(0)
          else [],
      )
      # Only the primary removes the old checkpoint. With skip_sync, the check
      # and removal run in background directory creation, off MainThread.
      threads = [(op, th) for op, p, th in events if p == str(self.directory)]
      rmtree_threads = [th for op, th in threads if op == 'rmtree']
      if multihost.is_primary_host(0):
        self.assertLen(rmtree_threads, 1)
        self.assertEqual(rmtree_threads[0] == 'MainThread', not skip_sync)
      else:
        self.assertEmpty(rmtree_threads)
      if skip_sync:
        self.assertNotIn('MainThread', [th for _, th in threads])
      test_utils.assert_tree_equal(
          self, self.numpy_pytree, ocp.load(self.directory)
      )

    def test_auto_overwrite_tmp_checkpoint(self):
      ocp.save(self.directory, self.pytree)
      if multihost.is_primary_host(0):
        self.directory.rename(
            self.directory.parent
            / (self.directory.name + atomicity.TMP_DIR_SUFFIX)
        )
      test_utils.sync_global_processes(
          'test_auto_overwrite_tmp_checkpoint:rename'
      )
      ocp.save(self.directory, self.numpy_pytree)
      test_utils.assert_tree_equal(
          self, self.numpy_pytree, ocp.load(self.directory)
      )

    def test_multiple_pytrees(self):
      checkpointables = {
          'pytree': self.pytree,
          'numpy_pytree': self.numpy_pytree,
      }
      abstract_checkpointables = {
          'pytree': self.abstract_pytree,
          'numpy_pytree': self.abstract_numpy_pytree,
      }
      ocp.save_checkpointables(
          self.directory,
          checkpointables,
      )
      with self.subTest('load_checkpointables'):
        loaded = ocp.load_checkpointables(
            self.directory, abstract_checkpointables
        )
        test_utils.assert_tree_equal(self, checkpointables, loaded)
      with self.subTest('load'):
        loaded = ocp.load(self.directory, self.abstract_pytree)
        test_utils.assert_tree_equal(self, self.pytree, loaded)
      with self.subTest('load_numpy_pytree'):
        loaded = ocp.load_checkpointables(
            self.directory, {'numpy_pytree': self.abstract_numpy_pytree}
        )
        self.assertSameElements(['numpy_pytree'], loaded.keys())
        test_utils.assert_tree_equal(
            self, self.numpy_pytree, loaded['numpy_pytree']
        )
      with self.subTest('load_numpy_pytree_no_abstract'):
        loaded = ocp.load_checkpointables(
            self.directory, {'numpy_pytree': None}
        )
        self.assertSameElements(['numpy_pytree'], loaded.keys())
        test_utils.assert_tree_equal(
            self, self.numpy_pytree, loaded['numpy_pytree']
        )
      with self.subTest('load_numpy_pytree_and_shard'):
        loaded = ocp.load_checkpointables(
            self.directory, {'numpy_pytree': self.abstract_pytree}
        )
        self.assertSameElements(['numpy_pytree'], loaded.keys())
        test_utils.assert_tree_equal(self, self.pytree, loaded['numpy_pytree'])

    def test_missing_keys(self):
      baz_checkpointable = handler_utils.Baz(123, 'hi')
      checkpointables = {
          'numpy_pytree': self.numpy_pytree,
          'baz': baz_checkpointable,
      }
      ocp.save_checkpointables(self.directory, checkpointables)

      with self.subTest('load'):
        loaded = ocp.load(self.directory)
        test_utils.assert_tree_equal(self, self.numpy_pytree, loaded)

      with self.subTest('load_checkpointables'):
        with self.assertRaisesRegex(
            KeyError, 'Requested checkpointables:'
        ):
          ocp.load_checkpointables(
              self.directory, {'foo': handler_utils.AbstractFoo()}
          )

    def test_custom_checkpointables(self):
      registry = ocp.handlers.local_registry()
      registry.add(handler_utils.FooHandler)
      registry.add(handler_utils.BarHandler)
      ctx = ocp.Context()
      ctx.checkpointables.registry = registry
      self.enter_context(ctx)
      checkpointables = {
          'pytree': self.numpy_pytree,
          'foo': Foo(123, 'hi'),
          'bar': Bar(456, 'bye'),
      }
      ocp.save_checkpointables(self.directory, checkpointables)
      with self.subTest('load'):
        loaded = ocp.load_checkpointables(self.directory)
        self.assertSameElements(['pytree', 'foo', 'bar'], loaded.keys())
        test_utils.assert_tree_equal(
            self, checkpointables['pytree'], loaded['pytree']
        )
        self.assertEqual(checkpointables['foo'], loaded['foo'])
        self.assertEqual(checkpointables['bar'], loaded['bar'])
      with self.subTest('load_with_abstract_checkpointables'):
        abstract_checkpointables = {
            'pytree': self.abstract_pytree,
            'foo': AbstractFoo(),
            'bar': AbstractBar(),
        }
        loaded = ocp.load_checkpointables(
            self.directory, abstract_checkpointables
        )
        self.assertSameElements(['pytree', 'foo', 'bar'], loaded.keys())
        test_utils.assert_tree_equal(self, self.pytree, loaded['pytree'])
        self.assertEqual(checkpointables['foo'], loaded['foo'])
        self.assertEqual(checkpointables['bar'], loaded['bar'])
      with self.subTest('load_with_abstract_checkpointables_none_values'):
        abstract_checkpointables = {
            'pytree': None,
            'foo': None,
            'bar': None,
        }
        loaded = ocp.load_checkpointables(
            self.directory, abstract_checkpointables
        )
        self.assertSameElements(['pytree', 'foo', 'bar'], loaded.keys())
        test_utils.assert_tree_equal(
            self, checkpointables['pytree'], loaded['pytree']
        )
        self.assertEqual(checkpointables['foo'], loaded['foo'])
        self.assertEqual(checkpointables['bar'], loaded['bar'])
      with self.subTest('load_partial'):
        abstract_checkpointables = {
            'foo': None,
        }
        loaded = ocp.load_checkpointables(
            self.directory, abstract_checkpointables
        )
        self.assertSameElements(['foo'], loaded.keys())
        self.assertEqual(checkpointables['foo'], loaded['foo'])
      with self.subTest('load_with_switched_abstract_checkpointables'):
        abstract_checkpointables = {
            'foo': AbstractBar(),
            'bar': AbstractFoo(),
        }
        loaded = ocp.load_checkpointables(
            self.directory, abstract_checkpointables
        )
        self.assertSameElements(['foo', 'bar'], loaded.keys())
        self.assertEqual(Bar(123, 'hi'), loaded['foo'])
        self.assertEqual(Foo(456, 'bye'), loaded['bar'])

    def test_save_checkpointables_ambiguous_resolution(self):
      checkpointables = {
          'one': {'a': 1, 'b': 2},
          'two': {'c': 3, 'd': 4},
      }
      directory = self.directory
      registry = ocp.handlers.local_registry()
      registry.add(handler_utils.DictHandler, checkpointable_name='one')
      ctx = ocp.Context()
      ctx.checkpointables.registry = registry
      self.enter_context(ctx)
      ocp.save_checkpointables(directory, checkpointables)
      self.assertTrue((directory / 'one' / 'data.txt').exists())
      self.assertFalse((directory / 'two' / 'data.txt').exists())

    def test_save_checkpointables_deleted(self):
      checkpointables = {
          'one': {'a': 1, 'b': 2},
          'two': {'c': 3, 'd': 4},
      }
      ocp.save_checkpointables(self.directory, checkpointables)
      self.assertTrue((self.directory / 'one').exists())
      self.assertTrue((self.directory / 'two').exists())

      (self.directory / 'one').rmtree(missing_ok=True)

      loaded = ocp.load_checkpointables(self.directory)
      self.assertSameElements(['two'], loaded.keys())

      with self.assertRaisesRegex(
          KeyError, 'Requested checkpointables:'
      ):
        ocp.load_checkpointables(self.directory, {'one': None})


    def test_abstract_pytree_types(self):
      # TODO(b/408241116): Enable tests on Pathways.
      if multihost.is_pathways_backend():
        self.skipTest('Sharding metadata not present in Pathways.')
      ocp.save(self.directory, self.pytree)
      with self.subTest('checkpoint_metadata'):
        loaded = ocp.load(self.directory, ocp.metadata(self.directory))
        test_utils.assert_tree_equal(self, self.pytree, loaded)
      with self.subTest('metadata'):
        loaded = ocp.load(self.directory, ocp.metadata(self.directory).metadata)
        test_utils.assert_tree_equal(self, self.pytree, loaded)
      with self.subTest('abstract_pytree'):
        loaded = ocp.load(self.directory, self.abstract_pytree)
        test_utils.assert_tree_equal(self, self.pytree, loaded)
      with self.subTest('none'):
        loaded = ocp.load(self.directory)
        test_utils.assert_tree_equal(self, self.pytree, loaded)

    def test_abstract_checkpointables_types(self):
      registry = ocp.handlers.local_registry()
      registry.add(handler_utils.FooHandler)
      registry.add(handler_utils.BarHandler)
      ctx = ocp.Context()
      ctx.checkpointables.registry = registry
      self.enter_context(ctx)
      checkpointables = {
          'foo': Foo(123, 'hi'),
          'bar': Bar(456, 'bye'),
      }
      ocp.save_checkpointables(self.directory, checkpointables)
      with self.subTest('checkpoint_metadata'):
        loaded = ocp.load_checkpointables(
            self.directory, ocp.checkpointables_metadata(self.directory)
        )
        self.assertEqual(checkpointables, loaded)
      with self.subTest('checkpointables_metadata'):
        loaded = ocp.load_checkpointables(
            self.directory,
            ocp.checkpointables_metadata(self.directory).metadata,
        )
        self.assertEqual(checkpointables, loaded)
      with self.subTest('abstract_checkpointables'):
        loaded = ocp.load_checkpointables(
            self.directory, {'foo': AbstractFoo(), 'bar': AbstractBar()}
        )
        self.assertEqual(checkpointables, loaded)
      with self.subTest('none'):
        loaded = ocp.load_checkpointables(self.directory)
        self.assertEqual(checkpointables, loaded)

    def test_async_directory_creation(self):
      registry = ocp.handlers.local_registry()
      registry.add(handler_utils.FooHandler)
      ctx = ocp.Context()
      ctx.checkpointables.registry = registry
      self.enter_context(ctx)
      self.enter_context(
          mock.patch.object(
              async_utils, '_create_paths', _sleep_and_create_paths
          )
      )
      result = ocp.save_checkpointables_async(
          self.directory, {'foo': Foo(123, 'hi')}
      )
      self.assertFalse(self.directory.exists())
      self.assertEmpty(list(self.directory.parent.iterdir()))
      result.result()
      self.assertTrue(self.directory.exists())
      self.assertLen(list(self.directory.parent.iterdir()), 1)

    def test_grain_dataset_checkpointable(self):
      # Create a simple dataset
      ds = pygrain.MapDataset.source(list(range(10)))
      dl = pygrain.DataLoader(
          data_source=ds,
          sampler=pygrain.SequentialSampler(10, pygrain.ShardOptions(0, 1)),
          operations=[pygrain.Batch(1)],
      )
      data_iter = iter(dl)

      # Advance it
      next(data_iter)  # [0]
      next(data_iter)  # [1]

      checkpointables = {
          STATE_CHECKPOINTABLE_KEY: self.pytree,
          'dataset': data_iter,
      }

      # Save
      ocp.save_checkpointables(self.directory, checkpointables)

      # Advance original to change state
      next(data_iter)  # [2]

      # Restore
      new_dl = pygrain.DataLoader(
          data_source=ds,
          sampler=pygrain.SequentialSampler(10, pygrain.ShardOptions(0, 1)),
          operations=[pygrain.Batch(1)],
      )
      new_data_iter = iter(new_dl)

      abstract_checkpointables = {
          STATE_CHECKPOINTABLE_KEY: self.abstract_pytree,
          'dataset': new_data_iter,
      }

      # Load
      loaded = ocp.load_checkpointables(
          self.directory, abstract_checkpointables
      )

      # The restored iterator should be at the saved position
      # (after [1], so next is [2])
      self.assertEqual(next(loaded['dataset']), [2])
      test_utils.assert_tree_equal(
          self, self.pytree, loaded[STATE_CHECKPOINTABLE_KEY]
      )

    def test_background_error(self):

      async def raise_background_error(*args, **kwargs):
        del args, kwargs  # Unused.
        raise RuntimeError()

      with mock.patch.object(
          handler_utils.DataclassHandler,
          'background_save',
          raise_background_error,
      ):
        r = ocp.save_checkpointables_async(
            self.directory, dict(baz=handler_utils.Baz(123, 'hi'))
        )
        with self.assertRaises(RuntimeError):
          r.result()

    @parameterized.parameters((True,), (False,))
    def test_partial_restore_with_placeholder(self, use_async):
      """Basic save and restore test."""
      directory = self.directory / 'partial_restore'

      self.save_and_wait(directory, self.pytree, use_async=use_async)

      with self.subTest('success'):
        reference_item = self.abstract_pytree.copy()
        reference_item['b'] = PLACEHOLDER
        reference_item['c']['e'] = PLACEHOLDER

        expected = self.pytree.copy()
        expected['b'] = PLACEHOLDER
        expected['c']['e'] = PLACEHOLDER

        test_utils.assert_tree_equal(
            self,
            expected,
            self.load_and_wait(directory, reference_item, use_async=use_async),
        )

      with self.subTest('missing_leaf'):
        reference_item = self.abstract_pytree.copy()
        reference_item['b'] = PLACEHOLDER
        reference_item['c']['e'] = PLACEHOLDER
        del reference_item['c']['a']

        with self.assertRaisesRegex(
            ValueError, 'User-provided restore item and on-disk value'
        ):
          self.load_and_wait(directory, reference_item, use_async=use_async)

      with self.subTest('non_leaf_placeholder'):
        reference_item = self.abstract_pytree.copy()
        reference_item['c'] = PLACEHOLDER

        with self.assertRaisesRegex(
            ValueError, 'User-provided restore item and on-disk value'
        ):
          self.load_and_wait(directory, reference_item, use_async=use_async)

    def test_checkpointable_with_stateful_checkpointable(self):
      point = handler_utils.Point(1, 2)
      checkpointables = {'point': point}
      ocp.save_checkpointables(self.directory, checkpointables)
      self.assertTrue((self.directory / 'point' / 'foo.txt').exists())
      with self.subTest('success'):
        loaded = ocp.load_checkpointables(
            self.directory, {'point': handler_utils.Point(0, 0)}
        )
        self.assertEqual(1, loaded['point'].x)
        self.assertEqual(2, loaded['point'].y)
      with self.subTest('No abstract_checkpointable'):
        with self.assertRaisesRegex(
            ValueError,
            'To restore a `StatefulCheckpointable`, you must pass an instance'
            ' of the object.',
        ):
          ocp.load_checkpointables(self.directory)

    def test_checkpointable_missing_load(self):

      @dataclasses.dataclass
      class PointMissingLoad:
        """Implements Point that violates StatefulCheckpointable protocol with missing load method."""

        x: int
        y: int

        async def save(
            self, directory: path_types.PathAwaitingCreation
        ) -> Awaitable[None]:
          return handler_utils.DataclassHandler().background_save(
              directory,
              self,
              primary_host=handler_utils.context_lib.get_context().multiprocessing_options.primary_host,
          )

      point = PointMissingLoad(1, 2)
      checkpointables = {'point': point}
      with self.assertRaisesRegex(
          registration.NoEntryError,
          'Could not identify a valid handler for the checkpointable: "point"',
      ):
        ocp.save_checkpointables(self.directory, checkpointables)

    def test_load_does_not_exist(self):
      with self.assertRaises(InvalidLayoutError):
        ocp.load_checkpointables(self.directory / 'foobar')

    def test_load_tmp_checkpoint(self):
      tmp_checkpoint_dir = self.directory / 'foo.orbax-checkpoint-tmp-1234'
      tmp_checkpoint_dir.mkdir(parents=True, exist_ok=True)
      with self.assertRaises(InvalidLayoutError):
        ocp.load_checkpointables(tmp_checkpoint_dir)

    def test_async_save_completes_without_result(self):
      self.enter_context(
          mock.patch.object(
              async_utils, '_create_paths', _sleep_and_create_paths
          )
      )
      ocp.save_checkpointables_async(
          self.directory, dict(baz=handler_utils.Baz(123, 'hi'))
      )
      self.assertFalse(self.directory.exists())
      time.sleep(3)
      self.assertTrue(self.directory.exists())

    def test_partial_restore_placeholder(self):
      ocp.save(self.directory, self.pytree)

      reference_pytree = jax.tree.map(lambda x: x, self.abstract_pytree)
      reference_pytree['b'] = PLACEHOLDER
      reference_pytree['c']['e'] = PLACEHOLDER
      reference_pytree['x'] = PLACEHOLDER

      expected = {
          'a': self.pytree['a'],
          'b': PLACEHOLDER,
          'c': {
              'a': self.pytree['c']['a'],
              'e': PLACEHOLDER,
          },
          'x': PLACEHOLDER,
          'y': self.pytree['y'],
      }

      loaded = ocp.load(self.directory, reference_pytree)
      test_utils.assert_tree_equal(self, expected, loaded)

    def test_partial_restore_omission(self):
      ocp.save(self.directory, self.pytree)

      reference_pytree = jax.tree.map(lambda x: x, self.abstract_pytree)
      del reference_pytree['b']
      del reference_pytree['c']['e']
      del reference_pytree['x']

      expected = {
          'a': self.pytree['a'],
          'c': {
              'a': self.pytree['c']['a'],
          },
          'y': self.pytree['y'],
      }

      ctx = ocp.Context()
      ctx.pytree.loading.partial_load = True
      with ctx:
        loaded = ocp.load(self.directory, reference_pytree)

      test_utils.assert_tree_equal(self, expected, loaded)

    @parameterized.parameters(True, False)
    def test_save_with_global_mesh(self, use_same_mesh: bool):
      if use_same_mesh:
        devices = np.asarray(jax.devices())
        axis_names = ('x',)
      else:
        devices = np.asarray(jax.devices()[:4])
        axis_names = ('x',)
      mesh = jax.sharding.Mesh(devices, axis_names)
      jax.sharding.set_mesh(mesh)

      ocp.save(self.directory, self.pytree)
      loaded = ocp.load(self.directory, self.abstract_pytree)
      test_utils.assert_tree_equal(self, self.pytree, loaded)

    @parameterized.parameters((3,), (8,))
    def test_primary_host_background_error(self, timeout):
      def _assert_false(*args, **kwargs):
        del args, kwargs
        assert False

      with (
          mock.patch.object(
              atomicity, '_create_tmp_directory', new=_assert_false
          ),
          mock.patch.object(
              multihost,
              'coordination_timeout',
              return_value=timeout,
          ),
          mock.patch.object(
              multihost_v0,
              'coordination_timeout',
              return_value=timeout,
          ),
      ):
        r = ocp.save_async(self.directory, self.pytree)
        start = time.time()
        if multihost.is_primary_host(primary_host=0):
          with self.assertRaises(AssertionError):
            r.result()
          # Error should be raised quickly on primary host.
          self.assertLessEqual(time.time() - start, timeout - 1)
        else:
          with self.assertRaises(BaseException):
            r.result()
          # The primary's error is signaled to other hosts, so they also fail
          # fast instead of waiting for the coordination timeout.
          self.assertLessEqual(time.time() - start, timeout - 1)

    def test_save_checkpointables_directory_consistency_failure(self):
      if jax.process_count() <= 1:
        self.skipTest('Skip test for single-process.')

      # Generates a random directory path for each process.
      # This will cause a directory mismatch error when running multi-process.
      directory = epath.Path(self.create_tempdir().full_path)

      with self.assertRaisesRegex(
          ValueError, 'Directory path mismatch in multi-process save'
      ):
        ocp.save(directory, self.pytree)

    def test_load_and_broadcast(self):
      replica_count = 2
      partition_count = jax.device_count() // replica_count
      mesh = jax.sharding.Mesh(
          np.asarray(jax.devices()).reshape(replica_count, partition_count),
          ('replica', 'model'),
      )
      spec = jax.sharding.PartitionSpec(None, 'model')
      sharding = jax.sharding.NamedSharding(mesh, spec)
      arr = array_test_utils.create_sharded_array(
          np.arange(4 * 32).reshape(4, 32), sharding
      )
      self.assertEqual(
          sharding.shard_shape((4, 32)), (4, 32 // partition_count)
      )
      ctx = ocp.Context()
      ctx.array.loading.use_load_and_broadcast = True
      with ctx:
        ocp.save(self.directory, [arr])
        with self.subTest('with_abstract_pytree'):
          loaded = ocp.load(
              self.directory, [array_test_utils.as_abstract_type(arr)]
          )
          test_utils.assert_tree_equal(self, [arr], loaded)
        with self.subTest('without_abstract_pytree'):
          with self.assertRaisesRegex(
              ValueError,
              'Must provide `sharding` to restore with'
              ' `SingleReplicaArrayHandler`',
          ):
            ocp.load(self.directory)

    def test_subchunking(self):
      self.assertEqual(jax.device_count(), 8)
      arr = np.arange(32, dtype=np.float32)
      sharding = jax.sharding.NamedSharding(
          jax.sharding.Mesh(np.array(jax.devices()), ('x',)),
          jax.sharding.PartitionSpec(
              'x',
          ),
      )
      # Size: 4 elements * 4 bytes = 16 bytes
      self.assertEqual(sharding.shard_shape(arr.shape), (4,))
      pytree = {
          'a': array_test_utils.create_sharded_array(arr, sharding),
          'b': array_test_utils.create_sharded_array(arr, sharding),
      }

      with self.subTest('global_setting'):
        ctx = ocp.Context()
        ctx.array.saving.storage_options.chunk_byte_size = 8
        with ctx:
          ocp.save(self.directory / 'global_setting', pytree)
          metadata = ocp.metadata(self.directory / 'global_setting').metadata
          for k in pytree:
            self.assertEqual(metadata[k].shape, (32,))
            self.assertEqual(metadata[k].storage_metadata.write_shape, (4,))
            self.assertEqual(metadata[k].storage_metadata.chunk_shape, (2,))

      with self.subTest('per_key_setting'):
        def scoped_storage_options_creator(key, value):
          del value
          if 'a' in tree_utils.str_keypath(key):
            return ocp.options.ArrayOptions.Saving.StorageOptions(
                chunk_byte_size=4,  # force divide in 4 subchunks
            )
          return ocp.options.ArrayOptions.Saving.StorageOptions(
              chunk_byte_size=8,  # force divide in 2 subchunks
          )

        ctx = ocp.Context()
        ctx.array.saving.scoped_storage_options_creator = (
            scoped_storage_options_creator
        )
        with ctx:
          ocp.save(self.directory / 'per_key_setting', pytree)
          metadata = ocp.metadata(self.directory / 'per_key_setting').metadata
          self.assertEqual(metadata['a'].shape, (32,))
          self.assertEqual(metadata['a'].storage_metadata.write_shape, (4,))
          self.assertEqual(metadata['a'].storage_metadata.chunk_shape, (1,))
          self.assertEqual(metadata['b'].shape, (32,))
          self.assertEqual(metadata['b'].storage_metadata.write_shape, (4,))
          self.assertEqual(metadata['b'].storage_metadata.chunk_shape, (2,))

  class SynchronizationTest(_TestSetup):

    def test_sync_save_increments_operation_id(self):
      initial_op_id = int(synchronization.get_operation_id())
      save_dir = self.directory / 'sync_save'
      ocp.save(save_dir, self.pytree)
      post_save_op_id = int(synchronization.get_operation_id())
      self.assertGreater(post_save_op_id, initial_op_id)

    def test_async_save_increments_operation_id(self):
      initial_op_id = int(synchronization.get_operation_id())
      save_dir = self.directory / 'async_save'
      response = ocp.save_async(save_dir, self.pytree)
      response.result()
      post_save_op_id = int(synchronization.get_operation_id())
      self.assertGreater(post_save_op_id, initial_op_id)

    def test_sync_load_increments_operation_id(self):
      save_dir = self.directory / 'sync_load'
      ocp.save(save_dir, self.pytree)

      initial_op_id = int(synchronization.get_operation_id())
      restored = ocp.load(save_dir, self.abstract_pytree)
      self.assertIsNotNone(restored)
      post_load_op_id = int(synchronization.get_operation_id())
      self.assertGreater(post_load_op_id, initial_op_id)

    def test_save_then_load_increments_operation_id_sequentially(self):
      initial_op_id = int(synchronization.get_operation_id())
      save_dir = self.directory / 'save_then_load_seq'
      mock_record = self.enter_context(
          mock.patch.object(monitoring, 'record_operation', autospec=True)
      )

      # 1. Perform save (should advance the operation id)
      ocp.save(save_dir, self.pytree)
      post_save_op_id = int(synchronization.get_operation_id())
      self.assertGreater(post_save_op_id, initial_op_id)

      # 2. Perform load (should advance the operation id again)
      restored = ocp.load(save_dir, self.abstract_pytree)
      self.assertIsNotNone(restored)
      post_load_op_id = int(synchronization.get_operation_id())
      self.assertGreater(post_load_op_id, post_save_op_id)

      # 3. Each logs one BEGIN and one END under its own operation ID.
      begin, end = (
          monitoring.OperationEvent.BEGIN,
          monitoring.OperationEvent.END,
      )
      save_id, load_id = str(post_save_op_id), str(post_load_op_id)
      # Every host adopts the primary host's ids.
      multihost_utils.assert_equal(
          np.frombuffer((save_id + load_id).encode(), np.uint8),
          'Operation ids differ across hosts.',
      )
      self.assertEqual(
          [call.args[:2] for call in mock_record.call_args_list],
          [(begin, save_id), (end, save_id), (begin, load_id), (end, load_id)],
      )

    def test_async_and_failure_operation_telemetry(self):
      mock_record = self.enter_context(
          mock.patch.object(monitoring, 'record_operation', autospec=True)
      )
      save_dir = self.directory / 'async_telemetry'
      ocp.save_async(save_dir, self.pytree).result()
      with self.assertRaisesRegex(ValueError, 'already exists'):
        ocp.save(save_dir, self.pytree)  # Destination already exists.
      with self.assertRaisesRegex(
          InvalidLayoutError, 'Could not recognize the checkpoint'
      ):
        ocp.load(self.directory / 'missing_telemetry')
      with (
          mock.patch.object(
              ocp.handlers.PyTreeHandler,
              '_finalize',
              autospec=True,
              side_effect=RuntimeError('boom'),
          ),
          self.assertRaisesRegex(RuntimeError, 'boom'),
      ):
        ocp.save_async(self.directory / 'async_fail', self.pytree).result()

      begin, end = (
          monitoring.OperationEvent.BEGIN,
          monitoring.OperationEvent.END,
      )
      ok, fail = (
          monitoring.OperationStatus.STATUS_SUCCESS,
          monitoring.OperationStatus.STATUS_FAILURE,
      )
      save_op = monitoring.OperationType.OPERATION_TYPE_SAVE
      load_op = monitoring.OperationType.OPERATION_TYPE_LOAD
      self.assertEqual(
          [
              (call.args[0], call.args[2], call.kwargs.get('status'))
              for call in mock_record.call_args_list
          ],
          [
              (begin, save_op, None),
              (end, save_op, ok),
              (begin, save_op, None),
              (end, save_op, fail),
              (begin, load_op, None),
              (end, load_op, fail),
              (begin, save_op, None),
              (end, save_op, fail),
          ],
      )
      calls = mock_record.call_args_list
      for idx in range(0, len(calls), 2):
        self.assertEqual(calls[idx].args[1], calls[idx + 1].args[1])


class SaveLoadTest(
    SaveLoadTestSuite.SaveLoadTest,
    multiprocess_test.MultiProcessTest,
):
  pass


class SynchronizationTest(
    SaveLoadTestSuite.SynchronizationTest,
    multiprocess_test.MultiProcessTest,
):
  pass


if __name__ == '__main__':
  multiprocess_test.main()
