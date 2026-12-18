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
import time
import typing
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from orbax.checkpoint import test_utils
from orbax.checkpoint.experimental.v1._src.context import context as context_lib
from orbax.checkpoint.experimental.v1._src.context import options as options_lib
from orbax.checkpoint.experimental.v1._src.layout import checkpoint_layout
from orbax.checkpoint.experimental.v1._src.loading import loading
from orbax.checkpoint.experimental.v1._src.metadata import types as metadata_types
from orbax.checkpoint.experimental.v1._src.saving import execution as saving_execution
from orbax.checkpoint.experimental.v1._src.saving import saving
from orbax.checkpoint.experimental.v1._src.synchronization import synchronization
from orbax.checkpoint.v0._src.logging import monitoring
import safetensors.numpy


STATE_CHECKPOINTABLE_KEY = checkpoint_layout.STATE_CHECKPOINTABLE_KEY
NamedSharding = sharding.NamedSharding
Mesh = sharding.Mesh
P = sharding.PartitionSpec
np_save_file = safetensors.numpy.save_file
InvalidLayoutError = checkpoint_layout.InvalidLayoutError


class LayoutLoadingTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.test_dir = self.create_tempdir()
    self.test_dir_safetensors = self.create_tempdir()
    self.orbax_path = epath.Path(self.test_dir.full_path) / 'test_checkpoint'
    self.orbax_pytree_path = (
        epath.Path(self.test_dir.full_path) / 'test_checkpoint_pytree'
    )
    self.orbax_checkpointables_path = (
        epath.Path(self.test_dir.full_path) / 'test_checkpoint_checkpointables'
    )
    self.safetensors_path = (
        epath.Path(self.test_dir.full_path) / 'test_checkpoint.safetensors'
    )

    # Create a mock SafeTensors and Orbax checkpoint pytree
    self.object_to_save = {
        'a': np.array(3 * [1, 2, 3], dtype=np.int32),
        'b': np.array([0, 1, 0.2], dtype=np.float32),
    }
    np_save_file(self.object_to_save, self.safetensors_path)
    saving.save(self.orbax_pytree_path, self.object_to_save)

    # Create a mock Orbax checkpoint checkpointables
    self.checkpointables_to_save = {
        'pytree_a': self.object_to_save,
        'pytree_b': self.object_to_save,
    }
    saving.save_checkpointables(
        self.orbax_checkpointables_path, self.checkpointables_to_save
    )

  def test_load_safetensors_checkpoint(self):
    ctx = context_lib.Context()
    ctx.checkpoint_layout = options_lib.CheckpointLayout.SAFETENSORS
    with ctx:
      pytree = loading.load(self.safetensors_path)
    self.assertIsInstance(pytree, dict)
    np.testing.assert_array_equal(pytree['a'], self.object_to_save['a'])
    # TODO(b/430651483)
    np.testing.assert_allclose(pytree['b'], self.object_to_save['b'])

  def test_load_orbax_pytree_checkpoint(self):
    pytree = loading.load(self.orbax_pytree_path)
    test_utils.assert_tree_equal(self, self.object_to_save, pytree)

  def test_load_orbax_checkpointables_checkpoint(self):
    loaded = loading.load_checkpointables(self.orbax_checkpointables_path)
    test_utils.assert_tree_equal(self, self.checkpointables_to_save, loaded)

  @parameterized.parameters(
      (options_lib.CheckpointLayout.ORBAX,),
  )
  def test_load_bad_path_orbax_ckpt(self, layout_enum):
    # User provides a directory of Orbax checkpoints, not specific one.
    ctx = context_lib.Context()
    ctx.checkpoint_layout = layout_enum
    with ctx:
      with self.assertRaises(InvalidLayoutError):
        loading.load(
            epath.Path(self.test_dir.full_path),
        )

  @parameterized.parameters(
      (options_lib.CheckpointLayout.SAFETENSORS,),
  )
  def test_load_bad_path_safetensors_ckpt(self, layout_enum):
    # User provides a empty directory of SafeTensors checkpoints, not a file.
    ctx = context_lib.Context()
    ctx.checkpoint_layout = layout_enum
    with ctx:
      with self.assertRaises(InvalidLayoutError):
        loading.load(
            epath.Path(self.test_dir_safetensors.full_path),
        )

  def test_load_safetensors_ckpt_from_dir(self):
    safetensors_dir = epath.Path(self.test_dir_safetensors.full_path)
    safetensors_path = safetensors_dir / 'model.safetensors'
    np_save_file(self.object_to_save, safetensors_path)
    ctx = context_lib.Context()
    ctx.checkpoint_layout = options_lib.CheckpointLayout.SAFETENSORS
    with ctx:
      pytree = loading.load(safetensors_dir)
    self.assertIsInstance(pytree, dict)
    np.testing.assert_array_equal(pytree['a'], self.object_to_save['a'])
    np.testing.assert_allclose(pytree['b'], self.object_to_save['b'])

  def test_nonexistent_path(self):
    # User provides a path that does not exist.
    with self.assertRaises(InvalidLayoutError):
      loading.load(
          epath.Path(self.test_dir.full_path) / 'nonexistent_path',
      )

  def test_load_with_checkpoint_metadata(self):
    abstract_pytree = self.object_to_save
    metadata = metadata_types.CheckpointMetadata(
        path=self.orbax_pytree_path, metadata=abstract_pytree
    )

    loaded = loading.load(self.orbax_pytree_path, abstract_state=metadata)
    test_utils.assert_tree_equal(self, self.object_to_save, loaded)

  def test_load_checkpointables_with_checkpoint_metadata(self):
    metadata = metadata_types.CheckpointMetadata(
        path=self.orbax_checkpointables_path,
        metadata=self.checkpointables_to_save,
    )

    loaded = loading.load_checkpointables(
        self.orbax_checkpointables_path, abstract_checkpointables=metadata
    )
    test_utils.assert_tree_equal(self, self.checkpointables_to_save, loaded)

  @parameterized.parameters(
      (options_lib.CheckpointLayout.SAFETENSORS, False),
      (options_lib.CheckpointLayout.SAFETENSORS, True),
      (options_lib.CheckpointLayout.ORBAX, False),
  )
  def test_load_async(
      self,
      layout: options_lib.CheckpointLayout,
      fail_in_finalize: bool,
  ):
    original_finalize_load = loading._LoadPyTreeResponse._finalize_load

    async def sleep_and_load(*args, **kwargs):
      if fail_in_finalize:
        raise RuntimeError('boom')
      await asyncio.sleep(2)
      return await original_finalize_load(*args, **kwargs)

    self.enter_context(
        mock.patch.object(
            loading._LoadPyTreeResponse,
            '_finalize_load',
            new=sleep_and_load,
        )
    )

    pytree = self.object_to_save
    if layout == options_lib.CheckpointLayout.SAFETENSORS:
      directory = self.safetensors_path
    else:
      directory = self.orbax_pytree_path

    mock_record = self.enter_context(
        mock.patch.object(monitoring, 'record_operation', autospec=True)
    )
    ctx = context_lib.Context()
    ctx.checkpoint_layout = layout
    with ctx:
      if layout != options_lib.CheckpointLayout.SAFETENSORS:
        with self.assertRaises(NotImplementedError):
          loading.load_async(directory)
        self._assert_load_telemetry(
            mock_record, monitoring.OperationStatus.STATUS_FAILURE
        )
        return

      start = time.time()
      response = loading.load_async(directory)

    if fail_in_finalize:
      with self.assertRaisesRegex(RuntimeError, 'boom'):
        response.result()
      self._assert_load_telemetry(
          mock_record, monitoring.OperationStatus.STATUS_FAILURE
      )
      return

    self.assertLess(time.time() - start, 1)
    loaded = response.result()
    self.assertGreater(time.time() - start, 2)
    test_utils.assert_tree_equal(self, pytree, loaded)
    self._assert_load_telemetry(
        mock_record, monitoring.OperationStatus.STATUS_SUCCESS
    )

  def _assert_load_telemetry(self, mock_record, expected_status):
    begin, end = (
        monitoring.OperationEvent.BEGIN,
        monitoring.OperationEvent.END,
    )
    load_op = monitoring.OperationType.OPERATION_TYPE_LOAD
    self.assertEqual(
        [
            (call.args[0], call.args[2], call.kwargs.get('status'))
            for call in mock_record.call_args_list
        ],
        [(begin, load_op, None), (end, load_op, expected_status)],
    )
    self.assertEqual(
        mock_record.call_args_list[0].args[1],
        mock_record.call_args_list[1].args[1],
    )

  # TODO(b/431045454): Add tests for abstract_checkpointables.

  def test_load_auto_resolution_mode_orbax(self):
    ctx = context_lib.Context()
    ctx.checkpoint_layout = options_lib.CheckpointLayout.ORBAX
    with ctx:
      loaded_orbax = loading.load(
          self.orbax_pytree_path,
          checkpointable_name=checkpoint_layout.AUTO_CHECKPOINTABLE_KEY,
      )
    test_utils.assert_tree_equal(self, self.object_to_save, loaded_orbax)

  def test_load_auto_resolution_mode_safetensors(self):
    ctx = context_lib.Context()
    ctx.checkpoint_layout = options_lib.CheckpointLayout.SAFETENSORS
    with ctx:
      loaded_safe = loading.load(
          self.safetensors_path,
          checkpointable_name=checkpoint_layout.AUTO_CHECKPOINTABLE_KEY,
      )
    test_utils.assert_tree_equal(self, self.object_to_save, loaded_safe)

  def test_load_auto_multiple_checkpointables_priority(self):
    # Save a checkpoint structure containing multiple checkpointable names.
    checkpointables = {
        'analytics': {'a': np.array([1, 2, 3])},
        STATE_CHECKPOINTABLE_KEY: {'a': np.array([1, 2, 3])},
        'pytree': {'b': np.array([4, 5, 6])},
    }
    multiple_path = epath.Path(self.test_dir.full_path) / 'multi_checkpoint'
    saving.save_checkpointables(multiple_path, checkpointables)

    # Triggering AUTO loading mode should prioritize resolving 'pytree'.
    ctx = context_lib.Context()
    ctx.checkpoint_layout = options_lib.CheckpointLayout.ORBAX
    with ctx:
      loaded = loading.load(multiple_path)

    test_utils.assert_tree_equal(
        self, checkpointables[STATE_CHECKPOINTABLE_KEY], loaded
    )

  def test_load_auto_non_pytree_fallback(self):
    # Save a checkpoint that intentionally omits the standard 'pytree' key.
    custom_checkpointables = {
        'custom_state': {'c': np.array([7, 8, 9])},
    }
    fallback_path = epath.Path(self.test_dir.full_path) / 'fallback_checkpoint'
    saving.save_checkpointables(fallback_path, custom_checkpointables)

    ctx = context_lib.Context()
    ctx.checkpoint_layout = options_lib.CheckpointLayout.ORBAX
    with ctx:
      loaded = loading.load(
          fallback_path,
          checkpointable_name=checkpoint_layout.AUTO_CHECKPOINTABLE_KEY,
      )

    # Returns the first valid checkpointable name alphabetically.
    test_utils.assert_tree_equal(
        self, custom_checkpointables['custom_state'], loaded
    )

  def test_load_indexing_and_structured_pytree_typing(self):
    loaded = loading.load(self.orbax_pytree_path)
    np.testing.assert_array_equal(loaded['a'], self.object_to_save['a'])

    ctx = context_lib.Context()
    ctx.checkpoint_layout = options_lib.CheckpointLayout.SAFETENSORS
    with ctx:
      async_loaded = loading.load_async(self.safetensors_path).result()
    np.testing.assert_allclose(async_loaded['b'], self.object_to_save['b'])

    class _StructuredState(typing.NamedTuple):
      weights: np.ndarray
      step: int

    state = _StructuredState(
        weights=np.array([1, 2], dtype=np.int32),
        step=3,
    )
    structured_path = epath.Path(self.test_dir.full_path) / 'structured_state'
    saving.save(structured_path, state)
    abstract_state = _StructuredState(
        weights=np.zeros((2,), dtype=np.int32),
        step=0,
    )
    restored = loading.load(structured_path, abstract_state=abstract_state)
    np.testing.assert_array_equal(restored.weights, state.weights)
    self.assertEqual(restored.step, 3)

  @parameterized.named_parameters(
      ('raw_pytree', False),
      ('checkpoint_metadata', True),
  )
  def test_load_with_abstract_mesh(self, wrap_in_metadata: bool):
    # Tests that load works with abstract_state containing an
    # AbstractMesh, similar to the pattern used when loading NNX models.
    # See:
    # https://flax.readthedocs.io/en/stable/guides/checkpointing.html#restore-checkpoints

    # The functionality being tested depends on jax.sharding.get_mesh being
    # available in the current JAX version.
    if not hasattr(jax.sharding, 'get_mesh'):
      self.skipTest('Current JAX version does not support get_mesh.')

    data = {'w': np.ones((8, 8), dtype=np.float32)}
    save_path = epath.Path(self.test_dir.full_path) / 'abstract_mesh_checkpoint'
    saving.save(save_path, data)

    # Construct an AbstractMesh and NamedSharding and an abstract_pytree that
    # uses it, simulating the output of nnx.eval_shape().
    abstract_mesh = jax.sharding.AbstractMesh(
        axis_sizes=(1, 1), axis_names=('x', 'y')
    )
    abstract_mesh_sharding = NamedSharding(abstract_mesh, P('x', 'y'))
    abstract_pytree = {
        'w': jax.ShapeDtypeStruct(
            (8, 8), jnp.float32, sharding=abstract_mesh_sharding
        )
    }
    if wrap_in_metadata:
      abstract_state = metadata_types.CheckpointMetadata(
          path=save_path, metadata=abstract_pytree
      )
    else:
      abstract_state = abstract_pytree

    # Load with a concrete mesh context and validate.
    concrete_mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ('x', 'y'))
    with jax.set_mesh(concrete_mesh):
      loaded = loading.load(save_path, abstract_state=abstract_state)

    # Convert to numpy for comparison with the original numpy 'data'
    loaded_np = jax.tree.map(np.array, loaded)
    test_utils.assert_tree_equal(self, data, loaded_np)
    # Verify the loaded array has the concrete sharding/devices
    self.assertEqual(loaded['w'].sharding.mesh, concrete_mesh)

  @parameterized.named_parameters(
      ('raw_checkpointables', False),
      ('checkpoint_metadata', True),
  )
  def test_load_checkpointables_with_abstract_mesh(
      self, wrap_in_metadata: bool
  ):
    if not hasattr(jax.sharding, 'get_mesh'):
      self.skipTest('Current JAX version does not support get_mesh.')

    data = {'state': {'w': np.ones((8, 8), dtype=np.float32)}}
    save_path = (
        epath.Path(self.test_dir.full_path) / 'abstract_mesh_checkpointables'
    )
    saving.save_checkpointables(save_path, data)

    abstract_mesh = jax.sharding.AbstractMesh(
        axis_sizes=(1, 1), axis_names=('x', 'y')
    )
    abstract_mesh_sharding = NamedSharding(abstract_mesh, P('x', 'y'))
    abstract_checkpointables = {
        'state': {
            'w': jax.ShapeDtypeStruct(
                (8, 8), jnp.float32, sharding=abstract_mesh_sharding
            )
        }
    }
    if wrap_in_metadata:
      abstract_checkpointables = metadata_types.CheckpointMetadata(
          path=save_path, metadata=abstract_checkpointables
      )

    concrete_mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ('x', 'y'))
    with jax.set_mesh(concrete_mesh):
      loaded = loading.load_checkpointables(
          save_path, abstract_checkpointables=abstract_checkpointables
      )

    loaded_np = jax.tree.map(np.array, loaded)
    test_utils.assert_tree_equal(self, data, loaded_np)
    self.assertEqual(loaded['state']['w'].sharding.mesh, concrete_mesh)

  def test_load_with_empty_checkpoint_metadata(self):
    metadata = metadata_types.CheckpointMetadata(
        path=self.orbax_pytree_path, metadata=None
    )
    loaded = loading.load(self.orbax_pytree_path, abstract_state=metadata)
    test_utils.assert_tree_equal(self, self.object_to_save, loaded)

  @parameterized.parameters(2, None)
  def test_save_and_load_forward_primary_host(self, primary_host):
    ctx = context_lib.Context()
    ctx.multiprocessing_options.barrier_sync_key_prefix = 'run'
    ctx.multiprocessing_options.primary_host = primary_host
    expected_kwargs = dict(
        prefix='run', processes=None, primary_host=primary_host
    )
    with (
        ctx,
        mock.patch.object(
            synchronization,
            'synchronize_next_operation_id',
            autospec=True,
        ) as sync_op_id,
        mock.patch.object(
            saving_execution,
            '_execute_save_checkpointables',
            autospec=True,
        ),
    ):
      saving.save_async(self.orbax_pytree_path, self.object_to_save)
      sync_op_id.assert_awaited_once_with(**expected_kwargs)
      sync_op_id.reset_mock()
      loading.load(self.orbax_pytree_path)
      sync_op_id.assert_awaited_once_with(**expected_kwargs)


if __name__ == '__main__':
  absltest.main()
