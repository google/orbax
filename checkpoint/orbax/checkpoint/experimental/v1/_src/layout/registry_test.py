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

import sys
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
import numpy as np
from orbax.checkpoint import args
from orbax.checkpoint.v0._src.checkpointers import checkpointer
from orbax.checkpoint.v0._src.handlers import composite_checkpoint_handler
from orbax.checkpoint.v0._src.handlers import standard_checkpoint_handler
from orbax.checkpoint.checkpoint_manager import CheckpointManager
from orbax.checkpoint.experimental.v1._src.layout import checkpoint_layout
from orbax.checkpoint.experimental.v1._src.layout import orbax_layout
from orbax.checkpoint.experimental.v1._src.layout import orbax_v0_layout
from orbax.checkpoint.experimental.v1._src.layout import registry
from orbax.checkpoint.experimental.v1._src.layout import safetensors_layout
from orbax.checkpoint.experimental.v1._src.saving import saving
import safetensors.numpy


STATE_CHECKPOINTABLE_KEY = checkpoint_layout.STATE_CHECKPOINTABLE_KEY


async def get_pytree_spec(path, layout_enum, pytree_name=None):
  resolver = await registry.CheckpointLayoutResolver.resolve(
      path, layout_enum, pytree_name=pytree_name
  )
  return resolver.layout, resolver.pytree_name
CheckpointLayoutEnum = registry.CheckpointLayoutEnum


class PyTreeCheckpointableResolutionAsyncTest(
    parameterized.TestCase, unittest.IsolatedAsyncioTestCase
):

  def setUp(self):
    super().setUp()
    self.root_directory = epath.Path(self.create_tempdir())
    self.v1_directory = self.root_directory / 'v1'
    saving.save(
        self.v1_directory,
        {'a': 1, 'b': 2},  # pyrefly: ignore[bad-argument-type]
    )
    self.v0_directory = self.root_directory / 'v0'
    ckptr = checkpointer.Checkpointer(
        composite_checkpoint_handler.CompositeCheckpointHandler()
    )
    ckptr.save(
        self.v0_directory,
        composite_checkpoint_handler.CompositeArgs(
            state=standard_checkpoint_handler.StandardSaveArgs({'a': 1, 'b': 2})
        ),
    )

  async def test_root_directory(self):
    # Root directory is not a valid checkpoint.
    with self.assertRaises(registry.InvalidLayoutError):
      await get_pytree_spec(
          self.root_directory, CheckpointLayoutEnum.ORBAX, None
      )

  async def test_v1_valid_name(self):
    layout, resolved_name = await get_pytree_spec(
        self.v1_directory, CheckpointLayoutEnum.ORBAX, STATE_CHECKPOINTABLE_KEY
    )
    self.assertEqual(resolved_name, STATE_CHECKPOINTABLE_KEY)
    self.assertIsInstance(layout, orbax_layout.OrbaxLayout)
    self.assertTrue(await orbax_layout.has_indicator_file(self.v1_directory))

  @parameterized.parameters([None, 'pytree', 'params'])
  async def test_v1_invalid_name(self, checkpointable_name):
    with self.assertRaises(registry.InvalidLayoutError):
      await get_pytree_spec(
          self.v1_directory, CheckpointLayoutEnum.ORBAX, checkpointable_name
      )

  async def test_v0_valid_name(self):
    layout, resolved_name = await get_pytree_spec(
        self.v0_directory, CheckpointLayoutEnum.ORBAX, 'state'
    )
    self.assertEqual(resolved_name, 'state')
    self.assertIsInstance(layout, orbax_v0_layout.OrbaxV0Layout)
    self.assertFalse(await orbax_layout.has_indicator_file(self.v0_directory))

  @parameterized.parameters([None, 'params'])
  async def test_v0_invalid_name(self, checkpointable_name):
    with self.assertRaises(registry.InvalidLayoutError):
      await get_pytree_spec(
          self.v0_directory, CheckpointLayoutEnum.ORBAX, checkpointable_name
      )

  async def test_v1_direct_path(self):
    with self.assertRaises(registry.InvalidLayoutError):
      await get_pytree_spec(
          self.v1_directory / STATE_CHECKPOINTABLE_KEY,
          CheckpointLayoutEnum.ORBAX,
          None,
      )

  async def test_v0_child_path_load_failure(self):
    with self.assertRaises(registry.InvalidLayoutError):
      await get_pytree_spec(
          self.v0_directory / 'state', CheckpointLayoutEnum.ORBAX, None
      )

  async def test_v1_missing_indicator_file(self):
    (self.v1_directory / orbax_layout.ORBAX_CHECKPOINT_INDICATOR_FILE).unlink()
    with self.assertRaises(registry.InvalidLayoutError):
      await get_pytree_spec(
          self.v1_directory, CheckpointLayoutEnum.ORBAX, None
      )

  async def test_v0_checkpoint_path(self):
    with self.assertRaises(registry.InvalidLayoutError):
      await get_pytree_spec(
          self.v0_directory, CheckpointLayoutEnum.ORBAX, None
      )

  async def test_v1_checkpoint_path_missing_pytree_metadata(self):
    (self.v1_directory / orbax_layout.ORBAX_CHECKPOINT_INDICATOR_FILE).unlink()
    (self.v1_directory / STATE_CHECKPOINTABLE_KEY / '_METADATA').unlink()
    with self.assertRaises(registry.InvalidLayoutError):
      await get_pytree_spec(
          self.v1_directory, CheckpointLayoutEnum.ORBAX, None
      )

  async def test_v0_checkpoint_path_missing_pytree_metadata(self):
    (self.v0_directory / 'state' / '_METADATA').unlink()
    with self.assertRaises(registry.InvalidLayoutError):
      await get_pytree_spec(
          self.v0_directory, CheckpointLayoutEnum.ORBAX, None
      )

  async def test_v0_flat(self):
    flat_directory = self.root_directory / 'v0_flat'
    ckptr = checkpointer.Checkpointer(
        standard_checkpoint_handler.StandardCheckpointHandler()
    )
    ckptr.save(
        flat_directory,
        standard_checkpoint_handler.StandardSaveArgs({'a': 1, 'b': 2}),
    )

    layout, resolved_name = await get_pytree_spec(
        flat_directory, CheckpointLayoutEnum.ORBAX, None
    )
    self.assertIsNone(resolved_name)
    self.assertIsInstance(layout, orbax_v0_layout.OrbaxV0Layout)

  async def test_v0_flat_auto_skips_ocdbt_process_dirs(self):
    flat_directory = self.root_directory / 'v0_flat_multihost'
    ckptr = checkpointer.Checkpointer(
        standard_checkpoint_handler.StandardCheckpointHandler()
    )
    ckptr.save(
        flat_directory,
        standard_checkpoint_handler.StandardSaveArgs({'a': 1, 'b': 2}),
    )
    for idx in range(4):
      (flat_directory / f'ocdbt.process_{idx}').mkdir(exist_ok=True)
    with mock.patch.object(
        orbax_v0_layout.OrbaxV0Layout,
        'validate',
        wraps=orbax_v0_layout.OrbaxV0Layout().validate,
    ) as spy_validate:
      layout, resolved_name = await get_pytree_spec(
          flat_directory,
          CheckpointLayoutEnum.ORBAX,
          checkpoint_layout.AUTO_CHECKPOINTABLE_KEY,
      )
    self.assertIsNone(resolved_name)
    self.assertIsInstance(layout, orbax_v0_layout.OrbaxV0Layout)
    validated_names = [call.args[1] for call in spy_validate.call_args_list]
    self.assertEqual(validated_names, [None])

  async def test_auto_short_circuits_when_state_is_valid(self):
    for idx in range(4):
      (self.v1_directory / f'extra_{idx}').mkdir(exist_ok=True)
    with mock.patch.object(
        orbax_layout.OrbaxLayout,
        'validate',
        wraps=orbax_layout.OrbaxLayout().validate,
    ) as spy_validate:
      layout, resolved_name = await get_pytree_spec(
          self.v1_directory,
          CheckpointLayoutEnum.ORBAX,
          checkpoint_layout.AUTO_CHECKPOINTABLE_KEY,
      )
    self.assertEqual(resolved_name, STATE_CHECKPOINTABLE_KEY)
    self.assertIsInstance(layout, orbax_layout.OrbaxLayout)
    validated_names = [call.args[1] for call in spy_validate.call_args_list]
    self.assertEqual(validated_names, [STATE_CHECKPOINTABLE_KEY])

  async def test_auto_validates_non_state_candidates_in_batches(self):
    ckpt_dir = self.root_directory / 'v1_many_items'
    saving.save(
        ckpt_dir,
        {'a': 1, 'b': 2},  # pyrefly: ignore[bad-argument-type]
    )
    # pylint: disable-next=protected-access
    batch_size = registry._AUTO_VALIDATE_BATCH_SIZE
    (ckpt_dir / STATE_CHECKPOINTABLE_KEY).rename(ckpt_dir / 'item_05')
    for idx in range(batch_size * 2 + 4):
      if idx != 5:
        (ckpt_dir / f'item_{idx:02d}').mkdir(exist_ok=True)

    with mock.patch.object(
        orbax_layout.OrbaxLayout,
        'validate',
        wraps=orbax_layout.OrbaxLayout().validate,
    ) as spy_validate:
      layout, resolved_name = await get_pytree_spec(
          ckpt_dir,
          CheckpointLayoutEnum.ORBAX,
          checkpoint_layout.AUTO_CHECKPOINTABLE_KEY,
      )
    self.assertEqual(resolved_name, 'item_05')
    self.assertIsInstance(layout, orbax_layout.OrbaxLayout)
    validated_names = [call.args[1] for call in spy_validate.call_args_list]
    self.assertLen(validated_names, batch_size)

  async def test_v1_flat_errors(self):
    flat_directory = self.root_directory / 'v1_flat'
    ckptr = checkpointer.Checkpointer(
        standard_checkpoint_handler.StandardCheckpointHandler()
    )
    ckptr.save(
        flat_directory,
        standard_checkpoint_handler.StandardSaveArgs({'a': 1}),
    )
    # Mutlitate to become V1 by adding indicator file
    (flat_directory / orbax_layout.ORBAX_CHECKPOINT_INDICATOR_FILE).touch()

    self.assertTrue(await orbax_layout.has_indicator_file(flat_directory))

    # V1 checkpoints cannot be flat
    with self.assertRaises(registry.InvalidLayoutError):
      await get_pytree_spec(
          flat_directory, CheckpointLayoutEnum.ORBAX, None
      )

  async def test_lower_level_error_propagation(self):
    with mock.patch.object(
        orbax_layout, 'has_tensorstore_data_files', new_callable=mock.AsyncMock
    ) as mock_has_ts:
      mock_has_ts.side_effect = PermissionError('Permission denied')
      with self.assertRaises(PermissionError):
        await get_pytree_spec(
            self.v1_directory,
            CheckpointLayoutEnum.ORBAX,
            checkpoint_layout.AUTO_CHECKPOINTABLE_KEY,
        )



class DetectLayoutTest(
    parameterized.TestCase, unittest.IsolatedAsyncioTestCase
):

  def setUp(self):
    super().setUp()
    self.root_directory = epath.Path(self.create_tempdir())
    self.v1_directory = self.root_directory / 'v1'
    saving.save(
        self.v1_directory,
        {'a': 1, 'b': 2},  # pyrefly: ignore[bad-argument-type]
    )
    self.v0_directory = self.root_directory / 'v0'
    ckptr = checkpointer.Checkpointer(
        composite_checkpoint_handler.CompositeCheckpointHandler()
    )
    ckptr.save(
        self.v0_directory,
        composite_checkpoint_handler.CompositeArgs(
            state=standard_checkpoint_handler.StandardSaveArgs({'a': 1, 'b': 2})
        ),
    )
    self.v0_flat_directory = self.root_directory / 'v0_flat'
    ckptr_flat = checkpointer.Checkpointer(
        standard_checkpoint_handler.StandardCheckpointHandler()
    )
    ckptr_flat.save(
        self.v0_flat_directory,
        standard_checkpoint_handler.StandardSaveArgs({'a': 1, 'b': 2}),
    )
    self.safetensors_dir = self.root_directory / 'safetensors_dir'
    self.safetensors_dir.mkdir()
    self.safetensors_file = self.safetensors_dir / 'model.safetensors'
    safetensors.numpy.save_file(
        {'weight': np.ones((2, 2))}, str(self.safetensors_file)
    )

  async def test_detect_safetensors_file(self):
    detected = await registry.detect_layout(self.safetensors_file)
    self.assertEqual(detected, CheckpointLayoutEnum.SAFETENSORS)

  async def test_detect_safetensors_directory(self):
    detected = await registry.detect_layout(self.safetensors_dir)
    self.assertEqual(detected, CheckpointLayoutEnum.SAFETENSORS)

  async def test_detect_orbax_v1(self):
    detected = await registry.detect_layout(self.v1_directory)
    self.assertEqual(detected, CheckpointLayoutEnum.ORBAX)

  async def test_detect_orbax_v0(self):
    detected = await registry.detect_layout(self.v0_directory)
    self.assertEqual(detected, CheckpointLayoutEnum.ORBAX)

  async def test_detect_orbax_v0_flat(self):
    detected = await registry.detect_layout(self.v0_flat_directory)
    self.assertEqual(detected, CheckpointLayoutEnum.ORBAX)

  async def test_detect_unrecognized_directory_raises(self):
    empty_dir = self.root_directory / 'empty'
    empty_dir.mkdir()
    with self.assertRaises(registry.InvalidLayoutError):
      await registry.detect_layout(empty_dir)

  async def test_auto_save_path_resolves_to_orbax(self):
    cls = await registry.get_layout_class(CheckpointLayoutEnum.AUTO, path=None)
    self.assertEqual(cls, orbax_layout.OrbaxLayout)

  async def test_auto_with_path(self):
    cls_v1 = await registry.get_layout_class(
        CheckpointLayoutEnum.AUTO, path=self.v1_directory
    )
    self.assertEqual(cls_v1, orbax_layout.OrbaxLayout)

    cls_v0 = await registry.get_layout_class(
        CheckpointLayoutEnum.AUTO, path=self.v0_directory
    )
    self.assertEqual(cls_v0, orbax_v0_layout.OrbaxV0Layout)

    cls_st = await registry.get_layout_class(
        CheckpointLayoutEnum.AUTO, path=self.safetensors_dir
    )
    self.assertEqual(cls_st, safetensors_layout.SafetensorsLayout)

  async def test_resolver_with_auto(self):
    resolver = await registry.CheckpointLayoutResolver.resolve(
        self.v1_directory,
        CheckpointLayoutEnum.AUTO,
        pytree_name=checkpoint_layout.AUTO_CHECKPOINTABLE_KEY,
    )
    self.assertEqual(resolver.pytree_name, STATE_CHECKPOINTABLE_KEY)
    self.assertIsInstance(resolver.layout, orbax_layout.OrbaxLayout)

  async def test_nonexistent_safetensors_raises_invalid_layout(self):
    missing_st = self.root_directory / 'nonexistent.safetensors'
    with self.assertRaises(registry.InvalidLayoutError):
      await registry.detect_layout(missing_st)



class IsOrbaxCheckpointTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.root_directory = epath.Path(self.create_tempdir())
    self.v1_directory = self.root_directory / 'v1'
    saving.save(
        self.v1_directory,
        {'a': 1, 'b': 2},  # pyrefly: ignore[bad-argument-type]
    )
    self.composite_dir = self.root_directory / 'composite_checkpoint'
    mngr = CheckpointManager(self.composite_dir)
    mngr.save(
        0,
        args=args.Composite(state=args.StandardSave({'a': 1, 'b': 2})),
    )
    mngr.wait_until_finished()

  def test_is_orbax_checkpoint(self):
    self.assertTrue(registry.is_orbax_checkpoint(self.v1_directory))
    self.assertTrue(orbax_layout.is_orbax_v1_checkpoint(self.v1_directory))
    self.assertTrue(registry.is_orbax_checkpoint(self.composite_dir / '0'))
    self.assertTrue(
        orbax_v0_layout.is_orbax_v0_checkpoint(self.composite_dir / '0')
    )


if __name__ == '__main__':
  absltest.main()
