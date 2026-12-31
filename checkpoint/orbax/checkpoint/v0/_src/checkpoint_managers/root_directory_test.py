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

import datetime
import json
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from orbax.checkpoint.v0._src.checkpoint_managers import root_directory
from orbax.checkpoint.v0._src.metadata import checkpoint as checkpoint_metadata
from orbax.checkpoint.v0._src.multihost import multihost
from orbax.checkpoint.v0._src.path import step as step_lib


def _write(path: epath.Path, metadata) -> None:
  path.write_text(json.dumps(metadata))


def _read(path: epath.Path):
  return json.loads(path.read_text()) if path.exists() else None


class RootDirectoryTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.directory = epath.Path(self.create_tempdir().full_path) / 'root'
    self.sync = self.enter_context(
        mock.patch.object(multihost, 'sync_global_processes', autospec=True)
    )

  def test_create(self):
    root_directory.create(self.directory, barrier_sync_key_prefix='trainer')
    self.assertTrue(self.directory.exists())
    self.sync.assert_called_once()
    self.assertEqual(
        self.sync.call_args.args[0],
        'trainer_CheckpointManager:create_directory',
    )

  def test_create_on_other_host(self):
    root_directory.create(
        self.directory, primary_host=multihost.process_index() + 1
    )
    self.assertFalse(self.directory.exists())
    self.sync.assert_called_once()

  @parameterized.named_parameters(
      dict(testcase_name='empty', active_processes=set()),
      dict(testcase_name='excludes_primary_host', active_processes={-1}),
  )
  def test_create_with_invalid_active_processes(self, active_processes):
    with self.assertRaises(ValueError):
      root_directory.create(self.directory, active_processes=active_processes)
    self.sync.assert_not_called()

  def test_save_root_metadata_once(self):
    metadata_directory = self.directory / root_directory.METADATA_DIRECTORY_NAME
    self.assertEqual(
        root_directory.save_root_metadata(
            metadata_directory, {'foo': 'bar'}, write=_write
        ),
        {'foo': 'bar'},
    )
    # Not overwritten.
    self.assertIsNone(
        root_directory.save_root_metadata(
            metadata_directory, {'baz': 1}, write=_write
        )
    )
    self.assertEqual(self.sync.call_count, 2)
    root_metadata = root_directory.read_root_metadata(
        metadata_directory, read=_read
    )
    assert root_metadata is not None
    self.assertEqual(root_metadata.custom_metadata, {'foo': 'bar'})

  def test_save_no_root_metadata(self):
    metadata_directory = self.directory / root_directory.METADATA_DIRECTORY_NAME
    self.assertIsNone(
        root_directory.save_root_metadata(
            metadata_directory, None, write=_write
        )
    )
    self.assertFalse(metadata_directory.exists())
    self.sync.assert_called_once()

  def test_read_missing_root_metadata(self):
    self.assertIsNone(
        root_directory.read_root_metadata(
            self.directory / root_directory.METADATA_DIRECTORY_NAME, read=_read
        )
    )

  def test_read_legacy_root_metadata(self):
    metadata_directory = self.directory / root_directory.METADATA_DIRECTORY_NAME
    metadata_directory.mkdir(parents=True)
    _write(
        checkpoint_metadata.root_metadata_file_path(
            metadata_directory, legacy=True
        ),
        {'custom_metadata': {'foo': 'bar'}},
    )
    root_metadata = root_directory.read_root_metadata(
        metadata_directory, read=_read
    )
    assert root_metadata is not None
    self.assertEqual(root_metadata.custom_metadata, {'foo': 'bar'})

  def test_read_unreadable_root_metadata(self):
    metadata_directory = self.directory / root_directory.METADATA_DIRECTORY_NAME
    metadata_directory.mkdir(parents=True)
    with self.assertRaises(IOError):
      root_directory.read_root_metadata(
          metadata_directory, read=lambda path: None
      )

  def test_load_from_missing_directory(self):
    self.assertEmpty(
        root_directory.load_checkpoint_infos(
            self.directory / 'missing',
            step_lib.standard_name_format(),
            read_metrics=lambda step: None,
        )
    )

  @parameterized.parameters(True, False)
  def test_load_checkpoint_infos(self, skip_metadata_read):
    for step in (2, 0, 1):
      (self.directory / str(step)).mkdir(parents=True)
    read_metrics = mock.Mock(side_effect=lambda step: {'step': step})
    infos = root_directory.load_checkpoint_infos(
        self.directory,
        step_lib.standard_name_format(),
        read_metrics=read_metrics,
        skip_metadata_read=skip_metadata_read,
    )
    self.assertEqual([info.step for info in infos], [0, 1, 2])
    if skip_metadata_read:
      read_metrics.assert_not_called()
      self.assertTrue(
          all(info.time == datetime.datetime.min for info in infos)
      )
      self.assertTrue(all(info.metrics is None for info in infos))
    else:
      self.assertEqual(
          [info.metrics for info in infos],
          [{'step': 0}, {'step': 1}, {'step': 2}],
      )


if __name__ == '__main__':
  absltest.main()
