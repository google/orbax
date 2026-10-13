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

from unittest import mock

from absl import flags
from orbax.checkpoint.proto import checkpoint_operation_pb2
from orbax.checkpoint.v0._src.checkpointers import checkpointer as checkpointer_lib
from orbax.checkpoint.v0._src.checkpointers import checkpointer_test_utils
from orbax.checkpoint.v0._src.logging import checkpoint_operation_logging
from orbax.checkpoint.v0._src.logging import monitoring
from orbax.checkpoint.v0._src.multihost import multihost
from orbax.checkpoint.v0._src.testing import multiprocess_test


FLAGS = flags.FLAGS


class CheckpointerTest(
    checkpointer_test_utils.CheckpointerTestBase.Test,
    multiprocess_test.MultiProcessTest,
):

  def checkpointer(self, handler, **kwargs):
    return checkpointer_lib.Checkpointer(handler, **kwargs)

  def test_save_metrics(self):
    handler = checkpointer_test_utils.PyTreeCheckpointHandler()
    checkpointer = self.checkpointer(handler)
    with mock.patch(
        'jax.monitoring.record_event_duration_secs'
    ) as mock_record_duration:
      checkpointer.save(
          self.directory,
          args=checkpointer_test_utils.args.PyTreeSave(self.pytree),
      )
      recorded_metrics = [
          call[0][0] for call in mock_record_duration.call_args_list
      ]
      if multihost.is_primary_host(checkpointer._primary_host):
        self.assertIn(
            '/jax/orbax/write/blocking_duration_secs', recorded_metrics
        )
      self.assertIn(
          '/jax/orbax/write/blocking_tree_map_duration_secs', recorded_metrics
      )
      self.assertIn(
          '/jax/orbax/write/blocking_d2h_duration_secs', recorded_metrics
      )
    checkpointer.close()

  def test_restore_records_operation(self):
    proto_cls = checkpoint_operation_pb2.CheckpointOperation
    restore_args = checkpointer_test_utils.args.PyTreeRestore(
        restore_args=self.pytree_restore_args
    )
    missing_dir = self.directory.parent / 'missing'
    records: list[checkpoint_operation_pb2.CheckpointOperation] = []
    with self.checkpointer(
        checkpointer_test_utils.PyTreeCheckpointHandler()
    ) as checkpointer:
      checkpointer.save(
          self.directory,
          args=checkpointer_test_utils.args.PyTreeSave(self.pytree),
      )
      with mock.patch.object(monitoring, '_recorders', []):
        monitoring.initialize(
            checkpoint_operation_logging.OperationMetricRecorder(
                sink=records.append
            )
        )
        checkpointer.restore(self.directory, args=restore_args)
        checkpointer.restore(self.directory, args=restore_args)
        with self.assertRaisesRegex(FileNotFoundError, 'not found'):
          checkpointer.restore(missing_dir)

    self.assertLen(records, 3)
    op_ids = [record.operation_id for record in records]
    self.assertTrue(all(op_ids))
    self.assertLen(set(op_ids), 3)
    status = monitoring.OperationStatus
    self.assertEqual(
        [
            (
                record.status,
                record.storage_metadata.directory,
                record.HasField('error_info'),
            )
            for record in records
        ],
        [
            (status.STATUS_SUCCESS, str(self.directory), False),
            (status.STATUS_SUCCESS, str(self.directory), False),
            (status.STATUS_FAILURE, str(missing_dir), True),
        ],
    )
    expected_common = (
        monitoring.OperationType.OPERATION_TYPE_LOAD,
        proto_cls.StorageType.STORAGE_TYPE_OTHER,
        proto_cls.RuntimeMetadata(
            runtime=proto_cls.Runtime.RUNTIME_MCJAX,
            process_index=multihost.process_index(),
            process_count=multihost.process_count(),
            is_controller=False,
        ),
    )
    for record in records:
      self.assertEqual(
          (
              record.operation_type,
              record.storage_metadata.type,
              record.runtime_metadata,
          ),
          expected_common,
      )
      self.assertGreater(record.start_time.ToNanoseconds(), 0)
      self.assertGreaterEqual(
          record.end_time.ToNanoseconds(), record.start_time.ToNanoseconds()
      )
    self.assertEqual(records[2].error_info.error_type, 'FileNotFoundError')
    self.assertIn('not found', records[2].error_info.error_message)
    self.assertNotEmpty(records[2].error_info.stack_frames)


if __name__ == '__main__':
  multiprocess_test.main()
