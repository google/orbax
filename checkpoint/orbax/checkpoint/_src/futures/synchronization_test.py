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

import itertools
import time
from unittest import mock
from absl.testing import absltest
from orbax.checkpoint import options as options_lib
from orbax.checkpoint._src.futures import synchronization
from orbax.checkpoint._src.multihost import multihost


OperationIdGenerator = synchronization.OperationIdGenerator
MultihostSynchronizedValue = synchronization.MultihostSynchronizedValue


class OperationIdGeneratorTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    OperationIdGenerator._operation_id_counter = itertools.count()
    OperationIdGenerator._operation_id = next(
        OperationIdGenerator._operation_id_counter
    )

  def test_get_operation_id(self):
    OperationIdGenerator.next_operation_id()
    operation_id_1 = OperationIdGenerator.get_current_operation_id()

    OperationIdGenerator.next_operation_id()
    operation_id_2 = OperationIdGenerator.get_current_operation_id()

    self.assertEqual(operation_id_1, "1")
    self.assertEqual(operation_id_2, "2")

    with self.subTest("sole_host_uses_own_clock"):
      start_ns = time.time_ns()
      with OperationIdGenerator.share_operation_id("key", is_source=True):
        pass
      self.assertBetween(
          int(OperationIdGenerator.get_current_operation_id()),
          start_ns,
          time.time_ns(),
      )

    with (
        self.subTest("no_distributed_client_keeps_counter"),
        mock.patch.object(
            multihost,
            "should_skip_process_sync",
            autospec=True,
            return_value=False,
        ),
    ):
      with OperationIdGenerator.share_operation_id("key", is_source=True):
        pass
      self.assertEqual(OperationIdGenerator.get_current_operation_id(), "4")


class MultihostSynchronizedValueTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.thread_save_barrier_sync_fn = mock.MagicMock()
    self.value_holder = MultihostSynchronizedValue(
        value="initial_value",
        multiprocessing_options=options_lib.MultiprocessingOptions(),
        async_options=options_lib.AsyncOptions(
            barrier_sync_fn=self.thread_save_barrier_sync_fn
        ),
    )

  def test_get(self):
    self.assertEqual(self.value_holder.get(), "initial_value")

  def test_set(self):
    new_value = "new_value"
    self.value_holder.set(new_value)
    self.assertEqual(self.value_holder.get(), new_value)
    self.assertEqual(self.thread_save_barrier_sync_fn.call_count, 2)


if __name__ == "__main__":
  absltest.main()
