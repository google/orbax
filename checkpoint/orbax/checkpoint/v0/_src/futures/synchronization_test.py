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
from typing import Any
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
from orbax.checkpoint.v0 import options as options_lib
from orbax.checkpoint.v0._src.futures import signaling_client
from orbax.checkpoint.v0._src.futures import synchronization
from orbax.checkpoint.v0._src.multihost import multihost


OperationIdGenerator = synchronization.OperationIdGenerator
MultihostSynchronizedValue = synchronization.MultihostSynchronizedValue


class OperationIdGeneratorTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    OperationIdGenerator._operation_id_counter = itertools.count()
    OperationIdGenerator._operation_id = next(
        OperationIdGenerator._operation_id_counter
    )
    OperationIdGenerator.reset_share_counters()

  def _enter_distributed_client(self, synced_id: str) -> Any:
    mock_client = mock.create_autospec(
        signaling_client.SignalingClient, instance=True
    )
    mock_client.blocking_key_value_get.return_value = synced_id
    self.enter_context(
        mock.patch.object(
            multihost,
            "is_jax_distributed_client_initialized",
            autospec=True,
            return_value=True,
        )
    )
    self.enter_context(
        mock.patch.object(
            signaling_client,
            "get_signaling_client",
            autospec=True,
            return_value=mock_client,
        )
    )
    return mock_client

  @parameterized.named_parameters(
      ("distributed_source", True, "111"),
      ("distributed_non_source", False, "222"),
  )
  def test_share_operation_id_distributed(
      self,
      is_source: bool,
      synced_id: str,
  ) -> None:
    mock_client = self._enter_distributed_client(synced_id)
    start_ns = time.time_ns()
    kv_key = "key_a/operation_id/0"
    with OperationIdGenerator.share_operation_id(
        "key_a", is_source=is_source, skip_sync=False
    ) as sync_id:
      self.assertEqual(sync_id, "0")
      # Source writes before the barrier; all hosts read only after it.
      if is_source:
        mock_client.key_value_set.assert_called_once_with(
            kv_key, mock.ANY, allow_overwrite=True
        )
        self.assertBetween(
            int(mock_client.key_value_set.call_args.args[1]),
            start_ns,
            time.time_ns(),
        )
      else:
        mock_client.key_value_set.assert_not_called()
      mock_client.blocking_key_value_get.assert_not_called()
    mock_client.blocking_key_value_get.assert_called_once_with(
        kv_key, multihost.coordination_timeout()
    )
    self.assertEqual(OperationIdGenerator.get_current_operation_id(), synced_id)

  def test_share_operation_id_increments_per_key_counter(self) -> None:
    mock_client = self._enter_distributed_client("111")
    with OperationIdGenerator.share_operation_id(
        "key_a", is_source=True, skip_sync=False
    ) as sync_id:
      self.assertEqual(sync_id, "0")
    with OperationIdGenerator.share_operation_id(
        "key_a", is_source=True, skip_sync=False
    ) as sync_id:
      self.assertEqual(sync_id, "1")
    with OperationIdGenerator.share_operation_id(
        "key_b", is_source=True, skip_sync=False
    ) as sync_id:
      self.assertEqual(sync_id, "0")
    OperationIdGenerator.reset_share_counters("7:")
    with OperationIdGenerator.share_operation_id(
        "key_a", is_source=True, skip_sync=False
    ) as sync_id:
      self.assertEqual(sync_id, "7:0")
    mock_client.blocking_key_value_get.assert_called_with(
        "key_a/operation_id/7:0", multihost.coordination_timeout()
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
      with OperationIdGenerator.share_operation_id(
          "key", is_source=True, skip_sync=True
      ):
        pass
      self.assertBetween(
          int(OperationIdGenerator.get_current_operation_id()),
          start_ns,
          time.time_ns(),
      )

    with self.subTest("no_distributed_client_keeps_counter"):
      with OperationIdGenerator.share_operation_id(
          "key", is_source=True, skip_sync=False
      ):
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
