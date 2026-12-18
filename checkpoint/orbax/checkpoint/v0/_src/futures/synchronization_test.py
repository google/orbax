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
_share = OperationIdGenerator.share_operation_id
_current_id = OperationIdGenerator.get_current_operation_id


class OperationIdGeneratorTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    OperationIdGenerator._operation_id_counter = itertools.count()
    OperationIdGenerator._operation_id = next(
        OperationIdGenerator._operation_id_counter
    )
    OperationIdGenerator.reset_share_counters()

  def _patch_client(self, synced_id: str = "111") -> Any:
    client = mock.create_autospec(
        signaling_client.SignalingClient, instance=True
    )
    client.blocking_key_value_get.return_value = synced_id
    for mod, attr, val in (
        (multihost, "is_jax_distributed_client_initialized", True),
        (signaling_client, "get_signaling_client", client),
    ):
      self.enter_context(
          mock.patch.object(mod, attr, autospec=True, return_value=val)
      )
    return client

  @parameterized.named_parameters(
      ("source", True, "111"), ("non_source", False, "222")
  )
  def test_share_operation_id_distributed(
      self, is_source: bool, synced_id: str
  ) -> None:
    client = self._patch_client(synced_id)
    start_ns, kv_key = time.time_ns(), "key_a/operation_id/0"
    with _share("key_a", is_source=is_source, skip_sync=False) as sync_id:
      self.assertEqual(sync_id, "0")
      # Source writes before the barrier; all hosts read only after it.
      if is_source:
        client.key_value_set.assert_called_once_with(
            kv_key, mock.ANY, allow_overwrite=True
        )
        self.assertBetween(
            int(client.key_value_set.call_args.args[1]),
            start_ns,
            time.time_ns(),
        )
      else:
        client.key_value_set.assert_not_called()
      client.blocking_key_value_get.assert_not_called()
    client.blocking_key_value_get.assert_called_once_with(
        kv_key, multihost.coordination_timeout()
    )
    self.assertEqual(_current_id(), synced_id)

  def test_share_operation_id_counters_and_reset(self) -> None:
    client = self._patch_client()
    for key, expected in (("key_a", "0"), ("key_a", "1"), ("key_b", "0")):
      with _share(key, is_source=True, skip_sync=False) as sync_id:
        self.assertEqual(sync_id, expected)
    OperationIdGenerator.reset_share_counters("7:")
    with _share("key_a", is_source=True, skip_sync=False) as sync_id:
      self.assertEqual(sync_id, "7:0")
    client.blocking_key_value_get.assert_called_with(
        "key_a/operation_id/7:0", multihost.coordination_timeout()
    )

  def test_share_operation_id_multi_writer_converges(self) -> None:
    store: dict[str, str] = {}

    def kv_set(key: str, value: str, *, allow_overwrite: bool = False) -> None:
      if not allow_overwrite and key in store:
        raise ValueError(f"Duplicate key: {key}")
      store[key] = value

    client = self._patch_client()
    client.key_value_set.side_effect = kv_set
    client.blocking_key_value_get.side_effect = lambda key, _: store[key]
    with mock.patch.object(
        time, "time_ns", autospec=True, side_effect=[100, 200]
    ):
      with _share("k", is_source=True, skip_sync=False) as sync0:
        OperationIdGenerator.reset_share_counters()
        with _share("k", is_source=True, skip_sync=False) as sync1:
          self.assertEqual((sync0, sync1), ("0", "0"))
          self.assertEqual(client.key_value_set.call_count, 2)
          self.assertEqual(store["k/operation_id/0"], "200")
        id1 = _current_id()
        # Clobber shared singleton so outer exit must read from KV store.
        OperationIdGenerator.next_operation_id()
      id0 = _current_id()
    self.assertEqual((id0, id1), ("200", "200"))
    self.assertEqual(client.blocking_key_value_get.call_count, 2)

  def test_get_operation_id(self):
    for expected in ("1", "2"):
      OperationIdGenerator.next_operation_id()
      self.assertEqual(_current_id(), expected)
    start_ns = time.time_ns()
    with _share("key", is_source=True, skip_sync=True):
      pass
    self.assertBetween(int(_current_id()), start_ns, time.time_ns())
    with _share("key", is_source=True, skip_sync=False):
      pass
    self.assertEqual(_current_id(), "4")


class MultihostSynchronizedValueTest(absltest.TestCase):

  def test_get_and_set(self):
    barrier_fn = mock.MagicMock()
    holder = MultihostSynchronizedValue(
        value="initial_value",
        multiprocessing_options=options_lib.MultiprocessingOptions(),
        async_options=options_lib.AsyncOptions(barrier_sync_fn=barrier_fn),
    )
    self.assertEqual(holder.get(), "initial_value")
    holder.set("new_value")
    self.assertEqual(holder.get(), "new_value")
    self.assertEqual(barrier_fn.call_count, 2)


if __name__ == "__main__":
  absltest.main()
