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
import contextlib
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from orbax.checkpoint.experimental.v1._src.synchronization import multihost
from orbax.checkpoint.experimental.v1._src.synchronization import synchronization


class SynchronizationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("non_zero_primary_non_source", 2, False, False, {0, 2}),
      ("zero_primary_source", 0, True, False, {0, 2}),
      ("all_primary_none_skip_sync", None, True, True, {0}),
  )
  def test_synchronize_next_operation_id_wiring(
      self,
      primary_host: int | None,
      expected_is_source: bool,
      skip_sync: bool,
      processes: set[int],
  ) -> None:
    events: list[str] = []

    @contextlib.contextmanager
    def _fake_share(*args, **kwargs):
      del args, kwargs
      events.append("enter")
      try:
        yield "sync-42"
      finally:
        events.append("exit")

    async def _fake_sync(*args, **kwargs):
      del args, kwargs
      events.append("sync")

    with (
        mock.patch.object(
            multihost,
            "_unique_barrier_key",
            autospec=True,
            side_effect=lambda k: f"scoped:{k}",
        ),
        mock.patch.object(
            multihost, "process_index", autospec=True, return_value=0
        ),
        mock.patch.object(
            multihost,
            "is_primary_host",
            autospec=True,
            wraps=multihost.is_primary_host,
        ) as mock_is_primary,
        mock.patch.object(
            multihost,
            "should_skip_process_sync",
            autospec=True,
            return_value=skip_sync,
        ) as mock_should_skip,
        mock.patch.object(
            synchronization.OperationIdGenerator,
            "share_operation_id",
            side_effect=_fake_share,
        ) as mock_share,
        mock.patch.object(
            multihost,
            "sync_global_processes",
            autospec=True,
            side_effect=_fake_sync,
        ) as mock_sync,
    ):
      asyncio.run(
          synchronization.synchronize_next_operation_id(
              prefix="run",
              processes=processes,
              primary_host=primary_host,
          )
      )

    expected_key = "run_next_awaitable_signal_operation_id:sync"
    self.assertEqual(events, ["enter", "sync", "exit"])
    mock_is_primary.assert_called_once_with(primary_host)
    mock_should_skip.assert_called_once_with(processes)
    mock_share.assert_called_once_with(
        f"scoped:{expected_key}",
        is_source=expected_is_source,
        skip_sync=skip_sync,
    )
    mock_sync.assert_awaited_once_with(
        expected_key,
        operation_id="sync-42",
        processes=processes,
    )


if __name__ == "__main__":
  absltest.main()
