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
import threading
import time
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from orbax.checkpoint.v0._src.checkpoint_managers import telemetry
from orbax.checkpoint.v0._src.logging import step_statistics
from orbax.checkpoint.v0._src.multihost import multihost

_TIME = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)


class TelemetryTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.record_duration = self.enter_context(
        mock.patch.object(
            jax.monitoring, 'record_event_duration_secs', autospec=True
        )
    )

  def test_preemption_skip_recorded_once_per_step(self):
    recorder = telemetry.PreemptionSkipRecorder()
    for step, reason in [(2, 'policy_rejected'), (2, 'save_in_progress')]:
      recorder.record(
          step,
          _TIME + datetime.timedelta(seconds=30),
          reason,
          primary_host=multihost.process_index(),
          latest_checkpoint_time=_TIME,
          continuous_checkpointing_enabled=True,
      )
    recorder.record(
        3,
        _TIME + datetime.timedelta(seconds=40),
        'step_already_saved',
        primary_host=None,
        latest_checkpoint_time=_TIME,
        continuous_checkpointing_enabled=False,
    )
    self.assertSequenceEqual(
        self.record_duration.call_args_list,
        [
            mock.call(
                '/jax/checkpoint/write/preempt/duration_lost_secs',
                30.0,
                reason='policy_rejected',
                continuous_checkpointing_enabled=1,
            ),
            mock.call(
                '/jax/checkpoint/write/preempt/duration_lost_secs',
                40.0,
                reason='step_already_saved',
                continuous_checkpointing_enabled=0,
            ),
        ],
    )

  def test_preemption_skip_not_recorded_on_other_hosts(self):
    telemetry.PreemptionSkipRecorder().record(
        2,
        _TIME,
        'policy_rejected',
        primary_host=multihost.process_index() + 1,
        latest_checkpoint_time=_TIME,
        continuous_checkpointing_enabled=False,
    )
    self.record_duration.assert_not_called()

  def test_preemption_duration_saved(self):
    telemetry.record_preemption_duration_saved(
        _TIME + datetime.timedelta(seconds=20),
        _TIME,
        continuous_checkpointing_enabled=True,
    )
    self.record_duration.assert_called_once_with(
        '/jax/checkpoint/write/preempt/duration_saved_secs',
        20.0,
        continuous_checkpointing_enabled=1,
    )

  @parameterized.named_parameters(
      dict(testcase_name='positive', last_save_time=5.0, expected=5.0),
      # The previous save may be finalized after the next save starts waiting.
      dict(testcase_name='negative', last_save_time=12.0, expected=-2.0),
  )
  def test_time_between_consecutive_saves(self, last_save_time, expected):
    step_stats = step_statistics.SaveStepStatistics(
        wait_for_prev_start_time=10.0
    )
    telemetry.record_time_between_consecutive_saves(
        step_stats,
        last_save_time=last_save_time,
        continuous_checkpointing_enabled=False,
    )
    self.assertEqual(step_stats.time_between_consecutive_saves_sec, expected)
    self.record_duration.assert_called_once_with(
        '/jax/orbax/checkpoint_manager/time_between_consecutive_saves_secs',
        expected,
        continuous_checkpointing_enabled=0,
    )

  def test_no_time_between_consecutive_saves_for_first_save(self):
    step_stats = step_statistics.SaveStepStatistics(
        wait_for_prev_start_time=10.0
    )
    telemetry.record_time_between_consecutive_saves(
        step_stats, last_save_time=None, continuous_checkpointing_enabled=False
    )
    self.assertIsNone(step_stats.time_between_consecutive_saves_sec)
    self.record_duration.assert_not_called()

  @parameterized.named_parameters(
      dict(testcase_name='short', duration=0.5, warns=False),
      dict(testcase_name='long', duration=2.0, warns=True),
  )
  def test_wait_for_prev_save(self, duration, warns):
    step_stats = step_statistics.SaveStepStatistics()
    with mock.patch.object(telemetry.logging, 'warning') as warning:
      telemetry.record_wait_for_prev_save(step_stats, duration)
    self.assertEqual(step_stats.wait_for_prev_duration_secs, duration)
    self.assertEqual(warning.called, warns)

  def test_blocking_save_waits(self):
    telemetry.record_blocking_save_waits(
        start_sync_duration_secs=1.0, wait_prev_duration_secs=2.0
    )
    self.assertSequenceEqual(
        self.record_duration.call_args_list,
        [
            mock.call(
                '/jax/orbax/write/checkpoint_start_sync_duration_secs', 1.0
            ),
            mock.call('/jax/orbax/write/blocking_wait_prev_duration_secs', 2.0),
        ],
    )

  @parameterized.parameters(True, False)
  def test_record_wait_duration(self, manual):
    with mock.patch.object(time, 'time', return_value=12.0):
      duration = telemetry.record_wait_duration(10.0, manual=manual)
    self.assertEqual(duration, 2.0)
    expected = [
        mock.call('/jax/checkpoint/write/wait_for_prev_duration_secs', 2.0)
    ]
    if manual:
      expected.append(
          mock.call(
              '/jax/orbax/write/manual_wait_until_finished_duration_secs', 2.0
          )
      )
    self.assertSequenceEqual(self.record_duration.call_args_list, expected)

  def test_record_wait_duration_ignores_background_threads(self):
    durations = []
    thread = threading.Thread(
        target=lambda: durations.append(
            telemetry.record_wait_duration(time.time() - 1, manual=True)
        )
    )
    thread.start()
    thread.join()
    self.assertEqual(durations, [0.0])
    self.record_duration.assert_not_called()

  def test_record_get_old_steps(self):
    step_stats = step_statistics.SaveStepStatistics()
    with (
        mock.patch.object(time, 'time', return_value=12.5),
        mock.patch.object(
            jax.monitoring, 'record_scalar', autospec=True
        ) as record_scalar,
    ):
      telemetry.record_get_old_steps(
          step_stats, start_time=10.0, examined_count=4
      )
    self.assertEqual(step_stats.get_old_steps_start_time, 10.0)
    self.assertEqual(step_stats.get_old_steps_duration_secs, 2.5)
    record_scalar.assert_called_once_with(
        '/jax/checkpoint/write/old_steps_examined_count', 4
    )
    self.record_duration.assert_called_once_with(
        '/jax/checkpoint/write/get_old_steps_duration_secs', 2.5
    )


if __name__ == '__main__':
  absltest.main()
