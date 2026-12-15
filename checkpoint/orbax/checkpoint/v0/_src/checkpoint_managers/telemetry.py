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

"""Save and preemption telemetry of the checkpoint managers.

Shared by `CheckpointManager` and v1 `training.Checkpointer`, so that both
record the same metrics, with the same names and tags.
"""

import datetime
import threading
import time

from absl import logging
import jax
from orbax.checkpoint.v0._src.logging import step_statistics
from orbax.checkpoint.v0._src.multihost import multihost

# Waiting longer than this for previous saves logs a warning.
WAIT_FOR_PREV_SAVE_WARNING_THRESHOLD_SECS = 1.0


class PreemptionSkipRecorder:
  """Records the training time lost when a save is skipped on a preemption step.

  Records `/jax/checkpoint/write/preempt/duration_lost_secs` on the primary
  host, at most once per step.
  """

  def __init__(self):
    self._last_recorded_step: int | None = None

  def record(
      self,
      step: int,
      current_time: datetime.datetime,
      reason: str,
      *,
      primary_host: int | None,
      latest_checkpoint_time: datetime.datetime,
      continuous_checkpointing_enabled: bool,
  ) -> None:
    """Records that the save at `step` was skipped.

    Args:
      step: The skipped step.
      current_time: When the save was skipped.
      reason: Why the save was skipped, recorded as the `reason` tag.
      primary_host: The primary host. Other processes record nothing.
      latest_checkpoint_time: When the latest checkpoint was saved. The time
        lost is measured from then.
      continuous_checkpointing_enabled: Recorded as the
        `continuous_checkpointing_enabled` tag.
    """
    if not multihost.is_primary_host(primary_host):
      return
    if self._last_recorded_step == step:
      return
    self._last_recorded_step = step
    jax.monitoring.record_event_duration_secs(
        '/jax/checkpoint/write/preempt/duration_lost_secs',
        (current_time - latest_checkpoint_time).total_seconds(),
        reason=reason,
        continuous_checkpointing_enabled=int(continuous_checkpointing_enabled),
    )


def record_preemption_duration_saved(
    checkpoint_time: datetime.datetime,
    prior_checkpoint_time: datetime.datetime,
    *,
    continuous_checkpointing_enabled: bool,
) -> None:
  """Records the training time kept by a save on a preemption step.

  Records `/jax/checkpoint/write/preempt/duration_saved_secs`: the time since
  the previous checkpoint, which would otherwise have been lost.

  Args:
    checkpoint_time: When the save on the preemption step started.
    prior_checkpoint_time: When the previous checkpoint was saved, or when
      training started if there was none.
    continuous_checkpointing_enabled: Recorded as the
      `continuous_checkpointing_enabled` tag.
  """
  jax.monitoring.record_event_duration_secs(
      '/jax/checkpoint/write/preempt/duration_saved_secs',
      (checkpoint_time - prior_checkpoint_time).total_seconds(),
      continuous_checkpointing_enabled=int(continuous_checkpointing_enabled),
  )


def record_time_between_consecutive_saves(
    step_stats: step_statistics.SaveStepStatistics,
    *,
    last_save_time: float | None,
    continuous_checkpointing_enabled: bool,
) -> None:
  """Records the time from the end of the previous save to this one.

  The time is measured until `step_stats.wait_for_prev_start_time`, and also
  set in `step_stats`. Nothing is recorded if there was no previous save.

  Args:
    step_stats: The statistics of this save.
    last_save_time: When the previous save was finalized, or None.
    continuous_checkpointing_enabled: Recorded as the
      `continuous_checkpointing_enabled` tag.
  """
  if last_save_time is None or step_stats.wait_for_prev_start_time is None:
    return
  # This may be negative if we arrive at wait_until_finished() before the save
  # completed.
  # TODO: b/448361885 - Investigate if we can make this more robust to manual
  # wait_until_finished() calls.
  step_stats.time_between_consecutive_saves_sec = (
      step_stats.wait_for_prev_start_time - last_save_time
  )
  jax.monitoring.record_event_duration_secs(
      '/jax/orbax/checkpoint_manager/time_between_consecutive_saves_secs',
      step_stats.time_between_consecutive_saves_sec,
      continuous_checkpointing_enabled=int(continuous_checkpointing_enabled),
  )


def record_wait_for_prev_save(
    step_stats: step_statistics.SaveStepStatistics,
    wait_for_prev_duration_secs: float,
) -> None:
  """Sets the time spent waiting for previous saves in `step_stats`.

  Logs a warning if it exceeds `WAIT_FOR_PREV_SAVE_WARNING_THRESHOLD_SECS`.

  Args:
    step_stats: The statistics of this save.
    wait_for_prev_duration_secs: The time spent waiting for previous saves
      since the previous save started, including explicit waits.
  """
  step_stats.wait_for_prev_duration_secs = wait_for_prev_duration_secs
  if wait_for_prev_duration_secs > WAIT_FOR_PREV_SAVE_WARNING_THRESHOLD_SECS:
    logging.warning(
        'Waiting for previous save to complete took %f seconds. If this'
        ' number is high, consider checkpointing less frequently.',
        wait_for_prev_duration_secs,
    )


def record_blocking_save_waits(
    *,
    start_sync_duration_secs: float,
    wait_prev_duration_secs: float,
) -> None:
  """Records the waits in the blocking phase of a save, once per save.

  Args:
    start_sync_duration_secs: The time spent in the barrier that starts the
      save.
    wait_prev_duration_secs: The time this save spent waiting for the previous
      save.
  """
  jax.monitoring.record_event_duration_secs(
      '/jax/orbax/write/checkpoint_start_sync_duration_secs',
      start_sync_duration_secs,
  )
  jax.monitoring.record_event_duration_secs(
      '/jax/orbax/write/blocking_wait_prev_duration_secs',
      wait_prev_duration_secs,
  )


def record_wait_duration(start_time: float, *, manual: bool) -> float:
  """Records the time spent waiting for a finalization since `start_time`.

  Only waits on the main thread are recorded, as
  `/jax/checkpoint/write/wait_for_prev_duration_secs`, and also as
  `/jax/orbax/write/manual_wait_until_finished_duration_secs` if `manual`.

  Args:
    start_time: When the wait started.
    manual: Whether the user asked to wait, as opposed to the automatic wait at
      the start of a save or when closing.

  Returns:
    The recorded duration, or 0 if nothing was recorded.
  """
  duration = time.time() - start_time
  if duration <= 0 or threading.current_thread() is not threading.main_thread():
    return 0.0
  jax.monitoring.record_event_duration_secs(
      '/jax/checkpoint/write/wait_for_prev_duration_secs',
      duration,
  )
  if manual:
    jax.monitoring.record_event_duration_secs(
        '/jax/orbax/write/manual_wait_until_finished_duration_secs',
        duration,
    )
  return duration


def record_get_old_steps(
    step_stats: step_statistics.SaveStepStatistics,
    *,
    start_time: float,
    examined_count: int,
) -> None:
  """Records telemetry for evaluating which old checkpoints to remove.

  Sets `get_old_steps_start_time` and `get_old_steps_duration_secs` on
  `step_stats`, and records `/jax/checkpoint/write/old_steps_examined_count`
  and `/jax/checkpoint/write/get_old_steps_duration_secs`.

  Args:
    step_stats: The statistics of this save.
    start_time: When preservation evaluation started (from `time.time()`).
    examined_count: Number of checkpoints passed to the preservation policy.
  """
  step_stats.get_old_steps_start_time = start_time
  step_stats.get_old_steps_duration_secs = time.time() - start_time
  jax.monitoring.record_scalar(
      '/jax/checkpoint/write/old_steps_examined_count',
      examined_count,
  )
  jax.monitoring.record_event_duration_secs(
      '/jax/checkpoint/write/get_old_steps_duration_secs',
      step_stats.get_old_steps_duration_secs,
  )
