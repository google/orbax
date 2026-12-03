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

"""Background finalization of saves in the checkpoint managers.

Shared by `CheckpointManager` and v1 `training.Checkpointer`. After the
blocking phase of a save, a `FinalizeThread` waits for the save to finish, then
deletes the checkpoints that the preservation policy no longer keeps. Each
checkpoint manager keeps its own state, such as its `FinalizeThread`, and passes
it to these functions.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Sequence

from absl import logging
import jax
from orbax.checkpoint._src import threading as threading_lib
from orbax.checkpoint._src.futures import signaling_client
from orbax.checkpoint._src.futures import synchronization
from orbax.checkpoint._src.multihost import multihost
from orbax.checkpoint._src.path import deleter

_THREAD_NAME = 'save_finalize'


class FinalizeThread(threading.Thread):
  """Thread wrapper that raises an exception if encountered."""

  exception = None

  def __init__(
      self,
      step: int,
      target: Callable[..., object],
      name: str,
      args=(),
      kwargs=None,
      *,
      daemon=None,
  ):
    super().__init__(
        target=target,
        name=name,
        args=args,
        kwargs=kwargs,
        daemon=daemon,
    )
    self._step = step
    self._lock = threading.Lock()
    self._cancelled = False
    self._finalizing = False
    self._cancel_handled = False
    self._thread_local = threading.local()

  def step(self) -> int:
    return self._step

  def try_cancel(self) -> bool:
    """Marks the thread as cancelled if finalization has not yet begun."""
    with self._lock:
      if self._cancelled or self._finalizing:
        return False
      self._cancelled = True
      return True

  def try_begin_finalize(self) -> bool:
    """Marks finalization as begun if the thread has not been cancelled."""
    with self._lock:
      if self._cancelled:
        return False
      self._finalizing = True
      return True

  def cancel(self) -> None:
    with self._lock:
      self._cancelled = True

  def is_cancelled(self) -> bool:
    with self._lock:
      return self._cancelled

  def is_cancel_handled(self) -> bool:
    return self._cancel_handled

  def mark_cancel_handled(self) -> None:
    self._cancel_handled = True

  def run(self):
    try:
      super().run()
    except BaseException as e:  # pylint:disable=broad-exception-caught
      self.exception = e

  def join(self, *args, **kwargs):
    super().join(*args, **kwargs)

    # Keep track of whether the calling thread should raise the exception.
    if not hasattr(self._thread_local, 'should_raise'):
      self._thread_local.should_raise = True
    if self.exception and self._thread_local.should_raise:
      # Each thread should only raise once.
      self._thread_local.should_raise = False
      raise self.exception


def in_progress_step(finalize_thread: FinalizeThread | None) -> int | None:
  """Returns the step that `finalize_thread` finalizes, if not cancelled."""
  if finalize_thread is None or finalize_thread.is_cancel_handled():
    return None
  return finalize_thread.step()


def start(
    finalize_thread: threading_lib.OptionalRef[FinalizeThread],
    *,
    step: int,
    target: Callable[..., object],
    args: tuple[Any, ...],
) -> None:
  """Starts finalizing `step` by running `target(*args)` in a new thread.

  Args:
    finalize_thread: Set to the new thread. The previous one must be done.
    step: The step to finalize.
    target: Finalizes `step`, typically by calling `finalize()`.
    args: The arguments of `target`.
  """

  def launch() -> FinalizeThread:
    is_finalize_in_progress = finalize_thread.map(
        lambda t: t is not None and t.is_alive()
    )
    assert not is_finalize_in_progress, (
        'Save finalization already in progress for'
        f' step={finalize_thread.get_not_none().step()}'
    )
    logging.info(
        '[process=%s][thread=%s][step=%s] Starting Save Finalize thread=%s',
        multihost.process_index(),
        threading.current_thread().name,
        step,
        _THREAD_NAME,
    )
    thread = FinalizeThread(
        step=step, name=_THREAD_NAME, target=target, args=args
    )
    thread.start()
    return thread

  finalize_thread.set_from(launch)


def wait(
    finalize_thread: threading_lib.OptionalRef[FinalizeThread],
    *,
    on_failure: Callable[[], None],
) -> None:
  """Blocks until `finalize_thread`, if any, is done.

  Args:
    finalize_thread: The finalization to wait for.
    on_failure: Called if the finalization failed, before its error is raised.
      Typically rolls back the checkpoints that the failed save added.

  Raises:
    BaseException: The error of the finalization, if it failed. Each waiting
      thread raises it once.
  """
  process_index = multihost.process_index()
  current_thread = threading.current_thread()
  thread_name = None
  step = None
  try:
    if finalize_thread.map(
        lambda t: t is None or (not t.is_alive() and t.exception is None)
    ):
      logging.info(
          '[process=%s][thread=%s][wait_until_finished] No Save Finalize'
          ' thread to wait for. Returning.',
          process_index,
          current_thread.name,
      )
      return
    thread = finalize_thread.get_not_none()
    step = thread.step()
    thread_name = thread.name
    logging.info(
        '[process=%s][thread=%s][step=%s][wait_until_finished] Waiting for'
        ' Save Finalize thread (%s) to complete.',
        process_index,
        current_thread.name,
        step,
        thread_name,
    )
    # Don't join while holding a lock, so that waiting threads are not
    # serialized.
    thread.join()
    logging.info(
        '[process=%s][thread=%s][step=%s][wait_until_finished] Done'
        ' waiting for Save Finalize thread (%s) running at step=%d.',
        process_index,
        current_thread.name,
        step,
        thread_name,
        step,
    )
  except BaseException:  # pylint:disable=broad-exception-caught
    logging.exception(
        '[process=%s][thread=%s][step=%s][wait_until_finished] Save'
        ' Finalize thread (%s) failed.',
        process_index,
        current_thread.name,
        step,
        thread_name,
    )
    on_failure()
    raise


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


def agree_to_cancel(
    finalize_thread: FinalizeThread,
    *,
    primary_host: int | None,
    active_processes: set[int] | None,
    signals_namespace: str,
) -> bool:
  """Returns whether the save that `finalize_thread` finalizes is cancelled.

  The primary host cancels it unless its finalization has already begun, then
  shares the decision, which all processes return.

  Args:
    finalize_thread: Finalizes the save to cancel.
    primary_host: The primary host, which decides.
    active_processes: The processes that follow the decision.
    signals_namespace: Namespace of the key that shares the decision.
  """
  in_flight_step = finalize_thread.step()
  is_primary_host = multihost.is_primary_host(primary_host)
  was_cancelled = False
  if is_primary_host:
    was_cancelled = finalize_thread.try_cancel()
  if (
      not multihost.should_skip_process_sync(active_processes)
      and primary_host is not None
  ):
    client = signaling_client.get_signaling_client()
    operation_id = synchronization.OperationIdGenerator.next_operation_id()
    cancel_barrier_key = (
        f'{signals_namespace}_checkpoint_manager_cancel_'
        f'{operation_id}_{in_flight_step}/'
    )
    if is_primary_host:
      client.key_value_set(
          cancel_barrier_key,
          str(int(was_cancelled)),
          allow_overwrite=True,
      )
    was_cancelled = bool(
        int(
            client.blocking_key_value_get(
                cancel_barrier_key,
                timeout_secs=multihost.coordination_timeout(),
            )
        )
    )
  return was_cancelled


def finalize(
    step: int,
    steps_to_remove: Sequence[int],
    *,
    finalize_thread: threading_lib.OptionalRef[FinalizeThread],
    wait_for_save: Callable[[], None],
    finalize_checkpoint: Callable[[int], None],
    checkpoint_deleter: deleter.CheckpointDeleter,
    save_progress_tracker: synchronization.MultihostSynchronizedValue[bool],
) -> None:
  """Finalizes the save of `step`, unless it was cancelled.

  Waits for the save, then calls `finalize_checkpoint(step)` and deletes
  `steps_to_remove`. Whether or not this succeeds, the save is then no longer
  in progress, which syncs the processes.

  Args:
    step: The saved step.
    steps_to_remove: The steps that the preservation policy no longer keeps.
    finalize_thread: The thread that finalizes the save, if any. Its
      cancellation is checked once the save is done.
    wait_for_save: Blocks until the save is done, raising if it failed.
    finalize_checkpoint: Runs final actions for the saved step.
    checkpoint_deleter: Deletes `steps_to_remove`.
    save_progress_tracker: Whether a save is in progress.
  """
  process_index = multihost.process_index()
  current_thread = threading.current_thread()
  try:
    wait_for_save()
    thread = finalize_thread.get()
    if thread is not None and not thread.try_begin_finalize():
      logging.info(
          '[process=%s][thread=%s][step=%s] Checkpoint save was cancelled;'
          ' skipping finalization and garbage collection.',
          process_index,
          current_thread.name,
          step,
      )
      return
    # If the save failed, `wait_for_save` raised, so this is not reached.
    finalize_checkpoint(step)
    remove_steps_start_time = time.time()
    checkpoint_deleter.delete_steps(steps_to_remove)
    jax.monitoring.record_event_duration_secs(
        '/jax/checkpoint/write/remove_steps_duration_secs',
        time.time() - remove_steps_start_time,
    )
  finally:
    logging.info(
        '[process=%s][thread=%s][step=%s] Save Finalize is syncing with'
        ' other hosts...',
        process_index,
        current_thread.name,
        step,
    )
    # Setting the tracker syncs hosts, so no barrier is needed here.
    save_progress_tracker.set(False)
    logging.info(
        '[process=%s][thread=%s][step=%s] Save Finalize is done on all hosts.',
        process_index,
        current_thread.name,
        step,
    )
