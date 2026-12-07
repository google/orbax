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

import threading
import time
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from orbax.checkpoint._src import threading as threading_lib
from orbax.checkpoint._src.checkpoint_managers import save_finalization
from orbax.checkpoint._src.multihost import multihost


def _finished_thread(
    step: int, target=lambda: None
) -> save_finalization.FinalizeThread:
  thread = save_finalization.FinalizeThread(
      step=step, target=target, name='save_finalize'
  )
  thread.start()
  thread.join()
  return thread


class FinalizeThreadTest(absltest.TestCase):

  def test_raises_exception_once_per_joining_thread(self):
    def fail():
      raise ValueError('failed')

    thread = save_finalization.FinalizeThread(
        step=1, target=fail, name='save_finalize'
    )
    thread.start()
    with self.assertRaisesRegex(ValueError, 'failed'):
      thread.join()
    thread.join()  # Does not raise again in this thread.

    errors = []

    def join_in_other_thread():
      try:
        thread.join()
      except ValueError as e:
        errors.append(e)

    other = threading.Thread(target=join_in_other_thread)
    other.start()
    other.join()
    self.assertLen(errors, 1)

  def test_cancel_before_finalize(self):
    thread = save_finalization.FinalizeThread(
        step=1, target=lambda: None, name='save_finalize'
    )
    self.assertTrue(thread.try_cancel())
    self.assertTrue(thread.is_cancelled())
    self.assertFalse(thread.try_cancel())
    self.assertFalse(thread.try_begin_finalize())

  def test_cannot_cancel_once_finalizing(self):
    thread = save_finalization.FinalizeThread(
        step=1, target=lambda: None, name='save_finalize'
    )
    self.assertTrue(thread.try_begin_finalize())
    self.assertFalse(thread.try_cancel())
    self.assertFalse(thread.is_cancelled())


class SaveFinalizationTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.record_duration = self.enter_context(
        mock.patch.object(
            jax.monitoring, 'record_event_duration_secs', autospec=True
        )
    )

  def test_in_progress_step(self):
    self.assertIsNone(save_finalization.in_progress_step(None))
    thread = _finished_thread(3)
    self.assertEqual(save_finalization.in_progress_step(thread), 3)
    thread.mark_cancel_handled()
    self.assertIsNone(save_finalization.in_progress_step(thread))

  def test_start(self):
    ref = threading_lib.OptionalRef[save_finalization.FinalizeThread]()
    done = []
    save_finalization.start(ref, step=2, target=done.append, args=(2,))
    ref.get_not_none().join()
    self.assertEqual(ref.get_not_none().step(), 2)
    self.assertEqual(done, [2])

  def test_start_while_finalizing_raises(self):
    release = threading.Event()
    ref = threading_lib.OptionalRef[save_finalization.FinalizeThread]()
    save_finalization.start(ref, step=1, target=release.wait, args=())
    try:
      with self.assertRaisesRegex(AssertionError, 'already in progress'):
        save_finalization.start(ref, step=2, target=lambda: None, args=())
    finally:
      release.set()
      ref.get_not_none().join()

  def test_wait_without_thread(self):
    on_failure = mock.Mock()
    save_finalization.wait(
        threading_lib.OptionalRef[save_finalization.FinalizeThread](),
        on_failure=on_failure,
    )
    on_failure.assert_not_called()

  def test_wait_for_failed_finalization(self):
    def fail():
      raise ValueError('failed')

    ref = threading_lib.OptionalRef[save_finalization.FinalizeThread]()
    save_finalization.start(ref, step=1, target=fail, args=())
    on_failure = mock.Mock()
    with self.assertRaisesRegex(ValueError, 'failed'):
      save_finalization.wait(ref, on_failure=on_failure)
    on_failure.assert_called_once()

  @parameterized.parameters(True, False)
  def test_record_wait_duration(self, manual):
    with mock.patch.object(time, 'time', return_value=12.0):
      duration = save_finalization.record_wait_duration(10.0, manual=manual)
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
            save_finalization.record_wait_duration(
                time.time() - 1, manual=True
            )
        )
    )
    thread.start()
    thread.join()
    self.assertEqual(durations, [0.0])
    self.record_duration.assert_not_called()

  def test_agree_to_cancel_on_single_process(self):
    thread = save_finalization.FinalizeThread(
        step=1, target=lambda: None, name='save_finalize'
    )
    agree = lambda: save_finalization.agree_to_cancel(
        thread,
        primary_host=multihost.process_index(),
        active_processes=None,
        signals_namespace='test',
    )
    self.assertTrue(agree())
    # Already cancelled.
    self.assertFalse(agree())

  def test_agree_not_to_cancel_once_finalizing(self):
    thread = save_finalization.FinalizeThread(
        step=1, target=lambda: None, name='save_finalize'
    )
    thread.try_begin_finalize()
    self.assertFalse(
        save_finalization.agree_to_cancel(
            thread,
            primary_host=multihost.process_index(),
            active_processes=None,
            signals_namespace='test',
        )
    )

  def finalize(self, *, finalize_thread=None, wait_for_save=lambda: None):
    ref = threading_lib.OptionalRef[save_finalization.FinalizeThread](
        finalize_thread
    )
    finalize_checkpoint = mock.Mock()
    deleter = mock.Mock()
    tracker = mock.Mock()
    try:
      save_finalization.finalize(
          3,
          [1, 2],
          finalize_thread=ref,
          wait_for_save=wait_for_save,
          finalize_checkpoint=finalize_checkpoint,
          checkpoint_deleter=deleter,
          save_progress_tracker=tracker,
      )
    finally:
      tracker.set.assert_called_once_with(False)
    return finalize_checkpoint, deleter

  def test_finalize(self):
    finalize_checkpoint, deleter = self.finalize(
        finalize_thread=_finished_thread(3)
    )
    finalize_checkpoint.assert_called_once_with(3)
    deleter.delete_steps.assert_called_once_with([1, 2])

  def test_finalize_cancelled_save(self):
    thread = _finished_thread(3)
    thread.cancel()
    finalize_checkpoint, deleter = self.finalize(finalize_thread=thread)
    finalize_checkpoint.assert_not_called()
    deleter.delete_steps.assert_not_called()

  def test_finalize_failed_save(self):
    def fail():
      raise ValueError('failed')

    with self.assertRaisesRegex(ValueError, 'failed'):
      self.finalize(wait_for_save=fail)


if __name__ == '__main__':
  absltest.main()
