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

"""Tests for AsyncCheckpointer class."""

from __future__ import annotations

import asyncio
from concurrent import futures
import contextlib
import dataclasses
import threading
import time
from typing import Any, Dict, List, Optional
from unittest import mock

from absl import flags
from absl.testing import parameterized
from etils import epath
from etils.epath import typing
import jax
from orbax.checkpoint import args as args_lib
from orbax.checkpoint import checkpoint_args
from orbax.checkpoint import options as options_lib
from orbax.checkpoint import test_utils
from orbax.checkpoint._src.checkpointers import async_checkpointer
from orbax.checkpoint._src.checkpointers import checkpointer_test_utils
from orbax.checkpoint._src.handlers import async_checkpoint_handler
from orbax.checkpoint._src.handlers import base_pytree_checkpoint_handler
from orbax.checkpoint._src.handlers import composite_checkpoint_handler
from orbax.checkpoint._src.handlers import pytree_checkpoint_handler
from orbax.checkpoint._src.logging import monitoring
from orbax.checkpoint._src.logging import step_statistics
from orbax.checkpoint._src.metadata import checkpoint
from orbax.checkpoint._src.metadata import step_metadata_serialization
from orbax.checkpoint._src.multihost import multihost
from orbax.checkpoint._src.path import async_path
from orbax.checkpoint._src.path import atomicity
from orbax.checkpoint._src.path import types as path_types
from orbax.checkpoint._src.testing import multiprocess_test


Future = futures.Future[None]
AsyncCheckpointer = async_checkpointer.AsyncCheckpointer

CheckpointArgs = checkpoint_args.CheckpointArgs
AsyncCheckpointHandler = async_checkpoint_handler.AsyncCheckpointHandler
PyTreeCheckpointHandler = pytree_checkpoint_handler.PyTreeCheckpointHandler
PyTreeSaveArgs = pytree_checkpoint_handler.PyTreeSaveArgs
PyTreeRestoreArgs = pytree_checkpoint_handler.PyTreeRestoreArgs
BasePyTreeCheckpointHandler = (
    base_pytree_checkpoint_handler.BasePyTreeCheckpointHandler
)
BasePyTreeSaveArgs = base_pytree_checkpoint_handler.BasePyTreeSaveArgs
CompositeCheckpointHandler = (
    composite_checkpoint_handler.CompositeCheckpointHandler
)
CompositeOptions = composite_checkpoint_handler.CompositeOptions
CompositeArgs = composite_checkpoint_handler.CompositeArgs
register_with_handler = checkpoint_args.register_with_handler

FLAGS = flags.FLAGS


_IRRELEVANT_FUTURE_RESULT = 42


async def _async_mkdir_with_delay(path: epath.Path, *args, **kwargs):
  await asyncio.sleep(1)
  return await asyncio.to_thread(path.mkdir, *args, **kwargs)


class SleepCheckpointHandler(AsyncCheckpointHandler):
  """Returns an extra commit future that takes extra time to complete."""

  def __init__(
      self,
      handler: PyTreeCheckpointHandler,
      executor: futures.ThreadPoolExecutor,
  ):
    self._handler = handler
    self._executor = executor

  def save(self, directory: epath.Path, args: SleepSaveArgs):
    self._handler.save(directory, args=args)

  def restore(
      self, directory: str, args: Optional[SleepRestoreArgs] = None
  ) -> Any:
    return self._handler.restore(directory, args=args)

  async def async_save(
      self, directory: epath.Path, args: SleepSaveArgs
  ) -> Optional[List[Future]]:
    """Delegates to base class but adds an extra future to wait some time."""
    commit_futures = await self._handler.async_save(directory, args=args)

    def long_commit():
      time.sleep(1)  # Pretend to write data.
      return _IRRELEVANT_FUTURE_RESULT

    for _ in range(2):
      commit_futures += [self._executor.submit(long_commit)]

    return commit_futures

  def finalize(self, directory: epath.Path):
    self._handler.finalize(directory)


class DeadlockCheckpointHandler(AsyncCheckpointHandler):
  """Returns an extra commit future that takes extra time to complete."""

  def __init__(
      self,
      executor: futures.ThreadPoolExecutor,
      per_process_completion_secs: Dict[int, int],
  ):
    self._executor = executor
    self._completion_secs = per_process_completion_secs

  def save(self, directory: epath.Path, args: DeadlockSaveArgs):
    pass

  def restore(
      self, directory: str, args: Optional[DeadlockRestoreArgs] = None
  ) -> None:
    pass

  async def async_save(
      self, directory: epath.Path, args: DeadlockSaveArgs
  ) -> Optional[List[Future]]:
    """Delegates to base class but adds an extra future to wait some time."""

    def long_commit():
      time.sleep(self._completion_secs[multihost.process_index()])
      return _IRRELEVANT_FUTURE_RESULT

    return [self._executor.submit(long_commit)]

  def finalize(self, directory: epath.Path):
    pass


@register_with_handler(SleepCheckpointHandler, for_save=True)
@dataclasses.dataclass
class SleepSaveArgs(PyTreeSaveArgs):
  pass


@register_with_handler(SleepCheckpointHandler, for_restore=True)
@dataclasses.dataclass
class SleepRestoreArgs(PyTreeRestoreArgs):
  pass


@register_with_handler(DeadlockCheckpointHandler, for_save=True)
@dataclasses.dataclass
class DeadlockSaveArgs(CheckpointArgs):
  pass


@register_with_handler(DeadlockCheckpointHandler, for_restore=True)
@dataclasses.dataclass
class DeadlockRestoreArgs(CheckpointArgs):
  pass


class TimeoutCheckpointHandler(AsyncCheckpointHandler):
  """Injects delays into checkpointing to test timeouts."""

  def __init__(
      self,
      sleep_secs: dict[int, int],
      executor: futures.ThreadPoolExecutor,
      delay_in_commit: bool = False,
      delay_in_finalize: bool = False,
  ):
    self._sleep_secs = sleep_secs
    self._executor = executor
    self._delay_in_commit = delay_in_commit
    self._delay_in_finalize = delay_in_finalize

  def _get_sleep_secs(self) -> int:
    return self._sleep_secs[multihost.process_index()]

  def save(self, directory: epath.Path, args: 'TimeoutSaveArgs'):
    pass

  def restore(
      self, directory: str, args: 'TimeoutRestoreArgs' | None = None
  ) -> Any:
    pass

  async def async_save(
      self, directory: epath.Path, args: 'TimeoutSaveArgs'
  ) -> Optional[List[Future]]:
    """Returns futures that sleep for given time."""

    def long_commit():
      if self._delay_in_commit:
        time.sleep(self._get_sleep_secs())
      return _IRRELEVANT_FUTURE_RESULT

    return [
        self._executor.submit(long_commit),
        self._executor.submit(long_commit),
    ]

  def finalize(self, directory: epath.Path):
    if self._delay_in_finalize:
      time.sleep(self._get_sleep_secs())


@register_with_handler(TimeoutCheckpointHandler, for_save=True)
@dataclasses.dataclass
class TimeoutSaveArgs(CheckpointArgs):
  pass


@register_with_handler(TimeoutCheckpointHandler, for_restore=True)
@dataclasses.dataclass
class TimeoutRestoreArgs(CheckpointArgs):
  pass


class MockPathAwaitingCreation(path_types.PathAwaitingCreation):
  """Mock PathAwaitingCreation for testing."""

  def __init__(self, path: epath.Path, delay: float = 0.1):
    self._path = path
    self._delay = delay
    self._awaited = False
    self._future = futures.ThreadPoolExecutor(max_workers=1).submit(
        self._create_path
    )

  def _create_path(self):
    time.sleep(self._delay)
    self._path.mkdir(parents=True, exist_ok=True)
    return self._path

  async def await_creation(self) -> epath.Path:
    result = await asyncio.wrap_future(self._future)
    self._awaited = True
    return result

  @property
  def awaited(self) -> bool:
    return self._awaited

  @property
  def path(self) -> epath.Path:
    if not self._future.done():
      raise RuntimeError('Path not yet created')
    return self._future.result()


MockDeferredWritableTemporaryPath = test_utils.MockDeferredWritableTemporaryPath


class _LifecycleRecordingCheckpointer(AsyncCheckpointer):
  """Records when `_save_lifecycle` is entered and exited."""

  def __init__(
      self,
      *args,
      events: list[Any],
      exit_error: Exception | None = None,
      **kwargs,
  ):
    super().__init__(*args, **kwargs)
    self._events = events
    self._exit_error = exit_error

  @contextlib.contextmanager
  def _save_lifecycle(self):
    self._events.append('lifecycle_enter')
    try:
      yield
    finally:
      self._events.append('lifecycle_exit')
      if self._exit_error is not None:
        raise self._exit_error


@test_utils.barrier_compatible_test
class AsyncCheckpointerTest(
    checkpointer_test_utils.CheckpointerTestBase.Test,
    multiprocess_test.MultiProcessTest,
):

  def setUp(self):
    self.executor = futures.ThreadPoolExecutor(max_workers=2)
    super().setUp()
    if not multihost.is_runtime_to_distributed_ids_initialized():
      multihost.initialize_runtime_to_distributed_ids()

  def tearDown(self):
    self.executor.shutdown(wait=True)
    super().tearDown()

  def checkpointer(self, handler, **kwargs):
    return AsyncCheckpointer(
        SleepCheckpointHandler(handler, self.executor), **kwargs
    )

  def test_legacy_api(self):
    self.skipTest('`SleepCheckpointHandler` only uses new API.')

  def test_interleave(self):
    self.assertEqual(jax.process_count(), 2)
    # Assume that process X is denoted as PX, and thread Y as TY. Assume a
    # barrier is denoted by <step>.<module_unique_count>, where
    # module_unique_count is a global module-level counter.
    # If we have two processes, and two threads per process, we may see
    # a deadlock in the following circumstance: (P0,T0) arrives at barrier 0.1,
    # and subsequently P1,T0 arrives at barrier 0.1 as well. Later P0,T1 arrives
    # at 0.2 and P1,T1 at 0.2 and we have a deadlock. This description of how
    # the barrier is constructed no longer reflects the current implementation,
    # since the behavior was fixed to avoid this scenario.
    primary = AsyncCheckpointer(
        DeadlockCheckpointHandler(self.executor, {0: 0, 1: 6})
    )
    secondary = AsyncCheckpointer(
        DeadlockCheckpointHandler(self.executor, {0: 3, 1: 9})
    )
    primary.save(self.directory / 'primary', args=DeadlockSaveArgs())
    secondary.save(self.directory / 'secondary', args=DeadlockSaveArgs())
    primary.close()
    secondary.close()

  @parameterized.named_parameters(
      dict(
          testcase_name='all_long_commit',
          stage_to_delay='commit',
          sleep_secs={0: 20, 1: 20},
          expected_msg_primary=(
              r'ChainedFuture completed \d+/\d+ futures but timed out after'
          ),
          expected_msg_non_primary=(
              r'ChainedFuture completed \d+/\d+ futures but timed out after'
          ),
      ),
      dict(
          testcase_name='host_long_commit',
          stage_to_delay='host_commit',
          sleep_secs={0: 20, 1: 0},
          expected_msg_primary=(
              r'ChainedFuture completed \d+/\d+ futures but timed out after'
          ),
          expected_msg_non_primary=(
              'Timed out while waiting for async_write_complete barrier.'
          ),
      ),
      dict(
          testcase_name='host_long_finalize',
          stage_to_delay='host_finalize',
          sleep_secs={0: 20, 1: 0},
          expected_msg_primary='Timed out after',
          expected_msg_non_primary=(
              'Timed out while waiting for async_commit_complete barrier.'
          ),
          # Timeout exception should be raised on primary host, but b/c of
          # the atomicity, we could not enforce until after finalize.
          # On non-primary hosts, the timeout exception is raised properly at
          # the sync barrier timeout check.
          check_elapsed_time_primary=False,
      ),
  )
  def test_async_save_overall_timeout(
      self,
      stage_to_delay,
      sleep_secs,
      expected_msg_primary,
      expected_msg_non_primary,
      check_elapsed_time_primary=True,
  ):
    timeout_secs = 10
    checkpointer = AsyncCheckpointer(
        TimeoutCheckpointHandler(
            sleep_secs=sleep_secs,
            executor=self.executor,
            delay_in_commit=('commit' in stage_to_delay),
            delay_in_finalize=('finalize' in stage_to_delay),
        ),
        timeout_secs=timeout_secs,
    )

    start = time.time()
    checkpointer.save(self.directory / 'timeout', args=TimeoutSaveArgs())

    is_primary = multihost.is_primary_host(primary_host=0)
    msg = expected_msg_primary if is_primary else expected_msg_non_primary
    with self.assertRaisesRegex(TimeoutError, msg):
      checkpointer.wait_until_finished()

    check_elapsed_time = (
        check_elapsed_time_primary if is_primary else True
    )
    if check_elapsed_time:
      elapsed = time.time() - start
      self.assertAlmostEqual(elapsed, timeout_secs, delta=1.5)

  def test_async_save(self):
    """Tests that background save actually works."""
    checkpointer = self.checkpointer(PyTreeCheckpointHandler())
    checkpointer.save(self.directory, self.pytree)
    self.assertFalse(self.directory.exists())  # Not finalized yet.
    # But a tmp dir should have been created.
    self.assertNotEmpty(list(self.directory.parent.iterdir()))
    self.wait_if_async(checkpointer)
    self.assertTrue(self.directory.exists())

  @mock.patch.object(
      async_path,
      'mkdir',
      new=_async_mkdir_with_delay,
  )
  def test_async_save_with_async_directory_creation(self):
    """Tests that background save actually works with async directory creation."""
    async_options = options_lib.AsyncOptions()
    async_options.create_directories_asynchronously = True
    composite_options = CompositeOptions()
    composite_options.async_options = async_options
    handler = CompositeCheckpointHandler(
        'state', composite_options=composite_options
    )
    checkpointer = self.checkpointer(handler, async_options=async_options)

    checkpointer.save(
        self.directory,
        CompositeArgs(
            state=args_lib.StandardSave(self.pytree),
        ),
    )

    self.assertFalse(self.directory.exists())  # Not finalized yet.
    # No tmp directories created yet
    self.assertEmpty(list(self.directory.parent.iterdir()))
    self.wait_if_async(checkpointer)
    self.assertTrue(self.directory.exists())
    self.assertTrue((self.directory / 'state').exists())

  @parameterized.parameters((3,), (8,))
  def test_primary_host_background_error(self, timeout):
    def _assert_false(*args, **kwargs):
      del args, kwargs
      assert False

    handler = CompositeCheckpointHandler('state')
    checkpointer = self.checkpointer(handler)

    start = time.time()
    with (
        mock.patch.object(
            atomicity, '_create_tmp_directory', new=_assert_false
        ),
        mock.patch.object(
            multihost,
            'coordination_timeout',
            return_value=timeout,
        ),
    ):
      checkpointer.save(
          self.directory,
          CompositeArgs(
              state=args_lib.StandardSave(self.pytree),
          ),
      )
      if multihost.is_primary_host(primary_host=0):
        with self.assertRaises(AssertionError):
          self.wait_if_async(checkpointer)
        # Error should be raised quickly on primary host.
        self.assertLessEqual(time.time() - start, timeout - 1)
      else:
        with self.assertRaises(BaseException):
          self.wait_if_async(checkpointer)
        self.assertLessEqual(time.time() - start, timeout + 2)

  def test_async_step_metadata_save(self):
    class SleepyMetadataStore(checkpoint._BlockingMetadataStore):
      """MetadataStore that sleeps for 5 seconds before writing."""

      def update(self, file_path: typing.PathLike, **kwargs: Any):
        time.sleep(1)
        super().update(file_path, **kwargs)

    checkpointer = self.checkpointer(
        PyTreeCheckpointHandler(),
        checkpoint_metadata_store=SleepyMetadataStore(enable_write=True),
    )
    checkpointer.save(self.directory, self.pytree)

    self.assertFalse(self.directory.exists())  # Not finalized yet.
    # But a tmp dir should have been created.
    self.assertLen(list(self.directory.parent.iterdir()), 1)
    tmp_dir = list(self.directory.parent.iterdir())[0]
    serialized_metadata = checkpointer._metadata_store.read(
        checkpoint.step_metadata_file_path(tmp_dir)
    )
    # Only the init timestamp should be set since it is written when the tmp dir
    # is created.
    self.assertGreater(serialized_metadata['init_timestamp_nsecs'], 0)
    # The rest of the fields should be unset.
    self.assertIsNone(serialized_metadata['item_handlers'])
    self.assertEqual(serialized_metadata['metrics'], {})
    self.assertEmpty(serialized_metadata['performance_metrics'])
    self.assertIsNone(serialized_metadata['commit_timestamp_nsecs'])

    self.wait_if_async(checkpointer)
    # The directory should exist now that the async save is complete.
    self.assertTrue(self.directory.exists())
    serialized_metadata = checkpointer._metadata_store.read(
        checkpoint.step_metadata_file_path(self.directory)
    )
    step_metadata = step_metadata_serialization.deserialize(serialized_metadata)
    # All metadata fields should be set now.
    self.assertEqual(
        step_metadata.item_handlers, checkpointer._handler.typestr()
    )
    self.assertIsNone(step_metadata.item_metadata)
    self.assertEqual(step_metadata.metrics, {})
    self.assertEqual(
        step_metadata.performance_metrics, step_statistics.SaveStepStatistics()
    )
    self.assertGreater(step_metadata.init_timestamp_nsecs, 0)
    self.assertGreater(step_metadata.commit_timestamp_nsecs, 0)

  # TODO(nikhilbansall): Open source this test.

  def test_save_metrics(self):
    handler = PyTreeCheckpointHandler()
    checkpointer = AsyncCheckpointer(handler)
    orig_sync_op_id = (
        checkpointer.synchronize_next_awaitable_signal_operation_id
    )

    def _delayed_sync_op_id():
      time.sleep(0.05)
      orig_sync_op_id()

    with (
        mock.patch.object(
            jax.monitoring,
            'record_event_duration_secs',
            autospec=True,
        ) as mock_record_duration,
        mock.patch.object(
            checkpointer,
            'synchronize_next_awaitable_signal_operation_id',
            autospec=True,
            side_effect=_delayed_sync_op_id,
        ),
    ):
      checkpointer.save(
          self.directory, args=PyTreeSaveArgs(item=self.pytree)
      )
      checkpointer.wait_until_finished()

      recorded_durations = {
          call.args[0]: call.args[1]
          for call in mock_record_duration.call_args_list
      }
      expected_metrics = {
          '/jax/orbax/write/checkpoint_start_sync_duration_secs',
          '/jax/orbax/write/blocking_wait_prev_duration_secs',
          '/jax/orbax/write/blocking_tree_map_duration_secs',
          '/jax/orbax/write/blocking_d2h_duration_secs',
          '/jax/orbax/write/background_ts_duration_secs',
          '/jax/orbax/write/background_duration_secs',
      }
      if multihost.is_primary_host(checkpointer._primary_host):
        expected_metrics.update({
            '/jax/orbax/write/async/blocking_duration_secs',
            '/jax/orbax/write/background_finalize_secs',
        })
      self.assertContainsSubset(expected_metrics, recorded_durations)
      self.assertGreaterEqual(
          recorded_durations[
              '/jax/orbax/write/checkpoint_start_sync_duration_secs'
          ],
          0.05,
      )
    checkpointer.close()

  def _checkpointer_with_file_options(
      self, skip_sync_file_validations, **kwargs
  ):
    return self.checkpointer(
        PyTreeCheckpointHandler(),
        file_options=options_lib.FileOptions(
            skip_sync_file_validations=skip_sync_file_validations
        ),
        **kwargs,
    )

  @parameterized.parameters((False,), (True,))
  def test_existing_destination_error(self, skip_sync_file_validations):
    """Collision raises in `save()`, or on wait when preparation is deferred."""
    checkpointer = self._checkpointer_with_file_options(
        skip_sync_file_validations
    )
    checkpointer.save(self.directory, self.pytree)
    self.wait_if_async(checkpointer)
    if skip_sync_file_validations:
      checkpointer.save(self.directory, self.doubled_pytree)
      with self.assertRaisesRegex(ValueError, 'already exists'):
        checkpointer.wait_until_finished()
    else:
      with self.assertRaisesRegex(ValueError, 'already exists'):
        checkpointer.save(self.directory, self.doubled_pytree)
    restored = checkpointer.restore(
        self.directory, restore_args=self.pytree_restore_args
    )
    test_utils.assert_tree_equal(self, self.pytree, restored)
    checkpointer.close()

  def _trace(self, events: list[tuple[str, epath.Path, str]], op: str):
    """Patches `async_path.<op>` to record (op, path, thread name)."""
    orig = getattr(async_path, op)

    async def traced(path: epath.Path, *args, **kwargs):
      events.append((op, path, threading.current_thread().name))
      return await orig(path, *args, **kwargs)

    return mock.patch.object(async_path, op, side_effect=traced)

  @parameterized.product(
      skip_sync_file_validations=(False, True),
      temporary_path_class=(
          atomicity.AtomicRenameTemporaryPath,
          atomicity.CommitFileTemporaryPath,
      ),
  )
  def test_overwrite_existing_primary_only_exists(
      self, skip_sync_file_validations, temporary_path_class
  ):
    """Only the primary checks/removes; off MainThread when deferred."""
    checkpointer = self._checkpointer_with_file_options(
        skip_sync_file_validations, temporary_path_class=temporary_path_class
    )
    checkpointer.save(self.directory, self.pytree)
    self.wait_if_async(checkpointer)
    events: list[tuple[str, epath.Path, str]] = []
    with (
        self._trace(events, 'exists'),
        self._trace(events, 'rmtree'),
        self._trace(events, 'mkdir'),
        mock.patch.object(
            jax.monitoring, 'record_event_duration_secs', autospec=True
        ) as mock_record,
    ):
      checkpointer.save(self.directory, self.doubled_pytree, force=True)
      self.wait_if_async(checkpointer)

    # Exactly one destination preparation metric per save, on primary only.
    prep_metrics = [
        c.args[0]
        for c in mock_record.call_args_list
        if c.args[0].endswith('_prepare_destination_secs')
    ]
    phase = 'background' if skip_sync_file_validations else 'blocking'
    self.assertEqual(
        prep_metrics,
        [f'/jax/orbax/write/{phase}_prepare_destination_secs']
        if multihost.is_primary_host(checkpointer._primary_host)
        else [],
    )
    dir_events = [(op, th) for op, arg, th in events if arg == self.directory]
    main_thread_ops = [op for op, th in dir_events if th == 'MainThread']
    rmtree_calls = [op for op, _ in dir_events if op == 'rmtree']
    exists_calls = [op for op, _ in dir_events if op == 'exists']
    if skip_sync_file_validations:
      self.assertEmpty(main_thread_ops)
    if multihost.is_primary_host(checkpointer._primary_host):
      self.assertNotEmpty(exists_calls)
      self.assertLen(rmtree_calls, 1)
      if not skip_sync_file_validations:
        self.assertIn('rmtree', main_thread_ops)
      ops_order = [
          op for op, arg, _ in events if op == 'mkdir' or arg == self.directory
      ]
      self.assertLess(ops_order.index('rmtree'), ops_order.index('mkdir'))
    else:
      self.assertEmpty(exists_calls + rmtree_calls)
    restored = checkpointer.restore(
        self.directory, restore_args=self.pytree_restore_args
    )
    test_utils.assert_tree_equal(self, self.doubled_pytree, restored)
    checkpointer.close()

  def test_cancel_save(self):
    """Cancelling an in-flight save skips commit, cleans tmpdir, and allows subsequent saves."""
    original_on_commit_callback = atomicity.on_commit_callback
    commit_started = threading.Event()
    should_delay = True

    async def mock_on_commit_callback(tmpdir, *a, **kw):
      if should_delay:
        commit_started.set()
        await asyncio.sleep(10)
      return await original_on_commit_callback(tmpdir, *a, **kw)

    checkpointer = AsyncCheckpointer(PyTreeCheckpointHandler())
    with mock.patch.object(
        atomicity, 'on_commit_callback', new=mock_on_commit_callback
    ):
      checkpointer.save(self.directory, args=PyTreeSaveArgs(item=self.pytree))
      if multihost.is_primary_host(checkpointer._primary_host):
        self.assertTrue(commit_started.wait(timeout=5.0))
      multihost.sync_global_processes('async_checkpointer_cancel_in_flight')

      start_time = time.time()
      checkpointer.cancel()
      checkpointer.wait_until_finished()
      self.assertLess(time.time() - start_time, 5.0)
      checkpointer.check_for_errors()
      self.assertFalse(self.directory.exists())
      self.assertEmpty(list(self.directory.parent.iterdir()))

      # Subsequent save to the same destination should succeed and restore.
      should_delay = False
      checkpointer.save(
          self.directory, args=PyTreeSaveArgs(item=self.doubled_pytree)
      )
      checkpointer.wait_until_finished()
      self.assertTrue(self.directory.exists())
      restored = checkpointer.restore(
          self.directory,
          args=PyTreeRestoreArgs(restore_args=self.pytree_restore_args),
      )
      test_utils.assert_tree_equal(self, self.doubled_pytree, restored)
    checkpointer.close()

  def test_cancel_during_commit_futures(self):
    """Cancelling while handler commit futures are running skips finalization and cleans up."""
    checkpointer = self.checkpointer(PyTreeCheckpointHandler())
    checkpointer.save(self.directory, self.pytree)
    checkpointer.cancel()
    self.wait_if_async(checkpointer)
    checkpointer.check_for_errors()
    self.assertFalse(self.directory.exists())
    self.assertEmpty(list(self.directory.parent.iterdir()))

    # Subsequent save after cancellation succeeds.
    checkpointer.save(self.directory, self.doubled_pytree)
    self.wait_if_async(checkpointer)
    self.assertTrue(self.directory.exists())
    restored = checkpointer.restore(
        self.directory, restore_args=self.pytree_restore_args
    )
    test_utils.assert_tree_equal(self, self.doubled_pytree, restored)
    checkpointer.close()

  def test_cancel_when_no_save_in_progress(self):
    """Calling cancel() when idle or after completion is a safe no-op."""
    checkpointer = self.checkpointer(PyTreeCheckpointHandler())
    # Cancel before any save has started.
    checkpointer.cancel()
    checkpointer.check_for_errors()

    checkpointer.save(self.directory, self.pytree)
    self.wait_if_async(checkpointer)
    self.assertTrue(self.directory.exists())

    # Cancel after save has already completed.
    checkpointer.cancel()
    self.wait_if_async(checkpointer)
    checkpointer.check_for_errors()
    self.assertTrue(self.directory.exists())
    restored = checkpointer.restore(
        self.directory, restore_args=self.pytree_restore_args
    )
    test_utils.assert_tree_equal(self, self.pytree, restored)
    checkpointer.close()

  def test_save_blocking_failure_records_failure(self):
    save_err = RuntimeError('save failed')
    with (
        mock.patch.object(
            monitoring, 'record_operation', autospec=True
        ) as mock_record_op,
        AsyncCheckpointer(PyTreeCheckpointHandler()) as ckptr,
        mock.patch.object(ckptr, '_save', autospec=True, side_effect=save_err),
    ):
      with self.assertRaisesRegex(RuntimeError, 'save failed'):
        ckptr.save(self.directory / 'step_1', args=PyTreeSaveArgs({'a': 1}))
    self.assertLen(mock_record_op.call_args_list, 2)
    begin_call, end_call = mock_record_op.call_args_list
    save_op = monitoring.OperationType.OPERATION_TYPE_SAVE
    op_id = begin_call.args[1]
    self.assertEqual(
        (
            begin_call.args[:3],
            end_call.args[:3],
            end_call.kwargs['status'],
            end_call.kwargs['error'],
        ),
        (
            (monitoring.OperationEvent.BEGIN, op_id, save_op),
            (monitoring.OperationEvent.END, op_id, save_op),
            monitoring.OperationStatus.STATUS_FAILURE,
            save_err,
        ),
    )

  def test_save_waits_for_prior_before_recording_start(self):
    events = []
    with AsyncCheckpointer(PyTreeCheckpointHandler()) as ckptr:
      orig_wait = ckptr.wait_until_finished

      def _wait_and_log():
        orig_wait()
        events.append(('wait_done',))

      with (
          mock.patch.object(
              monitoring,
              'record_operation',
              autospec=True,
              side_effect=(
                  lambda ev, op_id, *unused_a, **unused_kw: events.append(
                      ('op', ev, op_id)
                  )
              ),
          ),
          mock.patch.object(
              jax.monitoring,
              'record_event_duration_secs',
              autospec=True,
              side_effect=(
                  lambda name, *unused_a, **unused_kw: events.append(
                      ('dur', name)
                  )
              ),
          ),
          mock.patch.object(
              ckptr,
              'wait_until_finished',
              autospec=True,
              side_effect=_wait_and_log,
          ),
      ):
        ckptr.save(self.directory / 'step_1', args=PyTreeSaveArgs({'a': 1}))
        ckptr.save(self.directory / 'step_2', args=PyTreeSaveArgs({'a': 2}))
        orig_wait()
    op_events = [event for event in events if event[0] == 'op']
    self.assertLen(op_events, 4)
    step1_op_id, step2_op_id = op_events[0][2], op_events[2][2]
    self.assertGreater(int(step2_op_id), int(step1_op_id))
    step1_end = events.index(('op', monitoring.OperationEvent.END, step1_op_id))
    wait_idx = events.index(('wait_done',), step1_end)
    step2_begin = events.index(
        ('op', monitoring.OperationEvent.BEGIN, step2_op_id)
    )
    self.assertLess(step1_end, step2_begin)
    self.assertLess(wait_idx, step2_begin)
    self.assertIn(
        ('dur', '/jax/orbax/write/checkpoint_start_sync_duration_secs'),
        events[step2_begin:],
    )

  def test_save_lifecycle_spans_background_phase(self):
    events = []
    with (
        mock.patch.object(
            monitoring,
            'record_operation',
            autospec=True,
            side_effect=lambda ev, *unused_a, **unused_kw: events.append(ev),
        ),
        _LifecycleRecordingCheckpointer(
            PyTreeCheckpointHandler(), events=events
        ) as ckptr,
    ):
      ckptr.save(self.directory / 'step_1', args=PyTreeSaveArgs({'a': 1}))
      ckptr.wait_until_finished()
    self.assertEqual(
        events,
        [
            monitoring.OperationEvent.BEGIN,
            'lifecycle_enter',
            monitoring.OperationEvent.END,
            'lifecycle_exit',
        ],
    )

  def test_save_lifecycle_exits_on_blocking_failure(self):
    events = []
    with (
        _LifecycleRecordingCheckpointer(
            PyTreeCheckpointHandler(),
            events=events,
            # A failing lifecycle exit must not replace the save error.
            exit_error=RuntimeError('lifecycle exit failed'),
        ) as ckptr,
        mock.patch.object(
            ckptr,
            '_save',
            autospec=True,
            side_effect=RuntimeError('save failed'),
        ),
    ):
      with self.assertRaisesRegex(RuntimeError, 'save failed'):
        ckptr.save(self.directory / 'step_1', args=PyTreeSaveArgs({'a': 1}))
    self.assertEqual(events, ['lifecycle_enter', 'lifecycle_exit'])

  def test_save_lifecycle_exits_on_background_handoff_failure(self):
    events = []
    with (
        _LifecycleRecordingCheckpointer(
            PyTreeCheckpointHandler(),
            events=events,
            # A failing lifecycle exit must not replace the handoff error.
            exit_error=RuntimeError('lifecycle exit failed'),
        ) as ckptr,
        mock.patch.object(ckptr, '_save', autospec=True, return_value=[]),
        mock.patch.object(
            ckptr._async_manager,
            'start_async_commit',
            autospec=True,
            side_effect=RuntimeError('handoff failed'),
        ),
    ):
      with self.assertRaisesRegex(RuntimeError, 'handoff failed'):
        ckptr.save(self.directory / 'step_1', args=PyTreeSaveArgs({'a': 1}))
    self.assertEqual(events, ['lifecycle_enter', 'lifecycle_exit'])


def _noop_callback() -> None:
  pass


def _sync_fn_stub(key: str, timeout_ms: int) -> None:
  del key, timeout_ms


def _failure_callback(
    status: monitoring.OperationStatus, error: BaseException | None
) -> None:
  del status, error


def _complete_commit(*unused_args, on_commit_complete=None, **unused_kwargs):
  """Stands in for a `_background_wait_for_commit_futures` that succeeds."""
  if on_commit_complete is not None:
    on_commit_complete()


class BackgroundWaitForCommitFuturesTest(parameterized.TestCase):
  """Tests background wait for commit futures and completion callbacks."""

  def _run_background_wait(
      self,
      *,
      commit_futures=(),
      primary_host: int | None = None,
      cancel_requested: bool = False,
      on_commit_callback=None,
      on_commit_complete=None,
      sync_fn=None,
  ):
    async_checkpointer._background_wait_for_commit_futures(
        epath.Path('/tmp/ckpt'),
        list(commit_futures),
        on_commit_callback or mock.create_autospec(_noop_callback),
        barrier_sync_key_prefix='test',
        sync_fn=sync_fn or mock.create_autospec(_sync_fn_stub),
        timeout_secs=10,
        primary_host=(
            multihost.process_index() + 1
            if primary_host is None
            else primary_host
        ),
        is_cancel_requested=lambda: cancel_requested,
        on_commit_complete=on_commit_complete,
    )

  def _run_thread_func(
      self,
      *,
      side_effect=None,
      cancel_requested: bool = False,
      on_commit_complete=None,
      on_commit_failure=None,
      on_finish_callback=None,
  ):
    manager = async_checkpointer._AsyncManager(
        barrier_sync_fn=lambda **unused_kwargs: None,
        timeout_secs=10,
        primary_host=multihost.process_index() + 1,
    )
    manager._cancel_requested = cancel_requested
    with mock.patch.object(
        async_checkpointer,
        '_background_wait_for_commit_futures',
        autospec=True,
        side_effect=side_effect,
    ):
      manager._thread_func(
          epath.Path('/tmp/ckpt'),
          [],
          mock.create_autospec(_noop_callback),
          on_commit_complete=on_commit_complete,
          on_commit_failure=on_commit_failure,
          on_finish_callback=on_finish_callback,
      )
    return manager

  @parameterized.parameters((False, True), (True, False))
  def test_on_commit_complete_non_primary_host(
      self, cancel_requested: bool, expected_complete: bool
  ):
    events = []
    on_commit_callback = mock.create_autospec(_noop_callback)
    on_commit_complete = mock.create_autospec(
        _noop_callback, side_effect=lambda: events.append('on_commit_complete')
    )
    sync_fn = mock.create_autospec(_sync_fn_stub)
    with (
        mock.patch.object(jax, 'process_count', autospec=True, return_value=2),
        mock.patch.object(
            jax.monitoring,
            'record_event_duration_secs',
            autospec=True,
            side_effect=lambda name, unused_val: events.append(name),
        ),
    ):
      self._run_background_wait(
          cancel_requested=cancel_requested,
          on_commit_callback=on_commit_callback,
          on_commit_complete=on_commit_complete,
          sync_fn=sync_fn,
      )
    on_commit_callback.assert_not_called()
    self.assertEqual(on_commit_complete.called, expected_complete)
    self.assertEqual(sync_fn.call_count, 2)
    if expected_complete:
      self.assertLess(
          events.index('/jax/orbax/write/background_duration_secs'),
          events.index('on_commit_complete'),
      )

  def test_unrequested_future_cancellation_skips_complete(self):
    on_commit_callback = mock.create_autospec(_noop_callback)
    on_commit_complete = mock.create_autospec(_noop_callback)
    cancelled_future = futures.Future()
    cancelled_future.cancel()
    with (
        mock.patch.object(jax, 'process_count', autospec=True, return_value=1),
        self.assertRaisesRegex(futures.CancelledError, ''),
    ):
      self._run_background_wait(
          commit_futures=[cancelled_future],
          primary_host=multihost.process_index(),
          on_commit_callback=on_commit_callback,
          on_commit_complete=on_commit_complete,
      )
    on_commit_callback.assert_not_called()
    on_commit_complete.assert_not_called()

  def test_unrequested_on_commit_callback_cancellation_records_cancelled(self):
    on_commit_complete = mock.create_autospec(_noop_callback)
    on_commit_failure = mock.create_autospec(_failure_callback)
    ckpt_dir = epath.Path(self.create_tempdir().full_path) / 'step_1'
    with (
        mock.patch.object(jax, 'process_count', autospec=True, return_value=1),
        AsyncCheckpointer(
            PyTreeCheckpointHandler(),
            multiprocessing_options=options_lib.MultiprocessingOptions(
                primary_host=multihost.process_index()
            ),
        ) as ckptr,
        mock.patch.object(ckptr._handler, 'finalize', autospec=True),
        mock.patch.object(
            atomicity,
            'on_commit_callback',
            autospec=True,
            side_effect=futures.CancelledError(),
        ),
    ):
      tmpdir = ckptr.get_temporary_path(ckpt_dir)
      tmpdir.get().mkdir(parents=True)
      on_commit_callback = ckptr._make_on_commit_callback(
          tmpdir, custom_metadata=None, checkpoint_start_time=time.time()
      )
      ckptr._async_manager._thread_func(
          ckpt_dir,
          [],
          on_commit_callback,
          on_commit_complete=on_commit_complete,
          on_commit_failure=on_commit_failure,
      )
      self.assertFalse(tmpdir.get().exists())
      self.assertIsNone(ckptr._async_manager._exception)
    on_commit_complete.assert_not_called()
    on_commit_failure.assert_called_once_with(
        monitoring.OperationStatus.STATUS_CANCELLED, None
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='failure',
          side_effect=RuntimeError('boom'),
          cancel_requested=False,
          expected_status=monitoring.OperationStatus.STATUS_FAILURE,
          expected_error_str='boom',
      ),
      dict(
          testcase_name='timeout',
          side_effect=TimeoutError('timed out'),
          cancel_requested=False,
          expected_status=monitoring.OperationStatus.STATUS_TIMED_OUT,
          expected_error_str='timed out',
      ),
      dict(
          testcase_name='cancelled_exception',
          side_effect=futures.CancelledError(),
          cancel_requested=False,
          expected_status=monitoring.OperationStatus.STATUS_CANCELLED,
          expected_error_str=None,
      ),
      dict(
          testcase_name='cancelled_cleanly',
          side_effect=None,
          cancel_requested=True,
          expected_status=monitoring.OperationStatus.STATUS_CANCELLED,
          expected_error_str=None,
      ),
  )
  def test_async_manager_on_commit_failure(
      self, side_effect, cancel_requested, expected_status, expected_error_str
  ):
    on_commit_failure = mock.create_autospec(_failure_callback)
    on_commit_complete = mock.create_autospec(_noop_callback)
    self._run_thread_func(
        side_effect=side_effect,
        cancel_requested=cancel_requested,
        on_commit_complete=on_commit_complete,
        on_commit_failure=on_commit_failure,
    )
    on_commit_complete.assert_not_called()
    on_commit_failure.assert_called_once()
    status, err = on_commit_failure.call_args.args
    self.assertEqual(status, expected_status)
    self.assertEqual(None if err is None else str(err), expected_error_str)

  @parameterized.named_parameters(
      ('with_complete_callback', True), ('without_complete_callback', False)
  )
  def test_async_manager_cancel_after_complete_does_not_fail(
      self, has_complete_callback: bool
  ):
    on_commit_failure = mock.create_autospec(_failure_callback)
    on_commit_complete = (
        mock.create_autospec(_noop_callback) if has_complete_callback else None
    )
    manager_ref = []

    def _fake_wait(*unused_args, on_commit_complete, **unused_kwargs):
      on_commit_complete()
      manager_ref[0]._cancel_requested = True

    manager = async_checkpointer._AsyncManager(
        barrier_sync_fn=lambda **unused_kwargs: None,
        timeout_secs=10,
        primary_host=multihost.process_index() + 1,
    )
    manager_ref.append(manager)
    with mock.patch.object(
        async_checkpointer,
        '_background_wait_for_commit_futures',
        autospec=True,
        side_effect=_fake_wait,
    ):
      manager._thread_func(
          epath.Path('/tmp/ckpt'),
          [],
          mock.create_autospec(_noop_callback),
          on_commit_complete=on_commit_complete,
          on_commit_failure=on_commit_failure,
      )
    on_commit_failure.assert_not_called()

  def test_async_manager_on_commit_complete_error_does_not_fail_save(self):
    on_commit_failure = mock.create_autospec(_failure_callback)
    on_commit_complete = mock.create_autospec(
        _noop_callback, side_effect=RuntimeError('telemetry boom')
    )
    with self.assertLogs(level='WARNING') as log_context:
      manager = self._run_thread_func(
          side_effect=lambda *unused_a, on_commit_complete=None, **unused_kw: (
              on_commit_complete and on_commit_complete()
          ),
          on_commit_complete=on_commit_complete,
          on_commit_failure=on_commit_failure,
      )
    on_commit_complete.assert_called_once()
    on_commit_failure.assert_not_called()
    self.assertIsNone(manager._exception)
    self.assertIn(
        'Failed in on_commit_complete callback', '\n'.join(log_context.output)
    )

  def test_async_manager_on_commit_failure_error_preserves_commit_error(self):
    commit_err = RuntimeError('commit boom')
    on_commit_failure = mock.create_autospec(
        _failure_callback, side_effect=RuntimeError('telemetry boom')
    )
    with self.assertLogs(level='WARNING') as log_context:
      manager = self._run_thread_func(
          side_effect=commit_err, on_commit_failure=on_commit_failure
      )
    on_commit_failure.assert_called_once_with(
        monitoring.OperationStatus.STATUS_FAILURE, commit_err
    )
    self.assertIs(manager._exception, commit_err)
    self.assertIn(
        'Failed in on_commit_failure callback', '\n'.join(log_context.output)
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='success',
          side_effect=_complete_commit,
          cancel_requested=False,
          expected_events=['on_commit_complete', 'on_finish_callback'],
      ),
      dict(
          testcase_name='failure',
          side_effect=RuntimeError('boom'),
          cancel_requested=False,
          expected_events=['on_commit_failure', 'on_finish_callback'],
      ),
      dict(
          testcase_name='cancelled_exception',
          side_effect=futures.CancelledError(),
          cancel_requested=False,
          expected_events=['on_commit_failure', 'on_finish_callback'],
      ),
      dict(
          testcase_name='cancelled_cleanly',
          side_effect=None,
          cancel_requested=True,
          expected_events=['on_commit_failure', 'on_finish_callback'],
      ),
  )
  def test_async_manager_on_finish_callback_runs_after_outcome_is_recorded(
      self, side_effect, cancel_requested, expected_events
  ):
    events = []
    self._run_thread_func(
        side_effect=side_effect,
        cancel_requested=cancel_requested,
        on_commit_complete=mock.create_autospec(
            _noop_callback,
            side_effect=lambda: events.append('on_commit_complete'),
        ),
        on_commit_failure=mock.create_autospec(
            _failure_callback,
            side_effect=lambda status, error: events.append(
                'on_commit_failure'
            ),
        ),
        on_finish_callback=mock.create_autospec(
            _noop_callback,
            side_effect=lambda: events.append('on_finish_callback'),
        ),
    )
    self.assertEqual(events, expected_events)

  def test_async_manager_on_finish_callback_error_does_not_fail_save(self):
    on_commit_failure = mock.create_autospec(_failure_callback)
    on_finish_callback = mock.create_autospec(
        _noop_callback, side_effect=RuntimeError('finish boom')
    )
    with self.assertLogs(level='WARNING') as log_context:
      manager = self._run_thread_func(
          side_effect=_complete_commit,
          on_commit_failure=on_commit_failure,
          on_finish_callback=on_finish_callback,
      )
    on_finish_callback.assert_called_once()
    on_commit_failure.assert_not_called()
    self.assertIsNone(manager._exception)
    self.assertIn(
        'Failed in on_finish_callback', '\n'.join(log_context.output)
    )

  def test_async_manager_on_finish_callback_error_preserves_commit_error(self):
    commit_err = RuntimeError('commit boom')
    on_commit_failure = mock.create_autospec(_failure_callback)
    on_finish_callback = mock.create_autospec(
        _noop_callback, side_effect=RuntimeError('finish boom')
    )
    with self.assertLogs(level='WARNING') as log_context:
      manager = self._run_thread_func(
          side_effect=commit_err,
          on_commit_failure=on_commit_failure,
          on_finish_callback=on_finish_callback,
      )
    on_finish_callback.assert_called_once()
    on_commit_failure.assert_called_once_with(
        monitoring.OperationStatus.STATUS_FAILURE, commit_err
    )
    self.assertIs(manager._exception, commit_err)
    self.assertIn(
        'Failed in on_finish_callback', '\n'.join(log_context.output)
    )


if __name__ == '__main__':
  multiprocess_test.main()
