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

"""AsyncCheckpointer."""

import asyncio
from collections.abc import Iterator
import concurrent.futures
import contextlib
import datetime
import sys
import threading
import time
from typing import Any, Callable, Optional, Sequence, Type

from absl import logging
from etils import epath
import jax
from orbax.checkpoint.v0 import checkpoint_args
from orbax.checkpoint.v0 import options as options_lib
from orbax.checkpoint.v0 import utils
from orbax.checkpoint.v0._src import asyncio_utils
from orbax.checkpoint.v0._src.checkpointers import checkpointer
from orbax.checkpoint.v0._src.futures import future
from orbax.checkpoint.v0._src.futures import synchronization
from orbax.checkpoint.v0._src.handlers import async_checkpoint_handler
from orbax.checkpoint.v0._src.logging import event_tracking
from orbax.checkpoint.v0._src.logging import monitoring
from orbax.checkpoint.v0._src.metadata import checkpoint
from orbax.checkpoint.v0._src.multihost import multihost
from orbax.checkpoint.v0._src.path import async_path
from orbax.checkpoint.v0._src.path import atomicity
from orbax.checkpoint.v0._src.path import atomicity_types

BarrierSyncFn = multihost.BarrierSyncFn
_DIRECTORY_CREATION_SIGNALS = [
    synchronization.HandlerAwaitableSignal.STEP_DIRECTORY_CREATION
]


def _on_commit_callback(
    tmpdir: atomicity_types.TemporaryPath,
    checkpoint_start_time: float,
):
  """Finalize atomic save and record checkpoint save metrics."""
  asyncio_utils.run_sync(
      atomicity.on_commit_callback(
          tmpdir,
          checkpoint_start_time=checkpoint_start_time,
      )
  )


def _background_wait_for_commit_futures(
    directory: epath.Path,
    commit_futures: Sequence[future.Future],
    on_commit_callback: Callable[[], None],
    *,
    barrier_sync_key_prefix: str,
    sync_fn: Callable[[str, int], None],
    timeout_secs: int,
    primary_host: int | None,
    is_cancel_requested: Callable[[], bool] = lambda: False,
    on_commit_complete: Callable[[], None] | None = None,
):
  """A function to be run in a background thread that waits for futures."""
  current_process = multihost.process_index()
  current_thread_id = threading.current_thread().name
  process_count = jax.process_count()
  logging.info(
      '[process=%s][thread=%s] Background save thread started. Deadline for'
      ' this save operation is %s',
      current_process,
      current_thread_id,
      datetime.datetime.now() + datetime.timedelta(seconds=timeout_secs),
  )
  thread_start_time = time.time()

  # Wait for commit operations to complete.
  try:
    future.ChainedFuture(commit_futures, cb=lambda: None).result(
        timeout=timeout_secs
    )
  except BaseException as e:  # pylint: disable=broad-exception-caught
    if (
        isinstance(
            e, (concurrent.futures.CancelledError, asyncio.CancelledError)
        )
        or is_cancel_requested()
    ):
      logging.info(
          '[process=%s][thread=%s] Handler Commit operations were cancelled.',
          current_process,
          current_thread_id,
      )
      if not is_cancel_requested():
        raise
    else:
      raise
  commit_duration_secs = time.time() - thread_start_time
  logging.info(
      '[process=%s][thread=%s] %d Handler Commit operations completed. Time'
      ' taken: %fs.',
      current_process,
      current_thread_id,
      len(commit_futures),
      commit_duration_secs,
  )
  jax.monitoring.record_scalar(
      '/jax/checkpoint/write/async/commit_future_count',
      len(commit_futures),
  )
  # Log the per process storage commit latency excluding the barrier time.
  jax.monitoring.record_event_duration_secs(
      '/jax/checkpoint/write/async/commit_duration_sec',
      commit_duration_secs,
  )
  jax.monitoring.record_event_duration_secs(
      '/jax/orbax/write/background_ts_duration_secs',
      commit_duration_secs,
  )

  if process_count > 1:
    # All processes will wait at the barrier. When all processes are at the
    # barrier, the barrier will be satisfied. If not, then it will timeout.
    try:
      time_remaining_secs = future.get_remaining_time(
          thread_start_time, timeout_secs
      )
      sync_fn(
          multihost.unique_barrier_key(
              'async_write_complete',
              prefix=barrier_sync_key_prefix,
              suffix=f'{directory.name}',
          ),
          int(time_remaining_secs * 1000),  # pyrefly: ignore[unsupported-operation]
      )
    except jax.errors.JaxRuntimeError as e:
      if sys.version_info >= (3, 11):
        if 'DEADLINE_EXCEEDED' in str(e):
          _add_deadline_exceeded_notes(e)
      raise TimeoutError(
          'Timed out while waiting for async_write_complete barrier.'
      ) from e

  if utils.is_primary_host(primary_host):
    on_commit_callback()
  if process_count > 1:
    # Block until process 0 completes on_commit_callback.
    try:
      time_remaining_secs = future.get_remaining_time(
          thread_start_time, timeout_secs
      )
      sync_fn(
          multihost.unique_barrier_key(
              'async_commit_complete',
              prefix=barrier_sync_key_prefix,
              suffix=f'{directory.name}',
          ),
          int(time_remaining_secs * 1000),  # pyrefly: ignore[unsupported-operation]
      )
    except jax.errors.JaxRuntimeError as e:
      if sys.version_info >= (3, 11):
        if 'DEADLINE_EXCEEDED' in str(e):
          _add_deadline_exceeded_notes(e)
      raise TimeoutError(
          'Timed out while waiting for async_commit_complete barrier.'
      ) from e

  thread_duration_secs = time.time() - thread_start_time
  jax.monitoring.record_event_duration_secs(
      '/jax/checkpoint/write/async/thread_duration_sec',
      thread_duration_secs,
  )
  jax.monitoring.record_event_duration_secs(
      '/jax/orbax/write/background_duration_secs',
      thread_duration_secs,
  )
  if on_commit_complete is not None and not is_cancel_requested():
    on_commit_complete()
  logging.info(
      '[process=%s][thread=%s] Background save thread done. Time taken: %fs.',
      current_process,
      current_thread_id,
      thread_duration_secs,
  )


def _add_deadline_exceeded_notes(e: jax.errors.JaxRuntimeError):
  """Adds notes to the exception to help debug the deadline exceeded error."""
  e.add_note('1. Make sure that the job and storage are colocated.')
  e.add_note(
      '2. Make sure that the job has enough compute resources allocated.'
  )
  e.add_note('3. Make sure that the storage has enough throughput quota.')


def _run_on_finish_callback(
    on_finish_callback: Callable[[], None] | None,
) -> None:
  """Runs `on_finish_callback`, logging any error instead of raising it.

  The callback releases resources held for the duration of a save. An error
  raised here must not fail a save that already committed (in a multi-process
  job, only the affected process would see the failure) or replace the error of
  a save that failed.

  Args:
    on_finish_callback: The callback to run, or None to do nothing.
  """
  if on_finish_callback is None:
    return
  try:
    on_finish_callback()
  except Exception:  # pylint: disable=broad-exception-caught
    logging.warning(
        '[process=%s] Failed in on_finish_callback.',
        multihost.process_index(),
        exc_info=True,
    )


class _AsyncManager:
  """Helper class for background checkpoint saving work orchestration."""

  def __init__(
      self,
      *,
      barrier_sync_fn: multihost.BarrierSyncFn,
      timeout_secs: int,
      primary_host: Optional[int] = 0,
      barrier_sync_key_prefix: Optional[str] = None,
  ):
    if timeout_secs <= 0:
      raise ValueError(
          f'Timeout must be positive, but got {timeout_secs} seconds.'
      )
    logging.info(
        '[process=%s][thread=%s] Using barrier_sync_fn: %s timeout: %d secs and'
        ' primary_host=%s for async checkpoint writes',
        multihost.process_index(),
        threading.current_thread().name,
        barrier_sync_fn,
        timeout_secs,
        primary_host,
    )
    self._timeout_secs = timeout_secs
    self._primary_host = primary_host
    self._barrier_sync_key_prefix = barrier_sync_key_prefix

    self._thread = None
    self._commit_futures = None
    self._exception = None
    self._cancel_requested = False

    self._sync_fn: Callable[[str, int], None] = (
        lambda key, timeout_ms: barrier_sync_fn(key=key, timeout_ms=timeout_ms)
    )

  def __del__(self):
    if self._thread is not None and self._thread.is_alive():
      logging.warning(
          'Please add `.wait_until_finished()` in the main thread '
          'before your program finishes because there is a '
          'possibility of losing errors raised if the '
          'this class is deleted before writing is completed.'
      )

  def _thread_func(
      self,
      directory: epath.Path,
      commit_futures: Sequence[future.Future],
      on_commit_callback: Callable[[], None],
      on_commit_complete: Callable[[], None] | None = None,
      on_commit_failure: (
          Callable[[monitoring.OperationStatus, BaseException | None], None]
          | None
      ) = None,
      *,
      on_finish_callback: Callable[[], None] | None = None,
  ):
    """Awaits on commit futures and finalizes the checkpoint."""
    commit_completed = False

    def _on_complete():
      nonlocal commit_completed
      commit_completed = True
      if on_commit_complete is not None:
        try:
          on_commit_complete()
        except Exception:  # pylint: disable=broad-exception-caught
          logging.warning(
              '[process=%s] Failed in on_commit_complete callback.',
              multihost.process_index(),
              exc_info=True,
          )

    def _notify_failure(
        status: monitoring.OperationStatus,
        err: BaseException | None,
    ):
      if commit_completed or on_commit_failure is None:
        return
      try:
        on_commit_failure(status, err)
      except Exception:  # pylint: disable=broad-exception-caught
        logging.warning(
            '[process=%s] Failed in on_commit_failure callback.',
            multihost.process_index(),
            exc_info=True,
        )

    try:
      _background_wait_for_commit_futures(
          directory,
          commit_futures,
          on_commit_callback,
          barrier_sync_key_prefix=self._barrier_sync_key_prefix,  # pyrefly: ignore[bad-argument-type]
          sync_fn=self._sync_fn,
          timeout_secs=self._timeout_secs,
          primary_host=self._primary_host,
          is_cancel_requested=lambda: self._cancel_requested,
          on_commit_complete=_on_complete,
      )
    except BaseException as e:  # pylint: disable=broad-exception-caught

      if isinstance(
          e, (concurrent.futures.CancelledError, asyncio.CancelledError)
      ) or getattr(self, '_cancel_requested', False):
        logging.info(
            '[process=%s] Background save thread was cancelled cleanly.',
            multihost.process_index(),
        )
        _notify_failure(monitoring.OperationStatus.STATUS_CANCELLED, None)
        return
      else:
        msg = (
            f'[process={multihost.process_index()}] Failed to run'
            f' {len(commit_futures)} Handler Commit operations or the Commit'
            f' callback in background save thread, directory: {directory}'
        )
        logging.error(msg, exc_info=True)
        self._exception = e
        _notify_failure(monitoring.status_from_error(e), e)
    else:
      if self._cancel_requested:
        _notify_failure(monitoring.OperationStatus.STATUS_CANCELLED, None)
    finally:
      # Runs last, once the outcome of the save has been recorded above.
      _run_on_finish_callback(on_finish_callback)

  def start_async_commit(
      self,
      directory: epath.Path,
      commit_futures: Sequence[future.Future],
      on_commit_callback: Callable[[], None],
      on_commit_complete: Callable[[], None] | None = None,
      on_commit_failure: (
          Callable[[monitoring.OperationStatus, BaseException | None], None]
          | None
      ) = None,
      *,
      on_finish_callback: Callable[[], None] | None = None,
  ):
    """Completes checkpoint save in a background thread."""
    self._cancel_requested = False
    self._commit_futures = commit_futures
    self._thread = threading.Thread(
        name='async_save',
        target=self._thread_func,
        args=(
            directory,
            commit_futures,
            on_commit_callback,
            on_commit_complete,
            on_commit_failure,
        ),
        kwargs={'on_finish_callback': on_finish_callback},
    )
    self._thread.start()

  def check_for_errors(self):
    """Surfaces any errors from the background commit operations."""
    if self._exception is not None:
      if self._cancel_requested:
        logging.info('Ignoring background error due to cancellation request.')
        self._exception = None
        self._cancel_requested = False
        return
      # Clears self._exception so it is only raised once.
      exception = self._exception
      self._exception = None
      raise exception  # pylint: disable=raising-bad-type

  def wait_until_finished(self):
    """Waits for any outstanding operations to complete."""
    current_thread_name = threading.current_thread().name
    background_thread_name = (
        self._thread.name if self._thread is not None else None
    )
    if self._thread is not None:
      logging.info(
          '[process=%s][thread=%s] Waiting for background save thread=%s.',
          multihost.process_index(),
          current_thread_name,
          background_thread_name,
      )
      self._thread.join()
      self._thread = None
      logging.info(
          '[process=%s][thread=%s] Done with waiting for background save'
          ' thread=%s.',
          multihost.process_index(),
          current_thread_name,
          background_thread_name,
      )

    self.check_for_errors()
    self._cancel_requested = False
    if background_thread_name is not None:
      logging.info(
          '[process=%s][thread=%s] No errors found in background save'
          ' thread=%s.',
          multihost.process_index(),
          current_thread_name,
          background_thread_name,
      )

  def cancel(self):
    """Cancels any ongoing background save operations by detaching the process and canceling futures."""
    logging.info(
        '[process=%s] _AsyncManager.cancel() called.',
        multihost.process_index(),
    )
    if self._thread is not None and self._thread.is_alive():
      logging.info(
          '[process=%s] Cancelling background save thread and detaching it.',
          multihost.process_index(),
      )
      self._cancel_requested = True
      if self._commit_futures:
        for f in self._commit_futures:
          try:
            logging.info(
                '[process=%s] Calling cancel() on future %s',
                multihost.process_index(),
                getattr(f, 'name', str(f)),
            )
            f.cancel()
          except Exception as e:  # pylint: disable=broad-exception-caught
            logging.warning('Error while cancelling future: %s', e)
      self._commit_futures = None
      loop = getattr(self._thread, 'loop', None)
      main_task = getattr(self._thread, 'main_task', None)
      if loop is not None and main_task is not None:
        try:
          loop.call_soon_threadsafe(main_task.cancel)
        except RuntimeError:
          pass

  @property
  def is_cancel_requested(self) -> bool:
    return self._cancel_requested


class AsyncCheckpointer(checkpointer.Checkpointer):
  """An asynchronous implementation of Checkpointer.

  Save operations take place in a background thread (this functionality is
  provided by AsyncManager). Users should call `wait_until_finished` to block
  until a save operation running in the background is complete.

  Like its parent, AsyncCheckpointer also makes use of an underlying
  :py:class:`.CheckpointHandler` to deal with type-specific logic.

  Please see :py:class:`.Checkpointer` documentation for more generic usage
  instructions.
  """

  _handler: async_checkpoint_handler.AsyncCheckpointHandler

  # Options mirror checkpoint_manager.AsyncOptions.
  def __init__(
      self,
      handler: async_checkpoint_handler.AsyncCheckpointHandler,
      timeout_secs: Optional[int] = None,
      *,
      async_options: options_lib.AsyncOptions = options_lib.AsyncOptions(),
      multiprocessing_options: options_lib.MultiprocessingOptions = options_lib.MultiprocessingOptions(),
      file_options: Optional[options_lib.FileOptions] = None,
      atomicity_options: Optional[options_lib.AtomicityOptions] = None,
      checkpoint_metadata_store: Optional[checkpoint.MetadataStore] = None,
      temporary_path_class: Optional[
          Type[atomicity_types.TemporaryPath]
      ] = None,
  ):
    jax.monitoring.record_event('/jax/orbax/async_checkpointer/init')
    if not checkpoint_args.has_registered_args(handler):
      logging.warning(
          '[process=%s] No registered CheckpointArgs found for handler'
          ' type: %s',
          multihost.process_index(),
          type(handler),
      )
      handler = checkpointer.get_legacy_handler_wrapper(handler)  # pyrefly: ignore[bad-assignment]
      assert isinstance(
          handler, async_checkpoint_handler.AsyncCheckpointHandler
      )
    self._handler = handler
    self._primary_host = multiprocessing_options.primary_host
    self._active_processes = multiprocessing_options.active_processes
    self._post_finalization_callback = async_options.post_finalization_callback
    self._create_directories_asynchronously = (
        async_options.create_directories_asynchronously
    )
    barrier_sync_key_prefix = (
        ''
        if multiprocessing_options.barrier_sync_key_prefix is None
        else f'{multiprocessing_options.barrier_sync_key_prefix}'
    )
    self._barrier_sync_key_prefix = barrier_sync_key_prefix
    self._file_options = file_options or options_lib.FileOptions()
    self._atomicity_options = atomicity_options
    self._metadata_store = (
        checkpoint_metadata_store
        or checkpoint.metadata_store(enable_write=True)
    )
    self._temporary_path_class = temporary_path_class
    timeout_secs = timeout_secs or async_options.timeout_secs

    # TODO(dicentra): consider folding into AsyncCheckpointer directly.
    self._async_manager = _AsyncManager(
        barrier_sync_fn=(
            async_options.barrier_sync_fn
            or multihost.get_barrier_sync_fn(
                processes=multiprocessing_options.active_processes
            )
        ),
        timeout_secs=timeout_secs,
        primary_host=multiprocessing_options.primary_host,
        barrier_sync_key_prefix=barrier_sync_key_prefix,
    )
    self._multiprocessing_options = multiprocessing_options

  def _make_on_commit_callback(
      self,
      tmpdir: atomicity_types.TemporaryPath,
      custom_metadata: dict[str, Any] | None,
      checkpoint_start_time: float,
  ) -> Callable[[], None]:
    # Directory is the final directory.

    current_operation_id = (
        synchronization.OperationIdGenerator.get_current_operation_id()
    )
    # Captured synchronously; the callback runs in the background save thread.
    signals_namespace = future.current_signals_namespace()

    def _cleanup_cancelled_tmpdir() -> None:
      if not utils.is_primary_host(self._primary_host):
        return
      try:
        tmp_path = tmpdir.get()
        if tmp_path.exists():
          logging.info(
              '[process=%s][thread=%s] Removing uncommitted temporary'
              ' directory %s after cancellation.',
              multihost.process_index(),
              threading.current_thread().name,
              tmp_path,
          )
          tmp_path.rmtree()
      except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning(
            'Failed to clean up temporary directory after cancellation: %s', e
        )

    def _callback() -> None:
      try:
        if self._async_manager.is_cancel_requested:
          logging.info(
              '[process=%s][thread=%s] Skipping on_commit_callback due to'
              ' cancellation request.',
              multihost.process_index(),
              threading.current_thread().name,
          )
          _cleanup_cancelled_tmpdir()
          return
        finalize_start_time = time.time()
        if utils.is_primary_host(self._primary_host):
          # Update StepMetadata after the handler save is complete.
          # (blocking write)
          self._save_step_metadata(
              tmpdir.get(), custom_metadata=custom_metadata
          )
        logging.vlog(
            1,
            '[process=%s][thread=%s] Async Save Callback [1/3]: Finalizing'
            ' Handler: %s on %s',
            multihost.process_index(),
            threading.current_thread().name,
            self._handler,
            tmpdir.get(),
        )
        # Finalize does a final StepMetadata update.
        self._handler.finalize(tmpdir.get())
        logging.vlog(
            1,
            '[process=%s][thread=%s] Async Save Callback [2/3]: Running'
            ' post_finalization_callback: %s on %s',
            multihost.process_index(),
            threading.current_thread().name,
            self._post_finalization_callback,
            tmpdir.get_final(),
        )
        if self._post_finalization_callback is not None:
          self._post_finalization_callback()
        logging.vlog(
            1,
            '[process=%s][thread=%s] Async Save Callback [3/3]: Finalizing'
            ' checkpoint directory: %s',
            multihost.process_index(),
            threading.current_thread().name,
            tmpdir.get(),
        )
        if self._async_manager.is_cancel_requested:
          logging.info(
              '[process=%s][thread=%s] Skipping final commit due to'
              ' cancellation request.',
              multihost.process_index(),
              threading.current_thread().name,
          )
          _cleanup_cancelled_tmpdir()
          return
        _on_commit_callback(
            tmpdir,
            checkpoint_start_time,
        )
        jax.monitoring.record_event_duration_secs(
            '/jax/orbax/write/background_finalize_secs',
            time.time() - finalize_start_time,
        )
      except (concurrent.futures.CancelledError, asyncio.CancelledError):
        logging.info(
            '[process=%s][thread=%s] on_commit_callback was cancelled cleanly.',
            multihost.process_index(),
            threading.current_thread().name,
        )
        _cleanup_cancelled_tmpdir()
        if not self._async_manager.is_cancel_requested:
          raise
      finally:
        # Clean up all awaitable signals for the current operation id as they
        # are no longer needed.
        if self._create_directories_asynchronously:
          with future.signals_namespace(signals_namespace):
            future.AwaitableSignalsContract.remove_all_awaitable_signals(
                current_operation_id
            )

    return _callback

  async def _prepare_destination_async(
      self, directory: epath.Path, *, force: bool
  ) -> None:
    """Removes existing destination if force=True, or checks for collisions."""
    # 1. Force overwrite: only the primary host performs cleanup.
    if force:
      if not utils.is_primary_host(self._primary_host):
        return
      if await async_path.exists(directory):
        logging.info(
            '[process=%s] Specified `force`: removing existing directory.',
            multihost.process_index(),
        )
        await async_path.rmtree(
            directory,
        )  # Post-sync handled by create_tmp_directory.
      return

    # 2. Collision validation: verify destination directory does not exist.
    if await async_path.exists(directory):
      raise ValueError(f'Destination {directory} already exists.')

  async def _save(
      self,
      tmpdir: atomicity_types.TemporaryPath,
      *args,
      force: bool = False,
      **kwargs,
  ):
    directory = tmpdir.get_final()
    # Defer destination preparation to the background thread unless opted out.
    defer_preparation = (
        self._create_directories_asynchronously
        and self._file_options.skip_sync_file_validations
    )
    metric = (
        '/jax/orbax/write/background_prepare_destination_secs'
        if defer_preparation
        else '/jax/orbax/write/blocking_prepare_destination_secs'
    )

    async def prepare_destination():
      start = time.time()
      await self._prepare_destination_async(directory, force=force)
      # The create_all_async barriers block the main thread either way, so
      # exists() and rmtree() are the only time saved by deferring.
      if utils.is_primary_host(self._primary_host):
        jax.monitoring.record_event_duration_secs(metric, time.time() - start)

    if not defer_preparation:
      await prepare_destination()

    commit_ops = []
    if self._create_directories_asynchronously:
      # `STEP_DIRECTORY_CREATION` is sent only after `pre_create_fn` and
      # `tmpdir.create()` finish, so commit futures wait for preparation.
      # A deferred removal thus counts toward `timeout_secs` and the
      # `*_directory_creation_secs` metrics.
      commit_ops.append(
          atomicity.create_all_async(
              [tmpdir],
              completion_signals=_DIRECTORY_CREATION_SIGNALS,
              multiprocessing_options=self._multiprocessing_options,
              pre_create_fn=(
                  prepare_destination if defer_preparation else None
              ),
          )
      )
    else:
      await self.create_temporary_path(tmpdir)
    # Run copy ops.
    # Try to save using new CheckpointArgs API if supported by the handler.
    ckpt_args = checkpointer.construct_checkpoint_args(
        self._handler, True, *args, **kwargs
    )
    if isinstance(
        self._handler,
        async_checkpoint_handler.DeferredPathAsyncCheckpointHandler,
    ) and isinstance(tmpdir, atomicity.DeferredWritableTemporaryPath):
      path = tmpdir.get_awaitable_path()
    else:
      path = tmpdir.get()
    commit_ops.extend(
        await self._handler.async_save(path, args=ckpt_args) or []  # pyrefly: ignore[bad-argument-type]
    )
    commit_ops, _ = jax.tree.flatten(commit_ops)
    commit_ops = [op for op in commit_ops if op is not None]

    return commit_ops

  @contextlib.contextmanager
  def _save_lifecycle(self) -> Iterator[None]:
    """Context manager spanning both blocking and background phases of save.

    Entered on the calling thread. Exited on the background save thread once
    the save finishes, or on the calling thread if the save fails before the
    background thread starts. It is exited without exception details even when
    the save fails, and an error raised on exit is logged instead of raised.
    """
    yield

  def save(
      self,
      directory: epath.PathLike,
      *args,
      force: bool = False,
      custom_metadata: dict[str, Any] | None = None,
      save_context: checkpointer.SaveContext | None = None,
      **kwargs,
  ):
    """Saves the given item to the provided directory.

    Delegates to the underlying CheckpointHandler. Ensures save operation
    atomicity. Must first block until any previous save operations running in
    the background are completed.

    This method should be called by all hosts - process synchronization and
    actions that need to be performed on only one host are managed internally.

    Args:
      directory: a path to which to save.
      *args: additional args to provide to the CheckpointHandler's save method.
      force: if True, allows overwriting an existing directory. May add overhead
        due to the need to delete any existing files.
      custom_metadata: a dictionary of custom metadata to be written to the
        checkpoint directory via StepMetadata.
      save_context: optional blocking-phase context from a wrapping caller (e.g.
        `CheckpointManager.save()`), used to measure the full blocking save and
        to record each blocking metric exactly once per save.
      **kwargs: additional keyword args to provide to the CheckpointHandler's
        save method.

    Raises:
      ValueError: If the provided directory already exists. With
        `FileOptions.skip_sync_file_validations=True` and
        `AsyncOptions.create_directories_asynchronously=True`, this is raised
        when the background save is awaited (e.g. by `wait_until_finished`)
        rather than by `save`.
    """
    checkpoint_start_time = (
        save_context.checkpoint_start_time
        if save_context is not None
        else time.time()
    )
    start_sync_start_time = time.time()
    multihost.sync_global_processes(
        multihost.unique_barrier_key(
            'Checkpointer:save_start',
            prefix=self._barrier_sync_key_prefix,
        ),
        processes=self._active_processes,
    )
    start_sync_duration_secs = time.time() - start_sync_start_time
    if save_context is not None:
      start_sync_duration_secs += save_context.start_sync_duration_secs
    wait_prev_start_time = time.time()
    self.wait_until_finished()
    wait_prev_duration_secs = time.time() - wait_prev_start_time
    if save_context is not None:
      wait_prev_duration_secs += save_context.wait_prev_duration_secs
    directory = epath.Path(directory)
    op_id_sync_start_time = time.time()
    self.synchronize_next_awaitable_signal_operation_id()
    start_sync_duration_secs += time.time() - op_id_sync_start_time
    operation_recorder = event_tracking.OperationRecorder(
        directory,
        operation_type=event_tracking.OperationType.SAVE,
        async_origin=True,
        primary_host=self._primary_host,  # pyrefly: ignore[bad-argument-type]
        operation_id=(
            synchronization.OperationIdGenerator.get_current_operation_id()
        ),
    )
    operation_recorder.record_start(start_time=checkpoint_start_time)
    # Holds `_save_lifecycle()` open until the save finishes.
    save_stack = contextlib.ExitStack()
    try:
      jax.monitoring.record_event_duration_secs(
          '/jax/orbax/write/checkpoint_start_sync_duration_secs',
          start_sync_duration_secs,
      )
      jax.monitoring.record_event_duration_secs(
          '/jax/orbax/write/blocking_wait_prev_duration_secs',
          wait_prev_duration_secs,
      )
      tmpdir = self.get_temporary_path(directory)
      on_commit_callback = self._make_on_commit_callback(
          tmpdir, custom_metadata, checkpoint_start_time
      )
      save_stack.enter_context(self._save_lifecycle())
      commit_ops = asyncio_utils.run_sync(
          self._save(
              tmpdir,
              *args,
              force=force,
              **kwargs,
          )
      )
      blocking_end_time = time.time()
      blocking_duration_secs = blocking_end_time - checkpoint_start_time
      operation_recorder.record_blocking_completion(
          blocking_duration_secs,
          end_time=blocking_end_time,
      )
      self._async_manager.start_async_commit(
          directory,
          commit_futures=commit_ops,
          on_commit_callback=on_commit_callback,
          on_commit_complete=lambda: operation_recorder.record_completion(
              time.time() - checkpoint_start_time
          ),
          on_commit_failure=(
              lambda status, err: operation_recorder.record_failure(
                  err, status=status
              )
          ),
          on_finish_callback=save_stack.close,
      )
    except BaseException as e:
      operation_recorder.record_failure(e)
      # The background thread did not start, so the save lifecycle ends here.
      _run_on_finish_callback(save_stack.close)
      raise

  def restore(self, directory: epath.PathLike, *args, **kwargs) -> Any:
    """See superclass documentation."""
    self.wait_until_finished()
    return super().restore(directory, *args, **kwargs)

  def check_for_errors(self):
    """Surfaces any errors from the background commit operations."""
    self._async_manager.check_for_errors()
    self._metadata_store.wait_until_finished()

  def wait_until_finished(self):
    """Waits for any outstanding operations to finish."""
    self._async_manager.wait_until_finished()
    self._metadata_store.wait_until_finished()

  # TODO(nikhilbansall): add telemetry that allows tracking the time between
  # cancel initiated and cancel actually completed.
  def cancel(self):
    """Cancels any ongoing background save operations safely."""
    logging.info(
        '[process=%s] V0 AsyncCheckpointer.cancel() delegating to'
        ' _AsyncManager.cancel()',
        jax.process_index(),
    )
    self._async_manager.cancel()

  def close(self):
    """Waits to finish any outstanding operations before closing."""
    self.wait_until_finished()
    super().close()
    self._metadata_store.close()

  @property
  def handler(self) -> async_checkpoint_handler.AsyncCheckpointHandler:
    return self._handler
