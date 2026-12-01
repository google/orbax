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

"""Provides helper async functions."""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Iterable, Sequence, Sized
from concurrent import futures
import inspect
import itertools
import threading
from typing import Any, Coroutine, Literal, TypeVar, overload

from absl import logging

try:
  import uvloop  # pylint: disable=g-import-not-at-top
except ImportError:
  uvloop = None

try:
  import nest_asyncio  # pylint: disable=g-import-not-at-top # pyrefly: ignore[missing-import]
except ImportError:
  nest_asyncio = None

_T = TypeVar('_T')

# Marks "this attribute did not exist", which `None` cannot express.
_UNSET = object()


async def cancellable(
    coro: Any,
    message: str | None = None,
    *,
    process_index: Any = None,
    reraise: bool = True,
) -> Any:
  """Runs a coroutine, logging and optionally raising if cancelled.

  Args:
    coro: The coroutine/awaitable to run.
    message: The logging message to print if cancelled.
    process_index: The process index to format the message with.
    reraise: Whether to re-raise the CancelledError.

  Returns:
    The result of the coroutine, or None if it was cancelled.
  """
  try:
    return await coro
  except BaseException as e:
    if isinstance(e, (futures.CancelledError, asyncio.CancelledError)):
      if hasattr(coro, 'cancel') and callable(coro.cancel):
        try:
          coro.cancel()
        except Exception:  # pylint: disable=broad-exception-caught
          pass
      if message is not None:
        logging.info(message, process_index)
      if reraise:
        raise
      return None
    raise


def _run_event_loop(loop: asyncio.AbstractEventLoop) -> None:
  """Runs the event loop until stop() is called."""
  try:
    loop.run_forever()
  except BaseException as e:  # pylint: disable=broad-exception-caught
    logging.info('Background event loop ended: %r', e)
  finally:
    try:
      loop.close()
    except Exception:  # pylint: disable=broad-exception-caught
      pass


def _run_sync_via_new_loop(coro: Coroutine[Any, Any, _T]) -> _T:
  """Runs a coroutine in a fresh event loop without asyncio.run().

  Args:
    coro: The coroutine object to run.

  Returns:
    The result of the coroutine.

  asyncio.run() tears down the event loop via _cancel_all_tasks(), which
  iterates asyncio's global WeakSet of tasks. This WeakSet is not thread-safe:
  concurrent asyncio.run() calls from multiple threads can race on iteration
  vs. mutation, raising "RuntimeError: Set changed size during iteration".

  Using run_until_complete() + close() achieves the same functional result
  without the dangerous teardown.
  """
  loop = asyncio.new_event_loop()
  try:
    asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)
  finally:
    asyncio.set_event_loop(None)
    loop.close()


def run_sync(coro: Coroutine[Any, Any, _T]) -> _T:
  """Runs a coroutine and returns the result."""
  try:
    # no event loop: ~0.001s, otherwise: ~0.182s
    loop = asyncio.get_running_loop()
  except RuntimeError:
    loop = None

  async def _coro_with_registration():
    current_thread = threading.current_thread()
    # `loop` and `main_task` are plain attributes on a shared thread object,
    # not names Orbax owns. anyio's worker threads keep their own `loop` there
    # and read it back after the callable returns, so deleting ours would
    # destroy theirs: the worker then dies before resolving its future and the
    # awaiting coroutine hangs forever. Put back whatever was there before.
    previous = {
        name: getattr(current_thread, name, _UNSET)
        for name in ('loop', 'main_task')
    }
    current_thread.loop = asyncio.get_running_loop()  # pyrefly: ignore[missing-attribute]
    current_thread.main_task = asyncio.current_task()  # pyrefly: ignore[missing-attribute]
    try:
      return await coro
    finally:
      for name, value in previous.items():
        if value is _UNSET:
          try:
            delattr(current_thread, name)
          except AttributeError:
            pass
        else:
          setattr(current_thread, name, value)

  if loop is None:
    # No event loop is running. Use a fresh loop without asyncio.run() to
    # avoid thread-unsafe teardown in _cancel_all_tasks().
    return _run_sync_via_new_loop(_coro_with_registration())
  else:
    # An event loop is already running.
    if uvloop is None:
      if nest_asyncio is None:
        raise RuntimeError(
            'nest_asyncio is not installed. Please install it to use run_sync'
            ' with an existing event loop.'
        )
      nest_asyncio.apply()
      return _run_sync_via_new_loop(_coro_with_registration())
    else:
      event_loop = uvloop.new_event_loop()
      thread = threading.Thread(
          target=_run_event_loop, args=(event_loop,), daemon=True
      )
      thread.start()
      try:
        return asyncio.run_coroutine_threadsafe(
            _coro_with_registration(), event_loop
        ).result()
      finally:
        event_loop.call_soon_threadsafe(event_loop.stop)
        thread.join()


class AsyncRunner:
  """Executor that allows running coroutines in a separate thread.

  It creates and manages a new event loop in a dedicated thread, which can then
  be used to run coroutines from other threads using run_coroutine().

  NOTE: This class is currently not intended to be thread-safe. For example,
  calling shutdown() multiple times from multiple threads can result in an
  inconsistent behavior (the subsequent calls will not be guaranteed to wait for
  pending tasks to complete). If the need arises, we will add thread-safety
  in a future iteration.

  NOTE: This class can also be made a context manager, but we have not seen a
  use case for it yet.
  """

  def __init__(self):
    self._loop = asyncio.new_event_loop()
    self._loop_running = threading.Event()
    self._thread = threading.Thread(target=self._run_loop, daemon=True)
    self._thread.start()
    # Wait until the background thread confirms the event loop is running
    self._loop_running.wait()
    self._is_closed = False

  def _run_loop(self) -> None:
    """Runs the event loop in the background thread."""
    asyncio.set_event_loop(self._loop)
    # Signal that the loop has successfully started
    self._loop.call_soon_threadsafe(self._loop_running.set)
    try:
      self._loop.run_forever()
    except BaseException as e:  # pylint: disable=broad-exception-caught
      logging.info('AsyncRunner background loop ended: %r', e)
    finally:
      try:
        self._loop.close()
      except Exception:  # pylint: disable=broad-exception-caught
        pass

  def run_coroutine(self, coro: Coroutine[Any, Any, _T]) -> futures.Future[_T]:
    """Schedules a coroutine to run in the background thread's event loop.

    Args:
        coro: The coroutine object to run.

    Returns:
        A concurrent.futures.Future object representing the coroutine's result.

    Raises:
        RuntimeError: If the event loop is not running.
    """
    if self._is_closed:
      raise RuntimeError('AsyncRunner has been shut down.')
    return asyncio.run_coroutine_threadsafe(coro, self._loop)

  def shutdown(self, wait: bool = True, cancel: bool = False) -> None:
    """Stops the event loop, waiting for tasks to complete.

    See the note in the class docstring regarding thread-safety.

    Args:
      wait: If True, wait for all tasks to complete before shutting down.
        Otherwise, the shutdown will be non-blocking.
      cancel: If True, cancel all tasks before waiting for them to complete.
    """
    if self._is_closed:
      return

    self._is_closed = True

    async def _shutdown_tasks():
      current_task = asyncio.current_task(self._loop)
      tasks_to_wait_for = {
          t for t in asyncio.all_tasks(self._loop) if t is not current_task
      }

      if tasks_to_wait_for:
        if cancel:
          logging.info(
              'AsyncRunner: Cancelling %d tasks...',
              len(tasks_to_wait_for),
          )
          for t in tasks_to_wait_for:
            t.cancel()
        logging.info(
            'AsyncRunner: Waiting for %d tasks to complete...',
            len(tasks_to_wait_for),
        )
        # return_exceptions=True ensures gather waits for all tasks even if some
        # raise exceptions.
        await asyncio.gather(*tasks_to_wait_for, return_exceptions=True)
        logging.info('AsyncRunner: All tasks finished.')
      else:
        logging.info('AsyncRunner: No active tasks to wait for.')

    logging.info('AsyncRunner: Shutting down (wait=%s)...', wait)
    shutdown_future = asyncio.run_coroutine_threadsafe(
        _shutdown_tasks(), self._loop
    )

    if wait:
      shutdown_future.result()
      # Place the stop command gracefully at the end of the event queue.
      self._loop.call_soon_threadsafe(self._loop.stop)
      # Wait for the thread to exit.
      self._thread.join()
    else:
      # Only signal the event loop to stop, but do not wait for it to exit.
      self._loop.call_soon_threadsafe(self._loop.stop)
    logging.info('AsyncRunner: Stopped.')


@overload
def gather_batches(
    awaitables: Iterable[Awaitable[_T]],
    *,
    batch_size: int = 16,
    return_exceptions: Literal[False] = False,
) -> AsyncGenerator[list[_T], None]:
  ...


@overload
def gather_batches(
    awaitables: Iterable[Awaitable[_T]],
    *,
    batch_size: int = 16,
    return_exceptions: Literal[True],
) -> AsyncGenerator[list[_T | BaseException], None]:
  ...


@overload
def gather_batches(
    awaitables: Iterable[Awaitable[_T]],
    *,
    batch_size: int = 16,
    return_exceptions: bool,
) -> AsyncGenerator[list[_T | BaseException], None]:
  ...


async def gather_batches(
    awaitables: Iterable[Awaitable[_T]],
    *,
    batch_size: int = 16,
    return_exceptions: bool = False,
) -> AsyncGenerator[list[Any], None]:
  """Yields `asyncio.gather` results in lazy batches so callers can short-circuit.

  Example::

    checks = (async_path.exists(p / '.zarray') for p in subdirs)
    async for batch in asyncio_utils.gather_batches(checks, batch_size=32):
      if any(batch):
        return True
    return False

  Args:
    awaitables: An iterable of awaitables. Pass a generator expression rather
      than a materialized list when breaking early so remaining coroutines are
      never instantiated.
    batch_size: Maximum number of awaitables dispatched concurrently per batch.
    return_exceptions: If True, exceptions are returned in the batch result list
      instead of being raised.

  Yields:
    A list of results for each batch, in input order.

  Raises:
    ValueError: If `batch_size` is not positive.
  """
  if batch_size <= 0:
    raise ValueError(f'batch_size must be positive, got {batch_size}')

  it = iter(awaitables)
  try:
    while batch := list(itertools.islice(it, batch_size)):
      tasks: list[asyncio.Future[Any]] = []
      try:
        for aw in batch:
          tasks.append(asyncio.ensure_future(aw))
      except BaseException:
        for t in tasks:
          if not t.done():
            t.cancel()
        if tasks:
          await asyncio.gather(*tasks, return_exceptions=True)
        for aw in batch[len(tasks) :]:
          if inspect.iscoroutine(aw):
            aw.close()
        raise
      try:
        batch_results = await asyncio.gather(
            *tasks, return_exceptions=return_exceptions
        )
      except BaseException:
        for t in tasks:
          if not t.done():
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
      yield list(batch_results)
  finally:
    if isinstance(awaitables, Sequence):
      for aw in it:
        if inspect.iscoroutine(aw):
          aw.close()


@overload
async def gather_bounded(
    awaitables: Iterable[Awaitable[_T]],
    *,
    max_concurrency: int = 16,
    return_exceptions: Literal[False] = False,
) -> list[_T]:
  ...


@overload
async def gather_bounded(
    awaitables: Iterable[Awaitable[_T]],
    *,
    max_concurrency: int = 16,
    return_exceptions: Literal[True],
) -> list[_T | BaseException]:
  ...


@overload
async def gather_bounded(
    awaitables: Iterable[Awaitable[_T]],
    *,
    max_concurrency: int = 16,
    return_exceptions: bool,
) -> list[_T | BaseException]:
  ...


async def gather_bounded(
    awaitables: Iterable[Awaitable[_T]],
    *,
    max_concurrency: int = 16,
    return_exceptions: bool = False,
) -> list[Any]:
  """Runs `awaitables` with at most `max_concurrency` in flight, preserving order.

  Example::

    results = await asyncio_utils.gather_bounded(
        (handler.metadata(path / name) for name in names),
        max_concurrency=16,
    )

  Args:
    awaitables: An iterable of awaitables (prefer a generator expression so
      coroutines are created lazily as worker slots become available).
    max_concurrency: Maximum number of awaitables executing concurrently.
    return_exceptions: If True, `Exception` instances are returned in their
      corresponding result positions instead of aborting.

  Returns:
    Results aligned positionally with `awaitables`.

  Raises:
    ValueError: If `max_concurrency` is not positive.
  """
  if max_concurrency <= 0:
    raise ValueError(f'max_concurrency must be positive, got {max_concurrency}')
  if isinstance(awaitables, Sized):
    if not awaitables:
      return []
    num_workers = min(max_concurrency, len(awaitables))
  else:
    num_workers = max_concurrency

  it = enumerate(awaitables)
  results: dict[int, Any] = {}
  aborted = False

  async def _worker() -> None:
    nonlocal aborted
    while not aborted:
      try:
        idx, aw = next(it)
      except StopIteration:
        return
      try:
        results[idx] = await aw
      except Exception as e:  # pylint: disable=broad-exception-caught
        if not return_exceptions:
          aborted = True
          raise
        results[idx] = e

  workers = [asyncio.create_task(_worker()) for _ in range(num_workers)]
  try:
    await asyncio.gather(*workers)
  except BaseException:
    aborted = True
    for w in workers:
      if not w.done():
        w.cancel()
    await asyncio.gather(*workers, return_exceptions=True)
    raise
  finally:
    if isinstance(awaitables, Sequence):
      for _, aw in it:
        if inspect.iscoroutine(aw):
          aw.close()
  return [results[i] for i in range(len(results))]
