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

"""Orbax metrics telemetry base."""

from __future__ import annotations

import abc
import asyncio
import collections
from collections.abc import Callable, Mapping
import concurrent.futures
import contextvars
import enum
import functools
import inspect
import itertools
import logging
import os
import threading
import time
import traceback
import types
from typing import Any, TypeVar, cast

from orbax.checkpoint.proto import checkpoint_operation_pb2

OperationType = checkpoint_operation_pb2.CheckpointOperation.OperationType
OperationStatus = checkpoint_operation_pb2.CheckpointOperation.Status
Span = checkpoint_operation_pb2.CheckpointOperation.Span

_MAX_BACKTRACE_FRAMES = 5
_MAX_TRACKED_ERRORS = 16
_NS_PER_SEC = 1_000_000_000
_F = TypeVar('_F', bound=Callable[..., Any])


class OperationEvent(enum.Enum):
  """Lifecycle event for a checkpoint operation."""

  BEGIN = 'begin'
  END = 'end'


class _ActiveSpan:
  """Active span state propagated across nested calls via ContextVar."""

  __slots__ = ('span_id', 'operation_id', 'seen_errors')

  def __init__(self, span_id: int, operation_id: str | None):
    self.span_id = span_id
    self.operation_id = operation_id
    self.seen_errors: collections.deque[BaseException] | None = None


_ACTIVE_SPAN: contextvars.ContextVar[_ActiveSpan | None] = (
    contextvars.ContextVar('_orbax_active_span', default=None)
)
_span_id_counter = itertools.count(1)
_span_id_lock = threading.Lock()
_error_lock = threading.Lock()


def _next_span_id() -> int:
  with _span_id_lock:
    return next(_span_id_counter)


def status_from_error(error: BaseException | str | None) -> OperationStatus:
  """Returns the failure status corresponding to an error.

  Args:
    error: Exception, error string, or None.

  Returns:
    STATUS_CANCELLED for CancelledError, STATUS_TIMED_OUT for TimeoutError,
    otherwise STATUS_FAILURE.
  """
  if isinstance(
      error, (asyncio.CancelledError, concurrent.futures.CancelledError)
  ):
    return OperationStatus.STATUS_CANCELLED
  if isinstance(error, TimeoutError):
    return OperationStatus.STATUS_TIMED_OUT
  return OperationStatus.STATUS_FAILURE


def set_completion(
    target: checkpoint_operation_pb2.CheckpointOperation | Span,
    end_time: float,
    status: OperationStatus | None = None,
    error: BaseException | str | None = None,
) -> None:
  """Populates end_time, status, and error_info on an operation or span.

  Args:
    target: CheckpointOperation or Span proto to update.
    end_time: Completion timestamp in epoch seconds.
    status: OperationStatus enum value, or None to infer from `error` (or
      STATUS_SUCCESS when `error` is None or empty).
    error: Exception or error message string, or None when no error occurred.
  """
  target.end_time.FromNanoseconds(int(end_time * _NS_PER_SEC))
  if status is None:
    target.status = (
        status_from_error(error) if error else OperationStatus.STATUS_SUCCESS
    )
  else:
    target.status = status
  if not error:
    return
  target.error_info.error_message = str(error)
  if isinstance(error, BaseException):
    target.error_info.error_type = type(error).__name__
    frames = traceback.extract_tb(error.__traceback__)[-_MAX_BACKTRACE_FRAMES:]
    for frame in frames:
      target.error_info.stack_frames.add(
          file_name=frame.filename,
          line_number=frame.lineno or 0,
          function_name=frame.name,
      )


def _init_span(
    name: str,
    start_time: float,
    *,
    span_id: int | None = None,
    parent_span_id: int | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> Span:
  """Creates a Span proto with start time, thread, ID, and attribute fields."""
  thread = threading.current_thread()
  if parent_span_id is None:
    active = _ACTIVE_SPAN.get()
    parent_span_id = active.span_id if active is not None else 0
  span_proto = Span(
      name=name,
      thread_name=thread.name,
      thread_id=thread.native_id or 0,
      span_id=_next_span_id() if span_id is None else span_id,
      parent_span_id=parent_span_id,
  )
  span_proto.start_time.FromNanoseconds(int(start_time * _NS_PER_SEC))
  if attributes:
    for key, value in attributes.items():
      if value is not None:
        span_proto.attributes[str(key)] = str(value)
  return span_proto


def new_span(
    name: str,
    start_time: float,
    end_time: float,
    *,
    span_id: int | None = None,
    parent_span_id: int | None = None,
    status: OperationStatus | None = None,
    error: BaseException | str | None = None,
    is_error_origin: bool = False,
    attributes: Mapping[str, Any] | None = None,
) -> Span:
  """Builds a CheckpointOperation.Span with standard metadata populated.

  Args:
    name: Name of the execution span.
    start_time: Start timestamp in epoch seconds.
    end_time: End timestamp in epoch seconds.
    span_id: Optional span ID; auto-generated from a process-wide counter when
      None.
    parent_span_id: Optional parent span ID; defaults to the enclosing span's ID
      (or 0 if none) when None.
    status: Optional OperationStatus enum value; defaults to
      `status_from_error(error)` on error else STATUS_SUCCESS.
    error: Optional exception or error message string.
    is_error_origin: Whether this span is the innermost origin of `error`.
    attributes: Optional mapping of string-convertible attributes (`None` values
      are omitted).

  Returns:
    A populated `CheckpointOperation.Span` proto.
  """
  span_proto = _init_span(
      name,
      start_time,
      span_id=span_id,
      parent_span_id=parent_span_id,
      attributes=attributes,
  )
  set_completion(span_proto, end_time, status, error)
  if is_error_origin:
    span_proto.is_error_origin = True
  return span_proto


def _claim_error_origin(
    exc: BaseException | None,
    active: _ActiveSpan | None,
    parent: _ActiveSpan | None,
) -> bool:
  """Returns True if `exc` originated in `active` rather than a child span."""
  if active is None:
    return exc is not None
  if exc is None:
    active.seen_errors = None
    return False
  with _error_lock:
    seen = active.seen_errors
    is_origin = seen is None or all(e is not exc for e in seen)
    if parent is not None:
      if parent.seen_errors is None:
        parent.seen_errors = collections.deque(maxlen=_MAX_TRACKED_ERRORS)
      parent.seen_errors.append(exc)
    active.seen_errors = None
  return is_origin


class SpanContext:
  """Context manager and sync/async decorator recording an execution span."""

  def __init__(
      self,
      record_fn: Callable[..., None],
      name: str,
      *,
      operation_id: str | None = None,
      parent_span_id: int | None = None,
      attributes: Mapping[str, Any] | None = None,
  ):
    """Initializes the span context.

    Args:
      record_fn: Callback invoked as `record_fn(span, operation_id=...)` on
        exit.
      name: Name of the execution span.
      operation_id: Optional operation identifier; defaults to the enclosing
        span's operation_id when None.
      parent_span_id: Optional parent span ID; defaults to the enclosing span's
        ID (or 0 if none) when None.
      attributes: Optional string-convertible span attributes (`None` values are
        omitted).
    """
    self._record_fn = record_fn
    self._name = name
    self._operation_id = operation_id
    self._parent_span_id = parent_span_id
    self._attributes = dict(attributes) if attributes else None
    self._state: (
        tuple[
            Span,
            _ActiveSpan,
            _ActiveSpan | None,
            contextvars.Token[_ActiveSpan | None],
        ]
        | None
    ) = None

  def _clone(self) -> SpanContext:
    return SpanContext(
        self._record_fn,
        self._name,
        operation_id=self._operation_id,
        parent_span_id=self._parent_span_id,
        attributes=self._attributes,
    )

  def __enter__(self) -> Span:
    parent = _ACTIVE_SPAN.get()
    effective_op_id = self._operation_id or (
        parent.operation_id if parent is not None else None
    )
    span_proto = _init_span(
        self._name,
        time.time(),
        parent_span_id=self._parent_span_id,
        attributes=self._attributes,
    )
    active = _ActiveSpan(span_proto.span_id, effective_op_id)
    self._state = (span_proto, active, parent, _ACTIVE_SPAN.set(active))
    return span_proto

  def __exit__(
      self,
      exc_type: type[BaseException] | None,
      exc_val: BaseException | None,
      exc_tb: types.TracebackType | None,
  ) -> None:
    del exc_type, exc_tb
    state, self._state = self._state, None
    if state is None:
      return
    span_proto, active, parent, token = state
    try:
      _ACTIVE_SPAN.reset(token)
    except ValueError:
      logging.warning('Failed to reset span context for %s.', self._name)
    try:
      set_completion(span_proto, time.time(), error=exc_val)
      if _claim_error_origin(exc_val, active, parent):
        span_proto.is_error_origin = True
      self._record_fn(span_proto, operation_id=active.operation_id)
    # Telemetry failures must never disrupt the instrumented operation.
    except Exception:  # pylint: disable=broad-exception-caught
      logging.warning('Failed to record span %s.', self._name, exc_info=True)

  def __call__(self, fn: _F) -> _F:
    if inspect.iscoroutinefunction(fn):

      @functools.wraps(fn)
      async def _async_wrapper(*args: Any, **kwargs: Any) -> Any:
        with self._clone():
          return await fn(*args, **kwargs)

      return cast(_F, _async_wrapper)

    @functools.wraps(fn)
    def _sync_wrapper(*args: Any, **kwargs: Any) -> Any:
      with self._clone():
        return fn(*args, **kwargs)

    return cast(_F, _sync_wrapper)


_DEFAULT_PROMETHEUS_PORT = 9431


class MetricRecorder(abc.ABC):
  """Abstract base class for Orbax metric recorders."""

  @abc.abstractmethod
  def record_event(self, metric_name: str, **kwargs: Any) -> None:
    """Records a named event with optional metadata."""
    pass

  @abc.abstractmethod
  def record_scalar(
      self, metric_name: str, value: float | int, **kwargs: Any
  ) -> None:
    """Records a scalar summary value with optional metadata."""
    pass

  @abc.abstractmethod
  def record_duration(
      self, metric_name: str, duration: float | int, **kwargs: Any
  ) -> None:
    """Records an event duration in seconds with optional metadata."""
    pass

  def record_span(
      self,
      span_proto: Span,
      *,
      operation_id: str | None = None,
  ) -> None:
    """Records a timed execution span.

    By default, forwards clean non-negative spans to `record_duration` without
    span-specific metadata so label cardinality stays bounded.

    Args:
      span_proto: Pre-populated `CheckpointOperation.Span` proto.
      operation_id: Optional operation identifier associated with the span.
    """
    del operation_id
    if not span_proto.name or span_proto.HasField('error_info'):
      return
    if span_proto.status not in (
        OperationStatus.STATUS_UNSPECIFIED,
        OperationStatus.STATUS_SUCCESS,
    ):
      return
    duration_ns = (
        span_proto.end_time.ToNanoseconds()
        - span_proto.start_time.ToNanoseconds()
    )
    if duration_ns >= 0:
      self.record_duration(span_proto.name, duration_ns / _NS_PER_SEC)

  def span(
      self,
      name: str,
      *,
      operation_id: str | None = None,
      parent_span_id: int | None = None,
      **attributes: Any,
  ) -> SpanContext:
    """Returns a context manager and decorator that records a span.

    Args:
      name: Name of the execution span.
      operation_id: Optional operation identifier; defaults to the enclosing
        span's operation_id when None.
      parent_span_id: Optional parent span ID; defaults to the enclosing span's
        ID (or 0 if none) when None.
      **attributes: Optional string-convertible span attributes (`None` values
        are omitted).

    Returns:
      A SpanContext yielding the active Span proto in `with` blocks and wrapping
      both sync and async callables when used as a decorator.
    """
    return SpanContext(
        self.record_span,
        name,
        operation_id=operation_id,
        parent_span_id=parent_span_id,
        attributes=attributes or None,
    )

  def record_operation(
      self,
      event: OperationEvent,
      operation_id: str,
      operation_type: OperationType,
      timestamp: float,
      **kwargs: Any,
  ) -> None:
    """Records an operation lifecycle event (BEGIN or END).

    Args:
      event: Lifecycle event (`OperationEvent.BEGIN` or `OperationEvent.END`).
      operation_id: Unique identifier for the operation.
      operation_type: Checkpoint OperationType enum value.
      timestamp: Event timestamp in epoch seconds.
      **kwargs: Additional operation metadata.
    """
    del event, operation_id, operation_type, timestamp, kwargs


_recorders: list[MetricRecorder] = []  # Protected by _init_lock
_initialized = False  # Protected by _init_lock
_init_lock = threading.Lock()


def initialize(recorder: MetricRecorder) -> None:
  """Registers a recorder and binds its methods to JAX monitoring listeners."""
  global _initialized

  with _init_lock:
    _recorders.append(recorder)

    if _initialized:
      return

    from jax import monitoring as jax_monitoring  # pylint: disable=g-import-not-at-top

    def _proxy_record_event(metric_name: str, **kwargs: Any) -> None:
      with _init_lock:
        recorders_snapshot = _recorders[:]
      for r in recorders_snapshot:
        r.record_event(metric_name, **kwargs)

    def _proxy_record_scalar(
        metric_name: str, value: float | int, **kwargs: Any
    ) -> None:
      with _init_lock:
        recorders_snapshot = _recorders[:]
      for r in recorders_snapshot:
        r.record_scalar(metric_name, value, **kwargs)

    def _proxy_record_duration(
        metric_name: str, duration: float | int, **kwargs: Any
    ) -> None:
      with _init_lock:
        recorders_snapshot = _recorders[:]
      for r in recorders_snapshot:
        r.record_duration(metric_name, duration, **kwargs)

    jax_monitoring.register_event_listener(_proxy_record_event)  # pyrefly: ignore[bad-argument-type]
    jax_monitoring.register_scalar_listener(_proxy_record_scalar)  # pyrefly: ignore[bad-argument-type]
    jax_monitoring.register_event_duration_secs_listener(_proxy_record_duration)  # pyrefly: ignore[bad-argument-type]

    _initialized = True
    logging.info('Installed JAX monitoring proxy listeners for Orbax.')


def record_operation(
    event: OperationEvent,
    operation_id: str,
    operation_type: OperationType,
    timestamp: float | None = None,
    **kwargs: Any,
) -> None:
  """Forwards an operation BEGIN or END event to registered recorders.

  Args:
    event: Lifecycle event (`OperationEvent.BEGIN` or `OperationEvent.END`).
    operation_id: Unique identifier for the operation.
    operation_type: Checkpoint OperationType enum value.
    timestamp: Event timestamp in seconds, or None for current time.
    **kwargs: Additional metadata forwarded to registered recorders.
  """
  # Kept out of jax.monitoring fields to keep metric cardinality bounded.
  event_timestamp = time.time() if timestamp is None else timestamp
  with _init_lock:
    recorders_snapshot = _recorders[:]
  for recorder in recorders_snapshot:
    try:
      recorder.record_operation(
          event, operation_id, operation_type, event_timestamp, **kwargs
      )
    except Exception:  # pylint: disable=broad-exception-caught
      logging.warning(
          'Recorder %s failed to record operation %s (%s).',
          type(recorder).__name__,
          operation_id,
          event,
          exc_info=True,
      )


def _dispatch_span(
    span_proto: Span, *, operation_id: str | None = None
) -> None:
  """Dispatches a pre-built Span proto to all registered recorders."""
  with _init_lock:
    recorders_snapshot = _recorders[:]
  for recorder in recorders_snapshot:
    try:
      recorder.record_span(span_proto, operation_id=operation_id)
    # Isolate failing recorders so other recorders and callers proceed.
    except Exception:  # pylint: disable=broad-exception-caught
      logging.warning(
          'Recorder %s failed to record span %s.',
          type(recorder).__name__,
          span_proto.name,
          exc_info=True,
      )


def record_span(
    name: str,
    start_time: float,
    end_time: float,
    *,
    operation_id: str | None = None,
    parent_span_id: int | None = None,
    status: OperationStatus | None = None,
    error: BaseException | str | None = None,
    **attributes: Any,
) -> None:
  """Records an execution span across registered recorders.

  Args:
    name: Name of the execution span.
    start_time: Start timestamp in epoch seconds.
    end_time: End timestamp in epoch seconds.
    operation_id: Optional operation identifier; defaults to the enclosing
      span's operation_id when None.
    parent_span_id: Optional parent span ID; defaults to the enclosing span's ID
      (or 0 if none) when None.
    status: Optional OperationStatus enum value; defaults to
      `status_from_error(error)` on error else STATUS_SUCCESS.
    error: Optional exception or error message string.
    **attributes: Optional string-convertible span attributes (`None` values are
      omitted).
  """
  if not name or end_time < start_time:
    return
  with _init_lock:
    if not _recorders:
      return
  active = _ACTIVE_SPAN.get()
  effective_op_id = operation_id or (
      active.operation_id if active is not None else None
  )
  span_proto = new_span(
      name,
      start_time,
      end_time,
      parent_span_id=parent_span_id,
      status=status,
      error=error,
      attributes=attributes or None,
  )
  _dispatch_span(span_proto, operation_id=effective_op_id)


def span(
    name: str,
    *,
    operation_id: str | None = None,
    parent_span_id: int | None = None,
    **attributes: Any,
) -> SpanContext:
  """Returns a context manager and decorator that records a span.

  Args:
    name: Name of the execution span.
    operation_id: Optional operation identifier; defaults to the enclosing
      span's operation_id when None.
    parent_span_id: Optional parent span ID; defaults to the enclosing span's ID
      (or 0 if none) when None.
    **attributes: Optional string-convertible span attributes (`None` values are
      omitted).

  Returns:
    A SpanContext yielding the active Span proto in `with` blocks and wrapping
    both sync and async callables when used as a decorator.
  """
  return SpanContext(
      _dispatch_span,
      name,
      operation_id=operation_id,
      parent_span_id=parent_span_id,
      attributes=attributes or None,
  )


def initialize_from_env() -> None:
  """Initializes monitoring based on environment variables."""

  enable_telemetry = os.environ.get(
      'ENABLE_ORBAX_PROMETHEUS_TELEMETRY', 'false'
  )
  if enable_telemetry.lower() == 'true':
    try:
      from orbax.checkpoint.v0._src.logging import prometheus_monitoring  # pylint: disable=g-import-not-at-top
      import multiprocessing  # pylint: disable=g-import-not-at-top

      env_port = os.environ.get('ORBAX_PROMETHEUS_PORT')
      default_port = _DEFAULT_PROMETHEUS_PORT
      if env_port:
        try:
          default_port = int(env_port)
        except ValueError:
          logging.warning(
              'Invalid ORBAX_PROMETHEUS_PORT "%s". Falling back to default %d.',
              env_port,
              _DEFAULT_PROMETHEUS_PORT,
          )
      port = (
          default_port
          if multiprocessing.current_process().name == 'MainProcess'
          else 0
      )
      initialize(prometheus_monitoring.PrometheusMonitoring(port=port))
    except ImportError as e:
      logging.warning('Failed to import PrometheusMonitoring: %s', e)
