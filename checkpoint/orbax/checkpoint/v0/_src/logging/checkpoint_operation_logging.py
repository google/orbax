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

"""CheckpointOperation telemetry log recorder for Orbax."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import threading
import time
import types
from typing import Any, TypeVar

from absl import logging
from orbax.checkpoint.proto import checkpoint_operation_pb2
from orbax.checkpoint.v0._src.logging import monitoring
from orbax.checkpoint.v0._src.multihost import multihost
from orbax.checkpoint.v0._src.multihost import pathways

_MAX_SPANS = 1024  # Keeps serialized log record < 1 MiB.
_NS_PER_SEC = 1_000_000_000
_T = TypeVar("_T")
_LogProto = checkpoint_operation_pb2.CheckpointOperation
_SAVE_OPERATION_TYPES = frozenset({
    _LogProto.OperationType.OPERATION_TYPE_SAVE,
    _LogProto.OperationType.OPERATION_TYPE_PARTIAL_SAVE,
})
_LOAD_OPERATION_TYPES = frozenset({
    _LogProto.OperationType.OPERATION_TYPE_LOAD,
})
# Verified real-time duration metrics emitted immediately at phase end, where
# [now - duration, now] accurately reflects the span window. Excludes deferred,
# summed, inter-checkpoint, and duplicate alias metrics. Each metric maps to
# the OperationTypes it is allowed to attach to, preventing write spans from
# attaching to LOAD ops and read spans from attaching to SAVE/PARTIAL_SAVE ops.
# TODO(b/582858125): Add more spans (including cached metrics such as
# blocking_tree_map and blocking_d2h once instrumented with explicit start/end).
_ALLOWED_DURATION_SPANS = types.MappingProxyType({
    "/jax/orbax/write/blocking_prepare_destination_secs": _SAVE_OPERATION_TYPES,
    "/jax/orbax/write/blocking_directory_creation_secs": _SAVE_OPERATION_TYPES,
    "/jax/orbax/write/finalize_duration_secs": _SAVE_OPERATION_TYPES,
    "/jax/orbax/write/background_prepare_destination_secs": (
        _SAVE_OPERATION_TYPES
    ),
    "/jax/orbax/write/background_directory_creation_secs": (
        _SAVE_OPERATION_TYPES
    ),
    "/jax/orbax/write/background_ts_duration_secs": _SAVE_OPERATION_TYPES,
    "/jax/orbax/write/background_meta_write_secs": _SAVE_OPERATION_TYPES,
    "/jax/orbax/write/background_ocdbt_merge_secs": _SAVE_OPERATION_TYPES,
    "/jax/orbax/write/background_item_finalize_secs": _SAVE_OPERATION_TYPES,
    "/jax/orbax/write/background_finalize_secs": _SAVE_OPERATION_TYPES,
    "/jax/orbax/write/background_duration_secs": _SAVE_OPERATION_TYPES,
    "/jax/checkpoint/read/primary_replica_deserialization_duration_secs": (
        _LOAD_OPERATION_TYPES
    ),
    "/jax/checkpoint/read/broadcast_duration_secs": _LOAD_OPERATION_TYPES,
})
_PROTO_STORAGE_TYPES = types.MappingProxyType({
    "gcs": _LogProto.StorageType.STORAGE_TYPE_GCS,
    "other": _LogProto.StorageType.STORAGE_TYPE_OTHER,
})
_PROTO_STORAGE_LOCALITIES = types.MappingProxyType({
    "same_cluster": _LogProto.StorageLocality.STORAGE_LOCALITY_SAME_CLUSTER,
    "same_metro": _LogProto.StorageLocality.STORAGE_LOCALITY_SAME_METRO,
    "different_metro": (
        _LogProto.StorageLocality.STORAGE_LOCALITY_DIFFERENT_METRO
    ),
    "different_continent": (
        _LogProto.StorageLocality.STORAGE_LOCALITY_DIFFERENT_CONTINENT
    ),
})


def _safe_call(fn: Callable[[], _T], default: _T, description: str) -> _T:
  try:
    return fn()
  except Exception:  # pylint: disable=broad-exception-caught
    logging.warning("Failed to get %s.", description, exc_info=True)
    return default


def _detect_runtime() -> tuple[_LogProto.Runtime, bool]:
  if (
      multihost.is_pathways_backend()
      or multihost.is_pathways_colocated_runtime_active()
  ):
    return (
        _LogProto.Runtime.RUNTIME_PATHWAYS,
        multihost.is_pathways_controller(),
    )
  return _LogProto.Runtime.RUNTIME_MCJAX, False


def _get_runtime_metadata() -> _LogProto.RuntimeMetadata:
  """Returns RuntimeMetadata for the active JAX or Pathways runtime."""
  runtime, is_controller = _safe_call(
      _detect_runtime,
      (_LogProto.Runtime.RUNTIME_UNSPECIFIED, False),
      "active runtime",
  )
  process_index = _safe_call(multihost.process_index, 0, "process index")
  process_count = None
  if is_controller:
    # Pathways controller has jax.process_count() == 1; report worker count.
    process_count = _safe_call(
        lambda: pathways.worker_count(None), None, "Pathways worker count"
    )
  if process_count is None:
    process_count = _safe_call(multihost.process_count, 0, "process count")
  return _LogProto.RuntimeMetadata(
      runtime=runtime,
      process_index=process_index,
      process_count=process_count,
      is_controller=is_controller,
  )


def _populate_storage_metadata(
    proto: _LogProto, kwargs: Mapping[str, Any]
) -> None:
  """Populates storage_metadata fields from optional BEGIN kwargs."""
  if (directory := kwargs.get("directory")) is not None:
    proto.storage_metadata.directory = str(directory)
  if (storage_type := kwargs.get("storage_type")) is not None:
    proto.storage_metadata.type = _PROTO_STORAGE_TYPES.get(
        str(storage_type).lower(),
        _LogProto.StorageType.STORAGE_TYPE_UNSPECIFIED,
    )
  if (locality := kwargs.get("locality")) is not None:
    proto.storage_metadata.locality = _PROTO_STORAGE_LOCALITIES.get(
        str(locality).lower(),
        _LogProto.StorageLocality.STORAGE_LOCALITY_UNSPECIFIED,
    )


class OperationMetricRecorder(monitoring.MetricRecorder):
  """MetricRecorder that assembles CheckpointOperation protos."""

  def __init__(
      self,
      sink: Callable[[_LogProto], Any] | None = None,
      job_metadata: _LogProto.JobMetadata | None = None,
  ):
    """Initializes the instance.

    Args:
      sink: Callback invoked with each completed proto, or None to drop logs.
      job_metadata: JobMetadata attached to each operation, or None to omit.
    """
    self._lock = threading.Lock()
    self._sink = sink
    self._job_metadata = job_metadata
    self._operations: dict[str, _LogProto] = {}

  def record_event(self, metric_name: str, **kwargs: Any) -> None:
    """Records discrete events (currently no-op)."""
    # TODO(b/582858125): Select useful Orbax events to log on the operation.
    del metric_name, kwargs

  def record_scalar(
      self, metric_name: str, value: float | int, **kwargs: Any
  ) -> None:
    """Records scalar metrics (currently no-op)."""
    # TODO(b/582858125): Record useful scalars (e.g., raw_bytes,
    # logical_bytes) onto the active CheckpointOperation.
    del metric_name, value, kwargs

  def record_duration(
      self, metric_name: str, duration: float | int, **kwargs: Any
  ) -> None:
    """Records an allowlisted real-time duration metric as a span."""
    allowed_op_types = _ALLOWED_DURATION_SPANS.get(metric_name)
    if allowed_op_types is None:
      return
    try:
      duration_secs = float(duration)
      if duration_secs < 0:
        return
      now = time.time()
      span = monitoring.new_span(metric_name, now - duration_secs, now)
      self._record_span(
          span,
          operation_id=kwargs.get("operation_id"),
          allowed_op_types=allowed_op_types,
      )
    except Exception:  # pylint: disable=broad-exception-caught
      logging.warning("Failed to record span %r.", metric_name, exc_info=True)

  def record_span(
      self,
      span_proto: monitoring.Span,
      *,
      operation_id: str | None = None,
  ) -> None:
    """Adds an execution span to an open operation if eligible.

    Args:
      span_proto: Pre-populated `CheckpointOperation.Span` proto.
      operation_id: Optional operation identifier to attach the span to; when
        None, attaches to the sole open operation if exactly one is active.
    """
    try:
      self._record_span(span_proto, operation_id=operation_id)
    # Telemetry failures must never disrupt checkpoint operations.
    except Exception:  # pylint: disable=broad-exception-caught
      name = (
          span_proto.name
          if isinstance(span_proto, monitoring.Span)
          else span_proto
      )
      logging.warning("Failed to record span %r.", name, exc_info=True)

  def _record_span(
      self,
      span_proto: monitoring.Span,
      *,
      operation_id: str | None = None,
      allowed_op_types: frozenset[_LogProto.OperationType] | None = None,
  ) -> None:
    """Attaches a timed execution span onto an open operation proto."""
    if (
        not span_proto.name
        or span_proto.end_time.ToNanoseconds()
        < span_proto.start_time.ToNanoseconds()
    ):
      return
    with self._lock:
      # Fall back to the sole open op when operation_id is omitted; skip when
      # multiple ops overlap to avoid cross-operation span mis-attribution.
      # TODO(b/582858125): Pass explicit operation_id via an Orbax monitoring
      # wrapper to differentiate overlapping operations.
      op_id = operation_id or (
          next(iter(self._operations)) if len(self._operations) == 1 else ""
      )
      op_proto = self._operations.get(op_id)
      if (
          op_proto is None
          or (
              allowed_op_types is not None
              and op_proto.operation_type not in allowed_op_types
          )
          or len(op_proto.spans) >= _MAX_SPANS
      ):
        return
      op_proto.spans.add().CopyFrom(span_proto)

  def record_operation(
      self,
      event: monitoring.OperationEvent,
      operation_id: str,
      operation_type: monitoring.OperationType,
      timestamp: float,
      **kwargs: Any,
  ) -> None:
    """Records the start or end of a checkpoint save or load operation.

    On `OperationEvent.BEGIN`, creates an in-progress `CheckpointOperation`
    proto that subsequent `record_*` calls attach to. On `OperationEvent.END`,
    finalizes the proto and emits it to the configured sink via `_emit()`.

    Args:
      event: Lifecycle event (`OperationEvent.BEGIN` or `OperationEvent.END`).
      operation_id: Operation identifier shared across workers.
      operation_type: CheckpointOperation.OperationType enum value.
      timestamp: Event timestamp in epoch seconds.
      **kwargs: Optional 'step', 'directory', 'storage_type', and 'locality' for
        BEGIN; optional 'status' and 'error' for END.
    """
    try:
      self._record_operation(
          event, operation_id, operation_type, timestamp, **kwargs
      )
    except Exception:  # pylint: disable=broad-exception-caught
      logging.warning(
          "Failed to record operation %r (%s).",
          operation_id,
          event,
          exc_info=True,
      )

  def _record_operation(
      self,
      event: monitoring.OperationEvent,
      operation_id: str,
      operation_type: monitoring.OperationType,
      timestamp: float,
      **kwargs: Any,
  ) -> None:
    """Creates an operation proto on BEGIN or finalizes and emits on END."""
    if event == monitoring.OperationEvent.BEGIN:
      proto = _LogProto(
          operation_id=operation_id,
          step=kwargs.get("step"),
          operation_type=operation_type,
          runtime_metadata=_get_runtime_metadata(),
          status=_LogProto.Status.STATUS_IN_PROGRESS,
          job_metadata=self._job_metadata,
      )
      proto.start_time.FromNanoseconds(int(timestamp * _NS_PER_SEC))
      _populate_storage_metadata(proto, kwargs)
      with self._lock:
        if operation_id in self._operations:
          logging.warning(
              "Duplicate BEGIN for operation_id=%r; ignoring duplicate.",
              operation_id,
          )
          return
        self._operations[operation_id] = proto
    elif event == monitoring.OperationEvent.END:
      with self._lock:
        proto = self._operations.pop(operation_id, None)
      if proto is None:
        logging.warning(
            "Ignoring END for unknown or already-ended operation_id=%r.",
            operation_id,
        )
        return
      status, error = kwargs.get("status"), kwargs.get("error")
      monitoring.set_completion(proto, timestamp, status, error)
      self._emit(proto)
    else:
      logging.warning(
          "Ignoring unknown operation event %r for operation_id=%r.",
          event,
          operation_id,
      )

  def _emit(self, proto: _LogProto) -> None:
    """Invokes the configured sink callback with the completed proto."""
    if self._sink is not None:
      try:
        self._sink(proto)
      except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning("Operation log sink failed: %s", e)
