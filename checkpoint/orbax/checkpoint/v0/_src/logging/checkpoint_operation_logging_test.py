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

"""Tests for CheckpointOperation recording."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from jax import monitoring as jax_monitoring
from orbax.checkpoint.proto import checkpoint_operation_pb2
from orbax.checkpoint.v0._src.logging import checkpoint_operation_logging
from orbax.checkpoint.v0._src.logging import monitoring
from orbax.checkpoint.v0._src.multihost import multihost
from orbax.checkpoint.v0._src.multihost import pathways

_LogProto = checkpoint_operation_pb2.CheckpointOperation
_RT = _LogProto.Runtime
_STATUS = monitoring.OperationStatus
_STORAGE = _LogProto.StorageType
_LOCALITY = _LogProto.StorageLocality
_SAVE = monitoring.OperationType.OPERATION_TYPE_SAVE
_PARTIAL_SAVE = monitoring.OperationType.OPERATION_TYPE_PARTIAL_SAVE
_LOAD = monitoring.OperationType.OPERATION_TYPE_LOAD
_BEGIN = monitoring.OperationEvent.BEGIN
_END = monitoring.OperationEvent.END
_SPAN = "/jax/orbax/write/background_ts_duration_secs"  # Allowlisted write.
_READ_SPAN = "/jax/checkpoint/read/broadcast_duration_secs"  # Allowlisted read.


def _raise_deep_os_error(depth: int = 7) -> None:
  if depth <= 1:
    raise OSError("write err")
  _raise_deep_os_error(depth - 1)


class _FailingRecorder(checkpoint_operation_logging.OperationMetricRecorder):

  def record_operation(self, *unused_args: Any, **unused_kwargs: Any) -> None:
    raise RuntimeError("recorder boom")

  def record_span(self, *unused_args: Any, **unused_kwargs: Any) -> None:
    raise RuntimeError("span boom")


class OperationMetricRecorderTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.records: list[_LogProto] = []
    self.recorder = checkpoint_operation_logging.OperationMetricRecorder(
        sink=self.records.append
    )

  def _record(self, **begin_kwargs: Any) -> _LogProto:
    """Records one SAVE operation and returns the emitted proto."""
    self.recorder.record_operation(_BEGIN, "op", _SAVE, 10.0, **begin_kwargs)
    self.recorder.record_operation(_END, "op", _SAVE, 12.0)
    return self.records[-1]

  def test_lifecycle_and_filtering(self):
    recorder = checkpoint_operation_logging.OperationMetricRecorder(
        sink=self.records.append, job_metadata=_LogProto.JobMetadata()
    )
    self.enter_context(mock.patch.object(monitoring, "_recorders", []))
    monitoring.initialize(recorder)
    jax_monitoring.record_event_duration_secs(_READ_SPAN, 0.5)  # No open op.
    monitoring.record_operation(
        _BEGIN, "op-lc", _LOAD, 100.0, step=10, directory="/tmp/ckpt"
    )
    jax_monitoring.record_event("/jax/orbax/write/start")
    jax_monitoring.record_scalar("/jax/orbax/write/gbytes", 1.0)
    jax_monitoring.record_event_duration_secs(_READ_SPAN, 1.0)
    # Ignored: negative duration, and a duration that is not allowlisted.
    recorder.record_duration(_READ_SPAN, -1.0)
    recorder.record_duration("/jax/orbax/write/blocking_d2h_duration_secs", 1.0)
    monitoring.record_operation(_END, "op-lc", _LOAD, 105.0)

    self.assertLen(self.records, 1)
    record = self.records[0]
    self.assertEqual(
        (
            record.operation_id,
            record.operation_type,
            record.step,
            record.status,
        ),
        ("op-lc", _LOAD, 10, _STATUS.STATUS_SUCCESS),
    )
    self.assertEqual(
        (
            record.storage_metadata.directory,
            record.HasField("job_metadata"),
            record.start_time.ToNanoseconds(),
            record.end_time.ToNanoseconds(),
        ),
        ("/tmp/ckpt", True, 100_000_000_000, 105_000_000_000),
    )
    self.assertLen(record.spans, 1)
    span = record.spans[0]
    self.assertEqual(
        (span.name, span.thread_id, span.status),
        (_READ_SPAN, threading.get_native_id(), _STATUS.STATUS_SUCCESS),
    )
    self.assertEqual(
        span.end_time.ToNanoseconds() - span.start_time.ToNanoseconds(),
        1_000_000_000,
    )

  @parameterized.named_parameters(
      dict(testcase_name="mcjax", expected=(_RT.RUNTIME_MCJAX, False, 2, 4)),
      dict(
          testcase_name="pathways_colocated",
          is_pathways_colocated_runtime_active=True,
          expected=(_RT.RUNTIME_PATHWAYS, False, 2, 4),
      ),
      dict(
          testcase_name="pathways_colocated_controller",
          is_pathways_colocated_runtime_active=True,
          is_pathways_controller=True,
          expected=(_RT.RUNTIME_PATHWAYS, True, 2, 8),
      ),
      dict(
          testcase_name="pathways_proxy",
          is_pathways_backend=True,
          expected=(_RT.RUNTIME_PATHWAYS, False, 2, 4),
      ),
      dict(
          testcase_name="pathways_controller",
          is_pathways_backend=True,
          is_pathways_controller=True,
          expected=(_RT.RUNTIME_PATHWAYS, True, 2, 8),
      ),
      dict(
          testcase_name="worker_count_error",
          is_pathways_backend=True,
          is_pathways_controller=True,
          worker_count=OSError("x"),
          expected=(_RT.RUNTIME_PATHWAYS, True, 2, 4),
      ),
      dict(
          testcase_name="probe_errors",
          is_pathways_backend=OSError("x"),
          process_index=OSError("x"),
          process_count=OSError("x"),
          expected=(_RT.RUNTIME_UNSPECIFIED, False, 0, 0),
      ),
  )
  def test_runtime_detection(self, expected, **probes):
    defaults = dict(
        is_pathways_backend=False,
        is_pathways_controller=False,
        is_pathways_colocated_runtime_active=False,
        process_index=2,
        process_count=4,
        worker_count=8,
    )
    for name, value in (defaults | probes).items():
      self.enter_context(
          mock.patch.object(
              pathways if name == "worker_count" else multihost,
              name,
              autospec=True,
              side_effect=value if isinstance(value, Exception) else None,
              return_value=value,
          )
      )
    metadata = self._record().runtime_metadata
    self.assertEqual(
        (
            metadata.runtime,
            metadata.is_controller,
            metadata.process_index,
            metadata.process_count,
        ),
        expected,
    )

  def test_status_and_error_resolution(self):
    for op_id in ("ok", "raised", "msg"):
      self.recorder.record_operation(_BEGIN, op_id, _SAVE, 10.0)
    self.recorder.record_operation(_END, "ok", _SAVE, 12.0)
    try:
      _raise_deep_os_error()
    except OSError as e:
      self.recorder.record_operation(_END, "raised", _SAVE, 12.0, error=e)
    self.recorder.record_operation(
        _END, "msg", _SAVE, 12.0, status=_STATUS.STATUS_TIMED_OUT, error="io"
    )
    self.assertEqual(
        [
            (
                r.status,
                r.error_info.error_type,
                r.error_info.error_message,
                len(r.error_info.stack_frames),
            )
            for r in self.records
        ],
        [
            (_STATUS.STATUS_SUCCESS, "", "", 0),
            (_STATUS.STATUS_FAILURE, "OSError", "write err", 5),
            (_STATUS.STATUS_TIMED_OUT, "", "io", 0),
        ],
    )

  @parameterized.parameters(
      ("GCS", _STORAGE.STORAGE_TYPE_GCS),
      ("other", _STORAGE.STORAGE_TYPE_OTHER),
      ("unknown_fs", _STORAGE.STORAGE_TYPE_UNSPECIFIED),
  )
  def test_storage_type_mapping(self, storage_type, expected):
    record = self._record(storage_type=storage_type)
    self.assertEqual(record.storage_metadata.type, expected)

  @parameterized.parameters(
      ("same_cluster", _LOCALITY.STORAGE_LOCALITY_SAME_CLUSTER),
      ("same_metro", _LOCALITY.STORAGE_LOCALITY_SAME_METRO),
      ("different_metro", _LOCALITY.STORAGE_LOCALITY_DIFFERENT_METRO),
      ("different_continent", _LOCALITY.STORAGE_LOCALITY_DIFFERENT_CONTINENT),
      ("unknown", _LOCALITY.STORAGE_LOCALITY_UNSPECIFIED),
  )
  def test_storage_locality_mapping(self, locality, expected):
    record = self._record(locality=locality)
    self.assertEqual(record.storage_metadata.locality, expected)

  def test_routing_edge_cases_and_span_cap(self):
    self.recorder.record_operation(_BEGIN, "op-1", _SAVE, 100.0)
    self.recorder.record_operation(_BEGIN, "op-2", _SAVE, 101.0, step=1)
    with self.assertLogs(level="WARNING") as logs:
      self.recorder.record_operation(_BEGIN, "op-2", _SAVE, 101.5, step=2)
      self.recorder.record_operation(_END, "never-begun", _SAVE, 101.6)
      self.recorder.record_operation(cast(Any, "bogus"), "op-2", _SAVE, 101.6)
    log_text = "\n".join(logs.output)
    self.assertIn("Duplicate BEGIN", log_text)
    self.assertIn("unknown or already-ended", log_text)
    self.assertIn("unknown operation event", log_text)
    # With 2 open ops, un-keyed durations skip; explicit operation_id routes.
    self.recorder.record_duration(_SPAN, 0.1)
    self.recorder.record_duration(_SPAN, 0.2, operation_id="op-1")
    self.recorder.record_operation(_END, "op-1", _SAVE, 102.0)
    # Now only op-2 is open; un-keyed spans attach up to _MAX_SPANS (1024).
    for _ in range(1030):
      self.recorder.record_duration(_SPAN, 0.1)
    self.recorder.record_operation(_END, "op-2", _SAVE, 103.0)
    self.assertEqual([len(r.spans) for r in self.records], [1, 1024])
    self.assertEqual(self.records[1].step, 1)  # Duplicate BEGIN was ignored.

  @parameterized.named_parameters(
      dict(testcase_name="write_on_load", op_type=_LOAD, metric_name=_SPAN),
      dict(testcase_name="read_on_save", op_type=_SAVE, metric_name=_READ_SPAN),
      dict(
          testcase_name="read_on_partial_save",
          op_type=_PARTIAL_SAVE,
          metric_name=_READ_SPAN,
      ),
  )
  def test_duration_span_ignored_for_mismatched_operation_type(
      self, op_type, metric_name
  ):
    self.recorder.record_operation(_BEGIN, "op-mismatch", op_type, 10.0)
    # Ignored both via sole-open-op fallback and explicit operation_id.
    self.recorder.record_duration(metric_name, 0.5)
    self.recorder.record_duration(metric_name, 0.5, operation_id="op-mismatch")
    self.recorder.record_operation(_END, "op-mismatch", op_type, 12.0)

    self.assertLen(self.records, 1)
    self.assertEmpty(self.records[0].spans)

  @parameterized.named_parameters(
      dict(testcase_name="write_on_save", op_type=_SAVE, metric_name=_SPAN),
      dict(
          testcase_name="write_on_partial_save",
          op_type=_PARTIAL_SAVE,
          metric_name=_SPAN,
      ),
      dict(testcase_name="read_on_load", op_type=_LOAD, metric_name=_READ_SPAN),
  )
  def test_duration_span_attaches_to_matching_operation_type(
      self, op_type, metric_name
  ):
    self.recorder.record_operation(_BEGIN, "op-match", op_type, 10.0)
    self.recorder.record_duration(metric_name, 0.5)
    self.recorder.record_duration(metric_name, 0.25, operation_id="op-match")
    self.recorder.record_operation(_END, "op-match", op_type, 12.0)

    self.assertLen(self.records, 1)
    self.assertEqual([s.name for s in self.records[0].spans], [metric_name] * 2)

  def test_missing_or_failing_sink_is_tolerated(self):
    def _bad_sink(unused_proto: _LogProto) -> None:
      raise RuntimeError("sink boom")

    with self.assertLogs(level="WARNING") as logs:
      for sink in (None, _bad_sink):
        recorder = checkpoint_operation_logging.OperationMetricRecorder(
            sink=sink
        )
        recorder.record_operation(_BEGIN, "op", _SAVE, 1.0)
        recorder.record_operation(_END, "op", _SAVE, 2.0)
    self.assertIn("Operation log sink failed", "\n".join(logs.output))

  def test_internal_exception_isolation(self):
    with self.assertLogs(level="WARNING") as logs:
      self.recorder.record_operation(_BEGIN, "op-x", _SAVE, 1.0, step="bad")
      self.recorder.record_span(cast(Any, "bad"))
      self.recorder.record_duration(_SPAN, cast(Any, "bad"))
    log_text = "\n".join(logs.output)
    self.assertIn("Failed to record operation 'op-x'", log_text)
    self.assertIn("Failed to record span 'bad'", log_text)
    self.assertIn(f"Failed to record span {_SPAN!r}", log_text)

  def test_span_api(self):
    self.enter_context(mock.patch.object(monitoring, "_recorders", []))
    monitoring.initialize(self.recorder)
    monitoring.record_operation(_BEGIN, "op", _SAVE)
    monitoring.record_operation(_BEGIN, "op-other", _SAVE)

    monitoring.record_span("", 100.0, 102.0, operation_id="op")
    monitoring.record_span("inverted", 100.0, 99.0, operation_id="op")
    with monitoring.span("outer", operation_id="op") as outer:
      with monitoring.span("inner", shard=3, omitted=None):
        pass
      with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        worker_tid = pool.submit(
            self._run_worker_span, outer.span_id, "op"
        ).result()
      monitoring.record_span("explicit", 100.1, 101.1, tag="fast")
    with self.recorder.span("recorder_ctx", operation_id="op"):
      pass

    monitoring.record_operation(_END, "op", _SAVE)
    monitoring.record_operation(_END, "op-other", _SAVE)
    self.assertEmpty(self.records[1].spans)  # Routed to "op", not "op-other".

    by_name = {s.name: s for s in self.records[0].spans}
    self.assertCountEqual(
        by_name, ("inner", "worker", "explicit", "outer", "recorder_ctx")
    )
    self.assertGreater(outer.span_id, 0)
    self.assertLen({s.span_id for s in by_name.values()}, 5)
    cur = threading.current_thread()
    self.assertEqual(
        (outer.parent_span_id, outer.thread_name, outer.thread_id),
        (0, cur.name, cur.native_id),
    )
    self.assertEqual(
        (by_name["inner"].parent_span_id, dict(by_name["inner"].attributes)),
        (outer.span_id, {"shard": "3"}),
    )
    self.assertEqual(
        (by_name["worker"].parent_span_id, by_name["worker"].thread_id),
        (outer.span_id, worker_tid),
    )
    explicit = by_name["explicit"]
    self.assertEqual(
        (
            explicit.parent_span_id,
            explicit.start_time.ToNanoseconds(),
            explicit.end_time.ToNanoseconds(),
            dict(explicit.attributes),
        ),
        (outer.span_id, 100_100_000_000, 101_100_000_000, {"tag": "fast"}),
    )

  def _run_worker_span(self, parent_span_id: int, operation_id: str) -> int:
    with monitoring.span(
        "worker", operation_id=operation_id, parent_span_id=parent_span_id
    ):
      return threading.current_thread().native_id or 0

  def test_span_decorators_and_error_origin(self):
    self.enter_context(mock.patch.object(monitoring, "_recorders", []))
    monitoring.initialize(self.recorder)

    @monitoring.span("sync_fn")
    def _sync_work() -> str:
      return "ok"

    @monitoring.span("async_fn")
    async def _async_work() -> str:
      async def _child() -> None:
        await asyncio.sleep(0)
        with monitoring.span("task_child"):
          pass

      await asyncio.create_task(_child())
      return "async_ok"

    monitoring.record_operation(_BEGIN, "op", _SAVE)
    self.assertEqual((_sync_work(), _sync_work()), ("ok", "ok"))
    self.assertEqual(asyncio.run(_async_work()), "async_ok")
    with self.assertRaisesRegex(TimeoutError, "slow"):
      with monitoring.span("outer_err"):
        with monitoring.span("inner_err"):
          raise TimeoutError("slow")
    with self.assertRaisesRegex(RuntimeError, "wrapped"):
      with monitoring.span("outer_new"):
        try:
          with monitoring.span("inner_caught"):
            raise ValueError("orig")
        except ValueError as err:
          raise RuntimeError("wrapped") from err
    monitoring.record_operation(_END, "op", _SAVE)

    spans = self.records[0].spans
    self.assertEqual(
        [
            (s.name, s.status, s.error_info.error_type, s.is_error_origin)
            for s in spans
        ],
        [
            ("sync_fn", _STATUS.STATUS_SUCCESS, "", False),
            ("sync_fn", _STATUS.STATUS_SUCCESS, "", False),
            ("task_child", _STATUS.STATUS_SUCCESS, "", False),
            ("async_fn", _STATUS.STATUS_SUCCESS, "", False),
            ("inner_err", _STATUS.STATUS_TIMED_OUT, "TimeoutError", True),
            ("outer_err", _STATUS.STATUS_TIMED_OUT, "TimeoutError", False),
            ("inner_caught", _STATUS.STATUS_FAILURE, "ValueError", True),
            ("outer_new", _STATUS.STATUS_FAILURE, "RuntimeError", True),
        ],
    )
    self.assertNotEqual(spans[0].span_id, spans[1].span_id)
    self.assertEqual(spans[2].parent_span_id, spans[3].span_id)

  def test_default_record_span_forwards_only_clean_spans(self):
    recorder = mock.create_autospec(monitoring.MetricRecorder, instance=True)
    record_span = monitoring.MetricRecorder.record_span
    record_span(
        recorder,
        monitoring.new_span("clean", 10.0, 12.5, attributes={"tag": "x"}),
        operation_id="op-1",
    )
    record_span(recorder, monitoring.new_span("", 10.0, 12.0))
    record_span(recorder, monitoring.new_span("inverted", 12.0, 10.0))
    record_span(
        recorder, monitoring.new_span("err", 10.0, 11.0, error=RuntimeError())
    )
    record_span(
        recorder,
        monitoring.new_span(
            "cancel", 10.0, 11.0, status=_STATUS.STATUS_CANCELLED
        ),
    )
    recorder.record_duration.assert_called_once_with("clean", 2.5)

  def test_dispatch_isolates_failing_recorder(self):
    self.enter_context(mock.patch.object(monitoring, "_recorders", []))
    monitoring.initialize(_FailingRecorder())
    monitoring.initialize(self.recorder)
    with self.assertLogs(level="WARNING") as logs:
      monitoring.record_operation(_BEGIN, "op-ok", _SAVE)
      # Caller-supplied `status`/`error` go to attributes, not span outcome.
      with monitoring.span("dispatched", status="ignored", error="ignored"):
        pass
      with _FailingRecorder().span("direct"):
        pass
      monitoring.record_operation(_END, "op-ok", _SAVE)
    log_text = "\n".join(logs.output)
    self.assertIn("_FailingRecorder failed to record operation op-ok", log_text)
    self.assertIn("_FailingRecorder failed to record span dispatched", log_text)
    self.assertIn("Failed to record span direct", log_text)
    self.assertLen(self.records, 1)
    record = self.records[0]
    self.assertEqual(
        (record.operation_id, record.status, record.HasField("job_metadata")),
        ("op-ok", _STATUS.STATUS_SUCCESS, False),
    )
    self.assertGreater(record.start_time.ToNanoseconds(), 0)  # Defaults to now.
    self.assertEqual(
        [(s.name, s.status, dict(s.attributes)) for s in record.spans],
        [(
            "dispatched",
            _STATUS.STATUS_SUCCESS,
            {"status": "ignored", "error": "ignored"},
        )],
    )

  @parameterized.parameters(
      (asyncio.CancelledError(), _STATUS.STATUS_CANCELLED),
      (concurrent.futures.CancelledError(), _STATUS.STATUS_CANCELLED),
      (TimeoutError("slow"), _STATUS.STATUS_TIMED_OUT),
      (ValueError("bad"), _STATUS.STATUS_FAILURE),
      ("something failed", _STATUS.STATUS_FAILURE),
      (None, _STATUS.STATUS_FAILURE),
  )
  def test_status_from_error(self, error, expected):
    self.assertEqual(monitoring.status_from_error(error), expected)


if __name__ == "__main__":
  absltest.main()
