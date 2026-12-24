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

"""Tests for OSS ResultSink, live progress sidecars, and barrier-safe preemption."""

import dataclasses
import os
import random
from typing import Any
from unittest import mock

from absl.testing import absltest
from etils import epath
from orbax.checkpoint._src.testing.benchmarks.core import configs
from orbax.checkpoint._src.testing.benchmarks.core import core
from orbax.checkpoint._src.testing.benchmarks.core import live_control
from orbax.checkpoint._src.testing.benchmarks.core import metric as metric_lib
from orbax.checkpoint._src.testing.benchmarks.core import multihost
from orbax.checkpoint._src.testing.benchmarks.core import results as results_lib


@dataclasses.dataclass(frozen=True)
class _DummyOptions(core.BenchmarkOptions):
  variant: str | list[str] = "a"


class _RecordingSink(live_control.ResultSink):

  def __init__(self):
    self.events: list[tuple[str, Any]] = []

  def on_start(self, status: live_control.LiveStatus) -> None:
    self.events.append(("start", status))

  def on_record(self, record: results_lib.RunRecord) -> None:
    self.events.append(("record", record))

  def on_progress(self, status: live_control.LiveStatus) -> None:
    self.events.append(("progress", status))

  def on_finish(self, status: live_control.LiveStatus) -> None:
    self.events.append(("finish", status))


class _FailingSink(live_control.ResultSink):

  def on_start(self, status: live_control.LiveStatus) -> None:
    raise RuntimeError("sink start boom")

  def on_record(self, record: results_lib.RunRecord) -> None:
    raise RuntimeError("sink record boom")

  def on_progress(self, status: live_control.LiveStatus) -> None:
    raise RuntimeError("sink progress boom")

  def on_finish(self, status: live_control.LiveStatus) -> None:
    raise RuntimeError("sink finish boom")


class LiveSidecarAndStopRequestTest(absltest.TestCase):

  def test_status_round_trip(self):
    out = epath.Path(self.create_tempdir().full_path)
    status = live_control.LiveStatus(
        run_id="run-1",
        suite="s",
        state=live_control.STATE_RUNNING,
        started_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:01Z",
        benchmark="B_1",
        completed_repeats=1,
        total_repeats=3,
        benchmarks={
            "B_1": live_control.BenchmarkLiveStatus(
                benchmark="B_1",
                state=live_control.STATE_RUNNING,
                completed_repeats=1,
                total_repeats=3,
            )
        },
    )
    live_control.write_status(out, status)
    restored = live_control.read_status(out)
    self.assertEqual(restored, status)

  def test_request_stop_first_wins_and_replaces_stale_run_id(self):
    out = epath.Path(self.create_tempdir().full_path)
    first = live_control.request_stop(
        out, reason="too slow", requested_by="agent-a", run_id="run-1"
    )
    second = live_control.request_stop(
        out, reason="duplicate", requested_by="agent-b", run_id="run-1"
    )
    self.assertEqual(second, first)
    self.assertEqual(second.reason, "too slow")

    # Different run_id replaces stale stop file from prior run.
    new_req = live_control.request_stop(
        out, reason="new stop", requested_by="agent-c", run_id="run-2"
    )
    self.assertEqual(new_req.run_id, "run-2")
    self.assertEqual(new_req.reason, "new stop")

  def test_request_stop_without_run_id_binds_to_running_status_or_raises(self):
    out = epath.Path(self.create_tempdir().full_path)
    with self.assertRaises(ValueError):
      live_control.request_stop(out, reason="no status", requested_by="test")

    running = live_control.LiveStatus(
        run_id="active-99",
        suite="s",
        state=live_control.STATE_RUNNING,
        started_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:01Z",
    )
    live_control.write_status(out, running)
    req = live_control.request_stop(out, reason="stop active", requested_by="u")
    self.assertEqual(req.run_id, "active-99")

    # Non-RUNNING status refuses stop without explicit run_id.
    done = dataclasses.replace(running, state=live_control.STATE_COMPLETED)
    live_control.write_status(out, done)
    with self.assertRaises(ValueError):
      live_control.request_stop(out, reason="too late", requested_by="u")

  def test_non_local_remote_path_never_calls_os_replace_or_os_open(self):
    out = epath.Path(self.create_tempdir().full_path)
    (out / "live").mkdir(parents=True, exist_ok=True)
    status = live_control.LiveStatus(
        run_id="remote-run",
        suite="s",
        state=live_control.STATE_RUNNING,
        started_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:01Z",
    )
    real_replace = os.replace
    real_isdir = os.path.isdir
    replace_calls = []

    def _epath_replace(path_self, target):
      replace_calls.append((os.fspath(path_self), os.fspath(target)))
      real_replace(os.fspath(path_self), os.fspath(target))
      return epath.Path(target)

    def _epath_mkdir(path_self, mode=0o777, parents=False, exist_ok=False):
      del mode, parents
      if exist_ok and real_isdir(os.fspath(path_self)):
        return
      os.mkdir(os.fspath(path_self))

    # OSS epath defaults to os_backend, which delegates Path.replace and
    # Path.mkdir(exist_ok=True) to os.replace and os.path.isdir. Intercept
    # those epath methods separately so we verify live_control delegates to
    # epath instead of calling os.replace or os.open directly.
    with (
        mock.patch.object(
            type(out), "replace", autospec=True, side_effect=_epath_replace
        ),
        mock.patch.object(
            type(out), "mkdir", autospec=True, side_effect=_epath_mkdir
        ),
        mock.patch("os.replace", side_effect=OSError("not local POSIX")),
        mock.patch("os.open", side_effect=OSError("not local POSIX")),
        mock.patch("os.path.isdir", return_value=False),
    ):
      live_control.write_status(out, status)
      req = live_control.request_stop(
          out, reason="remote stop", requested_by="cli", run_id="remote-run"
      )
    self.assertLen(replace_calls, 2)
    self.assertEqual(live_control.read_status(out).run_id, "remote-run")
    self.assertEqual(req.run_id, "remote-run")

  def test_invalid_regex_in_preemption_rule_raises_upfront(self):
    with self.assertRaises(Exception):
      live_control.PreemptionRule(metric="[unclosed_regex")

  def test_evaluate_ignores_stop_request_without_run_id(self):
    out = epath.Path(self.create_tempdir().full_path)
    stop_file = live_control.stop_path(out)
    stop_file.parent.mkdir(parents=True, exist_ok=True)
    stop_file.write_text(
        '{"reason": "unscoped", "requested_by": "legacy", "requested_at": "t"}'
    )
    ctrl = live_control.PreemptionController(output_dir=out, run_id="run-1")
    decision = ctrl.evaluate(
        completed_repeats=1, elapsed_s=1.0, samples_by_metric={}
    )
    self.assertFalse(decision.should_stop)


class PreemptionControllerTest(absltest.TestCase):

  def test_ignores_stale_stop_from_different_run_id(self):
    out = epath.Path(self.create_tempdir().full_path)
    live_control.request_stop(
        out, reason="old", requested_by="human", run_id="old-run"
    )
    ctrl = live_control.PreemptionController(output_dir=out, run_id="new-run")
    decision = ctrl.evaluate(
        completed_repeats=1, elapsed_s=1.0, samples_by_metric={}
    )
    self.assertFalse(decision.should_stop)

  def test_auto_regression_rule_skips_repeat_0_and_requires_min_repeats(self):
    policy = live_control.PreemptionPolicy(
        rules=(
            live_control.PreemptionRule(
                metric=r"0_basics/time_s$",
                max_regression_pct=10.0,
                scope=live_control.SCOPE_BENCHMARK,
            ),
        ),
        check_stop_file=False,
    )
    ctrl = live_control.PreemptionController(policy)
    # Default min_repeats=4 counted after repeat 0 -> 4 total repeats
    # (3 post-r0) must NOT preempt yet.
    d1 = ctrl.evaluate(
        completed_repeats=4,
        elapsed_s=4.0,
        samples_by_metric={"load::0_basics/time_s": [30.0, 12.0, 12.1, 12.2]},
        baseline_metrics={"load::0_basics/time_s": 10.0},
    )
    self.assertFalse(d1.should_stop)

    # 5 total repeats (4 post-r0), all > 11.0 (+10%): preempt benchmark.
    d2 = ctrl.evaluate(
        completed_repeats=5,
        elapsed_s=5.0,
        samples_by_metric={
            "load::0_basics/time_s": [30.0, 12.0, 12.1, 12.2, 12.3]
        },
        baseline_metrics={"load::0_basics/time_s": 10.0},
    )
    self.assertTrue(d2.should_stop)
    self.assertEqual(d2.scope, live_control.SCOPE_BENCHMARK)
    self.assertEqual(d2.source, "auto")

  def test_aa_same_distribution_zero_false_stops_over_25_runs(self):
    rng = random.Random(2026)
    policy = live_control.PreemptionPolicy(
        rules=(
            live_control.PreemptionRule(
                metric=r"0_basics/time_s$",
                min_repeats=4,
                max_regression_pct=10.0,
                skip_first_repeat=True,
                require_non_overlapping=True,
            ),
        ),
        check_stop_file=False,
    )
    ctrl = live_control.PreemptionController(policy)
    false_stops = 0
    for _ in range(25):
      # Baseline mean=10.0, 3% std noise, plus noisy repeat 0 warmup=25.0.
      samples = [25.0]
      for rep in range(1, 8):
        samples.append(rng.gauss(10.0, 0.3))
        d = ctrl.evaluate(
            completed_repeats=rep + 1,
            elapsed_s=float(rep),
            samples_by_metric={"load::0_basics/time_s": samples},
            baseline_metrics={"load::0_basics/time_s": 10.0},
        )
        if d.should_stop:
          false_stops += 1
          break
    self.assertEqual(false_stops, 0)


class TestSuitePreemptionIntegrationTest(absltest.TestCase):

  def test_manual_stop_preempts_suite_and_flushes_records(self):
    out = epath.Path(self.create_tempdir().full_path)
    calls = []

    @core.benchmark_options(_DummyOptions)
    class _Gen(core.BenchmarksGenerator):

      def test_fn(self, context: core.TestContext) -> core.TestResult:
        calls.append((context.options.variant, context.repeat_index))  # pyrefly: ignore[missing-attribute]
        if len(calls) == 1:
          live_control.request_stop(
              out, reason="abort early", requested_by="test", run_id="run-42"
          )
        m = metric_lib.Metrics()
        m.results["op::0_basics/time_s"] = (1.5, "s")
        return core.TestResult(metrics=m)

    sink = _RecordingSink()
    suite = core.TestSuite(
        name="preempt_suite",
        benchmarks_generators=[
            _Gen(
                checkpoint_configs=[configs.CheckpointConfig()],
                options=_DummyOptions(variant=["a", "b"]),
                output_dir=str(out),
            )
        ],
        output_dir=str(out),
        num_repeats=4,
        run_id="run-42",
        result_sinks=[sink, _FailingSink()],
    )
    res = suite.run()
    # Stopped after repeat 0 of variant "a"; variant "b" never started.
    self.assertLen(res, 1)
    self.assertEqual(calls, [("a", 0)])
    status = live_control.read_status(out)
    self.assertEqual(status.state, live_control.STATE_PREEMPTED)
    self.assertIn("abort early", status.reason or "")
    self.assertEqual(
        [e[0] for e in sink.events], ["start", "record", "progress", "finish"]
    )
    # Partial RunRecord flushed to disk.
    records = results_lib.read_records([str(out)])
    self.assertLen(records, 1)
    self.assertEqual(records[0].run_id, "run-42")

  def test_auto_benchmark_scope_preempts_only_bad_variant(self):
    out = epath.Path(self.create_tempdir().full_path)
    calls = []

    @core.benchmark_options(_DummyOptions)
    class _Gen(core.BenchmarksGenerator):

      def test_fn(self, context: core.TestContext) -> core.TestResult:
        variant = context.options.variant  # pyrefly: ignore[missing-attribute]
        calls.append((variant, context.repeat_index))
        m = metric_lib.Metrics()
        # Variant "bad" exceeds max_value=5.0; variant "good" stays under.
        m.results["op::0_basics/time_s"] = (
            10.0 if variant == "bad" else 1.0,
            "s",
        )
        return core.TestResult(metrics=m)

    policy = live_control.PreemptionPolicy(
        rules=(
            live_control.PreemptionRule(
                metric=r"0_basics/time_s$",
                min_repeats=2,
                max_value=5.0,
                skip_first_repeat=False,
                scope=live_control.SCOPE_BENCHMARK,
            ),
        ),
    )
    suite = core.TestSuite(
        name="sweep_suite",
        benchmarks_generators=[
            _Gen(
                checkpoint_configs=[configs.CheckpointConfig()],
                options=_DummyOptions(variant=["bad", "good"]),
                output_dir=str(out),
            )
        ],
        output_dir=str(out),
        num_repeats=4,
        preemption_policy=policy,
    )
    suite.run()
    # "bad" ran 2 repeats then preempted; "good" ran all 4 repeats.
    self.assertEqual(
        calls,
        [
            ("bad", 0),
            ("bad", 1),
            ("good", 0),
            ("good", 1),
            ("good", 2),
            ("good", 3),
        ],
    )
    status = live_control.read_status(out)
    self.assertEqual(status.state, live_control.STATE_COMPLETED)
    states = {b.state for b in status.benchmarks.values()}
    self.assertEqual(
        states, {live_control.STATE_PREEMPTED, live_control.STATE_COMPLETED}
    )

  def test_non_primary_rank_follows_broadcast_decision_without_reading_stop(
      self,
  ):
    """Simulates rank 1 following rank 0's broadcast stop without deadlocking."""
    out = epath.Path(self.create_tempdir().full_path)
    calls = []

    @core.benchmark_options(_DummyOptions)
    class _Gen(core.BenchmarksGenerator):

      def test_fn(self, context: core.TestContext) -> core.TestResult:
        calls.append(context.repeat_index)
        m = metric_lib.Metrics()
        m.results["op::0_basics/time_s"] = (1.0, "s")
        return core.TestResult(metrics=m)

    def _fake_broadcast(name: str, value: Any) -> Any:
      if name == "test_suite:run_id":
        return "shared-run"
      if name == "preempt:b0:r0":
        return live_control.PreemptionDecision(
            should_stop=True,
            scope=live_control.SCOPE_SUITE,
            reason="rank0 stopped",
            source="manual",
        ).to_dict()
      return value

    with (
        mock.patch.object(multihost, "get_process_index", return_value=1),
        mock.patch.object(multihost, "sync_global_processes"),
        mock.patch.object(multihost, "gather_on_primary", return_value=None),
        mock.patch.object(
            multihost, "broadcast_from_primary", side_effect=_fake_broadcast
        ),
        mock.patch.object(live_control, "read_stop_request") as mock_read_stop,
    ):
      suite = core.TestSuite(
          name="rank1_suite",
          benchmarks_generators=[
              _Gen(
                  checkpoint_configs=[configs.CheckpointConfig()],
                  options=_DummyOptions(variant="a"),
                  output_dir=str(out),
              )
          ],
          output_dir=str(out),
          num_repeats=5,
      )
      suite.run()

    # Rank 1 stopped after repeat 0 and never polled stop.json directly.
    self.assertEqual(calls, [0])
    mock_read_stop.assert_not_called()

  def test_rerun_into_directory_with_stale_stop_file_does_not_stop(self):
    out = epath.Path(self.create_tempdir().full_path)
    live_control.request_stop(
        out, reason="old run stop", requested_by="human", run_id="old-run-id"
    )
    calls = []

    @core.benchmark_options(_DummyOptions)
    class _Gen(core.BenchmarksGenerator):

      def test_fn(self, context: core.TestContext) -> core.TestResult:
        calls.append(context.repeat_index)
        m = metric_lib.Metrics()
        m.results["op::0_basics/time_s"] = (1.0, "s")
        return core.TestResult(metrics=m)

    suite = core.TestSuite(
        name="rerun_suite",
        benchmarks_generators=[
            _Gen(
                checkpoint_configs=[configs.CheckpointConfig()],
                options=_DummyOptions(variant="a"),
                output_dir=str(out),
            )
        ],
        output_dir=str(out),
        num_repeats=3,
        run_id="fresh-run-id",
    )
    suite.run()
    self.assertEqual(calls, [0, 1, 2])
    self.assertEqual(
        live_control.read_status(out).state, live_control.STATE_COMPLETED
    )

  def test_rank0_evaluate_exception_still_broadcasts_so_other_ranks_never_hang(
      self,
  ):
    out = epath.Path(self.create_tempdir().full_path)

    @core.benchmark_options(_DummyOptions)
    class _Gen(core.BenchmarksGenerator):

      def test_fn(self, context: core.TestContext) -> core.TestResult:
        m = metric_lib.Metrics()
        m.results["op::0_basics/time_s"] = (1.0, "s")
        return core.TestResult(metrics=m)

    broadcast_tags = []

    def _record_broadcast(name: str, value: Any) -> Any:
      broadcast_tags.append(name)
      return value

    with (
        mock.patch.object(
            live_control.PreemptionController,
            "evaluate",
            side_effect=RuntimeError("boom on rank 0"),
        ),
        mock.patch.object(
            multihost, "broadcast_from_primary", side_effect=_record_broadcast
        ),
    ):
      suite = core.TestSuite(
          name="eval_error_suite",
          benchmarks_generators=[
              _Gen(
                  checkpoint_configs=[configs.CheckpointConfig()],
                  options=_DummyOptions(variant="a"),
                  output_dir=str(out),
              )
          ],
          output_dir=str(out),
          num_repeats=2,
          run_id="err-test",
      )
      results = suite.run()

    self.assertLen(results, 2)
    self.assertIn("preempt:b0:r0", broadcast_tags)
    self.assertIn("preempt:b0:r1", broadcast_tags)


if __name__ == "__main__":
  absltest.main()
