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

"""Tests for core/results.py (RunRecord, RecordWriter, comparability, compare)."""

import dataclasses
import json
import os
from unittest import mock

from absl.testing import absltest
from etils import epath
from orbax.checkpoint._src.testing.benchmarks.core import results


def _record(
    *,
    benchmark: str = "Bench_aaa",
    repeat: int = 0,
    process_index: int = 0,
    metrics: dict[str, float] | None = None,
    options: dict[str, object] | None = None,
    manifest: dict[str, object] | None = None,
    error: str | None = None,
    run_id: str | None = None,
) -> results.RunRecord:
  base_manifest: dict[str, object] = {
      "backend": "tpu",
      "jax_device_kind": "TPU v6 lite",
      "jax_device_count": 4,
      "jax_process_count": 2,
      "platform_version": "pjrt 1.0",
  }
  if manifest:
    base_manifest.update(manifest)
  return results.RunRecord(
      suite="suite",
      benchmark=benchmark,
      repeat=repeat,
      process_index=process_index,
      options=options if options is not None else {"a": 1},
      checkpoint_config={"path": "/ckpt"},
      mesh={"axis_names": ["data"], "shape": [4]},
      manifest=base_manifest,
      metrics=metrics
      if metrics is not None
      else {"load::0_basics/time_s": 1.0},
      error=error,
      run_id=run_id,
  )


class RunRecordTest(absltest.TestCase):

  def test_round_trip_and_forward_compatibility(self):
    rec = _record(run_id="r1")
    restored = results.RunRecord.from_json(rec.to_json())
    self.assertEqual(restored, rec)

    raw = json.loads(rec.to_json())
    raw["future_field"] = "ignored"
    self.assertEqual(results.RunRecord.from_json(json.dumps(raw)), rec)

  def test_to_plain_uses_str_for_paths(self):
    plain = results.to_plain({"p": epath.Path("/a/b")})
    self.assertEqual(plain["p"], "/a/b")

  def test_writer_and_reader_round_trip(self):
    out = epath.Path(self.create_tempdir().full_path)
    writer = results.RecordWriter(out / "results", process_index=0)
    r0 = _record(repeat=0)
    r1 = _record(repeat=1)
    writer.add(r0)
    writer.add(r1)
    loaded = results.read_records([str(out)])
    self.assertEqual(loaded, [r0, r1])

  def test_record_writer_uses_epath_replace_not_os_replace(self):
    # Simulates a non-POSIX remote path where direct os.replace fails while
    # epath.Path.replace still succeeds (OSS epath defaults to os_backend, so
    # intercept Path.replace and os.replace separately).
    out = epath.Path(self.create_tempdir().full_path)
    real_replace = os.replace
    replace_calls = []

    def _epath_replace(path_self, target):
      replace_calls.append((os.fspath(path_self), os.fspath(target)))
      real_replace(os.fspath(path_self), os.fspath(target))
      return epath.Path(target)

    with (
        mock.patch.object(
            type(out), "replace", autospec=True, side_effect=_epath_replace
        ),
        mock.patch("os.replace", side_effect=OSError("not local POSIX")),
    ):
      writer = results.RecordWriter(out / "results", process_index=0)
      writer.add(_record(repeat=0))
    self.assertLen(replace_calls, 1)
    loaded = results.read_records([str(out)])
    self.assertLen(loaded, 1)

  def test_write_failure_only_warns(self):
    d = epath.Path(self.create_tempdir().full_path)
    (d / "blocker").write_text("a file where the directory should be")
    writer = results.RecordWriter(d / "blocker" / "results", process_index=0)
    writer.add(_record())  # Does not raise.

  def test_missing_results_raise(self):
    with self.assertRaises(FileNotFoundError):
      results.read_records([self.create_tempdir().full_path])

  def test_unsupported_schema_raises(self):
    payload = dataclasses.asdict(_record())
    payload["schema_version"] = 99
    with self.assertRaises(ValueError):
      results.RunRecord.from_json(json.dumps(payload))

  def test_mesh_identity_and_as_dict(self):
    class FakeMesh:
      axis_names = ("data",)

      class devices:  # pylint: disable=invalid-name
        shape = (8,)

    self.assertEqual(
        results.mesh_identity(FakeMesh()),
        {"axis_names": ["data"], "shape": [8]},
    )
    self.assertIsNone(results.mesh_identity(None))
    self.assertIsNone(results.to_plain(None))
    self.assertEqual(results.as_dict({"a": 1}), {"a": 1})
    self.assertIsNone(results.as_dict("x"))


class ComparabilityTest(absltest.TestCase):

  def test_same_topology_is_comparable(self):
    self.assertIsNone(results.comparability_problem([_record()], [_record()]))

  def test_an_arm_mixing_backends_is_refused(self):
    self.assertIsNotNone(
        results.comparability_problem(
            [_record(), _record(manifest={"backend": "cpu"})], [_record()]
        )
    )

  def test_backend_or_topology_mismatch(self):
    self.assertIsNotNone(
        results.comparability_problem(
            [_record(manifest={"backend": "cpu"})], [_record()]
        )
    )
    self.assertIn(
        "jax_device_count",
        results.comparability_problem(
            [_record(manifest={"jax_device_count": 8})], [_record()]
        )
        or "",
    )

  def test_rejects_unknown_vs_known_by_default(self):
    a = [_record(manifest={"backend": "unknown"})]
    b = [_record(manifest={"backend": "tpu"})]
    self.assertIsNotNone(results.comparability_problem(a, b))
    self.assertIsNone(
        results.comparability_problem(a, b, allow_unknown_backend=True)
    )

  def test_rejects_intra_arm_heterogeneous_topology(self):
    a = [
        _record(manifest={"jax_device_count": 4}),
        _record(manifest={"jax_device_count": 8}),
    ]
    b = [
        _record(manifest={"jax_device_count": 4}),
        _record(manifest={"jax_device_count": 8}),
    ]
    problem = results.comparability_problem(a, b)
    self.assertIsNotNone(problem)
    self.assertIn("heterogeneous", problem)

  def test_rejects_platform_version_mismatch(self):
    a = [_record(manifest={"platform_version": "simdevice dummy"})]
    b = [_record(manifest={"platform_version": "pjrt tpu v6"})]
    problem = results.comparability_problem(a, b)
    self.assertIsNotNone(problem)
    self.assertIn("platform_version", problem)


class CompareTest(absltest.TestCase):

  def test_worst_host_aggregation_does_not_pool_hosts(self):
    # 2 hosts x 2 repeats per arm. Host 0 is consistently slower than host 1.
    # Arm A worst-host times: repeat 0 -> 10.0, repeat 1 -> 10.2.
    # Arm B worst-host times: repeat 0 -> 8.0,  repeat 1 -> 8.2.
    # Throughput (higher is better) worst-host: min across hosts.
    arm_a = [
        _record(
            repeat=0,
            process_index=0,
            run_id="a1",
            metrics={
                "load::0_basics/time_s": 10.0,
                "load::4_throughput/load_total_gbps": 5.0,
            },
        ),
        _record(
            repeat=0,
            process_index=1,
            run_id="a1",
            metrics={
                "load::0_basics/time_s": 7.0,
                "load::4_throughput/load_total_gbps": 8.0,
            },
        ),
        _record(
            repeat=1,
            process_index=0,
            run_id="a1",
            metrics={
                "load::0_basics/time_s": 10.2,
                "load::4_throughput/load_total_gbps": 5.1,
            },
        ),
        _record(
            repeat=1,
            process_index=1,
            run_id="a1",
            metrics={
                "load::0_basics/time_s": 7.1,
                "load::4_throughput/load_total_gbps": 8.2,
            },
        ),
    ]
    arm_b = [
        _record(
            repeat=0,
            process_index=0,
            run_id="b1",
            metrics={
                "load::0_basics/time_s": 8.0,
                "load::4_throughput/load_total_gbps": 6.5,
            },
        ),
        _record(
            repeat=0,
            process_index=1,
            run_id="b1",
            metrics={
                "load::0_basics/time_s": 6.0,
                "load::4_throughput/load_total_gbps": 9.0,
            },
        ),
        _record(
            repeat=1,
            process_index=0,
            run_id="b1",
            metrics={
                "load::0_basics/time_s": 8.2,
                "load::4_throughput/load_total_gbps": 6.6,
            },
        ),
        _record(
            repeat=1,
            process_index=1,
            run_id="b1",
            metrics={
                "load::0_basics/time_s": 6.1,
                "load::4_throughput/load_total_gbps": 9.1,
            },
        ),
    ]
    comp = results.compare(arm_a, arm_b)
    by_metric = {r.metric: r for r in comp.rows}
    time_row = by_metric["load::0_basics/time_s"]
    self.assertEqual(time_row.n_a, 2)
    self.assertEqual(time_row.n_b, 2)
    self.assertAlmostEqual(time_row.median_a, 10.1)
    self.assertAlmostEqual(time_row.median_b, 8.1)
    self.assertTrue(time_row.changed)
    self.assertEqual(time_row.verdict, "improved")

    tp_row = by_metric["load::4_throughput/load_total_gbps"]
    self.assertAlmostEqual(tp_row.median_a, 5.05)
    self.assertAlmostEqual(tp_row.median_b, 6.55)
    self.assertTrue(tp_row.changed)
    self.assertEqual(tp_row.verdict, "improved")

  def test_additive_bytes_sum_across_hosts_per_repeat(self):
    arm_a = [
        _record(
            repeat=0,
            process_index=0,
            run_id="a1",
            metrics={"load::6_io/file_bytes_read_per_host": 100.0},
        ),
        _record(
            repeat=0,
            process_index=1,
            run_id="a1",
            metrics={"load::6_io/file_bytes_read_per_host": 150.0},
        ),
        _record(
            repeat=1,
            process_index=0,
            run_id="a1",
            metrics={"load::6_io/file_bytes_read_per_host": 110.0},
        ),
        _record(
            repeat=1,
            process_index=1,
            run_id="a1",
            metrics={"load::6_io/file_bytes_read_per_host": 140.0},
        ),
    ]
    arm_b = [
        _record(
            repeat=0,
            process_index=0,
            run_id="b1",
            metrics={"load::6_io/file_bytes_read_per_host": 50.0},
        ),
        _record(
            repeat=0,
            process_index=1,
            run_id="b1",
            metrics={"load::6_io/file_bytes_read_per_host": 50.0},
        ),
        _record(
            repeat=1,
            process_index=0,
            run_id="b1",
            metrics={"load::6_io/file_bytes_read_per_host": 55.0},
        ),
        _record(
            repeat=1,
            process_index=1,
            run_id="b1",
            metrics={"load::6_io/file_bytes_read_per_host": 45.0},
        ),
    ]
    comp = results.compare(arm_a, arm_b)
    row = comp.rows[0]
    self.assertAlmostEqual(row.median_a, 250.0)
    self.assertAlmostEqual(row.median_b, 100.0)
    self.assertEqual(row.verdict, "improved")

  def test_single_sample_reports_insufficient_samples(self):
    arm_a = [_record(repeat=0, metrics={"load::0_basics/time_s": 10.0})]
    arm_b = [_record(repeat=0, metrics={"load::0_basics/time_s": 5.0})]
    comp = results.compare(arm_a, arm_b)
    self.assertFalse(comp.rows[0].changed)
    self.assertEqual(comp.rows[0].verdict, "insufficient samples")

  def test_identity_key_preserves_generator_prefix_when_ignoring_options(self):
    r1 = _record(benchmark="GenA_111111111111", options={"x": 1, "check": True})
    r2 = _record(
        benchmark="GenB_222222222222", options={"x": 1, "check": False}
    )
    self.assertNotEqual(
        results.identity_key(r1, ignore_options=["check"]),
        results.identity_key(r2, ignore_options=["check"]),
    )

  def test_format_markdown_includes_verdict(self):
    arm_a = [
        _record(repeat=0, metrics={"load::0_basics/time_s": 10.0}),
        _record(repeat=1, metrics={"load::0_basics/time_s": 10.2}),
    ]
    arm_b = [
        _record(repeat=0, metrics={"load::0_basics/time_s": 12.0}),
        _record(repeat=1, metrics={"load::0_basics/time_s": 12.2}),
    ]
    md = results.format_markdown(results.compare(arm_a, arm_b))
    self.assertIn("regressed", md)

  def test_incomplete_benchmarks_checks_suite_state_independently(self):
    out = epath.Path(self.create_tempdir().full_path)
    status_file = out / "live" / "status.json"
    status_file.parent.mkdir(parents=True, exist_ok=True)
    # First variant completed, but suite is still RUNNING (or later FAILED).
    status_file.write_text(
        json.dumps({
            "schema_version": 1,
            "run_id": "r1",
            "suite": "s",
            "state": "RUNNING",
            "benchmarks": {
                "Bench_1": {"benchmark": "Bench_1", "state": "COMPLETED"}
            },
        })
    )
    self.assertEqual(
        results.incomplete_benchmarks([str(out)]), {str(out): "RUNNING"}
    )

    status_file.write_text(
        json.dumps({
            "schema_version": 1,
            "run_id": "r1",
            "suite": "s",
            "state": "COMPLETED",
            "benchmarks": {
                "Bench_1": {"benchmark": "Bench_1", "state": "COMPLETED"}
            },
        })
    )
    self.assertEqual(results.incomplete_benchmarks([str(out)]), {})

  def test_non_overlapping_and_overlapping_ranges(self):
    a = [
        _record(repeat=0, metrics={"load::0_basics/time_s": 10.0}),
        _record(repeat=1, metrics={"load::0_basics/time_s": 11.0}),
    ]
    b = [
        _record(repeat=0, metrics={"load::0_basics/time_s": 5.0}),
        _record(repeat=1, metrics={"load::0_basics/time_s": 6.0}),
    ]
    (row,) = results.compare(a, b, metric_patterns=["time_s"]).rows
    self.assertEqual((row.median_a, row.median_b), (10.5, 5.5))
    assert row.delta_pct is not None
    self.assertAlmostEqual(row.delta_pct, -100 * 5 / 10.5)
    self.assertTrue(row.changed)

    a_ov = [
        _record(repeat=0, metrics={"load::0_basics/time_s": 10.0}),
        _record(repeat=1, metrics={"load::0_basics/time_s": 12.0}),
    ]
    b_ov = [
        _record(repeat=0, metrics={"load::0_basics/time_s": 11.0}),
        _record(repeat=1, metrics={"load::0_basics/time_s": 13.0}),
    ]
    self.assertFalse(any(r.changed for r in results.compare(a_ov, b_ov).rows))

  def test_skips_failed_runs_and_first_repeat(self):
    a = [
        _record(repeat=0, metrics={"load::0_basics/time_s": 100.0}),
        _record(repeat=1, metrics={"load::0_basics/time_s": 10.0}),
        _record(
            repeat=2, metrics={"load::0_basics/time_s": 999.0}, error="boom"
        ),
    ]
    rows = results.compare(a, a, skip_first_repeat=True).rows
    time_row = [r for r in rows if r.metric.endswith("time_s")][0]
    self.assertEqual((time_row.median_a, time_row.n_a), (10.0, 1))

  def test_unmatched_benchmarks_are_listed(self):
    comparison = results.compare(
        [_record(benchmark="x")], [_record(benchmark="y")]
    )
    self.assertEqual(comparison.rows, [])
    self.assertEqual(
        (comparison.only_in_a, comparison.only_in_b), (["x"], ["y"])
    )

  def test_ignore_options_matches_check_runs(self):
    timed = _record(
        benchmark="Gen_1111",
        options={"knob": 1, "reference_digests_path": None},
    )
    check = _record(
        benchmark="Gen_2222",
        options={"knob": 1, "reference_digests_path": "/d"},
    )
    comparison = results.compare(
        [timed], [check], ignore_options=["reference_digests_path"]
    )
    self.assertNotEmpty(comparison.rows)


if __name__ == "__main__":
  absltest.main()
