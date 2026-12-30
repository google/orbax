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

"""Tests for ab_compare CLI library."""

import json

from absl.testing import absltest
from etils import epath
from orbax.checkpoint._src.testing.benchmarks import ab_compare
from orbax.checkpoint._src.testing.benchmarks.core import results


def _write_arm(
    base: epath.Path,
    name: str,
    values: list[float],
    *,
    backend: str = "cpu",
) -> str:
  arm_dir = base / name
  writer = results.RecordWriter(arm_dir / "results", process_index=0)
  for i, val in enumerate(values):
    writer.add(
        results.RunRecord(
            suite="s",
            benchmark="Bench_111111111111",
            repeat=i,
            process_index=0,
            options={"k": 1},
            checkpoint_config=None,
            mesh=None,
            manifest={
                "backend": backend,
                "jax_device_kind": "cpu",
                "jax_device_count": 1,
                "jax_process_count": 1,
            },
            metrics={"load::0_basics/time_s": val},
            run_id=name,
        )
    )
  return str(arm_dir)


class AbCompareTest(absltest.TestCase):

  def test_json_output_is_valid_on_success_and_error(self):
    root = epath.Path(self.create_tempdir().full_path)
    a_dir = _write_arm(root, "a", [10.0, 10.2], backend="cpu")
    b_dir = _write_arm(root, "b", [7.0, 7.2], backend="cpu")
    code, report = ab_compare.run([a_dir], [b_dir], output_format="json")
    self.assertEqual(code, 0)
    parsed = json.loads(report)
    self.assertTrue(parsed["ok"])
    self.assertEqual(parsed["rows"][0]["verdict"], "improved")

    # Comparability failure also returns valid structured JSON.
    bad_dir = _write_arm(root, "bad", [7.0, 7.2], backend="tpu")
    code_err, report_err = ab_compare.run(
        [a_dir], [bad_dir], output_format="json"
    )
    self.assertEqual(code_err, 1)
    parsed_err = json.loads(report_err)
    self.assertFalse(parsed_err["ok"])
    self.assertIn("not comparable", parsed_err["error"])

  def test_markdown_output(self):
    root = epath.Path(self.create_tempdir().full_path)
    a_dir = _write_arm(root, "a", [10.0, 10.2])
    b_dir = _write_arm(root, "b", [13.0, 13.2])
    code, report = ab_compare.run([a_dir], [b_dir], output_format="markdown")
    self.assertEqual(code, 0)
    self.assertIn("regressed", report)

  def test_reports_changed_rows(self):
    root = epath.Path(self.create_tempdir().full_path)
    a_dir = _write_arm(root, "a", [10.0, 11.0])
    b_dir = _write_arm(root, "b", [5.0, 6.0])
    code, report = ab_compare.run([a_dir], [b_dir])
    self.assertEqual(code, 0)
    self.assertIn("| load::0_basics/time_s | 10.5 | 5.5 |", report)
    self.assertIn("improved", report)

  def test_no_shared_benchmark_fails_and_lists_them(self):
    root = epath.Path(self.create_tempdir().full_path)
    a_dir = root / "a"
    b_dir = root / "b"
    for arm_dir, bench_name in ((a_dir, "bench_a"), (b_dir, "bench_b")):
      writer = results.RecordWriter(arm_dir / "results", process_index=0)
      writer.add(
          results.RunRecord(
              suite="s",
              benchmark=bench_name,
              repeat=0,
              process_index=0,
              options={},
              checkpoint_config=None,
              mesh=None,
              manifest={
                  "backend": "cpu",
                  "jax_device_kind": "cpu",
                  "jax_device_count": 8,
                  "jax_process_count": 1,
              },
              metrics={"load::0_basics/time_s": 1.0},
          )
      )
    code, report = ab_compare.run([str(a_dir)], [str(b_dir)])
    self.assertEqual(code, 1)
    self.assertIn("bench_a", report)
    self.assertIn("bench_b", report)

  def test_topology_mismatch_fails(self):
    root = epath.Path(self.create_tempdir().full_path)
    a_dir = root / "a"
    b_dir = root / "b"
    for arm_dir, dev_count in ((a_dir, 8), (b_dir, 4)):
      writer = results.RecordWriter(arm_dir / "results", process_index=0)
      writer.add(
          results.RunRecord(
              suite="s",
              benchmark="bench",
              repeat=0,
              process_index=0,
              options={},
              checkpoint_config=None,
              mesh=None,
              manifest={
                  "backend": "cpu",
                  "jax_device_kind": "cpu",
                  "jax_device_count": dev_count,
                  "jax_process_count": 1,
              },
              metrics={"load::0_basics/time_s": 1.0},
          )
      )
    code, report = ab_compare.run([str(a_dir)], [str(b_dir)])
    self.assertEqual(code, 1)
    self.assertIn("jax_device_count", report)

  def test_refuses_preempted_arm_unless_allow_incomplete(self):
    root = epath.Path(self.create_tempdir().full_path)
    a_dir = _write_arm(root, "a", [10.0, 10.2])
    b_dir = _write_arm(root, "b", [7.0, 7.2])
    status_file = epath.Path(b_dir) / "live" / "status.json"
    status_file.parent.mkdir(parents=True, exist_ok=True)
    status_file.write_text(
        json.dumps({
            "schema_version": 1,
            "run_id": "b",
            "suite": "s",
            "state": "PREEMPTED",
            "benchmarks": {
                "Bench_111111111111": {
                    "benchmark": "Bench_111111111111",
                    "state": "PREEMPTED",
                }
            },
        })
    )
    code, report = ab_compare.run([a_dir], [b_dir], output_format="json")
    self.assertEqual(code, 1)
    parsed = json.loads(report)
    self.assertFalse(parsed["ok"])
    self.assertIn("PREEMPTED", parsed["error"])

    code_ok, report_ok = ab_compare.run(
        [a_dir], [b_dir], allow_incomplete=True, output_format="json"
    )
    self.assertEqual(code_ok, 0)
    self.assertTrue(json.loads(report_ok)["ok"])


if __name__ == "__main__":
  absltest.main()
