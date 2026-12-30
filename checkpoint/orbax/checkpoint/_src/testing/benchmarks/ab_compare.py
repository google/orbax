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

r"""Compares benchmark runs of two code revisions from their run records.

`run_benchmarks` writes one run record per run to
`<output_directory>/results/host_<idx>.jsonl` (`core/results.py`). Build
`run_benchmarks` twice from the same framework revision, patching only the
library under test, run the same config with each binary alternately
(A, B, A, B, ...) into separate output directories, then:

  ab_compare --a=/var/tmp/ab/a1,/var/tmp/ab/a2 --b=/var/tmp/ab/b1,/var/tmp/ab/b2 \
      --metrics='0_basics/time_s$' --skip_first_repeat

For every benchmark and metric present in both arms this prints each arm's
median, the delta, each arm's noise, n, and a direction-aware verdict.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import json
import sys

from absl import app
from absl import flags
from orbax.checkpoint._src.testing.benchmarks.core import results

_A = flags.DEFINE_list("a", None, "Output directories of the baseline arm.")
_B = flags.DEFINE_list("b", None, "Output directories of the change arm.")
_METRICS = flags.DEFINE_list(
    "metrics", [], "Regexes (re.search) selecting metric keys; empty: all."
)
_SKIP_FIRST_REPEAT = flags.DEFINE_bool(
    "skip_first_repeat",
    False,
    "Drop repeat 0 of every run (process warm-up: thread pools, JIT).",
)
_IGNORE_OPTIONS = flags.DEFINE_list(
    "ignore_options",
    [],
    "Option fields to leave out when matching runs, e.g."
    " reference_digests_path; by default runs match on the benchmark name.",
)
_HOST_AGGREGATION = flags.DEFINE_enum(
    "host_aggregation",
    "contract",
    ["contract", "none"],
    "How to combine multi-host values within one repeat before taking median.",
)
_ALLOW_UNKNOWN_BACKEND = flags.DEFINE_bool(
    "allow_unknown_backend",
    False,
    "Allow comparing a run with backend='unknown' against a known backend.",
)
_ALLOW_INCOMPLETE = flags.DEFINE_bool(
    "allow_incomplete",
    False,
    "Allow comparing arms with non-COMPLETED live/status.json (e.g."
    " PREEMPTED).",
)
_FORMAT = flags.DEFINE_enum(
    "format", "markdown", ["markdown", "json"], "Output format."
)

# Re-export for callers importing format_markdown from ab_compare.
format_markdown = results.format_markdown


def run(
    a_dirs: Sequence[str],
    b_dirs: Sequence[str],
    *,
    metric_patterns: Sequence[str] = (),
    skip_first_repeat: bool = False,
    ignore_options: Sequence[str] = (),
    host_aggregation: str = "contract",
    allow_unknown_backend: bool = False,
    allow_incomplete: bool = False,
    output_format: str = "markdown",
) -> tuple[int, str]:
  """Compares two arms and returns the exit code and the report."""
  if not allow_incomplete:
    inc_a = results.incomplete_benchmarks(a_dirs)
    inc_b = results.incomplete_benchmarks(b_dirs)
    if inc_a or inc_b:
      parts = []
      if inc_a:
        parts.append(f"arm A {inc_a}")
      if inc_b:
        parts.append(f"arm B {inc_b}")
      msg = (
          "Refusing to compare incomplete/preempted runs ("
          + "; ".join(parts)
          + "); pass --allow_incomplete to override."
      )
      if output_format == "json":
        return 1, json.dumps({"ok": False, "error": msg}, indent=2)
      return 1, msg

  a = results.read_records(a_dirs)
  b = results.read_records(b_dirs)
  problem = results.comparability_problem(
      a, b, allow_unknown_backend=allow_unknown_backend
  )
  if problem:
    msg = f"Arms are not comparable: {problem}."
    if output_format == "json":
      return 1, json.dumps({"ok": False, "error": msg}, indent=2)
    return 1, msg

  comparison = results.compare(
      a,
      b,
      metric_patterns=metric_patterns,
      skip_first_repeat=skip_first_repeat,
      ignore_options=ignore_options,
      host_aggregation=host_aggregation,
  )
  if not comparison.rows:
    msg = (
        "No benchmark and metric is present in both arms; check that both"
        " used the same framework revision and config."
    )
    if output_format == "json":
      return 1, json.dumps(
          {
              "ok": False,
              "error": msg,
              "comparison": dataclasses.asdict(comparison),
          },
          indent=2,
      )
    return 1, msg + "\n" + results.format_markdown(comparison)

  if output_format == "json":
    payload = {"ok": True, **dataclasses.asdict(comparison)}
    return 0, json.dumps(payload, indent=2)
  return 0, results.format_markdown(comparison)


def main(argv: Sequence[str]) -> None:
  del argv
  code, report = run(
      _A.value or [],
      _B.value or [],
      metric_patterns=_METRICS.value,
      skip_first_repeat=_SKIP_FIRST_REPEAT.value,
      ignore_options=_IGNORE_OPTIONS.value,
      host_aggregation=_HOST_AGGREGATION.value,
      allow_unknown_backend=_ALLOW_UNKNOWN_BACKEND.value,
      allow_incomplete=_ALLOW_INCOMPLETE.value,
      output_format=_FORMAT.value,
  )
  print(report)
  sys.exit(code)


if __name__ == "__main__":
  flags.mark_flags_as_required(["a", "b"])
  app.run(main)
