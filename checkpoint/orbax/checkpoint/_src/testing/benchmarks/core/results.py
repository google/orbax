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

"""Per-run benchmark result records: writer, reader, and A/B comparison.

A `Baseline` (`baseline.py`) is a snapshot of one run's cross-host means. A
run record is the raw sample behind it: one record per benchmark, repeat, and
host, with the benchmark's identity (options, checkpoint config, mesh) and the
run manifest fields that decide whether two runs are comparable.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Sequence
import dataclasses
import itertools
import json
import os
import re
import statistics
from typing import Any

from absl import logging
from etils import epath
from orbax.checkpoint._src.testing.benchmarks.core import baseline as baseline_lib
from orbax.checkpoint._src.testing.benchmarks.core import metric_contract

SCHEMA_VERSION = 1

# Run-manifest fields that must agree for two runs' timings to be comparable.
_TOPOLOGY_FIELDS = ("jax_device_kind", "jax_device_count", "jax_process_count")

_VALID_HOST_AGGREGATIONS = frozenset({"contract", "none"})


def as_dict(obj: Any) -> dict[str, Any] | None:
  """Returns a dataclass instance or dict as a plain dict, else None."""
  if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
    return dataclasses.asdict(obj)
  return obj if isinstance(obj, dict) else None


def to_plain(obj: Any) -> Any:
  """Returns `obj` as JSON-serialisable data (dataclasses become dicts).

  Args:
    obj: Object to convert (values JSON cannot hold become `str(x)`).

  Returns:
    JSON-serializable plain Python representation of `obj`.
  """
  if obj is None:
    return None
  as_mapping = as_dict(obj)
  return json.loads(
      json.dumps(obj if as_mapping is None else as_mapping, default=str)
  )


def mesh_identity(mesh: Any) -> dict[str, Any] | None:
  """Returns a mesh's axis names and shape, or None when there is no mesh."""
  if mesh is None:
    return None
  return {
      "axis_names": list(mesh.axis_names),
      "shape": list(mesh.devices.shape),
  }


@dataclasses.dataclass(frozen=True)
class RunRecord:
  """One run (benchmark, repeat, host) of a suite."""

  suite: str
  benchmark: str
  repeat: int
  process_index: int
  options: dict[str, Any]
  checkpoint_config: dict[str, Any] | None
  mesh: dict[str, Any] | None
  manifest: dict[str, Any]
  metrics: dict[str, float]
  error: str | None = None
  run_id: str | None = None
  schema_version: int = SCHEMA_VERSION

  def to_json(self) -> str:
    return json.dumps(dataclasses.asdict(self), sort_keys=True, allow_nan=False)

  @classmethod
  def from_json(cls, line: str) -> "RunRecord":
    raw = json.loads(line)
    version = raw.get("schema_version")
    if version != SCHEMA_VERSION:
      raise ValueError(
          f"Run record schema_version {version} != supported {SCHEMA_VERSION}."
      )
    known = {f.name for f in dataclasses.fields(cls)}
    filtered = {k: v for k, v in raw.items() if k in known}
    return cls(**filtered)


def _atomic_write_text(path: epath.Path, text: str) -> None:
  """Writes `text` atomically via epath temp-file + replace, or whole-object on GCS."""
  path.parent.mkdir(parents=True, exist_ok=True)
  path_str = os.fspath(path)
  if path_str.startswith("gs://"):
    # Object stores (gs://) upload whole objects atomically on close.
    path.write_text(text)
    return
  tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
  tmp_path.write_text(text)
  tmp_path.replace(path)


class RecordWriter:
  """Keeps one host's records and rewrites `host_<idx>.jsonl` after each run."""

  def __init__(self, results_dir: epath.Path, process_index: int):
    self._path = epath.Path(results_dir) / f"host_{process_index}.jsonl"
    self._lines: list[str] = []

  @property
  def path(self) -> epath.Path:
    return self._path

  def add(self, record: RunRecord) -> None:
    """Adds a record and rewrites the file; a write failure only warns."""
    self._lines.append(record.to_json())
    try:
      _atomic_write_text(self._path, "\n".join(self._lines) + "\n")
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.warning("Could not write run records to %s: %s", self._path, e)


def read_records(output_dirs: Iterable[str]) -> list[RunRecord]:
  """Reads every host's records under each `<output_dir>/results/`.

  Args:
    output_dirs: `run_benchmarks --output_directory` values.

  Returns:
    All records, in file order.

  Raises:
    FileNotFoundError: If a directory has no records.
  """
  records = []
  for output_dir in output_dirs:
    files = sorted((epath.Path(output_dir) / "results").glob("host_*.jsonl"))
    if not files:
      raise FileNotFoundError(f"No results/host_*.jsonl under {output_dir}.")
    for path in files:
      for line in path.read_text().splitlines():
        if line.strip():
          records.append(RunRecord.from_json(line))
  return records


def incomplete_benchmarks(output_dirs: Iterable[str]) -> dict[str, str]:
  """Returns non-COMPLETED benchmark states found in `<dir>/live/status.json`.

  Directories without `live/status.json` (legacy runs or direct unit-test
  fixtures) are treated as complete.

  Args:
    output_dirs: `run_benchmarks --output_directory` values.

  Returns:
    Mapping `{benchmark_or_dir: state}` for every entry not in `COMPLETED`.
  """
  incomplete: dict[str, str] = {}
  for output_dir in output_dirs:
    status_file = epath.Path(output_dir) / "live" / "status.json"
    if not status_file.exists():
      continue
    try:
      data = json.loads(status_file.read_text())
    except (OSError, ValueError, TypeError):
      incomplete[str(output_dir)] = "UNREADABLE_STATUS"
      continue
    suite_state = str(data.get("state", ""))
    if suite_state != "COMPLETED":
      incomplete[str(output_dir)] = suite_state or "UNKNOWN"
    benchmarks = data.get("benchmarks")
    if isinstance(benchmarks, dict):
      for bench_name, info in benchmarks.items():
        b_state = (
            str(info.get("state", suite_state))
            if isinstance(info, dict)
            else suite_state
        )
        if b_state != "COMPLETED":
          incomplete[str(bench_name)] = b_state or "UNKNOWN"
  return incomplete


def comparability_problem(
    a: Sequence[RunRecord],
    b: Sequence[RunRecord],
    *,
    allow_unknown_backend: bool = False,
) -> str | None:
  """Returns why two arms' runs must not be compared, or None if they may.

  Checks pairwise backend compatibility across all records of both arms,
  rejects intra-arm or cross-arm topology mismatches (`jax_device_kind`,
  `jax_device_count`, `jax_process_count`), and checks `platform_version`
  when both arms record it.

  Args:
    a: First arm's RunRecord sequence.
    b: Second arm's RunRecord sequence.
    allow_unknown_backend: Whether an unknown backend may pair with a known one.

  Returns:
    A human-readable mismatch reason, or None if the arms are comparable.
  """
  backends = sorted(
      {str(r.manifest.get("backend", "unknown")) for r in [*a, *b]}
  )
  for x, y in itertools.combinations(backends, 2):
    reason = baseline_lib.backend_mismatch_reason(
        x, y, allow_unknown=allow_unknown_backend
    )
    if reason:
      return reason
  for field in _TOPOLOGY_FIELDS:
    va = {r.manifest.get(field) for r in a}
    vb = {r.manifest.get(field) for r in b}
    if len(va) > 1 or len(vb) > 1:
      return (
          f"heterogeneous {field} within an arm:"
          f" {sorted(map(str, va))} vs {sorted(map(str, vb))}"
      )
    if va != vb:
      return (
          f"{field} differs: {sorted(map(str, va))} vs {sorted(map(str, vb))}"
      )
  pva = {
      str(r.manifest.get("platform_version", ""))
      for r in a
      if r.manifest.get("platform_version")
  }
  pvb = {
      str(r.manifest.get("platform_version", ""))
      for r in b
      if r.manifest.get("platform_version")
  }
  if pva and pvb and (len(pva) > 1 or len(pvb) > 1 or pva != pvb):
    return f"platform_version differs: {sorted(pva)} vs {sorted(pvb)}"
  return None


def identity_key(record: RunRecord, ignore_options: Iterable[str] = ()) -> str:
  """Returns the key two arms' records are matched on.

  When `ignore_options` is set, strips those fields while preserving the
  generator prefix so two generators with identical options do not collide.

  Args:
    record: RunRecord whose matching key should be computed.
    ignore_options: Option field names to ignore when pairing arms.

  Returns:
    Stable pairing key string.
  """
  ignored = set(ignore_options)
  if not ignored:
    return record.benchmark
  generator_prefix = record.benchmark.rsplit("_", 1)[0]
  options = {k: v for k, v in record.options.items() if k not in ignored}
  return json.dumps(
      [generator_prefix, options, record.checkpoint_config, record.mesh],
      sort_keys=True,
  )


@dataclasses.dataclass(frozen=True)
class Row:
  """One metric of one benchmark, compared across two arms."""

  benchmark: str
  metric: str
  median_a: float
  median_b: float
  delta_pct: float | None  # None when the first arm's median is 0.
  noise_a_pct: float | None
  noise_b_pct: float | None
  n_a: int
  n_b: int
  changed: bool  # Non-overlapping [min, max] ranges with >= 2 samples per arm.
  direction: str = metric_contract.MetricDirection.NEUTRAL.value
  verdict: str = "within noise"


@dataclasses.dataclass(frozen=True)
class Comparison:
  rows: list[Row]
  only_in_a: list[str]
  only_in_b: list[str]


def _noise_pct(values: Sequence[float], median: float) -> float | None:
  if median == 0:
    return None
  return 100.0 * max(abs(v - median) for v in values) / abs(median)


def reduce_host_values(
    values: Sequence[float],
    metric_key: str,
    host_aggregation: str = "contract",
) -> float:
  """Reduces one repeat's per-host values using `metric_contract.host_reduction`.

  Single shared reduction function used by `compare`, `PreemptionController`,
  and external ledgers so they always aggregate multi-host repeats identically.

  Args:
    values: Non-empty sequence of per-host metric values for one repeat.
    metric_key: Metric key used to look up the contract reduction.
    host_aggregation: Reserved selector (defaults to `"contract"`).

  Returns:
    Reduced repeat scalar float.
  """
  del host_aggregation
  reduction = metric_contract.host_reduction(metric_key)
  if reduction == metric_contract.HostReduction.SUM:
    return float(sum(values))
  if reduction == metric_contract.HostReduction.MAX:
    return float(max(values))
  if reduction == metric_contract.HostReduction.MIN:
    return float(min(values))
  return float(statistics.fmean(values))


def check_regression(
    baseline_value: float,
    candidate_samples: Sequence[float],
    metric_key: str,
    *,
    max_regression_pct: float,
    require_non_overlapping: bool = True,
) -> tuple[bool, float | None]:
  """Evaluates whether `candidate_samples` regressed past `max_regression_pct`.

  Shared between A/B checks and `PreemptionController` so both apply the exact
  same direction and range-separation rule.

  Args:
    baseline_value: Reference metric value from the baseline arm.
    candidate_samples: Candidate repeat values.
    metric_key: Metric key used to look up optimization direction.
    max_regression_pct: Allowed regression percentage threshold.
    require_non_overlapping: Require every candidate sample to cross threshold.

  Returns:
    `(is_regressed, regression_pct)` where `regression_pct` is positive when
    worse than baseline, or `(False, None)` if baseline is 0 or direction is
    neutral.
  """
  if not candidate_samples or baseline_value == 0:
    return False, None
  direction = metric_contract.metric_direction(metric_key)
  med = float(statistics.median(candidate_samples))
  if direction == metric_contract.MetricDirection.LOWER_IS_BETTER:
    regression_pct = 100.0 * (med - baseline_value) / abs(baseline_value)
    threshold = baseline_value * (1.0 + max_regression_pct / 100.0)
    separated = (
        not require_non_overlapping or min(candidate_samples) > threshold
    )
  elif direction == metric_contract.MetricDirection.HIGHER_IS_BETTER:
    regression_pct = 100.0 * (baseline_value - med) / abs(baseline_value)
    threshold = baseline_value * (1.0 - max_regression_pct / 100.0)
    separated = (
        not require_non_overlapping or max(candidate_samples) < threshold
    )
  else:
    return False, None
  return (regression_pct > max_regression_pct and separated), regression_pct


def _samples(
    records: Iterable[RunRecord],
    skip_first_repeat: bool,
    ignore_options: Iterable[str],
    host_aggregation: str,
) -> tuple[dict[str, dict[str, list[float]]], dict[str, str]]:
  """Collects per-(benchmark, metric) samples, aggregating across hosts per repeat."""
  names: dict[str, str] = {}
  if host_aggregation == "none":
    pooled: dict[str, dict[str, list[float]]] = {}
    for r in records:
      if r.error is not None or (skip_first_repeat and r.repeat == 0):
        continue
      key = identity_key(r, ignore_options)
      names.setdefault(key, r.benchmark)
      for metric, value in r.metrics.items():
        pooled.setdefault(key, {}).setdefault(metric, []).append(float(value))
    return pooled, names

  # Group hosts belonging to the same (benchmark, run, repeat).
  # Uses `run_id` when present; otherwise assigns a sequential occurrence index
  # per `(key, process_index, repeat)` so multi-dir runs without `run_id`
  # stay aligned across hosts.
  occ_counts: dict[tuple[str, int, int], int] = collections.defaultdict(int)
  grouped: dict[str, dict[str, dict[tuple[Any, ...], list[float]]]] = {}
  for r in records:
    if r.error is not None or (skip_first_repeat and r.repeat == 0):
      continue
    key = identity_key(r, ignore_options)
    names.setdefault(key, r.benchmark)
    if r.run_id is not None:
      group_id: tuple[Any, ...] = (r.run_id, r.repeat)
    else:
      occ = occ_counts[(key, r.process_index, r.repeat)]
      occ_counts[(key, r.process_index, r.repeat)] = occ + 1
      group_id = ("__anon__", occ, r.repeat)
    for metric, value in r.metrics.items():
      grouped.setdefault(key, {}).setdefault(metric, {}).setdefault(
          group_id, []
      ).append(float(value))

  samples: dict[str, dict[str, list[float]]] = {}
  for key, metric_groups in grouped.items():
    for metric, repeat_map in metric_groups.items():
      samples.setdefault(key, {})[metric] = [
          reduce_host_values(host_vals, metric, host_aggregation)
          for host_vals in repeat_map.values()
      ]
  return samples, names


def _classify_verdict(
    metric: str,
    delta_pct: float | None,
    n_a: int,
    n_b: int,
    changed: bool,
) -> str:
  """Classifies an A/B comparison row verdict using the metric contract."""
  if min(n_a, n_b) < 2:
    return "insufficient samples"
  if not changed:
    return "within noise"
  if delta_pct is None:
    return "changed"
  regressed = metric_contract.is_regression(metric, delta_pct)
  if regressed is None:
    return "changed"
  return "regressed" if regressed else "improved"


def compare(
    a: Sequence[RunRecord],
    b: Sequence[RunRecord],
    *,
    metric_patterns: Sequence[str] = (),
    skip_first_repeat: bool = False,
    ignore_options: Sequence[str] = (),
    host_aggregation: str = "contract",
) -> Comparison:
  """Compares every (benchmark, metric) present in both arms.

  Args:
    a: Records of the first (baseline) arm.
    b: Records of the second arm.
    metric_patterns: Regexes (`re.search`) selecting metric keys; empty selects
      all.
    skip_first_repeat: Whether to drop repeat 0 (process warm-up).
    ignore_options: Option fields left out when matching runs.
    host_aggregation: How to combine multi-host values within one repeat:
      `"contract"` (default; uses `metric_contract.host_reduction` — sum for
      additive bytes/counts, max for lower-is-better latency/peak/ratios, min
      for higher-is-better throughput/rates, mean for neutral) or `"none"` (pool
      raw host samples).

  Returns:
    The rows, sorted by benchmark then metric, and the benchmarks found in
    only one arm.
  """
  if host_aggregation not in _VALID_HOST_AGGREGATIONS:
    raise ValueError(
        f"Invalid host_aggregation {host_aggregation!r}; expected one of"
        f" {sorted(_VALID_HOST_AGGREGATIONS)}."
    )
  sa, names_a = _samples(a, skip_first_repeat, ignore_options, host_aggregation)
  sb, names_b = _samples(b, skip_first_repeat, ignore_options, host_aggregation)
  patterns = [re.compile(p) for p in metric_patterns]
  rows = []
  for key in sorted(set(sa) & set(sb), key=lambda k: names_a[k]):
    for metric in sorted(set(sa[key]) & set(sb[key])):
      if patterns and not any(p.search(metric) for p in patterns):
        continue
      va, vb = sa[key][metric], sb[key][metric]
      ma, mb = statistics.median(va), statistics.median(vb)
      delta_pct = 100.0 * (mb - ma) / abs(ma) if ma else None
      non_overlapping = max(vb) < min(va) or min(vb) > max(va)
      changed = min(len(va), len(vb)) >= 2 and non_overlapping
      direction = metric_contract.metric_direction(metric).value
      verdict = _classify_verdict(metric, delta_pct, len(va), len(vb), changed)
      rows.append(
          Row(
              benchmark=names_a[key],
              metric=metric,
              median_a=ma,
              median_b=mb,
              delta_pct=delta_pct,
              noise_a_pct=_noise_pct(va, ma),
              noise_b_pct=_noise_pct(vb, mb),
              n_a=len(va),
              n_b=len(vb),
              changed=changed,
              direction=direction,
              verdict=verdict,
          )
      )
  return Comparison(
      rows=rows,
      only_in_a=sorted(names_a[k] for k in set(sa) - set(sb)),
      only_in_b=sorted(names_b[k] for k in set(sb) - set(sa)),
  )


def _pct(value: float | None) -> str:
  return "n/a" if value is None else f"{value:+.1f}%"


def _noise(value: float | None) -> str:
  return "n/a" if value is None else f"{value:.1f}%"


def format_markdown(comparison: Comparison) -> str:
  """Renders a `Comparison` as one Markdown table per benchmark."""
  lines = []
  current = None
  for r in comparison.rows:
    if r.benchmark != current:
      current = r.benchmark
      lines += [
          f"\n### {current}\n",
          (
              "| metric | A (median) | B (median) | delta | noise A | noise B |"
              " n A/B | verdict |"
          ),
          "| :-- | --: | --: | --: | --: | --: | --: | :-- |",
      ]
    lines.append(
        f"| {r.metric} | {r.median_a:.4g} | {r.median_b:.4g} |"
        f" {_pct(r.delta_pct)} | {_noise(r.noise_a_pct)} |"
        f" {_noise(r.noise_b_pct)} | {r.n_a}/{r.n_b} |"
        f" {r.verdict} |"
    )
  if comparison.only_in_a or comparison.only_in_b:
    lines.append(
        f"\nOnly in A: {comparison.only_in_a}\nOnly in B:"
        f" {comparison.only_in_b}"
    )
  return "\n".join(lines)
