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

"""MetricsManager — aggregates benchmark metrics and writes the TB summary."""

import collections
from collections.abc import Sequence
import dataclasses
import math
from typing import Any

from absl import logging
from clu import metric_writers
from etils import epath
import numpy as np
from orbax.checkpoint._src.testing.benchmarks.core import inventory as inventory_lib
from orbax.checkpoint._src.testing.benchmarks.core import live_control
from orbax.checkpoint._src.testing.benchmarks.core import markdown_cards
from orbax.checkpoint._src.testing.benchmarks.core import metric as metric_lib
from orbax.checkpoint._src.testing.benchmarks.core import multihost
from orbax.checkpoint._src.testing.benchmarks.core import results as results_lib
from orbax.checkpoint._src.testing.benchmarks.core import run_manifest as run_manifest_lib


def _is_finite_number(value: Any) -> bool:
  """Returns True for finite int/float values (excluding bool)."""
  return (
      isinstance(value, (int, float))
      and not isinstance(value, bool)
      and math.isfinite(value)
  )


# Type aliases for cross-host metric aggregation
MetricStats = dict[
    str, float
]  # stat_name -> value (e.g. {"mean": 1.5, "max": 2.0})
BenchmarkSummary = dict[str, MetricStats]  # metric_key -> MetricStats
# Host name (host_<index>) -> metric -> mean, gathered on the primary host.
PerHostMeans = dict[str, dict[str, float]]


def _per_host_means(
    results: list[tuple[metric_lib.Metrics, Exception | None]],
) -> dict[str, list[Any]]:
  """Returns this host's mean of each numeric metric over its successful runs.

  Args:
    results: This host's (Metrics, error) tuples for a benchmark.

  Returns:
    {"keys": sorted metric keys, "means": the matching means}.
  """
  collector: dict[str, list[float]] = collections.defaultdict(list)
  for m, error in results:
    if error is None:
      for k, (v, _) in m.results.items():
        if _is_finite_number(v):
          collector[k].append(float(v))
  keys = sorted(collector)
  return {"keys": keys, "means": [float(np.mean(collector[k])) for k in keys]}


def _summary_aggregates(
    per_host_matrix: np.ndarray, keys: list[str]
) -> BenchmarkSummary:
  """Computes per-metric max/min/mean (p50/p99 with >1 host) across hosts.

  NaN entries (a host that didn't report a key) are dropped per column, so
  primary-only events still aggregate from the hosts that did report. "max" is
  the MLPerf-honest headline (slowest rank for time, smallest for throughput —
  callers translate per metric).

  Args:
    per_host_matrix: (host_count, metric_count) values; NaN where unreported.
    keys: Metric keys, one per matrix column.

  Returns:
    Metric key -> {stat: value}; empty if the matrix or keys are empty.
  """
  if per_host_matrix.size == 0 or len(keys) == 0:
    return {}
  out: dict[str, dict[str, float]] = {}
  for j, key in enumerate(keys):
    column = per_host_matrix[:, j]
    column = column[~np.isnan(column)]
    if column.size == 0:
      continue
    entry = {
        "max": float(np.max(column)),
        "min": float(np.min(column)),
        "mean": float(np.mean(column)),
    }
    if column.size > 1:
      entry["p50"] = float(np.percentile(column, 50))
      entry["p99"] = float(np.percentile(column, 99))
    out[key] = entry
  return out


@dataclasses.dataclass
class AggregatedStats:
  """Statistics aggregated over multiple benchmark repetitions.

  Attributes:
    mean: Mean value.
    std: Standard deviation.
    min: Minimum value.
    max: Maximum value.
    count: Number of values aggregated.
  """

  mean: float
  std: float
  min: float
  max: float
  count: int


def _slice_namespace(d: dict[str, Any], name: str) -> dict[str, Any]:
  """Returns entries of `d` keyed `{name}::{key}`, stripped to `{key}`."""
  prefix = f"{name}::"
  return {k[len(prefix) :]: v for k, v in d.items() if k.startswith(prefix)}


def _slice_per_host(
    per_host_values: list[tuple[int, dict[str, float]]], name: str
) -> list[tuple[int, dict[str, float]]]:
  """Per-host values for one capture name, with the `{name}::` prefix stripped."""
  return [(idx, _slice_namespace(vals, name)) for idx, vals in per_host_values]


class MetricsManager:
  """Manages metrics aggregation and reporting for a test suite.

  This class collects metrics from multiple benchmark runs and repetitions,
  computes aggregate statistics (mean, std, min, max), generates a
  human-readable report for logging, and exports metrics to TensorBoard
  if configured.
  """

  def __init__(
      self,
      name: str,
      num_repeats: int,
      tensorboard_dir: epath.Path | None = None,
      enable_per_host_metrics: bool = True,
      results_dir: epath.Path | None = None,
      run_id: str | None = None,
      result_sinks: Sequence[live_control.ResultSink] = (),
  ):
    """Initializes the MetricsManager.

    Args:
      name: The name of the test suite.
      num_repeats: The number of repetitions for each benchmark configuration.
      tensorboard_dir: The directory to write TensorBoard events to. If None,
        metrics will not be written to TensorBoard during the run.
      enable_per_host_metrics: When True, every process opens its own writer at
        <tensorboard_dir>/<benchmark>/host_<idx>/ so per-host scalars are
        visible in the TB Scalars view as sibling runs. When False, only the
        primary host writes (legacy behavior).
      results_dir: If set, every host writes one run record per run to
        `<results_dir>/host_<idx>.jsonl` (`results.RunRecord`).
      run_id: Optional run identifier attached to emitted `RunRecord`s.
      result_sinks: Optional OSS sinks receiving `on_record` on every host.
    """
    self._name = name
    self._num_repeats = num_repeats
    self._runs: dict[str, list[tuple[metric_lib.Metrics, Exception | None]]] = (
        collections.defaultdict(list)
    )
    self._benchmark_options: dict[str, Any] = {}
    self._checkpoint_configs: dict[str, Any] = {}
    self._tensorboard_dir = tensorboard_dir
    self._enable_per_host_metrics = enable_per_host_metrics
    self._results_dir = results_dir
    self._run_id = run_id
    self._result_sinks = list(result_sinks)
    self._record_writer: results_lib.RecordWriter | None = None
    self._writers: dict[str, Any] = {}
    # Suite-level: first non-None inventory per benchmark wins.
    self._inventories: dict[str, Any] = {}
    # Cross-host metric aggregate per benchmark; filled by the primary during
    # generate_report's gather, read by baseline capture/compare.
    self._cross_host_aggregates: dict[str, BenchmarkSummary] = {}
    # Captured once so the manifest reflects the reported run, not the machine
    # state at generate_report time.
    self._suite_run_manifest = run_manifest_lib.capture_run_manifest()

  @property
  def run_manifest(self) -> run_manifest_lib.RunManifest:
    """The environment snapshot captured once when this manager was created."""
    return self._suite_run_manifest

  def set_run_id(self, run_id: str | None) -> None:
    """Sets the shared run identifier attached to emitted `RunRecord`s."""
    self._run_id = run_id

  def add_result(
      self,
      benchmark_name: str,
      metrics: metric_lib.Metrics,
      *,
      benchmark_options: Any | None = None,
      checkpoint_config: Any | None = None,
      error: Exception | None = None,
      inventory: Any | None = None,
      mesh: Any | None = None,
  ):
    """Adds metrics from a single benchmark run/repetition.

    Args:
      benchmark_name: The name of the benchmark configuration.
      metrics: The Metrics object containing results for this run.
      benchmark_options: The BenchmarkOptions used for this run.
      checkpoint_config: The CheckpointConfig used for this run.
      error: An exception if the run failed, otherwise None.
      inventory: Optional post-save CheckpointInventory; the first non-None
        provided per benchmark wins (subsequent repeats overwrite the same
        target dir, so the inventory is invariant across repeats).
      mesh: The benchmark's mesh, recorded in the run record.
    """
    if inventory is not None and benchmark_name not in self._inventories:
      self._inventories[benchmark_name] = inventory
    if inventory is not None and error is None:
      inv_metrics = inventory_lib.inventory_to_metrics(inventory)
      for key, val_unit in inv_metrics.items():
        metrics.results.setdefault(f"inventory::{key}", val_unit)

    self._runs[benchmark_name].append((metrics, error))
    if benchmark_name not in self._benchmark_options:
      self._benchmark_options[benchmark_name] = benchmark_options
    if benchmark_name not in self._checkpoint_configs:
      self._checkpoint_configs[benchmark_name] = checkpoint_config

    repeat_index = len(self._runs[benchmark_name]) - 1
    if self._tensorboard_dir:
      self._write_result_to_tensorboard(
          benchmark_name,
          metrics,
          error,
          repeat_index,
      )
    if self._results_dir or self._result_sinks:
      self._emit_run_record(
          benchmark_name,
          metrics,
          repeat_index,
          benchmark_options=benchmark_options,
          checkpoint_config=checkpoint_config,
          error=error,
          mesh=mesh,
      )

  def _emit_run_record(
      self,
      benchmark_name: str,
      metrics: metric_lib.Metrics,
      repeat: int,
      *,
      benchmark_options: Any | None,
      checkpoint_config: Any | None,
      error: Exception | None,
      mesh: Any | None,
  ) -> None:
    """Writes one run record for this host and notifies registered sinks."""
    record = results_lib.RunRecord(
        suite=self._name,
        benchmark=benchmark_name,
        repeat=repeat,
        process_index=multihost.get_process_index(),
        options=results_lib.to_plain(benchmark_options) or {},
        checkpoint_config=results_lib.to_plain(checkpoint_config),
        mesh=results_lib.mesh_identity(mesh),
        manifest=results_lib.to_plain(self._suite_run_manifest) or {},
        metrics={
            key: float(value)
            for key, (value, _) in metrics.results.items()
            if _is_finite_number(value)
        },
        error=None if error is None else repr(error)[:1000],
        run_id=self._run_id,
    )
    if self._results_dir is not None:
      if self._record_writer is None:
        self._record_writer = results_lib.RecordWriter(
            self._results_dir, multihost.get_process_index()
        )
      self._record_writer.add(record)
    for sink in self._result_sinks:
      try:
        sink.on_record(record)
      except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning(
            "ResultSink.on_record failed (%s): %s", type(sink).__name__, e
        )

  def benchmark_metric_samples(
      self, benchmark_name: str
  ) -> dict[str, list[float]]:
    """Returns this host's successful repeat samples per metric key."""
    samples: dict[str, list[float]] = collections.defaultdict(list)
    for metrics, error in self._runs.get(benchmark_name, ()):
      if error is not None:
        continue
      for key, (value, _) in metrics.results.items():
        if _is_finite_number(value):
          samples[key].append(float(value))
    return dict(samples)

  def _get_writer(self, benchmark_name: str) -> Any:
    """Gets or creates the cached per-benchmark TensorBoard writer.

    Per-host mode opens a writer per process at <benchmark>/host_<idx>/;
    legacy mode writes only from the primary host.

    Args:
      benchmark_name: The benchmark whose writer is fetched.

    Returns:
      The cached or newly created writer.
    """
    if benchmark_name in self._writers:
      return self._writers[benchmark_name]

    host_idx = multihost.get_process_index()
    if self._enable_per_host_metrics:
      # clu plants events at <logdir>/<collection>/, so the host suffix goes in
      # the collection to keep the layout flat at <benchmark>/host_<idx>/.
      writer = metric_writers.create_default_writer(
          self._tensorboard_dir,
          collection=f"{benchmark_name}/host_{host_idx}",
      )
    else:
      writer = metric_writers.create_default_writer(
          self._tensorboard_dir,
          just_logging=host_idx != 0,
          collection=benchmark_name,
      )
    self._writers[benchmark_name] = writer
    return writer

  def _write_result_to_tensorboard(
      self,
      benchmark_name: str,
      metrics: metric_lib.Metrics,
      error: Exception | None,
      step: int,
  ):
    """Writes a single result to TensorBoard."""
    writer = self._get_writer(benchmark_name)
    # One write_* call per kind: clu writes the event file after every call,
    # which on GCS re-uploads the whole file.
    if error is None:
      scalars: dict[str, float] = {}
      texts: dict[str, str] = {}
      for key, (value, _) in metrics.results.items():
        # Keys are "{name}::{section}/{leaf}"; render the name namespace as a TB
        # group so a benchmark's per-name scalars stay visible per host.
        tag = key.replace("::", "/")
        if _is_finite_number(value):
          scalars[tag] = float(value)
        else:
          texts[tag] = str(value)
      if scalars:
        writer.write_scalars(step=step, scalars=scalars)
      if texts:
        writer.write_texts(step=step, texts=texts)
    else:
      tag = "error"
      writer.write_texts(step=step, texts={tag: f"<pre>{repr(error)}</pre>"})

    # Config/HParams/aggregated_metrics are suite-level cards written once to
    # __summary__, so per-host writers carry scalars only.
    writer.flush()

  def _aggregate_metrics(
      self, results: list[tuple[metric_lib.Metrics, Exception | None]]
  ) -> tuple[dict[str, AggregatedStats], dict[str, str]]:
    """Computes aggregate stats (mean, std, etc.) for successful runs.

    Args:
      results: A list of (Metrics, error) tuples for a benchmark configuration.

    Returns:
      A tuple containing:
        - A dict mapping metric keys to AggregatedStats.
        - A dict mapping metric keys to their units.
    """
    metrics_collector = collections.defaultdict(list)
    metric_units = {}
    for metrics, error in results:
      if error is None:
        for key, (value, unit) in metrics.results.items():
          if _is_finite_number(value):
            metrics_collector[key].append(float(value))
            metric_units[key] = unit

    aggregated_stats_dict = {}
    for key, values in metrics_collector.items():
      aggregated_stats_dict[key] = AggregatedStats(
          mean=np.mean(values),
          std=np.std(values),
          min=np.min(values),
          max=np.max(values),
          count=len(values),
      )
    return aggregated_stats_dict, metric_units

  def mean_metrics(self, benchmark_name: str) -> dict[str, float]:
    """Returns each metric's mean across a benchmark's successful repeats.

    Args:
      benchmark_name: The benchmark configuration to aggregate.

    Returns:
      Mapping of metric key to its mean value over the successful repeats.
    """
    stats, _ = self._aggregate_metrics(self._runs[benchmark_name])
    return {key: float(value.mean) for key, value in stats.items()}

  def cross_host_aggregates(
      self, benchmark_name: str
  ) -> BenchmarkSummary | None:
    """Returns the cross-host metric aggregate for a benchmark, if gathered.

    Populated on the primary host during generate_report when a TensorBoard
    dir is configured; None otherwise.

    Args:
      benchmark_name: The benchmark to look up.

    Returns:
      Metric key -> {stat: value} across hosts, or None if not gathered.
    """
    return self._cross_host_aggregates.get(benchmark_name)

  def _count_runs(self) -> tuple[int, int, int]:
    total = passed = failed = 0
    for _, results in self._runs.items():
      total += len(results)
      for _, error in results:
        if error is None:
          passed += 1
        else:
          failed += 1
    return total, passed, failed

  def _format_stats_lines(
      self,
      aggregated_stats_dict: dict[str, AggregatedStats],
      metric_units: dict[str, str],
      indent: str,
  ) -> list[str]:
    """Formats aggregated stats into human-readable report lines."""
    lines = []
    for key, stats in aggregated_stats_dict.items():
      unit = metric_units[key]
      lines.append(
          f"{indent}{key}: {stats.mean:.4f} +/- {stats.std:.4f} {unit} (min:"
          f" {stats.min:.4f}, max: {stats.max:.4f}, n={stats.count})"
      )
    return lines

  def _format_aggregated_report_section(self) -> list[str]:
    """Builds the per-benchmark aggregated-metrics section of the report."""
    lines = ["\n" + "-" * 80, "--- Aggregated Metrics per Benchmark ---"]
    for benchmark_name, results in self._runs.items():
      if not results:
        continue
      lines.append(f"\nBenchmark: {benchmark_name}")
      aggregated_stats_dict, metric_units = self._aggregate_metrics(results)
      if not aggregated_stats_dict:
        lines.append("  No successful runs to aggregate.")
        continue
      lines.extend(
          self._format_stats_lines(aggregated_stats_dict, metric_units, "  ")
      )
    return lines

  def _format_failed_runs_section(self) -> list[str]:
    lines = ["\n" + "-" * 80, "--- Failed Runs ---"]
    for _, results in self._runs.items():
      for metrics, error in results:
        if error is None:
          continue
        error_repr = repr(error)
        # Limit error length to avoid flooding logs.
        if len(error_repr) > 1000:
          error_repr = error_repr[:1000] + "..."
        lines.append(f"Test: {metrics.name}, Error: {error_repr}")
    return lines

  def _write_aggregated_to_tensorboard(self) -> None:
    """Writes each benchmark's aggregated metrics to TensorBoard as text."""
    logging.info("Writing aggregated metrics to TensorBoard...")
    for benchmark_name, results in self._runs.items():
      self._aggregate_and_write_summary(benchmark_name, results)
    for w in self._writers.values():
      w.flush()
      w.close()
    self._writers.clear()
    logging.info("Finished writing metrics to TensorBoard.")

  def generate_report(self) -> None:
    """Generates a final string report containing aggregated metrics.

    And exports aggregated metrics to TensorBoard if configured.
    """
    title = f" Test Suite Report: {self._name} "
    report_lines = [f"\n{title:=^80}"]
    total_runs, passed_runs, failed_runs = self._count_runs()
    report_lines.append(f"Total benchmark configurations: {len(self._runs)}")
    report_lines.append(
        f"Total runs ({self._num_repeats} repeats): {total_runs}, Passed:"
        f" {passed_runs}, Failed: {failed_runs}"
    )
    if self._num_repeats > 1:
      report_lines.extend(self._format_aggregated_report_section())
    if failed_runs > 0:
      report_lines.extend(self._format_failed_runs_section())
    report_lines.append("\n" + "=" * 80)
    logging.info("\n".join(report_lines))
    if self._tensorboard_dir:
      self._write_aggregated_to_tensorboard()

  def _aggregate_and_write_summary(
      self,
      benchmark_name: str,
      results: list[tuple[metric_lib.Metrics, Exception | None]],
  ) -> None:
    """Gathers per-host means and writes the cross-host __summary__ run.

    Each host sends its means to the primary host through the jax.distributed
    key-value store; the primary host unions the keys, computes max/min/mean
    (p50/p99 with >1 host), and
    writes the summary scalars and cards. "max" is the MLPerf-shape headline
    (slowest rank for time, smallest for throughput — callers pick the relevant
    column).

    Args:
      benchmark_name: The benchmark being summarized.
      results: The (Metrics, error) tuples for that benchmark.
    """
    if self._tensorboard_dir is None:
      return
    barrier_name = f"metrics:summary:{benchmark_name}"
    gathered = multihost.gather_on_primary(
        barrier_name, _per_host_means(results)
    )
    per_host_means: PerHostMeans = {
        f"host_{index}": dict(zip(means["keys"], means["means"]))
        for index, means in enumerate(gathered or [])
    }
    if multihost.get_process_index() == 0:
      aggregates = self._gather_cross_host_aggregates(per_host_means)
      if aggregates:
        self._cross_host_aggregates[benchmark_name] = aggregates
        per_host_values = self._gather_per_host_values(per_host_means)
        self._write_summary_cards(
            benchmark_name, results, aggregates, per_host_values
        )
    # Final barrier so non-primaries don't exit while the primary writes —
    # otherwise the coordinator marks them gone and the shutdown barrier fails.
    multihost.sync_global_processes(f"metrics:summary-done:{benchmark_name}")

  def _gather_cross_host_aggregates(
      self, per_host_means: PerHostMeans
  ) -> BenchmarkSummary:
    """Aggregates the hosts' means across hosts.

    Keys absent on some hosts become NaN, so primary-only events (e.g.
    metadata_write_s) still aggregate from the hosts that reported them.

    Args:
      per_host_means: The hosts' means, gathered on the primary host.

    Returns:
      Metric key -> aggregate stats, or empty if no host reported a metric.
    """
    per_host = list(per_host_means.values())
    if not per_host:
      return {}
    union_keys = sorted(set().union(*(d.keys() for d in per_host)))
    matrix = np.full((len(per_host), len(union_keys)), np.nan, dtype=np.float64)
    for i, d in enumerate(per_host):
      for j, key in enumerate(union_keys):
        if key in d:
          matrix[i, j] = d[key]
    return _summary_aggregates(matrix, union_keys)

  def _gather_per_host_values(
      self, per_host_means: PerHostMeans
  ) -> list[tuple[int, dict[str, float]]]:
    """Returns the hosts' means as (host_index, metric->mean) pairs.

    Keeps the per-host values for the at-a-glance card instead of collapsing
    them across hosts.

    Args:
      per_host_means: The hosts' means, gathered on the primary host.

    Returns:
      (host_index, metric->mean) per host, sorted by host index.
    """
    out: list[tuple[int, dict[str, float]]] = []
    for name, means in per_host_means.items():
      try:
        idx = int(name.split("_", 1)[1])
      except ValueError:
        continue
      out.append((idx, means))
    out.sort(key=lambda item: item[0])
    return out

  def _write_config_and_hparams(self, writer: Any, benchmark_name: str) -> None:
    """Writes the configuration text card and HParams for a benchmark.

    Args:
      writer: The TensorBoard writer to emit to.
      benchmark_name: The benchmark whose options/config are rendered.
    """
    benchmark_options = self._benchmark_options.get(benchmark_name)
    if benchmark_options is None:
      return
    opt_dict = results_lib.as_dict(benchmark_options)
    if opt_dict is not None:
      writer.write_texts(
          step=0,
          texts={
              "configuration": markdown_cards.render_configuration(
                  benchmark_name,
                  opt_dict,
                  results_lib.as_dict(
                      self._checkpoint_configs.get(benchmark_name)
                  ),
              )
          },
      )
    hparams_dict = markdown_cards.options_to_hparams(benchmark_options)
    if hparams_dict:
      writer.write_hparams(hparams_dict)

  def _write_summary_cards(
      self,
      benchmark_name: str,
      results: list[tuple[metric_lib.Metrics, Exception | None]],
      aggregates: BenchmarkSummary,
      per_host_values: list[tuple[int, dict[str, float]]],
  ) -> None:
    """Writes the __summary__ run: aggregate scalars, text cards, and HParams.

    One at-a-glance + aggregated-metrics card per distinct operation name — a
    name is a `measure()` block name, and its metrics are keyed `{name}::{tag}`
    (`at_a_glance/<name>`, `aggregated_metrics/<name>`). Per-host mode opens a
    sibling __summary__ writer; legacy mode reuses the single writer.

    Args:
      benchmark_name: The benchmark being summarized.
      results: The (Metrics, error) tuples for that benchmark.
      aggregates: Cross-host aggregate stats per metric key, keyed
        `{name}::{tag}`.
      per_host_values: (host_index, metric->mean) per host for the glance cards.
    """
    assert self._tensorboard_dir is not None
    if self._enable_per_host_metrics:
      writer = metric_writers.create_default_writer(
          self._tensorboard_dir,
          collection=f"{benchmark_name}/__summary__",
      )
      owned = True
    else:
      writer = self._get_writer(benchmark_name)
      owned = False
    try:
      # Aggregate scalars only — TB's Distributions/Histograms views plot over
      # a step axis and collapse to empty at step 0, so histograms are skipped.
      # Keys carry a `name::` namespace; render it as a `/` group. One call for
      # all of them: clu writes the event file after every write_* call.
      scalars = {}
      for key, stats in aggregates.items():
        tag = key.replace("::", "/")
        for stat, v in stats.items():
          scalars[f"{tag}_{stat}"] = v
      if scalars:
        writer.write_scalars(step=0, scalars=scalars)

      self._write_config_and_hparams(writer, benchmark_name)
      stats_dict, units_dict = self._aggregate_metrics(results)
      inventory = self._inventories.get(benchmark_name)

      cards: dict[str, str] = {}
      names = sorted({k.split("::", 1)[0] for k in aggregates if "::" in k})
      for name in names:
        cards[f"at_a_glance/{name}"] = markdown_cards.render_glance_card(
            f"{benchmark_name} · {name}",
            _slice_namespace(aggregates, name),
            _slice_per_host(per_host_values, name),
            inventory,
            self._suite_run_manifest,
        )
        cards[f"aggregated_metrics/{name}"] = (
            markdown_cards.render_aggregated_metrics(
                f"{benchmark_name} · {name}",
                _slice_namespace(stats_dict, name),
                _slice_namespace(units_dict, name),
            )
        )

      if cards:
        writer.write_texts(step=0, texts=cards)
      writer.flush()
    finally:
      if owned:
        writer.close()
