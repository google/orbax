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

"""Machine-readable metric contract mapping Orbax improvements to metrics.

Single source of truth shared by:
- `core/results.py` and `ab_compare.py` (metric direction for worst-host
  aggregation and improved/regressed verdicts),
- `core/live_control.py` (`PreemptionController` regression rules), and
- Orbax MCP `advise_benchmark` tool.
"""

from __future__ import annotations

import dataclasses
import enum
import re
from typing import Any


class MetricDirection(str, enum.Enum):
  """Whether lower or higher values represent an improvement."""

  LOWER_IS_BETTER = "lower_is_better"
  HIGHER_IS_BETTER = "higher_is_better"
  NEUTRAL = "neutral"


# Pattern -> direction rules checked against the metric leaf (after `::`).
_DIRECTION_RULES: tuple[tuple[re.Pattern[str], MetricDirection], ...] = (
    (re.compile(r"^4_throughput/"), MetricDirection.HIGHER_IS_BETTER),
    (re.compile(r"_gbps$"), MetricDirection.HIGHER_IS_BETTER),
    (
        re.compile(r"^5_inventory/compression_ratio$"),
        MetricDirection.HIGHER_IS_BETTER,
    ),
    (re.compile(r"^8_jax/cache_hit_rate$"), MetricDirection.HIGHER_IS_BETTER),
    (re.compile(r"^8_jax/cache_hits_count$"), MetricDirection.HIGHER_IS_BETTER),
    (
        re.compile(r"^8_jax/compile_time_saved_s$"),
        MetricDirection.HIGHER_IS_BETTER,
    ),
    (re.compile(r"^0_basics/time_s$"), MetricDirection.LOWER_IS_BETTER),
    (
        re.compile(r"^0_basics/host_rss_diff_mb$"),
        MetricDirection.LOWER_IS_BETTER,
    ),
    (re.compile(r"^2_save_breakdown/.*_s$"), MetricDirection.LOWER_IS_BETTER),
    (re.compile(r"^3_load_breakdown/.*_s$"), MetricDirection.LOWER_IS_BETTER),
    (re.compile(r"^7_overhead/.*_s$"), MetricDirection.LOWER_IS_BETTER),
    (
        re.compile(
            r"^7_memory/(host_rss_peak|tracemalloc_peak|device_hbm_|host_ram_|read_amplification|over_read_)"
        ),
        MetricDirection.LOWER_IS_BETTER,
    ),
    (
        re.compile(
            r"^5_inventory/(on_disk_total_bytes|file_count|small_file_|metadata_)"
        ),
        MetricDirection.LOWER_IS_BETTER,
    ),
    (re.compile(r"^6_io/"), MetricDirection.LOWER_IS_BETTER),
    (
        re.compile(r"^8_jax/(cache_misses_count|cache_retrieval_s)$"),
        MetricDirection.LOWER_IS_BETTER,
    ),
)


class HostReduction(str, enum.Enum):
  """How per-host samples within one repeat combine across hosts."""

  MAX = "max"
  MIN = "min"
  MEAN = "mean"
  SUM = "sum"


# Additive per-host byte/count metrics that sum across hosts within a repeat.
_SUM_REDUCTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^6_io/"),
    re.compile(r"^6_tensorstore/.*_(bytes|read|write)_.*_diff$"),
    re.compile(
        r"^7_memory/(local_shard_bytes|host_ram_excess_mb|"
        r"device_hbm_retained_excess_mb|over_read_mb)$"
    ),
)


def strip_operation_namespace(metric_key: str) -> str:
  """Returns the bare `{section}/{leaf}` tag without any `{op}::` prefix."""
  return metric_key.split("::", 1)[1] if "::" in metric_key else metric_key


def metric_direction(metric_key: str) -> MetricDirection:
  """Returns the optimization direction for `metric_key`."""
  tag = strip_operation_namespace(metric_key)
  for pattern, direction in _DIRECTION_RULES:
    if pattern.search(tag):
      return direction
  return MetricDirection.NEUTRAL


def host_reduction(metric_key: str) -> HostReduction:
  """Returns the canonical cross-host reduction within one repeat.

  Additive byte/IO totals sum across hosts; lower-is-better latencies, peaks,
  and ratios take max (slowest/heaviest host); higher-is-better throughputs
  and rates take min (bottleneck host); neutral metrics take mean.

  Args:
    metric_key: Full or bare metric key string.

  Returns:
    Canonical HostReduction for `metric_key`.
  """
  tag = strip_operation_namespace(metric_key)
  for pattern in _SUM_REDUCTION_PATTERNS:
    if pattern.search(tag):
      return HostReduction.SUM
  direction = metric_direction(metric_key)
  if direction == MetricDirection.LOWER_IS_BETTER:
    return HostReduction.MAX
  if direction == MetricDirection.HIGHER_IS_BETTER:
    return HostReduction.MIN
  return HostReduction.MEAN


def is_regression(
    metric_key: str,
    delta_pct: float,
    *,
    direction: MetricDirection | None = None,
) -> bool | None:
  """Returns True if `delta_pct` is a regression, False if improvement, else None."""
  d = direction if direction is not None else metric_direction(metric_key)
  if d == MetricDirection.LOWER_IS_BETTER:
    return delta_pct > 0
  if d == MetricDirection.HIGHER_IS_BETTER:
    return delta_pct < 0
  return None


@dataclasses.dataclass(frozen=True)
class ImprovementSpec:
  """Standardized benchmark & metric contract for one Orbax improvement type."""

  category: str
  description: str
  primary_metrics: tuple[str, ...]
  guardrail_metrics: tuple[str, ...]
  required_collectors: tuple[str, ...]
  correctness_checks: tuple[str, ...]
  recommended_generators: tuple[str, ...]
  recommended_configs: tuple[str, ...]
  notes: str = ""

  def to_dict(self) -> dict[str, Any]:
    """Serializes this contract to a JSON-friendly dictionary."""
    return {
        "category": self.category,
        "description": self.description,
        "primary_metrics": [
            {"metric": m, "direction": metric_direction(m).value}
            for m in self.primary_metrics
        ],
        "guardrail_metrics": [
            {"metric": m, "direction": metric_direction(m).value}
            for m in self.guardrail_metrics
        ],
        "required_collectors": list(self.required_collectors),
        "correctness_checks": list(self.correctness_checks),
        "recommended_generators": list(self.recommended_generators),
        "recommended_configs": list(self.recommended_configs),
        "notes": self.notes,
    }


IMPROVEMENT_CATALOG: dict[str, ImprovementSpec] = {
    "safetensors_load": ImprovementSpec(
        category="safetensors_load",
        description=(
            "SafeTensors checkpoint loading latency, throughput, and over-read"
            " ratio."
        ),
        primary_metrics=(
            "0_basics/time_s",
            "4_throughput/load_per_host_gbps",
            "7_memory/read_amplification",
            "6_io/file_bytes_read_per_host",
        ),
        guardrail_metrics=(
            "7_memory/host_rss_peak_diff_mb",
            "7_memory/host_ram_amplification",
            "7_memory/device_hbm_peak_diff_gb",
            "6_io/storage_reads_per_host_count",
        ),
        required_collectors=(
            "time",
            "rss",
            "rss_peak",
            "jax_monitoring",
            "device_memory",
        ),
        correctness_checks=(
            "verify_against_source",
            "check_host_digests",
            "simdevice_guard",
        ),
        recommended_generators=(
            "orbax.checkpoint._src.testing.benchmarks.safetensors.load_benchmark.SafetensorLoadBenchmark",
        ),
        recommended_configs=(
            "safetensors_fsdp.yaml",
            "safetensors_tp.yaml",
            "safetensors_hsdp.yaml",
        ),
        notes=(
            "Enable metric_rss_peak_enabled and drop_page_cache for cold reads;"
            " generate matrix configs via benchmarks/matrix:generate."
        ),
    ),
    "ocdbt_save": ImprovementSpec(
        category="ocdbt_save",
        description=(
            "Orbax OCDBT save blocking/total latency, throughput, and on-disk"
            " layout."
        ),
        primary_metrics=(
            "2_save_breakdown/blocking_s",
            "2_save_breakdown/total_s",
            "4_throughput/save_total_gbps",
            "2_save_breakdown/ocdbt_merge_s",
        ),
        guardrail_metrics=(
            "7_memory/host_rss_peak_diff_mb",
            "7_memory/host_ram_amplification",
            "5_inventory/small_file_pct",
            "5_inventory/metadata_overhead_pct",
        ),
        required_collectors=(
            "time",
            "rss",
            "rss_peak",
            "jax_monitoring",
            "device_memory",
            "tensorstore",
        ),
        correctness_checks=("assert_pytree_equal", "simdevice_guard"),
        recommended_generators=(
            "orbax.checkpoint._src.testing.benchmarks.v1.benchmark.Benchmark",
        ),
        recommended_configs=("ocdbt.yaml",),
        notes=(
            "Compare use_ocdbt=True vs False under identical checkpoint_config"
            " and mesh."
        ),
    ),
    "ocdbt_load": ImprovementSpec(
        category="ocdbt_load",
        description=(
            "Orbax OCDBT load latency, worker I/O breakdown, and throughput."
        ),
        primary_metrics=(
            "0_basics/time_s",
            "3_load_breakdown/total_s",
            "3_load_breakdown/worker_io_s",
            "4_throughput/load_total_gbps",
        ),
        guardrail_metrics=(
            "7_memory/host_rss_peak_diff_mb",
            "7_memory/host_ram_amplification",
            "7_memory/device_hbm_peak_diff_gb",
            "7_memory/read_amplification",
        ),
        required_collectors=(
            "time",
            "rss",
            "rss_peak",
            "jax_monitoring",
            "device_memory",
            "tensorstore",
        ),
        correctness_checks=("check_host_digests", "simdevice_guard"),
        recommended_generators=(
            "orbax.checkpoint._src.testing.benchmarks.orbax_load.load_benchmark.OrbaxLoadBenchmark",
            "orbax.checkpoint._src.testing.benchmarks.v1.benchmark.Benchmark",
        ),
        recommended_configs=("ocdbt.yaml",),
    ),
    "non_ocdbt_save": ImprovementSpec(
        category="non_ocdbt_save",
        description=(
            "Non-OCDBT Zarr v2/v3 save latency, file count, and small-file"
            " ratio."
        ),
        primary_metrics=(
            "2_save_breakdown/blocking_s",
            "2_save_breakdown/total_s",
            "4_throughput/save_total_gbps",
            "5_inventory/file_count",
        ),
        guardrail_metrics=(
            "5_inventory/small_file_pct",
            "5_inventory/on_disk_total_bytes",
            "7_memory/host_rss_peak_diff_mb",
        ),
        required_collectors=(
            "time",
            "rss",
            "rss_peak",
            "jax_monitoring",
            "device_memory",
            "tensorstore",
        ),
        correctness_checks=("assert_pytree_equal", "simdevice_guard"),
        recommended_generators=(
            "orbax.checkpoint._src.testing.benchmarks.v1.benchmark.Benchmark",
        ),
        recommended_configs=("ocdbt.yaml",),
    ),
    "non_ocdbt_load": ImprovementSpec(
        category="non_ocdbt_load",
        description=(
            "Non-OCDBT Zarr v2/v3 load latency, kvstore read count, and"
            " throughput."
        ),
        primary_metrics=(
            "0_basics/time_s",
            "3_load_breakdown/total_s",
            "4_throughput/load_total_gbps",
            "7_memory/read_amplification",
        ),
        guardrail_metrics=(
            "7_memory/host_rss_peak_diff_mb",
            "7_memory/device_hbm_peak_diff_gb",
            "5_inventory/small_file_pct",
        ),
        required_collectors=(
            "time",
            "rss",
            "rss_peak",
            "jax_monitoring",
            "device_memory",
            "tensorstore",
        ),
        correctness_checks=("check_host_digests", "simdevice_guard"),
        recommended_generators=(
            "orbax.checkpoint._src.testing.benchmarks.orbax_load.load_benchmark.OrbaxLoadBenchmark",
            "orbax.checkpoint._src.testing.benchmarks.v1.benchmark.Benchmark",
        ),
        recommended_configs=("ocdbt.yaml",),
    ),
    "cross_topology_reshard": ImprovementSpec(
        category="cross_topology_reshard",
        description=(
            "Cross-topology / cross-sharding checkpoint restore (Topology A"
            " -> B)."
        ),
        primary_metrics=(
            "0_basics/time_s",
            "3_load_breakdown/total_s",
            "4_throughput/load_total_gbps",
            "7_memory/read_amplification",
        ),
        guardrail_metrics=(
            "7_memory/host_ram_amplification",
            "7_memory/host_ram_excess_mb",
            "7_memory/device_hbm_amplification",
            "7_memory/over_read_mb",
        ),
        required_collectors=(
            "time",
            "rss",
            "rss_peak",
            "jax_monitoring",
            "device_memory",
            "tensorstore",
        ),
        correctness_checks=("check_host_digests", "simdevice_guard"),
        recommended_generators=(
            "orbax.checkpoint._src.testing.benchmarks.v1.resharding_benchmark.ReshardingBenchmark",
            "orbax.checkpoint._src.testing.benchmarks.orbax_load.load_benchmark.OrbaxLoadBenchmark",
        ),
        recommended_configs=(
            "reshard_fsdp.yaml",
            "reshard_tp.yaml",
            "reshard_hsdp.yaml",
        ),
        notes=(
            "Use separate producer and consumer runs over an explicit"
            " checkpoint directory for real topology transitions."
        ),
    ),
    "wasted_memory": ImprovementSpec(
        category="wasted_memory",
        description=(
            "Host RAM peak, device HBM peak/retained excess, and storage read"
            " amplification."
        ),
        primary_metrics=(
            "7_memory/host_ram_amplification",
            "7_memory/host_ram_excess_mb",
            "7_memory/device_hbm_amplification",
            "7_memory/device_hbm_retained_excess_mb",
            "7_memory/read_amplification",
        ),
        guardrail_metrics=(
            "0_basics/time_s",
            "7_memory/device_hbm_max_device_excess_bytes",
            "7_memory/jax_live_arrays_count_delta",
            "7_memory/tracemalloc_peak_diff_mb",
        ),
        required_collectors=(
            "time",
            "rss",
            "rss_peak",
            "device_memory",
            "jax_monitoring",
            "tensorstore",
            "tracemalloc",
        ),
        correctness_checks=("check_host_digests", "assert_pytree_equal"),
        recommended_generators=(
            "orbax.checkpoint._src.testing.benchmarks.orbax_load.load_benchmark.OrbaxLoadBenchmark",
            "orbax.checkpoint._src.testing.benchmarks.safetensors.load_benchmark.SafetensorLoadBenchmark",
            "orbax.checkpoint._src.testing.benchmarks.v1.benchmark.Benchmark",
        ),
        recommended_configs=(
            "ocdbt.yaml",
            "reshard_tp.yaml",
            "safetensors_tp.yaml",
        ),
        notes=(
            "Enable metric_rss_peak_enabled=True (and"
            " metric_tracemalloc_enabled=True for allocation site attribution)."
            " Because stored bytes may be compressed, compare"
            " read_amplification only at equal compression settings."
        ),
    ),
    "storage_space": ImprovementSpec(
        category="storage_space",
        description=(
            "On-disk checkpoint footprint, compression ratio, file count, and"
            " metadata overhead."
        ),
        primary_metrics=(
            "5_inventory/on_disk_total_bytes",
            "5_inventory/compression_ratio",
            "5_inventory/file_count",
            "5_inventory/small_file_pct",
            "5_inventory/metadata_overhead_pct",
        ),
        guardrail_metrics=(
            "2_save_breakdown/total_s",
            "3_load_breakdown/total_s",
            "7_memory/host_rss_peak_diff_mb",
        ),
        required_collectors=(
            "time",
            "rss",
            "jax_monitoring",
            "tensorstore",
        ),
        correctness_checks=("assert_pytree_equal",),
        recommended_generators=(
            "orbax.checkpoint._src.testing.benchmarks.v1.benchmark.Benchmark",
        ),
        recommended_configs=("ocdbt.yaml",),
    ),
    "p2p_elastic_recovery": ImprovementSpec(
        category="p2p_elastic_recovery",
        description=(
            "Multi-slice P2P restore, broadcast, and elastic recovery latency."
        ),
        primary_metrics=(
            "0_basics/time_s",
            "3_load_breakdown/broadcast_s",
            "3_load_breakdown/primary_deserialization_s",
            "4_throughput/load_total_gbps",
        ),
        guardrail_metrics=(
            "7_memory/host_rss_peak_diff_mb",
            "7_memory/device_hbm_peak_diff_gb",
            "7_overhead/sync_global_devices_s",
        ),
        required_collectors=(
            "time",
            "rss",
            "rss_peak",
            "jax_monitoring",
            "device_memory",
        ),
        correctness_checks=("assert_pytree_equal", "simdevice_guard"),
        recommended_generators=(
            "orbax.checkpoint._src.testing.benchmarks.p2p_scale_benchmark.P2pScaleBenchmark",
            "orbax.checkpoint._src.testing.benchmarks.v1.restore_and_broadcast_benchmark.RestoreAndBroadcastBenchmark",
            "orbax.checkpoint._src.testing.benchmarks.v1.snapshotter_benchmark.SnapshotterBenchmark",
        ),
        recommended_configs=(),
    ),
}


def list_improvement_categories() -> list[str]:
  """Returns all registered improvement category names in sorted order."""
  return sorted(IMPROVEMENT_CATALOG)


def get_improvement_spec(category: str) -> ImprovementSpec:
  """Looks up an `ImprovementSpec` by category name (case-insensitive)."""
  key = category.strip().lower().replace("-", "_")
  if key not in IMPROVEMENT_CATALOG:
    available = ", ".join(list_improvement_categories())
    raise KeyError(
        f"Unknown improvement category {category!r}. Available: {available}"
    )
  return IMPROVEMENT_CATALOG[key]


def advise_for_improvement(category: str) -> dict[str, Any]:
  """Returns a JSON-serializable benchmark & metric advisory for `category`."""
  return get_improvement_spec(category).to_dict()
