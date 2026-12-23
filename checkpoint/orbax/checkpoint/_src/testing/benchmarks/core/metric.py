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

"""Metric classes for benchmarking."""

from collections.abc import MutableMapping
import contextlib
import dataclasses
import linecache  # To show the source code line
import os
import threading
import time
import tracemalloc
from typing import Any

from absl import logging
import jax
from orbax.checkpoint._src.testing.benchmarks.core import backends
from orbax.checkpoint._src.testing.benchmarks.core import jax_monitoring_tags
from orbax.checkpoint._src.testing.benchmarks.core import multihost
import psutil
import tensorstore as ts


class BaseMetric:
  """Base class for a metric type.

  Subclass override knobs:
    OMIT_REGISTRY_KEY_PREFIX: when True, the metric's result keys are taken
      as final and the METRIC_REGISTRY key (e.g. "jax_monitoring") is NOT
      spliced into the TB tag. Use when the metric already namespaces its
      own keys (e.g. JaxMonitoringMetric returns "2_save_breakdown/...").
  """

  OMIT_REGISTRY_KEY_PREFIX: bool = False

  def __init__(self, name: str):
    self.name = name
    self._start_time = 0

  def start(self):
    """Start the metric collection."""
    logging.info(
        "[process_id=%s] Starting metric: '%s'...",
        multihost.get_process_index(),
        self.name,
    )
    self._start_time = time.perf_counter()  # pyrefly: ignore[bad-assignment]

  def stop(self) -> dict[str, tuple[Any, str]]:
    """Stop the metric collection and return results."""
    duration = time.perf_counter() - self._start_time
    logging.info(
        "[process_id=%s] Finished metric: '%s' (took %.4fs)",
        multihost.get_process_index(),
        self.name,
        duration,
    )
    return {}


class TimeMetric(BaseMetric):
  """Measures execution time."""

  OMIT_REGISTRY_KEY_PREFIX = True

  def stop(self) -> dict[str, tuple[Any, str]]:
    duration = time.perf_counter() - self._start_time
    results = super().stop()
    results["0_basics/time_s"] = (duration, "s")
    return results


class RssMetric(BaseMetric):
  """Measures RSS memory difference."""

  OMIT_REGISTRY_KEY_PREFIX = True
  _start_rss: float = 0

  def start(self):
    super().start()
    self._start_rss = self._get_process_memory()

  def stop(self) -> dict[str, tuple[Any, str]]:
    rss_diff = self._get_process_memory() - self._start_rss
    results = super().stop()
    results["0_basics/host_rss_diff_mb"] = (rss_diff, "MB")
    return results

  def _get_process_memory(self):
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


class RssPeakMetric(BaseMetric):
  """Measures the peak host RSS during the block by sampling.

  `RssMetric` reports only end minus start, which misses transient spikes freed
  before the block ends (staging buffers, read chunks). This samples process RSS
  on a background thread every `SAMPLE_INTERVAL_S`, so the reported peak is a
  lower bound while keeping nested `measure()` blocks independent.
  """

  OMIT_REGISTRY_KEY_PREFIX = True
  SAMPLE_INTERVAL_S = 0.005

  def start(self):
    super().start()
    self._process = psutil.Process(os.getpid())
    self._start_rss = self._process.memory_info().rss
    self._peak_rss = self._start_rss
    self._stop_event = threading.Event()
    self._thread = threading.Thread(
        target=self._sample_until_stopped, name="rss_peak_sampler", daemon=True
    )
    self._thread.start()

  def _sample_once(self) -> None:
    """Folds the current RSS into the peak."""
    self._peak_rss = max(self._peak_rss, self._process.memory_info().rss)

  def _sample_until_stopped(self) -> None:
    while not self._stop_event.wait(self.SAMPLE_INTERVAL_S):
      self._sample_once()

  def stop(self) -> dict[str, tuple[Any, str]]:
    self._stop_event.set()
    self._thread.join()
    self._sample_once()
    results = super().stop()
    mb = 1024 * 1024
    results["7_memory/host_rss_peak_diff_mb"] = (
        (self._peak_rss - self._start_rss) / mb,
        "MB",
    )
    results["7_memory/host_rss_peak_mb"] = (self._peak_rss / mb, "MB")
    return results


class TracemallocMetric(BaseMetric):
  """Measures memory allocation differences using tracemalloc."""

  OMIT_REGISTRY_KEY_PREFIX = True
  _lock = threading.Lock()
  _active_count = 0
  _start_snapshot: Any = None
  _start_peak: int = 0

  def start(self):
    super().start()
    with TracemallocMetric._lock:
      if TracemallocMetric._active_count == 0:
        tracemalloc.start()
      TracemallocMetric._active_count += 1
    self._start_snapshot = tracemalloc.take_snapshot()
    _, self._start_peak = tracemalloc.get_traced_memory()

  def stop(self) -> dict[str, tuple[Any, str]]:
    results = super().stop()
    if self._start_snapshot is None:
      return results

    _, end_peak = tracemalloc.get_traced_memory()
    end_snapshot = tracemalloc.take_snapshot()

    with TracemallocMetric._lock:
      TracemallocMetric._active_count -= 1
      if TracemallocMetric._active_count == 0:
        tracemalloc.stop()

    peak_diff = end_peak - self._start_peak
    results["7_memory/tracemalloc_peak_diff_mb"] = (peak_diff / (1024**2), "MB")

    self._log_tracemalloc_snapshot_diff(
        self.name,
        multihost.get_process_index(),
        self._start_snapshot,
        end_snapshot,
        top_n=15,
        peak=peak_diff,
    )
    return results

  def _log_tracemalloc_snapshot_diff(
      self,
      name: str,
      process_index: int,
      snapshot1: tracemalloc.Snapshot,
      snapshot2: tracemalloc.Snapshot,
      top_n: int,
      peak: float,
  ):
    """Compares two tracemalloc snapshots and logs the differences using logging.info.

    Args:
        name: The name of the metric.
        process_index: The process index of the metric.
        snapshot1: The earlier tracemalloc Snapshot.
        snapshot2: The later tracemalloc Snapshot.
        top_n: Number of top differences to log, sorted by memory difference.
        peak: The peak memory usage of the process.
    """
    if not isinstance(snapshot1, tracemalloc.Snapshot) or not isinstance(
        snapshot2, tracemalloc.Snapshot
    ):
      logging.error(
          "Invalid input: Both inputs must be tracemalloc.Snapshot objects."
      )
      return

    logging.info("--- Comparing tracemalloc snapshots for %s ---", name)
    stats = snapshot2.compare_to(snapshot1, "lineno")

    if not stats:
      logging.info(
          "[process_id=%s][name=%s] No memory differences found between"
          " snapshots.",
          process_index,
          name,
      )
      return

    total_diff_bytes = sum(stat.size_diff for stat in stats)
    total_new_allocs = sum(stat.count_diff for stat in stats)

    logging.info(
        "[process_id=%s][name=%s] Total memory difference: %.2f KiB, peak:"
        " %.4f GiB",
        process_index,
        name,
        total_diff_bytes / 1024,
        peak / (1024 * 1024 * 1024),
    )
    logging.info(
        "[process_id=%s][name=%s] Total new allocations: %s",
        process_index,
        name,
        total_new_allocs,
    )

    logging.info(
        "[process_id=%s][name=%s] Top %d line-item memory differences:",
        process_index,
        name,
        top_n,
    )
    for index, stat in enumerate(stats[:top_n]):
      size_diff_kb = stat.size_diff / 1024
      if size_diff_kb == 0 and stat.count_diff == 0:
        continue

      frame = stat.traceback[0]
      filename = os.path.basename(frame.filename)
      logging.info(
          "[process_id=%s][name=%s]   #%d: %+.2f KiB, %+d new allocs | at"
          " %s:%s",
          process_index,
          name,
          index + 1,
          size_diff_kb,
          stat.count_diff,
          filename,
          frame.lineno,
      )

      # Get the line from the source file
      line = linecache.getline(frame.filename, frame.lineno).strip()
      if line:
        logging.info("      >> %s", line)

    logging.info(
        "[process_id=%s][name=%s] --- End of snapshot comparison ---",
        process_index,
        name,
    )


_TS_WHITELIST_PREFIXES: tuple[str, ...] = (
    "/tensorstore/kvstore/",
    "/tensorstore/cache/",
    "/tcmalloc/current_allocated_bytes",
    "/tcmalloc/peak_memory_usage",
)


class TensorstoreMetric(BaseMetric):
  """Measures tensorstore metrics."""

  OMIT_REGISTRY_KEY_PREFIX = True
  _start_metrics: dict[str, dict[str, Any]]

  def start(self):
    super().start()
    self._start_metrics = self._collect_metrics()

  def stop(self) -> dict[str, tuple[Any, str]]:
    results = super().stop()
    end_metrics = self._collect_metrics()
    diff = self._diff_metrics(self._start_metrics, end_metrics)
    logging.info(
        "[process_id=%s] Finished metric: %s, num_diffs=%d",
        multihost.get_process_index(),
        self.name,
        len(diff),
    )
    # Demote per-key start/end/diff dumps to vlog(2) to keep INFO logs quiet.
    for key, values in self._start_metrics.items():
      logging.vlog(
          2, "TensorstoreMetric[%s] start for %s: %s", self.name, key, values
      )
    for key, values in end_metrics.items():
      logging.vlog(
          2, "TensorstoreMetric[%s] end for %s: %s", self.name, key, values
      )
    for key, values in diff.items():
      logging.vlog(
          2, "TensorstoreMetric[%s] diff for %s: %s", self.name, key, values
      )

    # Emit per-bucket scalars for whitelisted metric prefixes. The whitelist
    # keeps the tensorstore internal-counter firehose from flooding the
    # dashboard while still surfacing the metrics that diagnose orbax
    # checkpoint behaviour (kvstore op counts, cache hit/miss, tcmalloc
    # current allocation).
    results["6_tensorstore/changed_metric_count"] = (len(diff), "count")
    for name, diff_vals in diff.items():
      if not any(name.startswith(p) for p in _TS_WHITELIST_PREFIXES):
        continue
      flat = name.lstrip("/").replace("/", "_")
      for stat_name, value in diff_vals.items():
        results[f"6_tensorstore/{flat}_{stat_name}_diff"] = (value, "count")
    return results

  def _collect_metrics(self) -> dict[str, dict[str, Any]]:
    """Collects tensorstore metrics for interested metrics."""

    interested_metric_paths = ["/tensorstore", "/mallocz", "/tcmalloc/"]
    metrics_list = []
    for path in interested_metric_paths:
      try:
        metrics_list += ts.experimental_collect_matching_metrics(path)
      except Exception as e:  # pylint: disable=broad-except
        logging.warning(
            "Failed to collect tensorstore metrics for path %s: %s", path, e
        )
    metrics_dict = {}
    for m in metrics_list:
      if m and "name" in m and m.get("values"):
        # For now, only consider metrics with a single value entry that
        # contains 'value' or 'count'.
        if len(m["values"]) == 1:
          metrics_dict[m["name"]] = m["values"][0]
    return metrics_dict

  def _diff_metrics(
      self,
      start_metrics: dict[str, dict[str, Any]],
      end_metrics: dict[str, dict[str, Any]],
  ) -> dict[str, dict[str, Any]]:
    """Diffs two dictionaries of metrics."""
    diff_metrics = {}
    all_keys = set(start_metrics.keys()) | set(end_metrics.keys())
    for key in all_keys:
      start_vals = start_metrics.get(key, {})
      end_vals = end_metrics.get(key, {})

      diff = {}
      if "value" in end_vals or "value" in start_vals:
        start_v = start_vals.get("value", 0)
        end_v = end_vals.get("value", 0)
        if isinstance(start_v, (int, float)) and isinstance(
            end_v, (int, float)
        ):
          val_diff = end_v - start_v
          if val_diff != 0:
            diff["value"] = val_diff

      if "count" in end_vals or "count" in start_vals:
        start_c = start_vals.get("count", 0)
        end_c = end_vals.get("count", 0)
        if isinstance(start_c, (int, float)) and isinstance(
            end_c, (int, float)
        ):
          count_diff = end_c - start_c
          if count_diff != 0:
            diff["count"] = count_diff

      if diff:
        diff_metrics[key] = diff

    return diff_metrics


class JaxMonitoringMetric(BaseMetric):
  """Captures jax.monitoring emissions during a measure() block.

  Result keys are the final, curated TB tags (`2_save_breakdown/blocking_s`,
  …). Splicing the registry key in between would just create
  `..._jax_monitoring_2_save_breakdown/...` for no benefit, so this class opts
  out via OMIT_REGISTRY_KEY_PREFIX. Event-name → tag mappings live in
  jax_monitoring_tags.py.

  Three listener kinds: scalars (`record_scalar`), durations
  (`record_event_duration_secs`), and discrete events (`record_event`).
  Discrete events are counted by name — used for compile-cache hit/miss
  tallies that JAX emits without a value.
  """

  OMIT_REGISTRY_KEY_PREFIX = True

  def start(self) -> None:
    super().start()
    self._records: list[tuple[str, Any, str]] = []
    self._event_counts: dict[str, int] = {}

    def _on_scalar(event: str, value: float, **unused_kwargs):
      if any(event.startswith(p) for p in jax_monitoring_tags.PREFIX_FILTER):
        self._records.append((event, value, "scalar"))

    def _on_duration(event: str, duration: float, **unused_kwargs):
      if any(event.startswith(p) for p in jax_monitoring_tags.PREFIX_FILTER):
        self._records.append((event, duration, "duration"))

    def _on_event(event: str, **unused_kwargs):
      if any(event.startswith(p) for p in jax_monitoring_tags.PREFIX_FILTER):
        self._event_counts[event] = self._event_counts.get(event, 0) + 1

    self._scalar_cb = _on_scalar
    self._duration_cb = _on_duration
    self._event_cb = _on_event
    jax.monitoring.register_scalar_listener(_on_scalar)
    jax.monitoring.register_event_duration_secs_listener(_on_duration)  # pyrefly: ignore[bad-argument-type]
    jax.monitoring.register_event_listener(_on_event)

  def stop(self) -> dict[str, tuple[Any, str]]:
    results = super().stop()
    try:
      jax.monitoring.unregister_scalar_listener(self._scalar_cb)
      jax.monitoring.unregister_event_duration_listener(self._duration_cb)  # pyrefly: ignore[bad-argument-type]
      jax.monitoring.unregister_event_listener(self._event_cb)
    except (ValueError, AttributeError) as e:
      logging.warning("Failed to unregister jax.monitoring listener: %s", e)

    duration_counts: dict[str, int] = {}
    for event, value, kind in self._records:
      tag_unit = jax_monitoring_tags.TAG_MAP.get(event)
      if tag_unit is None:
        tag = jax_monitoring_tags.default_tag(event)
        unit = "s" if kind == "duration" else ""
      else:
        tag, unit = tag_unit
      if kind == "duration" and tag in results:
        prev_val, _ = results[tag]
        results[tag] = (prev_val + value, unit)
        duration_counts[tag] = duration_counts.get(tag, 1) + 1
      else:
        results[tag] = (value, unit)
        if kind == "duration":
          duration_counts[tag] = 1
    for tag, count in duration_counts.items():
      if count > 1:
        results[f"{tag}_count"] = (count, "count")

    for event, count in self._event_counts.items():
      tag = jax_monitoring_tags.EVENT_TAG_MAP.get(event)
      if tag is not None:
        results[tag] = (count, "count")

    # Derived cache hit rate. Useful headline; cheap to compute when both
    # counts are present.
    hits = self._event_counts.get("/jax/compilation_cache/cache_hits", 0)
    misses = self._event_counts.get("/jax/compilation_cache/cache_misses", 0)
    if hits + misses > 0:
      results["8_jax/cache_hit_rate"] = (hits / (hits + misses), "")
    return results


def _capture_device_memory() -> (
    tuple[list[Any], list[int], list[int] | None] | None
):
  """Returns (devices, peak_bytes_in_use, bytes_in_use) per local device, or None.

  Returns None on SimDevice (memory is simulated, not real HBM) or when any
  local device does not expose `peak_bytes_in_use`.
  """
  if backends.is_simdevice():
    return None
  devices: list[Any] = []
  peaks: list[int] = []
  in_use: list[int] = []
  has_in_use = True
  for d in jax.local_devices():
    try:
      stats = d.memory_stats()
      if not stats or "peak_bytes_in_use" not in stats:
        logging.warning(
            "Device %s does not support 'peak_bytes_in_use' in memory_stats.", d
        )
        return None
      devices.append(d)
      peaks.append(int(stats["peak_bytes_in_use"]))
      if "bytes_in_use" in stats:
        in_use.append(int(stats["bytes_in_use"]))
      else:
        has_in_use = False
    except jax.errors.JaxRuntimeError as e:
      if "MemoryStats is only supported for addressable PjRt devices" in str(e):
        logging.warning(
            "Cannot get memory stats for device %s, it may not be an"
            " addressable PjRt device: %s",
            d,
            e,
        )
        return None
      else:
        logging.exception(
            "Unexpected JAX error with memory_stats on device %s: %s", d, e
        )
        raise
    except (AttributeError, TypeError):
      logging.warning(
          "memory_stats() not available or in unexpected format for device %s.",
          d,
      )
      return None
  return (
      devices,
      peaks,
      (in_use if has_in_use and len(in_use) == len(peaks) else None),
  )


def _capture_peaks() -> list[int] | None:
  """Returns the per-local-device peak_bytes_in_use, or None if unsupported."""
  captured = _capture_device_memory()
  return None if captured is None else captured[1]


class DeviceMemoryMetric(BaseMetric):
  """Captures jax.live_arrays delta + per-device/host HBM peak and retained diff.

  Because `peak_bytes_in_use` is a monotonic high-water mark, a repeat that does
  not set a new high (`end_peak <= start_peak`) has an unknown block peak and
  omits the HBM peak metrics rather than emitting a misleading 0. When a new
  peak IS reached (`end_peak > start_peak`), peak rise is measured from
  `start_bytes_in_use` when available (else `start_peak`).
  """

  OMIT_REGISTRY_KEY_PREFIX = True

  def start(self) -> None:
    super().start()
    self._start_live = len(jax.live_arrays())
    self.per_device_peak_rises: dict[Any, int] = {}
    captured = _capture_device_memory()
    if captured is None:
      self._start_devices = None
      self._start_peaks = None
      self._start_in_use = None
    else:
      self._start_devices, self._start_peaks, self._start_in_use = captured

  def stop(self) -> dict[str, tuple[Any, str]]:
    results = super().stop()
    end_live = len(jax.live_arrays())
    results["7_memory/jax_live_arrays_count_delta"] = (
        end_live - self._start_live,
        "count",
    )
    captured = _capture_device_memory()
    end_devices, end_peaks, end_in_use = (
        (None, None, None) if captured is None else captured
    )
    if (
        self._start_peaks is not None
        and end_peaks is not None
        and end_devices is not None
    ):
      peak_rises: dict[Any, int] = {}
      for idx, (dev, s_peak, e_peak) in enumerate(
          zip(end_devices, self._start_peaks, end_peaks)
      ):
        if e_peak > s_peak:
          baseline = (
              self._start_in_use[idx]
              if self._start_in_use is not None
              else s_peak
          )
          peak_rises[dev] = max(0, e_peak - baseline)
      self.per_device_peak_rises = peak_rises
      if peak_rises:
        max_rise = max(peak_rises.values())
        results["7_memory/device_hbm_peak_diff_gb"] = (
            max_rise / (1024**3),
            "GiB",
        )
        results["7_memory/device_hbm_peak_host_diff_bytes"] = (
            float(sum(peak_rises.values())),
            "bytes",
        )
        results["7_memory/device_hbm_max_device_peak_rise_bytes"] = (
            float(max_rise),
            "bytes",
        )
    if self._start_in_use is not None and end_in_use is not None:
      retained = [max(0, e - s) for s, e in zip(self._start_in_use, end_in_use)]
      if retained:
        results["7_memory/device_hbm_retained_host_diff_bytes"] = (
            float(sum(retained)),
            "bytes",
        )
    return results


# Registry of available metric types
METRIC_REGISTRY: dict[str, type[BaseMetric]] = {
    "time": TimeMetric,
    "rss": RssMetric,
    "rss_peak": RssPeakMetric,
    "tracemalloc": TracemallocMetric,
    "tensorstore": TensorstoreMetric,
    "jax_monitoring": JaxMonitoringMetric,
    "device_memory": DeviceMemoryMetric,
}


def default_metrics() -> list[str]:
  """Returns the default metrics to measure."""
  return [
      "time",
      "rss",
      "jax_monitoring",
      "device_memory",
      "tensorstore",
  ]


def get_metrics_to_measure(
    options: Any, *, base: list[str] | None = None
) -> list[str]:
  """Returns the base metrics plus the ones `options` opts into.

  Benchmarks opt into costly collectors with boolean option fields:
  `metric_tracemalloc_enabled` adds `tracemalloc`, `metric_rss_peak_enabled`
  adds `rss_peak`. Options without a field leave that collector off.

  Args:
    options: The benchmark's options.
    base: Optional base metric list; defaults to `default_metrics()`.
  """
  metrics = list(default_metrics() if base is None else base)
  if getattr(options, "metric_tracemalloc_enabled", False):
    metrics.append("tracemalloc")
  if getattr(options, "metric_rss_peak_enabled", False):
    metrics.append("rss_peak")
  return metrics


# Physical/transport storage bytes-read counters (mutually exclusive from the
# layered OCDBT kvstore counter, which sits on top of file/gfile/gcs).
_TRANSPORT_BYTES_READ_KEYS: tuple[str, ...] = (
    "6_tensorstore/tensorstore_kvstore_gfile_bytes_read_value_diff",
    "6_tensorstore/tensorstore_kvstore_file_bytes_read_value_diff",
    "6_tensorstore/tensorstore_kvstore_gcs_bytes_read_value_diff",
    "6_tensorstore/tensorstore_kvstore_s3_bytes_read_value_diff",
    "6_tensorstore/tensorstore_kvstore_http_bytes_read_value_diff",
)
_LAYERED_BYTES_READ_KEYS: tuple[str, ...] = (
    "6_tensorstore/tensorstore_kvstore_ocdbt_bytes_read_value_diff",
)


def _extract_storage_bytes_read(
    metrics: "Metrics", operation_name: str
) -> float | None:
  """Extracts measured storage bytes read by this host for `operation_name`.

  Prefers explicit host I/O counters (`6_io/file_bytes_read_per_host`), then
  underlying TensorStore transport counters (`gfile`/`file`/`gcs`/`s3`/`http`)
  without double-counting layered `ocdbt` counters above them. Returns None
  when no bytes-read counter was recorded (never substitutes requested bytes).

  Args:
    metrics: Metrics container holding recorded block counters.
    operation_name: Operation namespace prefix (for example, `"load"`).

  Returns:
    Measured storage bytes read, or None when no counter is present.
  """
  prefix = f"{operation_name}::"
  direct_io = metrics.results.get(prefix + "6_io/file_bytes_read_per_host")
  if (
      direct_io is not None
      and isinstance(direct_io[0], (int, float))
      and not isinstance(direct_io[0], bool)
      and direct_io[0] > 0
  ):
    return float(direct_io[0])

  for group in (_TRANSPORT_BYTES_READ_KEYS, _LAYERED_BYTES_READ_KEYS):
    total = 0.0
    found = False
    for tag in group:
      entry = metrics.results.get(prefix + tag)
      if (
          entry is not None
          and isinstance(entry[0], (int, float))
          and not isinstance(entry[0], bool)
          and entry[0] > 0
      ):
        total += float(entry[0])
        found = True
    if found:
      return total
  return None


def record_wasted_memory_metrics(
    metrics: "Metrics",
    operation_name: str,
    *,
    local_shard_bytes: int,
    per_device_shard_bytes: dict[Any, int] | None = None,
    storage_bytes_read: int | float | None = None,
) -> dict[str, tuple[float, str]]:
  """Computes and records host RAM, device HBM, and read amplification metrics.

  All amplification ratios are host-scoped against `local_shard_bytes` (the
  total addressable shard bytes owned by this process). Also emits the
  per-device guardrail `7_memory/device_hbm_max_device_excess_bytes` so a
  single spiking device is never hidden by a host sum. Skips ratio emission
  cleanly when `local_shard_bytes <= 0`.

  Args:
    metrics: Metrics container populated by `metrics.measure(operation_name)`.
    operation_name: Operation namespace (e.g. `"load"`, `"save"`).
    local_shard_bytes: Addressable shard bytes on this process.
    per_device_shard_bytes: Optional mapping `{device: shard_bytes}` for exact
      per-device HBM excess computation.
    storage_bytes_read: Optional override for bytes read from storage; if None,
      auto-extracted from `6_io/*` or `6_tensorstore/*` bytes-read metrics.

  Returns:
    The newly recorded `{tag: (value, unit)}` entries (without op prefix).
  """
  if local_shard_bytes <= 0:
    return {}
  mib = float(1024 * 1024)
  prefix = f"{operation_name}::"
  added: dict[str, tuple[float, str]] = {
      "7_memory/local_shard_bytes": (float(local_shard_bytes), "bytes"),
  }

  rss_peak_diff = metrics.results.get(prefix + "7_memory/host_rss_peak_diff_mb")
  if rss_peak_diff is not None and isinstance(rss_peak_diff[0], (int, float)):
    peak_bytes = max(0.0, float(rss_peak_diff[0]) * mib)
    added["7_memory/host_ram_amplification"] = (
        peak_bytes / float(local_shard_bytes),
        "ratio",
    )
    added["7_memory/host_ram_excess_mb"] = (
        max(0.0, peak_bytes - float(local_shard_bytes)) / mib,
        "MB",
    )

  hbm_peak = metrics.results.get(
      prefix + "7_memory/device_hbm_peak_host_diff_bytes"
  )
  if hbm_peak is not None and isinstance(hbm_peak[0], (int, float)):
    hbm_peak_bytes = max(0.0, float(hbm_peak[0]))
    added["7_memory/device_hbm_amplification"] = (
        hbm_peak_bytes / float(local_shard_bytes),
        "ratio",
    )

  per_dev_rises = metrics.device_peak_rises.get(operation_name)
  if per_dev_rises:
    if per_device_shard_bytes:
      max_excess = max(
          max(0, rise - per_device_shard_bytes.get(dev, 0))
          for dev, rise in per_dev_rises.items()
      )
    else:
      avg_per_dev = float(local_shard_bytes) / max(1, len(per_dev_rises))
      max_excess = max(
          max(0.0, float(rise) - avg_per_dev) for rise in per_dev_rises.values()
      )
    added["7_memory/device_hbm_max_device_excess_bytes"] = (
        float(max_excess),
        "bytes",
    )

  hbm_retained = metrics.results.get(
      prefix + "7_memory/device_hbm_retained_host_diff_bytes"
  )
  if hbm_retained is not None and isinstance(hbm_retained[0], (int, float)):
    retained_bytes = max(0.0, float(hbm_retained[0]))
    added["7_memory/device_hbm_retained_excess_mb"] = (
        max(0.0, retained_bytes - float(local_shard_bytes)) / mib,
        "MB",
    )

  if storage_bytes_read is not None:
    read_bytes = float(storage_bytes_read)
  elif operation_name != "save":
    read_bytes = _extract_storage_bytes_read(metrics, operation_name)
  else:
    read_bytes = None
  if read_bytes is not None and read_bytes > 0:
    added["7_memory/read_amplification"] = (
        read_bytes / float(local_shard_bytes),
        "ratio",
    )
    added["7_memory/over_read_mb"] = (
        max(0.0, read_bytes - float(local_shard_bytes)) / mib,
        "MB",
    )

  metrics._add_results(operation_name, "", added)  # pylint: disable=protected-access
  return added


@dataclasses.dataclass
class Metrics:
  """Container and manager for all metric results from a profiling block."""

  results: MutableMapping[str, tuple[Any, str]] = dataclasses.field(
      default_factory=dict
  )
  name: str = ""
  device_peak_rises: dict[str, dict[Any, int]] = dataclasses.field(
      default_factory=dict, repr=False
  )

  def _add_results(
      self,
      metric_name: str,
      metric_key: str,
      metric_results: dict[str, tuple[Any, str]],
  ):
    """Stores results keyed `{metric_name}::{tag}`.

    The `name::` namespace lets the summary group results into one card per
    operation name; `::` (not `_`) so names containing `_` split cleanly.

    Args:
        metric_name: The name of the metric.
        metric_key: The key of the metric.
        metric_results: A dictionary of metric results.
    """
    for key, (value, unit) in metric_results.items():
      if metric_key:
        full_key = f"{metric_name}::{metric_key}_{key}"
      else:
        full_key = f"{metric_name}::{key}"
      self.results[full_key] = (value, unit)

  @contextlib.contextmanager
  def measure(self, operation_name: str, metric_keys: list[str] | None = None):
    """Context manager to measure a block of code with the specified metrics.

    Args:
      operation_name: The name of the operation to measure.
      metric_keys: The keys of the metrics to measure. If None, the default
        metrics (time) will be measured.
    """
    if metric_keys is None:
      metric_keys = default_metrics()

    collector = _MetricsCollector(self, operation_name, metric_keys)
    with collector:
      yield

  def report(self):
    """Logs a formatted report of all collected metrics."""
    report_lines = []
    report_lines.append(
        f"---[process_id={multihost.get_process_index()}] {self.name} Metrics"
        " Report ---"
    )
    if not self.results:
      report_lines.append(
          f"[process_id={multihost.get_process_index()}] No metrics recorded."
      )
    else:
      for name, (value, unit) in sorted(self.results.items()):
        if isinstance(value, float):
          report_lines.append(f"{name}: {value:.4f} {unit}")
        else:
          report_lines.append(f"{name}: {value} {unit}")
    report_lines.append("----------------------")
    logging.info("\n".join(report_lines))


class _MetricsCollector:
  """Internal context manager to collect specified metrics."""

  def __init__(
      self, metrics_obj: Metrics, operation_name: str, metric_keys: list[str]
  ):
    self.metrics_obj = metrics_obj
    self.operation_name = operation_name
    self._metrics: dict[str, BaseMetric] = {}

    for key in metric_keys:
      if key in METRIC_REGISTRY:
        metric_class = METRIC_REGISTRY[key]
        self._metrics[key] = metric_class(operation_name)
      else:
        logging.warning("Unknown metric key: %s", key)

  def __enter__(self):
    # Start `time` last so other collectors' setup does not inflate `time_s`.
    ordered = [(k, m) for k, m in self._metrics.items() if k != "time"] + (
        [("time", self._metrics["time"])] if "time" in self._metrics else []
    )
    self._ordered = ordered
    for _, metric in self._ordered:
      metric.start()
    return self

  def __exit__(self, *exc):
    # Stop in LIFO order (`time` stops first) so collector teardown never
    # leaks into `0_basics/time_s`.
    for key, metric in reversed(self._ordered):
      try:
        metric_results = metric.stop()
        if (
            isinstance(metric, DeviceMemoryMetric)
            and metric.per_device_peak_rises
        ):
          self.metrics_obj.device_peak_rises[metric.name] = dict(
              metric.per_device_peak_rises
          )
        tag_key = "" if metric.OMIT_REGISTRY_KEY_PREFIX else key
        self.metrics_obj._add_results(metric.name, tag_key, metric_results)
      except Exception as e:  # pylint: disable=broad-exception-caught
        logging.exception("Error stopping metric %s: %s", metric.name, e)
