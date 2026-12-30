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

"""OSS-clean result sink, live per-repeat progress, and preemption control.

File layout under `<output_dir>`:
- `live/status.json`: written atomically by process 0 on suite start, after
  every repeat, and on suite finish (`RUNNING | COMPLETED | PREEMPTED |
  FAILED`).
- `live/stop.json`: written once by CLI, MCP, or human via `request_stop`.
  First request wins; bound to `run_id` so stale requests on reused paths are
  ignored.

All preemption decisions are evaluated strictly on process 0 and broadcast to
all ranks via `multihost.broadcast_from_primary` at repeat boundaries so ranks
never diverge or deadlock on JAX/Orbax barriers.
"""

from __future__ import annotations

import abc
from collections.abc import Mapping, Sequence
import dataclasses
import datetime
import json
import os
import re
import statistics
from typing import Any
import uuid

from absl import logging
from etils import epath
from orbax.checkpoint._src.testing.benchmarks.core import results as results_lib

SCHEMA_VERSION = 1

STATE_RUNNING = "RUNNING"
STATE_COMPLETED = "COMPLETED"
STATE_PREEMPTED = "PREEMPTED"
STATE_FAILED = "FAILED"

SCOPE_BENCHMARK = "benchmark"
SCOPE_SUITE = "suite"


def utc_now_iso() -> str:
  """Returns the current UTC timestamp in ISO-8601 format."""
  return datetime.datetime.now(datetime.timezone.utc).isoformat()


def generate_run_id() -> str:
  """Generates a unique, filesystem-safe run identifier."""
  ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
  return f"{ts}-{uuid.uuid4().hex[:8]}"


def status_path(output_dir: epath.PathLike) -> epath.Path:
  """Returns `<output_dir>/live/status.json`."""
  return epath.Path(output_dir) / "live" / "status.json"


def stop_path(output_dir: epath.PathLike) -> epath.Path:
  """Returns `<output_dir>/live/stop.json`."""
  return epath.Path(output_dir) / "live" / "stop.json"


def _atomic_write_json(path: epath.Path, payload: dict[str, Any]) -> None:
  """Writes JSON atomically via epath temp-file + replace (local & CNS), or whole-object on GCS."""
  text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
  path.parent.mkdir(parents=True, exist_ok=True)
  path_str = os.fspath(path)
  if path_str.startswith("gs://"):
    path.write_text(text)
    return
  tmp_path = (
      path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}"
  )
  tmp_path.write_text(text)
  tmp_path.replace(path)


@dataclasses.dataclass(frozen=True)
class BenchmarkLiveStatus:
  """Per-benchmark progress and terminal state inside `LiveStatus`."""

  benchmark: str
  state: str
  completed_repeats: int
  total_repeats: int
  reason: str | None = None
  metrics: dict[str, dict[str, float | int | None]] = dataclasses.field(
      default_factory=dict
  )

  @classmethod
  def from_dict(cls, raw: Mapping[str, Any]) -> "BenchmarkLiveStatus":
    known = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in raw.items() if k in known})


@dataclasses.dataclass(frozen=True)
class LiveStatus:
  """Live status snapshot of an active or finished benchmark suite run."""

  run_id: str
  suite: str
  state: str
  started_at: str
  updated_at: str
  elapsed_s: float = 0.0
  reason: str | None = None
  benchmark: str = ""
  completed_benchmarks: int = 0
  total_benchmarks: int = 0
  completed_repeats: int = 0
  total_repeats: int = 0
  metrics: dict[str, dict[str, float | int | None]] = dataclasses.field(
      default_factory=dict
  )
  benchmarks: dict[str, BenchmarkLiveStatus] = dataclasses.field(
      default_factory=dict
  )
  output_dir: str | None = None
  schema_version: int = SCHEMA_VERSION

  def to_dict(self) -> dict[str, Any]:
    return dataclasses.asdict(self)

  def to_json(self) -> str:
    return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False)

  @classmethod
  def from_json(cls, payload: str) -> "LiveStatus":
    """Deserializes a LiveStatus snapshot from JSON."""
    raw = json.loads(payload)
    version = raw.get("schema_version")
    if version != SCHEMA_VERSION:
      raise ValueError(
          f"LiveStatus schema_version {version} != supported {SCHEMA_VERSION}."
      )
    known = {f.name for f in dataclasses.fields(cls)}
    filtered = {k: v for k, v in raw.items() if k in known}
    raw_benchmarks = filtered.get("benchmarks")
    if isinstance(raw_benchmarks, Mapping):
      filtered["benchmarks"] = {
          name: BenchmarkLiveStatus.from_dict(entry)
          for name, entry in raw_benchmarks.items()
      }
    return cls(**filtered)


@dataclasses.dataclass(frozen=True)
class StopRequest:
  """External preemption request written to `live/stop.json`."""

  reason: str
  requested_by: str
  requested_at: str
  run_id: str | None = None
  scope: str = SCOPE_SUITE
  schema_version: int = SCHEMA_VERSION

  def to_dict(self) -> dict[str, Any]:
    return dataclasses.asdict(self)

  @classmethod
  def from_json(cls, payload: str) -> "StopRequest":
    raw = json.loads(payload)
    known = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in raw.items() if k in known})


def write_status(output_dir: epath.PathLike, status: LiveStatus) -> epath.Path:
  """Atomically writes `live/status.json` under `output_dir`."""
  path = status_path(output_dir)
  _atomic_write_json(path, status.to_dict())
  return path


def read_status(output_dir: epath.PathLike) -> LiveStatus:
  """Reads `live/status.json` under `output_dir`."""
  path = status_path(output_dir)
  if not path.exists():
    raise FileNotFoundError(f"Live status file {path} does not exist.")
  return LiveStatus.from_json(path.read_text())


def read_stop_request(output_dir: epath.PathLike) -> StopRequest | None:
  """Reads `live/stop.json` under `output_dir`, or None if absent."""
  path = stop_path(output_dir)
  if not path.exists():
    return None
  try:
    return StopRequest.from_json(path.read_text())
  except (OSError, ValueError, TypeError) as e:
    logging.warning("Could not parse stop request at %s: %s", path, e)
    return None


def request_stop(
    output_dir: epath.PathLike,
    *,
    reason: str,
    requested_by: str,
    run_id: str | None = None,
    scope: str = SCOPE_SUITE,
) -> StopRequest:
  """Writes `live/stop.json` bound to `run_id`; first request for a run wins.

  When `run_id` is omitted, reads `<output_dir>/live/status.json` and binds to
  the active RUNNING run's `run_id` (raising `ValueError` if no RUNNING status
  exists). This ensures a stop file never lacks a `run_id` and can never
  accidentally stop future runs that reuse `output_dir`.

  Args:
    output_dir: Benchmark suite output directory containing `live/`.
    reason: Human- or agent-readable reason for the stop request.
    requested_by: Identifier of the caller requesting preemption.
    run_id: Optional target run ID; auto-bound from RUNNING status if None.
    scope: Either `"suite"` or `"benchmark"`.

  Returns:
    The active StopRequest stored in `live/stop.json`.
  """
  if scope not in (SCOPE_BENCHMARK, SCOPE_SUITE):
    raise ValueError(
        f"Invalid stop scope {scope!r}; expected {SCOPE_BENCHMARK!r} or"
        f" {SCOPE_SUITE!r}."
    )
  if run_id is None:
    try:
      live = read_status(output_dir)
    except FileNotFoundError as e:
      raise ValueError(
          f"Cannot request stop without run_id: no status.json in {output_dir}."
      ) from e
    if live.state != STATE_RUNNING or not live.run_id:
      raise ValueError(
          f"Cannot request stop without run_id: run in {output_dir} has state"
          f" {live.state!r}, not {STATE_RUNNING!r}."
      )
    run_id = live.run_id

  req = StopRequest(
      reason=reason,
      requested_by=requested_by,
      requested_at=utc_now_iso(),
      run_id=run_id,
      scope=scope,
  )
  path = stop_path(output_dir)
  path.parent.mkdir(parents=True, exist_ok=True)
  path_str = os.fspath(path)

  existing = read_stop_request(output_dir)
  if existing is not None:
    if existing.run_id == run_id:
      return existing
    # Replace stale stop file from a prior run (or legacy untagged file).
    _atomic_write_json(path, req.to_dict())
    return req

  # Use O_CREAT|O_EXCL only when parent is an actual local POSIX directory;
  # for remote or non-POSIX filesystems use epath atomic publish.
  if "://" not in path_str and os.path.isdir(os.fspath(path.parent)):
    text = (
        json.dumps(req.to_dict(), indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )
    try:
      fd = os.open(path_str, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
      with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
      return req
    except FileExistsError:
      winner = read_stop_request(output_dir)
      return winner if winner is not None else req

  _atomic_write_json(path, req.to_dict())
  return req


class ResultSink(abc.ABC):
  """OSS-clean hook interface for observing benchmark lifecycle and records.

  Process scoping:
  - `on_start`, `on_progress`, and `on_finish` are called on process 0 only.
  - `on_record` is called on every host after each repeat.
  - `on_finish` is called after the final multi-host barrier so all hosts'
    `results/host_<idx>.jsonl` files are flushed before ingestion.
  - Exceptions raised by sinks are caught and logged by the harness so a sink
    outage never fails a benchmark run.
  """

  def on_start(self, status: LiveStatus) -> None:
    """Called once on process 0 when the suite begins."""

  def on_record(self, record: results_lib.RunRecord) -> None:
    """Called on every host after each benchmark repeat."""

  def on_progress(self, status: LiveStatus) -> None:
    """Called on process 0 after each repeat with updated running stats."""

  def on_finish(self, status: LiveStatus) -> None:
    """Called on process 0 after the final barrier (COMPLETED/PREEMPTED/FAILED)."""


class LiveSidecarSink(ResultSink):
  """Default OSS sink that writes `<output_dir>/live/status.json` atomically."""

  def __init__(self, output_dir: epath.PathLike):
    self._output_dir = epath.Path(output_dir)

  def on_start(self, status: LiveStatus) -> None:
    write_status(self._output_dir, status)

  def on_progress(self, status: LiveStatus) -> None:
    write_status(self._output_dir, status)

  def on_finish(self, status: LiveStatus) -> None:
    write_status(self._output_dir, status)


@dataclasses.dataclass(frozen=True)
class PreemptionRule:
  """Automatic early-stop rule evaluated on process 0 after each repeat.

  Defaults to `min_repeats=4` counted after repeat 0 (`skip_first_repeat=True`)
  and `require_non_overlapping=True` so A/A noise does not cause false stops.
  """

  metric: str
  min_repeats: int = 4
  max_regression_pct: float | None = None
  max_value: float | None = None
  min_value: float | None = None
  skip_first_repeat: bool = True
  require_non_overlapping: bool = True
  scope: str = SCOPE_BENCHMARK

  def __post_init__(self):
    if self.min_repeats < 1:
      raise ValueError(f"min_repeats must be >= 1, got {self.min_repeats}.")
    if self.scope not in (SCOPE_BENCHMARK, SCOPE_SUITE):
      raise ValueError(
          f"Invalid rule scope {self.scope!r}; expected {SCOPE_BENCHMARK!r} or"
          f" {SCOPE_SUITE!r}."
      )
    # Validate regex upfront on all ranks before entering any barrier.
    re.compile(self.metric)

  @classmethod
  def from_dict(cls, raw: Mapping[str, Any]) -> "PreemptionRule":
    known = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in raw.items() if k in known})


@dataclasses.dataclass(frozen=True)
class PreemptionPolicy:
  """Suite-level automatic and external preemption configuration."""

  rules: tuple[PreemptionRule, ...] = ()
  max_elapsed_s: float | None = None
  check_stop_file: bool = True

  @classmethod
  def from_dict(cls, raw: Mapping[str, Any]) -> "PreemptionPolicy":
    rules = tuple(PreemptionRule.from_dict(r) for r in raw.get("rules", ()))
    return cls(
        rules=rules,
        max_elapsed_s=raw.get("max_elapsed_s"),
        check_stop_file=bool(raw.get("check_stop_file", True)),
    )


@dataclasses.dataclass(frozen=True)
class PreemptionDecision:
  """Rank-0 preemption decision broadcast verbatim to all processes."""

  should_stop: bool = False
  scope: str = SCOPE_SUITE
  reason: str | None = None
  source: str | None = None  # "manual" or "auto"

  def to_dict(self) -> dict[str, Any]:
    return dataclasses.asdict(self)

  @classmethod
  def from_dict(cls, raw: Mapping[str, Any]) -> "PreemptionDecision":
    return cls(
        should_stop=bool(raw.get("should_stop", False)),
        scope=str(raw.get("scope", SCOPE_SUITE)),
        reason=raw.get("reason"),
        source=raw.get("source"),
    )


def build_metric_progress(
    samples_by_metric: Mapping[str, Sequence[float]],
    baseline_metrics: Mapping[str, float] | None = None,
) -> dict[str, dict[str, float | int | None]]:
  """Computes per-metric running median, n, noise_pct, baseline, and delta_pct."""
  out: dict[str, dict[str, float | int | None]] = {}
  baseline_map = baseline_metrics or {}
  for key, values in sorted(samples_by_metric.items()):
    if not values:
      continue
    med = float(statistics.median(values))
    noise_pct = (
        100.0 * max(abs(v - med) for v in values) / abs(med)
        if med != 0
        else None
    )
    base = baseline_map.get(key)
    delta_pct = (
        100.0 * (med - base) / abs(base)
        if base is not None and base != 0
        else None
    )
    out[key] = {
        "median": med,
        "n": len(values),
        "noise_pct": noise_pct,
        "baseline": float(base) if base is not None else None,
        "delta_pct": delta_pct,
    }
  return out


class PreemptionController:
  """Evaluates manual stop requests and automatic preemption rules on rank 0."""

  def __init__(
      self,
      policy: PreemptionPolicy | None = None,
      *,
      output_dir: epath.PathLike | None = None,
      run_id: str | None = None,
  ):
    self._policy = policy or PreemptionPolicy()
    self._output_dir = (
        epath.Path(output_dir) if output_dir is not None else None
    )
    self._run_id = run_id

  def evaluate(
      self,
      *,
      completed_repeats: int,
      elapsed_s: float,
      samples_by_metric: Mapping[str, Sequence[float]],
      baseline_metrics: Mapping[str, float] | None = None,
  ) -> PreemptionDecision:
    """Returns a `PreemptionDecision` (must only be called on process 0)."""
    if self._policy.check_stop_file and self._output_dir is not None:
      stop_req = read_stop_request(self._output_dir)
      if (
          stop_req is not None
          and stop_req.run_id is not None
          and self._run_id is not None
          and stop_req.run_id == self._run_id
      ):
        return PreemptionDecision(
            should_stop=True,
            scope=stop_req.scope,
            reason=f"manual stop by {stop_req.requested_by}: {stop_req.reason}",
            source="manual",
        )

    if (
        self._policy.max_elapsed_s is not None
        and elapsed_s > self._policy.max_elapsed_s
    ):
      return PreemptionDecision(
          should_stop=True,
          scope=SCOPE_SUITE,
          reason=(
              f"suite elapsed {elapsed_s:.1f}s exceeded max_elapsed_s="
              f"{self._policy.max_elapsed_s:.1f}s"
          ),
          source="auto",
      )

    baseline_map = baseline_metrics or {}
    for rule in self._policy.rules:
      effective_repeats = (
          max(0, completed_repeats - 1)
          if rule.skip_first_repeat
          else completed_repeats
      )
      if effective_repeats < rule.min_repeats:
        continue
      pattern = re.compile(rule.metric)
      for key, raw_values in sorted(samples_by_metric.items()):
        values = raw_values[1:] if rule.skip_first_repeat else raw_values
        if len(values) < rule.min_repeats or not pattern.search(key):
          continue
        med = float(statistics.median(values))
        if rule.max_value is not None and med > rule.max_value:
          return PreemptionDecision(
              should_stop=True,
              scope=rule.scope,
              reason=(
                  f"{key} median={med:.4g} exceeded"
                  f" max_value={rule.max_value:.4g} after {len(values)} repeats"
              ),
              source="auto",
          )
        if rule.min_value is not None and med < rule.min_value:
          return PreemptionDecision(
              should_stop=True,
              scope=rule.scope,
              reason=(
                  f"{key} median={med:.4g} below min_value={rule.min_value:.4g}"
                  f" after {len(values)} repeats"
              ),
              source="auto",
          )
        if rule.max_regression_pct is not None and key in baseline_map:
          base = float(baseline_map[key])
          regressed, regression_pct = results_lib.check_regression(
              base,
              values,
              key,
              max_regression_pct=rule.max_regression_pct,
              require_non_overlapping=rule.require_non_overlapping,
          )
          if regressed and regression_pct is not None:
            return PreemptionDecision(
                should_stop=True,
                scope=rule.scope,
                reason=(
                    f"{key} regressed by {regression_pct:.1f}% vs baseline"
                    f" ({med:.4g} vs {base:.4g}, limit"
                    f" {rule.max_regression_pct:.1f}%) after {len(values)}"
                    " repeats"
                ),
                source="auto",
            )

    return PreemptionDecision(should_stop=False)
