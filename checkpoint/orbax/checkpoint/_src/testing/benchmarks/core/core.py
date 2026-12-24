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

"""Core classes and functions for benchmarking Orbax."""

import abc
from collections.abc import Callable, Sequence
import dataclasses
import hashlib
import itertools
import os
import sys
import time
from typing import Any

from absl import logging
from etils import epath
import jax
from orbax.checkpoint._src.testing.benchmarks.core import baseline as baseline_lib
from orbax.checkpoint._src.testing.benchmarks.core import checkpoint_generation
from orbax.checkpoint._src.testing.benchmarks.core import configs
from orbax.checkpoint._src.testing.benchmarks.core import device_mesh
from orbax.checkpoint._src.testing.benchmarks.core import directory_setup
from orbax.checkpoint._src.testing.benchmarks.core import inventory as inventory_lib
from orbax.checkpoint._src.testing.benchmarks.core import live_control
from orbax.checkpoint._src.testing.benchmarks.core import metric as metric_lib
from orbax.checkpoint._src.testing.benchmarks.core import metrics_manager
from orbax.checkpoint._src.testing.benchmarks.core import multihost
from orbax.checkpoint._src.testing.benchmarks.core import results as results_lib



@dataclasses.dataclass(frozen=True, kw_only=True)
class BenchmarkOptions:
  """Base class for benchmark generator options.

  Attributes:
    enable_trace: Whether to capture a per-operation `jax.profiler` trace for
      each measured save/load. Off by default.
    trace_every_repeat: Whether to capture traces on every repeat, or only the
      first repeat (the default); traces on every repeat overflow the Trace
      Viewer.
    metric_tracemalloc_enabled: Opt-in tracemalloc collector. Included in
      benchmark identity when non-default so traced and untraced runs never pair
      in A/B comparisons.
    metric_rss_peak_enabled: Opt-in 5 ms host RSS peak sampler.
  """

  enable_trace: bool = False
  trace_every_repeat: bool = False
  metric_tracemalloc_enabled: bool = False
  metric_rss_peak_enabled: bool = False

  @classmethod
  def from_dict(cls, options_dict: dict[str, Any]) -> "BenchmarkOptions":
    """Creates a BenchmarkOptions subclass from a dictionary of options."""
    return cls(**options_dict)

  def is_valid(self) -> bool:
    """Returns whether the current option combination is valid."""
    return True


def benchmark_options(options_cls):
  """Decorator to associate a BenchmarkOptions subclass with a BenchmarksGenerator."""
  if not issubclass(options_cls, BenchmarkOptions):
    raise TypeError(
        "Decorating class must be a subclass of BenchmarkOptions, got"
        f" {options_cls}"
    )

  def wrapper(generator_cls):
    if not issubclass(generator_cls, BenchmarksGenerator):
      raise TypeError(
          "benchmark_options decorator can only be used on BenchmarksGenerator"
          f" subclasses, got {generator_cls}"
      )

    generator_cls.options_class = options_cls
    return generator_cls

  return wrapper


@dataclasses.dataclass
class TestContext:
  """Input object passed to each test function, providing pre-configured components for the test run.

  Attributes:
    pytree: The generated or loaded checkpoint data. May be None.
    path: The test directory path.
    options: The specific BenchmarkOptions for this test variant.
    mesh: The mesh used for sharding the checkpoint data.
    repeat_index: The index of the repeat run, if this test is run multiple
      times.
    local_path: The local path to store the checkpoint data.
    output_dir: The suite-level output directory. Used by `trace_path` to
      compose TB Profile-plugin-discoverable trace paths.
    name: The benchmark's stable hashed name. Used by `trace_path` as the
      Profile-plugin <run> segment so traces show up alongside scalars.
  """

  pytree: Any | None
  path: epath.Path
  options: BenchmarkOptions  # The specific options for this test variant.
  mesh: jax.sharding.Mesh | None = None
  repeat_index: int | None = None
  local_path: epath.Path | None = None
  output_dir: epath.Path | str | None = None
  name: str | None = None

  def trace_path(self, operation: str) -> epath.Path | None:
    """Trace destination for an operation, or None if no trace is captured.

    Args:
      operation: The operation label (e.g. `save`, `load`) used as the
        Profile-plugin run segment so each operation traces as a distinct run.

    Returns:
      The per-operation run directory under the suite's TensorBoard logdir
      (`<output_dir>/tensorboard/<name>__<operation>`), beneath which
      `jax.profiler` writes its `plugins/profile/<timestamp>/` tree so each
      operation surfaces as a separate Profile-tab run alongside the scalar
      runs. None when `options.enable_trace` is False, when `repeat_index` > 0
      and `options.trace_every_repeat` is False (first-repeat-only is the
      default; traces on every repeat overflow the Trace Viewer), or when
      `output_dir` or `name` is missing.
    """
    if not self.options.enable_trace:
      return None
    if (
        self.repeat_index is not None
        and self.repeat_index > 0
        and not self.options.trace_every_repeat
    ):
      return None
    if self.output_dir is None or self.name is None:
      return None
    return (
        epath.Path(self.output_dir)
        / "tensorboard"
        / f"{self.name}__{operation}"
    )


@dataclasses.dataclass
class TestResult:
  """Output object returned by each test function, containing the results of the test run, including collected metrics."""

  metrics: metric_lib.Metrics
  error: Exception | None = (
      None  # The error raised during the test run, if any.
  )
  path: epath.Path | None = None
  local_path: epath.Path | None = None
  inventory: inventory_lib.CheckpointInventory | None = None

  def is_successful(self) -> bool:
    """Returns whether the test run was successful."""
    return self.error is None


class Benchmark(abc.ABC):
  """An object that encapsulates a single, runnable benchmark test case, including its configuration and metadata."""

  def __init__(
      self,
      test_fn: Callable[[TestContext], TestResult],
      checkpoint_config: configs.CheckpointConfig,
      options: BenchmarkOptions,
      name: str,
      output_dir: str | None = None,
      mesh: jax.sharding.Mesh | None = None,
      local_directory: str | None = None,
  ):
    self.test_fn = test_fn
    self.checkpoint_config = checkpoint_config
    self.options = options
    self.mesh = mesh
    self.name = name
    self.output_dir = output_dir
    self.local_directory = local_directory

  def _build_test_context_summary(self, context: TestContext) -> str:
    """Builds a string summary of the test context."""
    pytree_summary = jax.tree_util.tree_map(
        lambda x: (
            f"shape={x.shape}, dtype={x.dtype}"
            if hasattr(x, "shape") and hasattr(x, "dtype")
            else str(x)
        ),
        context.pytree,
    )
    test_context_str = f"TestContext for '{self.name}':\n"
    test_context_str += f"Path: {context.path}\n"
    test_context_str += f"Options: {context.options}\n"
    test_context_str += f"PyTree Summary:\n{pytree_summary}\n"
    return test_context_str

  def run(self, repeat_index: int | None = None) -> TestResult:
    """Executes the benchmark test case."""
    name = self.name
    if repeat_index is not None:
      name += f"_repeat_{repeat_index}"
    logging.info(
        "[process_id=%s] Setting up test: %s",
        multihost.get_process_index(),
        name,
    )

    benchmark_metrics = metric_lib.Metrics(name=f"{name} Internal")
    with benchmark_metrics.measure(
        "sync_global_processes:benchmark:run", metric_keys=["time"]
    ):
      multihost.sync_global_processes("benchmark:run")

    path = directory_setup.setup_test_directory(
        self.name, self.output_dir, repeat_index
    )
    local_path = None
    if self.local_directory is not None:
      expanded_local_dir = os.path.expandvars(self.local_directory)
      local_path = epath.Path(expanded_local_dir) / self.name
      if repeat_index is not None:
        local_path = local_path / f"repeat_{repeat_index}"

    with benchmark_metrics.measure(
        "sync_global_processes:benchmark:setup_test_directory",
        metric_keys=["time"],
    ):
      multihost.sync_global_processes("benchmark:setup_test_directory")

    if self.checkpoint_config.path is not None:
      pytree = checkpoint_generation.load_checkpoint(
          self.checkpoint_config, mesh=self.mesh
      )
    elif self.checkpoint_config.spec is not None:
      pytree = checkpoint_generation.generate_checkpoint(
          self.checkpoint_config, mesh=self.mesh
      )
    else:
      pytree = None

    with benchmark_metrics.measure(
        "sync_global_processes:benchmark:setup_pytree", metric_keys=["time"]
    ):
      multihost.sync_global_processes("benchmark:setup_pytree")

    context = TestContext(
        pytree=pytree,
        path=path,
        options=self.options,
        mesh=self.mesh,
        repeat_index=repeat_index,
        local_path=local_path,
        output_dir=self.output_dir,
        name=self.name,
    )

    test_context_summary = self._build_test_context_summary(context)
    logging.info(test_context_summary)

    logging.info(
        "[process_id=%s] Executing test function: %s",
        multihost.get_process_index(),
        name,
    )
    try:
      result = self.test_fn(context)
      result.path = path
      result.local_path = local_path
      # Inventory captures bytes/files the benchmark wrote under context.path
      # (the per-run test dir). Only the primary host scans, and only on the
      # first repeat since MetricsManager keeps the first non-None inventory.
      if (
          multihost.get_process_index() == 0
          and repeat_index in (None, 0)
          and result.inventory is None
          and path is not None
      ):
        result.inventory = inventory_lib.scan_checkpoint(path)
    except Exception as e:  # pylint: disable=broad-exception-caught
      # We catch all exceptions to ensure that any error during the test
      # execution is recorded in the TestResult.
      if sys.version_info >= (3, 11):
        e.add_note(
            f"[process_id={multihost.get_process_index()}],"
            f" {test_context_summary[:100]}"
        )
      logging.error(
          "[process_id=%s] Test function '%s' context: %s, raised an"
          " exception: %s",
          multihost.get_process_index(),
          name,
          test_context_summary[:100],
          e,
          exc_info=True,
      )
      result = TestResult(
          metrics=metric_lib.Metrics(),
          error=e,
          path=path,
          local_path=local_path,
      )
    result.metrics.name = name

    result.metrics.report()
    benchmark_metrics.report()

    logging.info(
        "[process_id=%s] Test finished: %s",
        multihost.get_process_index(),
        name,
    )

    return result


class BenchmarksGenerator(abc.ABC):
  """An abstract base class for generating a matrix of benchmark tests.

  Subclasses define a set of configurable options. This class then computes
  the Cartesian product of all provided option values to generate a list
  of distinct `Benchmark` objects.

  Attributes:
    options_class: The dataclass type for the benchmark options, set by the
      @benchmark_options decorator.
  """

  options_class: type[BenchmarkOptions] | None = None

  def __init__(
      self,
      checkpoint_configs: Sequence[configs.CheckpointConfig],
      options: BenchmarkOptions,
      output_dir: str | None = None,
      mesh_configs: Sequence[configs.MeshConfig] | None = None,
      local_directory: str | None = None,
  ):
    """Initializes the generator.

    Args:
        checkpoint_configs: The checkpoint configurations, shared across all
          generated benchmarks.
        options: A dataclass instance defining the parameters to sweep over.
        output_dir: The directory to store the benchmark results in.
        mesh_configs: The mesh configurations, shared across all generated
          benchmarks. If None, no mesh will be created.
        local_directory: The local directory to store the benchmark results in.
    """
    if self.options_class is None:
      raise TypeError(
          f"BenchmarksGenerator subclass {self.__class__.__name__} must be"
          " decorated with @benchmark_options to set the 'options_class'"
          " attribute."
      )
    if not isinstance(options, self.options_class):
      raise TypeError(
          f"Expected options of type {self.options_class.__name__}, but got"
          f" {type(options).__name__}"
      )

    self._checkpoint_configs = checkpoint_configs
    self._mesh_configs = mesh_configs
    self._options = options
    self._output_dir = output_dir
    self._local_directory = local_directory

  @abc.abstractmethod
  def test_fn(self, test_context: TestContext) -> TestResult:
    """A user-defined test function that will be run for every generated benchmark variant."""

  def _get_options_product(self) -> Sequence[BenchmarkOptions]:
    """Computes the Cartesian product of all options in the dataclass."""
    option_value_lists = []
    option_fields = dataclasses.fields(self._options)
    for option_field in option_fields:
      value = getattr(self._options, option_field.name)
      if not isinstance(value, list):
        value = [value]
      option_value_lists.append(value)

    product = itertools.product(*option_value_lists)

    option_instances = []
    option_names = [field.name for field in option_fields]
    for p in product:
      kwargs = dict(zip(option_names, p))
      option_instance = self._options.__class__(**kwargs)
      if option_instance.is_valid():
        option_instances.append(option_instance)
        logging.info(
            "[process_id=%s] Generating valid option combination: %s",
            multihost.get_process_index(),
            option_instance,
        )
      else:
        logging.info(
            "[process_id=%s] Skipping invalid option combination: %s",
            multihost.get_process_index(),
            option_instance,
        )
    return option_instances

  def _get_meshes(
      self, skip_incompatible_mesh_configs: bool
  ) -> Sequence[jax.sharding.Mesh]:
    """Returns a list of meshes for all mesh configs that are compatible with the runtime environment."""
    meshes = []
    for mesh_config in self._mesh_configs:  # pyrefly: ignore[not-iterable]
      try:
        mesh = device_mesh.create_mesh(mesh_config)
        meshes.append(mesh)
      except ValueError as e:
        if not skip_incompatible_mesh_configs:
          raise ValueError(
              f"Failed to create mesh with config {mesh_config}: {e}"
          ) from e
        else:
          logging.warning(
              "Failed to create mesh with config %s: %s", mesh_config, e
          )
    if not meshes:
      raise ValueError("No compatibile meshes found.")
    return meshes

  def generate_benchmark_name(
      self,
      option: BenchmarkOptions,
      mesh: jax.sharding.Mesh,
      checkpoint_config: configs.CheckpointConfig,
  ) -> str:
    """Generates a unique, durable short benchmark name.

    Hashes sorted `(field_name, value)` pairs omitting fields at their default
    value, so adding a new opt-in default-False flag never renames existing
    benchmarks, while enabling a flag (like `metric_tracemalloc_enabled=True`)
    always produces a distinct name.

    Args:
      option: BenchmarkOptions instance for the variant.
      mesh: JAX mesh (or None) used for this benchmark.
      checkpoint_config: CheckpointConfig instance for this benchmark.

    Returns:
      Short benchmark identifier string `<ClassName>_<hash12>`.
    """
    class_name = self.__class__.__name__
    non_default_items = []
    for f in sorted(dataclasses.fields(option), key=lambda field: field.name):
      val = getattr(option, f.name)
      if f.default is not dataclasses.MISSING and val == f.default:
        continue
      if (
          f.default_factory is not dataclasses.MISSING
          and val == f.default_factory()
      ):
        continue
      non_default_items.append((f.name, val))
    option_sig = repr(non_default_items)
    long_name = (
        f"{class_name}-{option_sig}-{repr(mesh)}-{repr(checkpoint_config)}"
    )
    short_hash = hashlib.md5(long_name.encode()).hexdigest()[:12]
    return f"{class_name}_{short_hash}"

  def generate(
      self, skip_incompatible_mesh_configs: bool = True
  ) -> Sequence[Benchmark]:
    """Generates a list of `Benchmark` objects for all option combinations."""
    benchmarks = []
    option_combinations = self._get_options_product()
    if self._mesh_configs is None:
      meshes = [None]
    else:
      meshes = self._get_meshes(skip_incompatible_mesh_configs)

    for test_config_options, mesh, checkpoint_config in itertools.product(
        option_combinations, meshes, self._checkpoint_configs
    ):
      benchmark_name = self.generate_benchmark_name(
          test_config_options, mesh, checkpoint_config  # pyrefly: ignore[bad-argument-type]
      )
      benchmark_obj = Benchmark(
          test_fn=self.test_fn,
          name=benchmark_name,
          checkpoint_config=checkpoint_config,
          options=test_config_options,
          output_dir=self._output_dir,
          mesh=mesh,
          local_directory=self._local_directory,
      )
      benchmarks.append(benchmark_obj)

    return benchmarks


class TestSuite:
  """A class to orchestrate running and comparing a list of benchmarks."""

  def __init__(
      self,
      name: str,
      benchmarks_generators: Sequence[BenchmarksGenerator],
      output_dir: str | None = None,
      skip_incompatible_mesh_configs: bool = True,
      num_repeats: int = 1,
      local_directory: str | None = None,
      remove_repeated_dir: bool = False,
      baseline_path: str | None = None,
      baseline_capture_path: str | None = None,
      result_sinks: Sequence[live_control.ResultSink] = (),
      preemption_policy: live_control.PreemptionPolicy | None = None,
      run_id: str | None = None,
  ):
    self._name = name
    self._benchmarks_generators = benchmarks_generators
    self._skip_incompatible_mesh_configs = skip_incompatible_mesh_configs
    self._num_repeats = num_repeats
    self._output_dir = output_dir
    self._local_directory = local_directory
    self._remove_repeated_dir = remove_repeated_dir
    self._baseline_path = baseline_path
    self._baseline_capture_path = baseline_capture_path
    self._preemption_policy = preemption_policy
    self._run_id = run_id
    self._last_status: live_control.LiveStatus | None = None
    self._sinks: list[live_control.ResultSink] = []
    if output_dir:
      self._sinks.append(live_control.LiveSidecarSink(output_dir))
    self._sinks.extend(result_sinks)

    tensorboard_dir = None
    results_dir = None
    if output_dir:
      tensorboard_dir = epath.Path(output_dir) / "tensorboard"
      results_dir = epath.Path(output_dir) / "results"

    self._suite_metrics = metrics_manager.MetricsManager(
        name=name,
        num_repeats=num_repeats,
        tensorboard_dir=tensorboard_dir,
        results_dir=results_dir,
        run_id=run_id,
        result_sinks=self._sinks,
    )

  @property
  def last_status(self) -> live_control.LiveStatus | None:
    """The most recent `LiveStatus` snapshot built during `run()`."""
    return self._last_status

  def _notify_sinks(self, method: str, status: live_control.LiveStatus) -> None:
    """Invokes `method` on all registered sinks on process 0; logs errors."""
    self._last_status = status
    if multihost.get_process_index() != 0:
      return
    for sink in self._sinks:
      try:
        getattr(sink, method)(status)
      except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning(
            "ResultSink.%s failed (%s): %s", method, type(sink).__name__, e
        )

  def _load_baseline_means(
      self, benchmark_name: str, *, strict_for_preemption: bool = False
  ) -> dict[str, float] | None:
    """Loads baseline per-metric means for `benchmark_name` on process 0.

    When `strict_for_preemption` is True, requires the exact same known backend
    (`allow_unknown=False`) and identical topology (`jax_device_kind`,
    `jax_device_count`, `jax_process_count`, `platform_version`) so automatic
    regression preemption never fires against an incomparable baseline.

    Args:
      benchmark_name: Benchmark name used to resolve the baseline file.
      strict_for_preemption: Require strict backend/topology match.

    Returns:
      Mapping of metric key to baseline mean, or None when unavailable.
    """
    if multihost.get_process_index() != 0 or not self._baseline_path:
      return None
    resolved = baseline_lib.resolve_baseline_path(
        self._baseline_path, benchmark_name
    )
    try:
      baseline = baseline_lib.BaselineComparer(resolved).load()
    except (OSError, ValueError, TypeError) as e:
      logging.warning(
          "Could not load baseline %s for %s: %s", resolved, benchmark_name, e
      )
      return None
    manifest = self._suite_metrics.run_manifest
    mismatch = baseline_lib.benchmark_mismatch(baseline, benchmark_name)
    if mismatch:
      logging.warning("Skipping baseline for %s: %s", benchmark_name, mismatch)
      return None
    b_backend = str(baseline.manifest.get("backend", "unknown"))
    backend_reason = baseline_lib.backend_mismatch_reason(
        b_backend, manifest.backend, allow_unknown=not strict_for_preemption
    )
    if backend_reason:
      logging.warning(
          "Disabling baseline comparison for %s: %s",
          benchmark_name,
          backend_reason,
      )
      return None
    if strict_for_preemption:
      for field in ("jax_device_kind", "jax_device_count", "jax_process_count"):
        b_val = baseline.manifest.get(field)
        c_val = getattr(manifest, field, None)
        if b_val is None or b_val != c_val:
          logging.warning(
              "Disabling automatic regression preemption for %s: baseline %s=%r"
              " != current %r",
              benchmark_name,
              field,
              b_val,
              c_val,
          )
          return None
      b_pv = str(baseline.manifest.get("platform_version", ""))
      if (
          b_pv
          and manifest.platform_version
          and b_pv != manifest.platform_version
      ):
        logging.warning(
            "Disabling automatic regression preemption for %s:"
            " platform_version %r != %r",
            benchmark_name,
            b_pv,
            manifest.platform_version,
        )
        return None
    return {
        k: float(stats["mean"])
        for k, stats in baseline.metrics.items()
        if "mean" in stats
    }

  def _remove_repeat_directory(
      self, path: epath.Path | None, *, primary_only: bool = True
  ):
    """Removes the repeat directory for a specific repeat."""
    if path is None:
      return
    if primary_only and multihost.get_process_index() != 0:
      return

    try:
      logging.info("Removing repeat directory: %s", path)
      path.rmtree()
    except FileNotFoundError:
      logging.warning("Repeat directory %s not found. Skipping removal.", path)


  def run(self) -> Sequence[TestResult]:
    """Runs all benchmarks in the suite sequentially."""
    logging.info(
        "\n%s Running Test Suite: %s %s", "=" * 25, self._name, "=" * 25
    )

    started_at = live_control.utc_now_iso()
    start_monotonic = time.monotonic()
    local_run_id = self._run_id or live_control.generate_run_id()
    run_id = str(
        multihost.broadcast_from_primary("test_suite:run_id", local_run_id)
    )
    self._run_id = run_id
    self._suite_metrics.set_run_id(run_id)

    all_benchmarks: list[Benchmark] = []
    for i, generator in enumerate(self._benchmarks_generators):
      logging.info(
          "\n%s Running Generator %d: %s %s",
          "-" * 15,
          i + 1,
          generator.__class__.__name__,
          "-" * 15,
      )
      generated_benchmarks = generator.generate(
          self._skip_incompatible_mesh_configs
      )
      if not generated_benchmarks:
        logging.warning(
            "Generator %s produced no benchmarks.",
            generator.__class__.__name__,
        )
        continue
      all_benchmarks.extend(generated_benchmarks)

    controller = live_control.PreemptionController(
        self._preemption_policy,
        output_dir=self._output_dir,
        run_id=run_id,
    )
    benchmark_statuses: dict[str, live_control.BenchmarkLiveStatus] = {}
    preempted_benchmarks: set[str] = set()
    suite_preempted = False
    suite_reason: str | None = None
    all_results: list[TestResult] = []
    completed_benchmarks = 0

    def _make_status(
        state: str,
        *,
        benchmark_name: str = "",
        completed_repeats: int = 0,
        metrics_progress: (
            dict[str, dict[str, float | int | None]] | None
        ) = None,
        reason: str | None = None,
    ) -> live_control.LiveStatus:
      return live_control.LiveStatus(
          run_id=run_id,
          suite=self._name,
          state=state,
          started_at=started_at,
          updated_at=live_control.utc_now_iso(),
          elapsed_s=round(time.monotonic() - start_monotonic, 3),
          reason=reason,
          benchmark=benchmark_name,
          completed_benchmarks=completed_benchmarks,
          total_benchmarks=len(all_benchmarks),
          completed_repeats=completed_repeats,
          total_repeats=self._num_repeats,
          metrics=metrics_progress or {},
          benchmarks=dict(benchmark_statuses),
          output_dir=str(self._output_dir) if self._output_dir else None,
      )

    self._notify_sinks("on_start", _make_status(live_control.STATE_RUNNING))

    try:
      for bench_idx, benchmark in enumerate(all_benchmarks):
        has_auto_rules = bool(
            self._preemption_policy and self._preemption_policy.rules
        )
        baseline_means = self._load_baseline_means(
            benchmark.name, strict_for_preemption=has_auto_rules
        )
        bench_preempted = False
        bench_reason: str | None = None
        bench_failed = False
        completed_reps = 0
        progress_metrics: dict[str, dict[str, float | int | None]] = {}
        # Cross-host reduced repeat samples (used when automatic rules exist).
        gathered_samples: dict[str, list[float]] = {}

        for rep_idx in range(self._num_repeats):
          repeat_index = rep_idx if self._num_repeats > 1 else None
          logging.info(
              "\n--- Running test: %s (Repeat %d/%d) ---",
              benchmark.name,
              rep_idx + 1,
              self._num_repeats,
          )
          result = benchmark.run(repeat_index=repeat_index)
          all_results.append(result)
          if not result.is_successful():
            bench_failed = True
          self._suite_metrics.add_result(
              benchmark.name,
              result.metrics,
              benchmark_options=benchmark.options,
              checkpoint_config=benchmark.checkpoint_config,
              error=result.error,
              inventory=result.inventory,
              mesh=benchmark.mesh,
          )
          if self._remove_repeated_dir:
            multihost.sync_global_processes("test_suite:repeat_cleanup")
            self._remove_repeat_directory(result.path, primary_only=True)
            self._remove_repeat_directory(result.local_path, primary_only=False)

          completed_reps = rep_idx + 1
          # When automatic rules are configured, gather all hosts' repeat
          # metrics onto rank 0 so ceilings and regression rules watch every
          # rank (not only rank 0).
          if has_auto_rules:
            host_repeat_vals = {
                k: float(v)
                for k, (v, _) in result.metrics.results.items()
                if result.is_successful()
                and isinstance(v, (int, float))
                and not isinstance(v, bool)
            }
            all_hosts_vals = multihost.gather_on_primary(
                f"preempt_gather:b{bench_idx}:r{rep_idx}", host_repeat_vals
            )
            if multihost.get_process_index() == 0 and all_hosts_vals:
              union_keys = sorted(
                  set().union(*(d.keys() for d in all_hosts_vals))
              )
              for k in union_keys:
                vals = [d[k] for d in all_hosts_vals if k in d]
                if vals:
                  gathered_samples.setdefault(k, []).append(
                      results_lib.reduce_host_values(vals, k)
                  )

          if multihost.get_process_index() == 0:
            try:
              if has_auto_rules:
                samples = gathered_samples
              else:
                samples = self._suite_metrics.benchmark_metric_samples(
                    benchmark.name
                )
              progress_metrics = live_control.build_metric_progress(
                  samples, baseline_means
              )
              decision = controller.evaluate(
                  completed_repeats=completed_reps,
                  elapsed_s=time.monotonic() - start_monotonic,
                  samples_by_metric=samples,
                  baseline_metrics=baseline_means,
              )
            except Exception as e:  # pylint: disable=broad-exception-caught
              # Never skip broadcast_from_primary on rank-0 evaluation errors,
              # or non-primary ranks will block until the barrier timeout.
              logging.exception(
                  "Rank-0 preemption evaluation failed for %s; continuing"
                  " without preemption: %s",
                  benchmark.name,
                  e,
              )
              decision = live_control.PreemptionDecision(should_stop=False)
          else:
            decision = live_control.PreemptionDecision(should_stop=False)

          decision_payload = multihost.broadcast_from_primary(
              f"preempt:b{bench_idx}:r{rep_idx}", decision.to_dict()
          )
          decision = live_control.PreemptionDecision.from_dict(decision_payload)

          if decision.should_stop:
            logging.warning(
                "[process_id=%s] Preempting (%s, scope=%s): %s",
                multihost.get_process_index(),
                decision.source,
                decision.scope,
                decision.reason,
            )
            bench_preempted = True
            bench_reason = decision.reason
            preempted_benchmarks.add(benchmark.name)
            benchmark_statuses[benchmark.name] = (
                live_control.BenchmarkLiveStatus(
                    benchmark=benchmark.name,
                    state=live_control.STATE_PREEMPTED,
                    completed_repeats=completed_reps,
                    total_repeats=self._num_repeats,
                    reason=decision.reason,
                    metrics=progress_metrics,
                )
            )
            if decision.scope == live_control.SCOPE_SUITE:
              suite_preempted = True
              suite_reason = decision.reason
            self._notify_sinks(
                "on_progress",
                _make_status(
                    live_control.STATE_PREEMPTED
                    if suite_preempted
                    else live_control.STATE_RUNNING,
                    benchmark_name=benchmark.name,
                    completed_repeats=completed_reps,
                    metrics_progress=progress_metrics,
                    reason=decision.reason,
                ),
            )
            break

          benchmark_statuses[benchmark.name] = live_control.BenchmarkLiveStatus(
              benchmark=benchmark.name,
              state=live_control.STATE_RUNNING,
              completed_repeats=completed_reps,
              total_repeats=self._num_repeats,
              metrics=progress_metrics,
          )
          self._notify_sinks(
              "on_progress",
              _make_status(
                  live_control.STATE_RUNNING,
                  benchmark_name=benchmark.name,
                  completed_repeats=completed_reps,
                  metrics_progress=progress_metrics,
              ),
          )

        if not bench_preempted:
          completed_benchmarks += 1
          benchmark_statuses[benchmark.name] = live_control.BenchmarkLiveStatus(
              benchmark=benchmark.name,
              state=(
                  live_control.STATE_FAILED
                  if bench_failed
                  else live_control.STATE_COMPLETED
              ),
              completed_repeats=completed_reps,
              total_repeats=self._num_repeats,
              reason=bench_reason,
              metrics=progress_metrics,
          )
        if suite_preempted:
          break

      if not all_results:
        logging.warning("No benchmarks were run for this suite.")

      # Aggregate first (the cross-host gather runs here), then capture/compare
      # baselines from that aggregate.
      self._suite_metrics.generate_report()
      for benchmark in all_benchmarks:
        if benchmark.name not in preempted_benchmarks:
          self._capture_or_compare_baseline(benchmark)
      # Final barrier before on_finish so all hosts' JSONL files are flushed.
      multihost.sync_global_processes("test_suite:run_end")
      multihost.cleanup_broadcasts()

      if suite_preempted:
        final_state = live_control.STATE_PREEMPTED
      elif any(not r.is_successful() for r in all_results):
        final_state = live_control.STATE_FAILED
      else:
        final_state = live_control.STATE_COMPLETED
      last_name = all_benchmarks[-1].name if all_benchmarks else ""
      last_reps = (
          benchmark_statuses[last_name].completed_repeats
          if last_name in benchmark_statuses
          else 0
      )
      self._notify_sinks(
          "on_finish",
          _make_status(
              final_state,
              benchmark_name=last_name,
              completed_repeats=last_reps,
              reason=suite_reason,
          ),
      )
      return all_results
    except Exception as e:
      self._notify_sinks(
          "on_finish",
          _make_status(
              live_control.STATE_FAILED,
              reason=repr(e)[:1000],
          ),
      )
      raise

  def _capture_or_compare_baseline(self, benchmark: "Benchmark") -> None:
    """Captures and/or compares a baseline for one benchmark, post-aggregation.

    Runs after generate_report, so it reads the cross-host metric aggregate the
    suite gather produced. Only the primary host writes/reads.

    Args:
      benchmark: The benchmark whose name keys the baseline + its aggregated
        metrics, and whose options snapshot is recorded in a captured baseline.
        The capture/compare paths themselves are suite-level.
    """
    if multihost.get_process_index() != 0:
      return
    options = benchmark.options
    capture = self._baseline_capture_path
    compare = self._baseline_path
    if not capture and not compare:
      return
    metrics = self._baseline_metrics(benchmark.name)
    if capture:
      manifest = self._suite_metrics.run_manifest
      baseline = baseline_lib.Baseline(
          benchmark_name=benchmark.name,
          captured_at=manifest.captured_at,
          captured_at_sha=manifest.git_sha,
          fixture=str(benchmark.checkpoint_config.path or "generated"),
          config=dataclasses.asdict(options),
          metrics=metrics,
          manifest=dataclasses.asdict(manifest),
      )
      out = baseline_lib.BaselineRecorder(capture).write(baseline)
      logging.info("Wrote baseline for %s to %s", benchmark.name, out)
    if compare:
      compare = baseline_lib.resolve_baseline_path(compare, benchmark.name)
      comparer = baseline_lib.BaselineComparer(compare)
      try:
        baseline = comparer.load()
      except FileNotFoundError:
        logging.warning(
            "baseline_path=%s missing for %s; skipping compare.",
            compare,
            benchmark.name,
        )
        return
      mismatch = baseline_lib.benchmark_mismatch(
          baseline, benchmark.name
      ) or baseline_lib.backend_mismatch(
          baseline, self._suite_metrics.run_manifest.backend
      )
      if mismatch:
        logging.warning(
            "[baseline] Not comparing %s: %s.", benchmark.name, mismatch
        )
        return
      report = comparer.compare(metrics, baseline)
      lines = [_format_baseline_delta(d) for d in report.deltas]
      logging.info(
          "[baseline] %s vs %s:\n%s",
          benchmark.name,
          report.baseline.captured_at_sha,
          "\n".join(lines) if lines else "  (no overlapping metrics)",
      )

  def _baseline_metrics(
      self, benchmark_name: str
  ) -> dict[str, dict[str, float]]:
    """Cross-host metric aggregate for a benchmark, falling back to rank 0.

    Args:
      benchmark_name: The benchmark to aggregate.

    Returns:
      Metric key -> {stat: value}. Uses the all-host gather when available;
      otherwise wraps rank-0's per-repeat means as a `{"mean": value}` fallback.
    """
    aggregate = self._suite_metrics.cross_host_aggregates(benchmark_name)
    if aggregate is not None:
      return aggregate
    logging.warning(
        "Baseline for %s reflects rank-0 only; enable TensorBoard for the "
        "cross-host aggregate.",
        benchmark_name,
    )
    means = self._suite_metrics.mean_metrics(benchmark_name)
    return {key: {"mean": value} for key, value in means.items()}


def _format_baseline_delta(d: baseline_lib.MetricDelta) -> str:
  """Formats one baseline metric delta as a single report line.

  Args:
    d: The metric delta to render.

  Returns:
    A line with baseline/current values, plus the speedup ratio when defined.
  """
  line = f"  {d.key}: baseline={d.baseline:.4f} current={d.current:.4f}"
  if d.ratio is not None:
    line += f" ratio={d.ratio:.3f}x"
  return line
