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

"""Parses benchmark YAML configurations to create a core.TestSuite.

YAML Structure:

suite_name: str
checkpoint_config:  # See configs.CheckpointConfig
  path: Optional[str]  # Path to load, null to generate.
  spec: Dict[str, Any]  # Spec to generate. {"dtype": ..., "shape": ...,
  "sharding": ...}
mesh_config: Optional[Dict[str, Any]]  # See configs.MeshConfig
simdevice: Optional[Dict[str, Any]]  # See configs.SimDeviceConfig
benchmarks: List[Dict[str, Any]]
  - generator: str  # Import path to core.BenchmarksGenerator subclass.
    options: Dict[str, Any]  # Kwargs for generator's options dataclass.

Example:

suite_name: My Awesome Benchmark Suite
checkpoint_config:
  spec:
    params: {dtype: float32, shape: [2048, 2048], sharding: [data, model]}
    step: int
mesh_config:
  mesh_axes: [data, model]
  ici_parallelism: {data: 2, model: 2}
  dcn_parallelism: {}
benchmarks:
  - generator: my.module.MyBenchmarkGenerator
    options: {batch_sizes: [64, 128], use_ssd: false}
"""

import importlib
from typing import Any

from absl import logging
from etils import epath
from orbax.checkpoint._src.testing.benchmarks.core import configs as config_lib
from orbax.checkpoint._src.testing.benchmarks.core import core
from orbax.checkpoint._src.testing.benchmarks.core import live_control
import yaml


# Top-level YAML key that selects the SimDevice backend.
_SIMDEVICE_KEY = 'simdevice'


def _import_class(class_path: str) -> type[Any]:
  """Dynamically imports a class from a string path."""
  try:
    module_path, class_name = class_path.rsplit('.', 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)
  except (ImportError, ValueError, AttributeError) as e:
    raise ImportError(f'Failed to import class {class_path}: {e}') from e


def _load_yaml_config(config_path: str) -> dict[str, Any]:
  """Loads a YAML configuration file."""
  logging.info('Loading configuration from: %s', config_path)
  try:
    with epath.Path(config_path).open('r') as f:
      return yaml.safe_load(f)
  except yaml.YAMLError as e:
    logging.error('Error parsing YAML file: %s', e)
    raise
  except FileNotFoundError:
    logging.error('Configuration file not found: %s', config_path)
    raise


def _validate_config(config: dict[str, Any]) -> None:
  """Performs basic validation on the loaded YAML config."""
  required_keys = ['suite_name', 'benchmarks']
  for key in required_keys:
    if key not in config:
      raise ValueError(f'Missing required key in YAML config: {key}')

  if not isinstance(config['benchmarks'], list):
    raise ValueError("'benchmarks' must be a list.")

  for i, benchmark_group in enumerate(config['benchmarks']):
    if not isinstance(benchmark_group, dict):
      raise ValueError(
          "Each item in 'benchmarks' must be a dict, got"
          f' {type(benchmark_group)} at index {i}'
      )
    if 'generator' not in benchmark_group:
      raise ValueError(f"Missing 'generator' in benchmarks entry at index {i}")
    if 'options' not in benchmark_group:
      raise ValueError(f"Missing 'options' in benchmarks entry at index {i}")
    if not isinstance(benchmark_group['options'], dict):
      raise ValueError(
          f"'options' must be a dict in benchmarks entry at index {i}"
      )
    options = benchmark_group['options']
    if options.get('capture_digests_path') and options.get(
        'reference_digests_path'
    ):
      raise ValueError(
          'capture_digests_path and reference_digests_path are mutually'
          f' exclusive in benchmarks entry at index {i}: a run either captures'
          ' digests or compares against them.'
      )
    if _SIMDEVICE_KEY in config and (
        options.get('capture_digests_path')
        or options.get('reference_digests_path')
    ):
      raise ValueError(
          'Correctness digests cannot be captured or compared on SimDevice'
          f' (benchmarks entry at index {i}): values that pass through a'
          ' compiled program are fabricated, so the digests do not describe'
          ' real data.'
      )

  # Raises if the `simdevice:` block is malformed.
  _parse_simdevice_config(config)


def _parse_checkpoint_configs(
    config: dict[str, Any],
) -> list[config_lib.CheckpointConfig]:
  """Builds the checkpoint configs from the YAML; defaults to a single one."""
  if 'checkpoint_configs' in config:
    return [
        config_lib.CheckpointConfig(**cc) for cc in config['checkpoint_configs']
    ]
  if 'checkpoint_config' in config:
    return [config_lib.CheckpointConfig(**config['checkpoint_config'])]
  return [config_lib.CheckpointConfig()]


def _parse_mesh_configs(
    config: dict[str, Any],
) -> list[config_lib.MeshConfig] | None:
  """Builds the mesh configs from the YAML, or None if unspecified."""
  if 'mesh_configs' in config:
    return [config_lib.MeshConfig(**mc) for mc in config['mesh_configs']]
  if 'mesh_config' in config:
    return [config_lib.MeshConfig(**config['mesh_config'])]
  return None


def _parse_simdevice_config(
    config: dict[str, Any],
) -> config_lib.SimDeviceConfig | None:
  """Builds the SimDevice config from the YAML, or None if unspecified."""
  if _SIMDEVICE_KEY not in config:
    return None
  block = config[_SIMDEVICE_KEY]
  if not isinstance(block, dict):
    raise ValueError(f"'{_SIMDEVICE_KEY}' must be a dict, got {type(block)}.")
  try:
    return config_lib.SimDeviceConfig(**block)
  except (TypeError, ValueError) as e:
    raise ValueError(f"Invalid '{_SIMDEVICE_KEY}' block: {e}") from e


def parse_config(
    config_path: str,
) -> tuple[
    list[config_lib.CheckpointConfig], list[config_lib.MeshConfig] | None
]:
  """Parses the checkpoint + mesh configs from a benchmark YAML.

  Pure parsing — no mesh construction or checkpoint generation. Callers that
  need to materialise a fixture (e.g. the `--generate_fixture` entrypoint) use
  the returned configs to drive `device_mesh` + `checkpoint_generation`.

  Args:
    config_path: Path to the YAML configuration file.

  Returns:
    A tuple of (checkpoint configs, mesh configs or None).
  """
  config = _load_yaml_config(config_path)
  return _parse_checkpoint_configs(config), _parse_mesh_configs(config)


def parse_simdevice_config(
    config_path: str,
) -> config_lib.SimDeviceConfig | None:
  """Parses the `simdevice:` block from a benchmark YAML.

  Kept separate from `parse_config` because it must be read before any JAX
  backend starts, to decide whether to run on SimDevice at all.

  Args:
    config_path: Path to the YAML configuration file.

  Returns:
    The SimDevice config, or None if the YAML has no `simdevice:` block.
  """
  return _parse_simdevice_config(_load_yaml_config(config_path))


def load_config(config_path: str) -> dict[str, Any]:
  """Loads and validates a benchmark YAML config into a raw dict.

  Args:
    config_path: Path to the YAML configuration file.

  Returns:
    The parsed, validated config dict.
  """
  config = _load_yaml_config(config_path)
  _validate_config(config)
  return config


def create_test_suite_from_config(
    config_path: str,
    output_dir: str | None = None,
    local_directory: str | None = None,
    remove_repeated_dir: bool = False,
    run_id: str | None = None,
    result_sinks: tuple[live_control.ResultSink, ...] = (),
) -> core.TestSuite:
  """Loads a benchmark YAML config and builds its TestSuite.

  Perf baseline capture/compare paths (`baseline_capture_path` /
  `baseline_path`) and each load benchmark's correctness-digest paths
  (`capture_digests_path` / `reference_digests_path`, under a benchmark's
  `options`) are read from the config itself — there is no run-flag override.

  Args:
    config_path: Path to the YAML configuration file.
    output_dir: Optional directory to store benchmark results in. If None,
      results will be stored in a temporary directory.
    local_directory: Optional local directory for benchmark results. This is
      used for ECM benchmarks.
    remove_repeated_dir: Whether to remove the generated repeat_* directories
      after execution.
    run_id: Optional stable run identifier shared across hosts.
    result_sinks: Optional OSS-clean ResultSink callbacks invoked during run.

  Returns:
    A TestSuite object containing all benchmarks generated from the config.
  """
  config = load_config(config_path)
  suite_name = config['suite_name']
  num_repeats = config.get('num_repeats', 1)
  checkpoint_configs = _parse_checkpoint_configs(config)
  mesh_configs = _parse_mesh_configs(config)
  baseline_capture_path = config.get('baseline_capture_path')
  baseline_path = config.get('baseline_path')
  preemption_raw = config.get('preemption')
  preemption_policy = (
      live_control.PreemptionPolicy.from_dict(preemption_raw)
      if isinstance(preemption_raw, dict)
      else None
  )

  generators: list[core.BenchmarksGenerator] = []

  for i, benchmark_group in enumerate(config['benchmarks']):
    generator_class_path = benchmark_group['generator']
    logging.info(
        'Processing benchmark group %d: %s', i + 1, generator_class_path
    )
    try:
      generator_class = _import_class(generator_class_path)
    except ImportError as e:
      logging.error('Failed to import generator class: %s', e)
      raise

    if not issubclass(generator_class, core.BenchmarksGenerator):
      raise TypeError(
          f'Class {generator_class_path} is not a subclass of'
          ' BenchmarksGenerator.'
      )

    options_class = generator_class.options_class
    if options_class is None:
      raise TypeError(
          f'Generator class {generator_class_path} is not decorated with'
          ' @benchmark_options.'
      )

    generator_options_dict = benchmark_group['options']
    try:
      generator_options = options_class.from_dict(generator_options_dict)
    except TypeError as e:
      logging.error(
          'Failed to instantiate options class %s with provided options %s: %s',
          options_class.__name__,
          generator_options_dict,
          e,
      )
      raise

    generator = generator_class(
        checkpoint_configs=checkpoint_configs,
        options=generator_options,
        output_dir=output_dir,
        mesh_configs=mesh_configs,
        local_directory=local_directory,
    )
    generators.append(generator)

  return core.TestSuite(
      name=suite_name,
      benchmarks_generators=generators,
      num_repeats=num_repeats,
      output_dir=output_dir,
      local_directory=local_directory,
      remove_repeated_dir=remove_repeated_dir,
      baseline_path=baseline_path,
      baseline_capture_path=baseline_capture_path,
      preemption_policy=preemption_policy,
      run_id=run_id,
      result_sinks=result_sinks,
  )
