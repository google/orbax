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

r"""Main script to run Orbax checkpoint benchmarks based on YAML configurations.


When running in an open-source environment (e.g., on a cluster with mpirun),
jax.distributed.initialize() will be called to set up the distributed system
using standard environment variables like JAX_COORDINATOR_ADDRESS,
JAX_PROCESS_ID and JAX_NUM_PROCESSES.
"""

import os

from absl import app
from absl import flags
from absl import logging
from etils import epath
import jax
from orbax.checkpoint._src.testing.benchmarks.core import checkpoint_generation
from orbax.checkpoint._src.testing.benchmarks.core import config_parsing
from orbax.checkpoint._src.testing.benchmarks.core import device_mesh
from orbax.checkpoint._src.testing.benchmarks.core import launch_env
from orbax.checkpoint._src.testing.benchmarks.core import live_control
from orbax.checkpoint._src.testing.benchmarks.core import simdevice_backend

try:
  # pylint: disable=g-import-not-at-top
  import pathwaysutils

  _PATHWAYS_AVAILABLE = True
except ImportError:
  _PATHWAYS_AVAILABLE = False

# Core Flags
_CONFIG_FILE = flags.DEFINE_string(
    'config_file',
    None,
    'Path to the YAML configuration file for the benchmark.',
    required=True,
)
_OUTPUT_DIRECTORY = flags.DEFINE_string(
    'output_directory',
    None,
    'Output directory for benchmark results.',
    required=True,
)
_LOCAL_DIRECTORY = flags.DEFINE_string(
    'local_directory',
    None,
    'Local directory for benchmark results. This is used for ECM benchmarks.',
)
_ENABLE_HLO_DUMP = flags.DEFINE_bool(
    'enable_hlo_dump',
    False,
    'Enables HLO dumping to a subdirectory within --output_directory.',
)
_REMOVE_REPEATED_DIR = flags.DEFINE_bool(
    'remove_repeated_dir',
    False,
    'Remove the generated repeat_* directories after execution.',
)
_GENERATE_FIXTURE = flags.DEFINE_bool(
    'generate_fixture',
    False,
    "If set, generate the synthetic checkpoint described by the config's "
    'checkpoint_config spec into --output_directory and exit, instead of '
    'running benchmarks.',
)
_RUN_ID = flags.DEFINE_string(
    'run_id',
    None,
    'Optional run identifier written to RunRecord and live/status.json.',
)




def _init_jax_distributed():
  """Initializes JAX distributed system if not managed by XManager."""

  try:
    if _PATHWAYS_AVAILABLE and pathwaysutils.is_pathways_backend_used():
      pathwaysutils.initialize()
      logging.info('Pathways initialized.')
    else:
      jax_platforms = os.environ.get('JAX_PLATFORMS')
      jax_coordinator_address = os.environ.get('JAX_COORDINATOR_ADDRESS')
      jax_process_id = os.environ.get('JAX_PROCESS_ID')
      jax_num_processes = os.environ.get('JAX_NUM_PROCESSES')
      jax_coordinator_port = os.environ.get('JAX_COORDINATOR_PORT')
      if jax_process_id is None and (jax_platforms or '').startswith('cpu'):
        # CPU runs on several machines (e.g. XPK CPU pods) take their place in
        # the launch from the platform's environment. TPU and GPU runs rely on
        # JAX's own cluster detection.
        launch = launch_env.resolve_multi_task()
        if launch is not None:
          logging.info('Launch environment: %s', launch)
          jax_coordinator_address = launch.coordinator_address
          jax_process_id = str(launch.task_id)
          jax_num_processes = str(launch.num_tasks)
      logging.info('JAX_PLATFORMS: %s', jax_platforms)
      logging.info(
          'JAX_COORDINATOR_ADDRESS: %s',
          jax_coordinator_address,
      )
      logging.info('JAX_PROCESS_ID: %s', jax_process_id)
      logging.info('JAX_NUM_PROCESSES: %s', jax_num_processes)
      logging.info('JAX_COORDINATOR_PORT: %s', jax_coordinator_port)
      if jax_num_processes is not None:
        jax_num_processes = int(jax_num_processes)
      if jax_process_id is not None:
        jax_process_id = int(jax_process_id)
      jax.distributed.initialize(
          coordinator_address=jax_coordinator_address,
          num_processes=jax_num_processes,
          process_id=jax_process_id,
          initialization_timeout=600,
      )
      logging.info('JAX distributed system initialized.')
      logging.info('Default JAX backend: %s', jax.default_backend())
      logging.info('Available devices: %s', jax.devices())
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.warning(
        'Failed to initialize JAX distributed system: %s. '
        'This is expected if running in a single-process environment. '
        'Continuing as single-process.',
        e,
        exc_info=True,
    )

  logging.info('JAX process index: %d', jax.process_index())
  logging.info('JAX process count: %d', jax.process_count())
  logging.info('JAX device count: %d', jax.device_count())
  logging.info('JAX local device count: %d', jax.local_device_count())


def _configure_hlo_dump(output_directory: str):
  """Sets the XLA_FLAGS environment variable to enable HLO dumping."""
  hlo_dump_path = epath.Path(output_directory) / 'hlo_dump'
  try:
    hlo_dump_path.mkdir(parents=True, exist_ok=True)
    logging.info('Created HLO dump directory: %s', hlo_dump_path)
  except OSError as e:
    logging.exception(
        'Failed to create HLO dump directory %s: %s', hlo_dump_path, e
    )
    raise

  xla_flags = os.environ.get('XLA_FLAGS', '')
  # Options: as_proto, as_text, as_url
  dump_flags = f'--xla_dump_to={hlo_dump_path} --xla_dump_hlo_as_proto'

  new_xla_flags = f'{xla_flags} {dump_flags}'.strip()
  os.environ['XLA_FLAGS'] = new_xla_flags
  logging.info('Set XLA_FLAGS for HLO dump: %s', new_xla_flags)


def _generate_fixture(config_file: str, output_directory: str) -> None:
  """Generates the synthetic checkpoint described by a config, then returns.

  Builds the data from the config's `checkpoint_config` spec on the config's
  mesh and writes it with `ocp.save`. The plumbing stops at this entrypoint:
  the benchmark classes are never involved in fixture generation.

  Args:
    config_file: Path to the YAML config whose `checkpoint_config` supplies the
      spec and whose `mesh_config` supplies the mesh.
    output_directory: Directory to write the generated Orbax checkpoint to.
  """
  checkpoint_configs, mesh_configs = config_parsing.parse_config(config_file)
  mesh = device_mesh.create_mesh(mesh_configs[0]) if mesh_configs else None
  checkpoint_generation.generate_and_save_checkpoint(
      checkpoint_configs[0], output_directory, mesh=mesh
  )


def _run_benchmarks(
    config_file: str,
    output_directory: str,
    local_directory: str | None = None,
    remove_repeated_dir: bool = False,
    run_id: str | None = None,
) -> None:
  """Runs Orbax checkpoint benchmarks based on a generator class and a config file.

  Args:
    config_file: Path to the YAML configuration file.
    output_directory: Directory to store benchmark results in.
    local_directory: Local directory for benchmark results. This is used for ECM
      benchmarks.
    remove_repeated_dir: Whether to remove the generated repeat_* directories
      after execution.
    run_id: Optional stable run identifier shared across hosts.

  Raises:
    RuntimeError: If any benchmark test fails.
  """
  logging.info('Running benchmarks from config: %s', config_file)
  logging.info('Output directory: %s', output_directory)
  try:
    epath.Path(output_directory).mkdir(parents=True, exist_ok=True)
    logging.info('Ensured output directory exists: %s', output_directory)
  except OSError as e:
    logging.exception(
        'Failed to create output directory %s: %s', output_directory, e
    )
    raise

  try:
    test_suite = config_parsing.create_test_suite_from_config(
        config_file,
        output_dir=output_directory,
        local_directory=local_directory,
        remove_repeated_dir=remove_repeated_dir,
        run_id=run_id,
    )
  except Exception as e:
    logging.error('Failed to create test suite from config: %s', e)
    raise

  logging.info('Benchmark test suite created successfully.')
  results = test_suite.run()
  last_status = test_suite.last_status
  if (
      last_status is not None
      and last_status.state == live_control.STATE_PREEMPTED
  ):
    logging.info(
        'Benchmark test suite preempted cleanly (run_id=%s): %s',
        last_status.run_id,
        last_status.reason,
    )
    return
  failed_results = [result for result in results if not result.is_successful()]
  if not failed_results:
    logging.info('Benchmark test suite run completed successfully.')
  else:
    error_messages = []
    for result in failed_results:
      error_messages.append(
          f'Test: {result.metrics.name}, Error: {repr(result.error)}'
      )
    exception_message = (
        'Benchmark test suite run failed with following errors:\n'
        + '\n'.join(error_messages)
    )
    raise RuntimeError(exception_message)


def main(argv: list[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f'Too many command-line arguments: {argv[1:]}')

  logging.info('run_benchmarks.py started.')

  # Before anything starts a JAX backend.
  simdevice_config = config_parsing.parse_simdevice_config(_CONFIG_FILE.value)
  if simdevice_config is not None:
    if simdevice_backend.needs_local_cluster(simdevice_config):
      simdevice_backend.run_local_cluster(simdevice_config)
      return
    simdevice_backend.activate(simdevice_config)

  _init_jax_distributed()
  simdevice_backend.check_process_count()

  if _ENABLE_HLO_DUMP.value:
    _configure_hlo_dump(_OUTPUT_DIRECTORY.value)
  else:
    logging.info('HLO dump is disabled.')

  xla_flags = os.environ.get('XLA_FLAGS')
  if xla_flags:
    logging.info('XLA_FLAGS is set to: %s', xla_flags)
  else:
    logging.info('XLA_FLAGS is not set in environment.')

  jax.config.update('jax_enable_x64', True)
  logging.info('Set jax_enable_x64=True')

  if _GENERATE_FIXTURE.value:
    logging.info(
        'Generating fixture from %s into %s',
        _CONFIG_FILE.value,
        _OUTPUT_DIRECTORY.value,
    )
    _generate_fixture(_CONFIG_FILE.value, _OUTPUT_DIRECTORY.value)
    logging.info('Fixture generation complete.')
    return

  _run_benchmarks(
      _CONFIG_FILE.value,
      _OUTPUT_DIRECTORY.value,
      _LOCAL_DIRECTORY.value,
      remove_repeated_dir=_REMOVE_REPEATED_DIR.value,
      run_id=_RUN_ID.value,
  )

  logging.info('run_benchmarks.py finished.')


if __name__ == '__main__':
  jax.config.config_with_absl()
  app.run(main)
