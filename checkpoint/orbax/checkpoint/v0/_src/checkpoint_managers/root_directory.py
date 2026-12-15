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

"""Sets up and inspects the root directory of a checkpoint manager.

Shared by `CheckpointManager` and v1 `training.Checkpointer`. The barrier
names are those of `CheckpointManager`.
"""

from __future__ import annotations

import concurrent.futures
import datetime
import json
import time
from typing import Any, Callable, Mapping

from absl import logging
from etils import epath
import jax
from orbax.checkpoint.v0 import options as options_lib
from orbax.checkpoint.v0._src.metadata import checkpoint as checkpoint_metadata
from orbax.checkpoint.v0._src.metadata import checkpoint_info
from orbax.checkpoint.v0._src.metadata import root_metadata_serialization
from orbax.checkpoint.v0._src.multihost import multihost
from orbax.checkpoint.v0._src.path import step as step_lib


# Subdirectory of the root directory that holds the root metadata file.
METADATA_DIRECTORY_NAME = 'metadata'
# Name of the directory in a step, and of the file in it, holding its metrics.
METRICS_ITEM_NAME = 'metrics'


def _sync_global_processes(
    name: str, multiprocessing_options: options_lib.MultiprocessingOptions
) -> None:
  multihost.sync_global_processes(
      multihost.unique_barrier_key(
          name, prefix=multiprocessing_options.barrier_sync_key_prefix
      ),
      timeout=multihost.coordination_timeout(),
      processes=multiprocessing_options.active_processes,
  )


def create(
    directory: epath.Path,
    multiprocessing_options: options_lib.MultiprocessingOptions,
    *,
    path_permission_mode: int | None = None,
) -> None:
  """Creates `directory` if it does not already exist.

  The primary host creates the directory, then all processes (or only
  `multiprocessing_options.active_processes`, if set) sync on a barrier.

  Args:
    directory: The directory to create.
    multiprocessing_options: Names the primary host and the participating
      processes.
    path_permission_mode: The mode of the created directory.

  Raises:
    ValueError: If `active_processes` is empty, excludes `primary_host`, or
      excludes the current process (`multihost.process_index()`).
  """
  active_processes = multiprocessing_options.active_processes
  primary_host = multiprocessing_options.primary_host
  if active_processes is not None:
    if not active_processes:
      raise ValueError(
          'active_processes must be non-empty to create the root directory.'
      )
    if primary_host is not None and primary_host not in active_processes:
      raise ValueError(
          f'primary_host={primary_host} must be in'
          f' active_processes={active_processes} to create the root directory.'
      )
    process_index = multihost.process_index()
    if process_index not in active_processes:
      raise ValueError(
          f'Current process {process_index} must be in'
          f' active_processes={active_processes} to create the root directory.'
      )
  if not directory.exists() and multihost.is_primary_host(primary_host):
    # exists_ok=True is required, see b/362903314.
    directory.mkdir(parents=True, exist_ok=True, mode=path_permission_mode)
    logging.info('Created directory=%s', directory)
  _sync_global_processes(
      'CheckpointManager:create_directory', multiprocessing_options
  )




def save_root_metadata(
    metadata_directory: epath.Path,
    custom_metadata: Mapping[str, Any] | None,
    multiprocessing_options: options_lib.MultiprocessingOptions,
    *,
    write: Callable[[epath.Path, dict[str, Any]], None],
) -> dict[str, Any] | None:
  """Saves `custom_metadata` as the root metadata, unless it already exists.

  The primary host writes it, unless a previous run already did. Then all
  processes sync.

  Args:
    metadata_directory: The directory of the root metadata file.
    custom_metadata: The custom metadata to save. Nothing is saved if None.
    multiprocessing_options: Names the primary host and the participating
      processes.
    write: Writes serialized metadata to a file.

  Returns:
    The custom metadata, if this call wrote it. Otherwise, None.
  """
  saved = None
  if custom_metadata is not None and multihost.is_primary_host(
      multiprocessing_options.primary_host
  ):
    metadata_directory.mkdir(parents=True, exist_ok=True)
    file_path = checkpoint_metadata.root_metadata_file_path(metadata_directory)
    if not file_path.exists():  # May have been created by a previous run.
      saved = dict(custom_metadata)
      write(
          file_path,
          root_metadata_serialization.serialize(
              checkpoint_metadata.RootMetadata(custom_metadata=saved)
          ),
      )
  _sync_global_processes(
      'CheckpointManager:save_root_metadata', multiprocessing_options
  )
  return saved


def read_root_metadata(
    metadata_directory: epath.Path,
    *,
    read: Callable[[epath.Path], dict[str, Any] | None],
) -> checkpoint_metadata.RootMetadata | None:
  """Reads the root metadata.

  Falls back to the legacy root metadata file if the current one is missing.

  Args:
    metadata_directory: The directory of the root metadata file.
    read: Reads serialized metadata from a file, or returns None.

  Returns:
    The root metadata, or None if `metadata_directory` does not exist.

  Raises:
    IOError: If the root metadata file cannot be read.
  """
  if not metadata_directory.exists():
    return None
  file_path = checkpoint_metadata.root_metadata_file_path(metadata_directory)
  if not file_path.exists():
    logging.warning(
        'New root metadata file not found in directory: %s. '
        'Will try to read legacy file.',
        metadata_directory,
    )
    file_path = checkpoint_metadata.root_metadata_file_path(
        metadata_directory, legacy=True
    )
  serialized_metadata = read(file_path)
  if serialized_metadata is None:
    raise IOError(f'Failed to read metadata from {file_path}')
  return root_metadata_serialization.deserialize(serialized_metadata)


def read_step_metrics(step_directory: epath.Path, *, step: int) -> Any | None:
  """Returns the metrics saved with a step, or None if there are none.

  Reads the file directly, since this runs in background threads, where
  barriers cannot be used.

  Args:
    step_directory: The directory of the step.
    step: The step, for logging.
  """
  path = step_directory / METRICS_ITEM_NAME / METRICS_ITEM_NAME
  if not path.exists():
    logging.log_first_n(logging.INFO, 'Missing metrics for step %d', 1, step)
    return None
  return json.loads(path.read_text())


def load_checkpoint_infos(
    directory: epath.Path,
    name_format: step_lib.NameFormat[step_lib.Metadata],
    *,
    read_metrics: Callable[[int], Any | None],
    skip_metadata_read: bool = False,
) -> list[checkpoint_info.CheckpointInfo]:
  """Lists the finalized checkpoints in `directory`.

  Args:
    directory: The root directory.
    name_format: Finds the step directories in `directory`.
    read_metrics: Returns the metrics saved with a step, or None.
    skip_metadata_read: If True, does not read step metadata or metrics. The
      time of each checkpoint is then `datetime.datetime.min`.

  Returns:
    The checkpoints, sorted by increasing step.
  """
  if not directory.exists():
    return []
  start = time.time()
  step_metadatas = name_format.find_all(directory)

  def build_checkpoint_info(step_metadata):
    if skip_metadata_read:
      return checkpoint_info.CheckpointInfo(
          step=step_metadata.step, time=datetime.datetime.min, metrics=None
      )
    return checkpoint_info.CheckpointInfo(
        step=step_metadata.step,
        time=step_metadata.commit_timestamp,
        metrics=read_metrics(step_metadata.step),
    )

  with concurrent.futures.ThreadPoolExecutor() as executor:
    checkpoint_infos = list(executor.map(build_checkpoint_info, step_metadatas))
    checkpoint_infos.sort(key=lambda info: info.step)
    jax.monitoring.record_event_duration_secs(
        '/jax/checkpoint/read/load_all_step_metadata_duration_secs',
        time.time() - start,
    )
    logging.info(
        'Found %d checkpoint steps in %s',
        len(checkpoint_infos),
        directory,
    )
    return checkpoint_infos
