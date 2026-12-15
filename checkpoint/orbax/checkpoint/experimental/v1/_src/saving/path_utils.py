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

"""Internal utilities for path handling in saving."""

import time

from absl import logging
import jax
from orbax.checkpoint.v0._src.path import async_path
from orbax.checkpoint.v0._src.path import atomicity_defaults
from orbax.checkpoint.v0._src.path import atomicity_types
from orbax.checkpoint.v0._src.path.snapshot import snapshot as snapshot_lib
from orbax.checkpoint.experimental.v1._src.context import context as context_lib
from orbax.checkpoint.experimental.v1._src.deletion import metadata as deletion_metadata
from orbax.checkpoint.experimental.v1._src.path import types as path_types
from orbax.checkpoint.experimental.v1._src.synchronization import multihost
from orbax.checkpoint.experimental.v1._src.synchronization import synchronization


def get_temporary_path(
    path: path_types.Path,
    *,
    context: context_lib.Context,
    snapshot_type: snapshot_lib.SnapshotType | None = None,
) -> atomicity_types.TemporaryPath:
  """Gets a :py:class:`~.atomicity_types.TemporaryPath` for the given path.

  Args:
    path: The final path to use for the checkpoint.
    context: The Orbax context.
    snapshot_type: The type of snapshot to use for the temporary path.

  Returns:
    A TemporaryPath for the given path.
  """
  temporary_path_cls = atomicity_defaults.get_default_temporary_path_class(
      path,
      atomicity_options=context.atomicity.v0(),
  )
  tmpdir = temporary_path_cls.from_final(
      path,
      # Ensure metadata store is NOT passed, to prevent separate metadata
      # writing.
      checkpoint_metadata_store=None,
      file_options=context.file_options.v0(),
      snapshot_type=snapshot_type,
  )
  return tmpdir


async def remove_existing_path(
    path: path_types.Path,
    *,
    context: context_lib.Context,
) -> None:
  """Removes the existing path.

  Args:
    path: The path to remove.
    context: The Orbax context.
  """
  if multihost.is_primary_host(context.multiprocessing_options.primary_host):
    logging.info(
        '[process=%s] Specified `overwrite`: removing existing path.',
        multihost.process_index(),
    )
    await async_path.rmtree(path)
  await multihost.sync_global_processes(
      multihost.unique_barrier_key(
          'save_checkpointables_async:rmtree',
          prefix=context.multiprocessing_options.barrier_sync_key_prefix,
      ),
      operation_id=synchronization.get_operation_id(),
      processes=context.multiprocessing_options.active_processes,
  )


async def maybe_overwrite_existing(
    path: path_types.Path,
    *,
    overwrite: bool,
    context: context_lib.Context,
) -> None:
  """Checks if the path exists and overwrites it if necessary.

  Args:
    path: The path to check.
    overwrite: Whether to overwrite the path if it exists.
    context: The Orbax context.

  Raises:
    ValueError: If the path exists and overwrite is False.
  """
  start = time.time()
  await deletion_metadata.ensure_available(path)
  # Sync before and after existence check, since otherwise the processes may
  # not agree and it is possible for one process to run ahead and create the
  # directory before another has checked for its existence.
  await multihost.sync_global_processes(
      multihost.unique_barrier_key(
          'save_checkpointables_async:maybe_overwrite_existing:pre',
          prefix=context.multiprocessing_options.barrier_sync_key_prefix,
      ),
      operation_id=synchronization.get_operation_id(),
      processes=context.multiprocessing_options.active_processes,
  )
  if await async_path.exists(path):
    if overwrite:
      await remove_existing_path(path, context=context)
    else:
      raise ValueError(f'Destination {path} already exists.')
  await multihost.sync_global_processes(
      multihost.unique_barrier_key(
          'save_checkpointables_async:maybe_overwrite_existing:post',
          prefix=context.multiprocessing_options.barrier_sync_key_prefix,
      ),
      operation_id=synchronization.get_operation_id(),
      processes=context.multiprocessing_options.active_processes,
  )
  if multihost.is_primary_host(context.multiprocessing_options.primary_host):
    jax.monitoring.record_event_duration_secs(
        '/jax/orbax/write/blocking_prepare_destination_secs',
        time.time() - start,
    )


async def prepare_destination_pre_creation(
    path: path_types.Path,
    *,
    overwrite: bool,
) -> None:
  """Barrier-free `maybe_overwrite_existing`, run as `pre_create_fn`.

  Runs on the primary host only, right before `tmp_path.create()`; other hosts
  wait on the directory-creation signals instead of barriers.

  Args:
    path: The final checkpoint path.
    overwrite: Whether to remove the path if it exists.

  Raises:
    ValueError: If the path exists and overwrite is False.
    deletion_metadata.DeletionInProgressError: If the path has an unfinished
      deletion.
    deletion_metadata.DeletionRecoveryError: If the path has an invalid
      deletion record.
  """
  start = time.time()
  await deletion_metadata.ensure_available(path)
  if await async_path.exists(path):
    if not overwrite:
      raise ValueError(f'Destination {path} already exists.')
    logging.info(
        '[process=%s] Specified `overwrite`: removing existing path.',
        multihost.process_index(),
    )
    await async_path.rmtree(path)
  jax.monitoring.record_event_duration_secs(
      '/jax/orbax/write/background_prepare_destination_secs',
      time.time() - start,
  )
