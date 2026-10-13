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

"""MetadataManager class for Orbax PyTree checkpointing."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any, Optional
import uuid

from absl import logging
from etils import epath
import jax
from orbax.checkpoint.v0._src.logging import event_tracking
from orbax.checkpoint.v0._src.metadata import array_metadata_store as array_metadata_store_lib
from orbax.checkpoint.v0._src.metadata import tree as tree_metadata
from orbax.checkpoint.v0._src.multihost import dispatchers
from orbax.checkpoint.v0._src.multihost import multihost
from orbax.checkpoint.v0._src.multihost import pathways as pathways_multihost
from orbax.checkpoint.v0._src.path import async_path
from orbax.checkpoint.v0._src.path import format_utils
from orbax.checkpoint.v0._src.serialization import ocdbt_utils
from orbax.checkpoint.v0._src.serialization import tensorstore_utils as ts_utils
from orbax.checkpoint.v0._src.serialization import type_handlers
from orbax.checkpoint.v0._src.serialization import types



def _is_single_controller_dispatcher(
    dispatcher: dispatchers.Dispatcher | None,
) -> bool:
  """Returns whether `dispatcher` runs work on TPU workers of a controller."""
  if isinstance(dispatcher, dispatchers.ColocatedPythonDispatcher):
    return True
  return False


def _resolve_worker_primary_host(
    dispatcher: dispatchers.Dispatcher | None,
    devices: tuple[jax.Device, ...],
    primary_host: int | None,
) -> int | None:
  """Returns the worker primary host of a single-controller save.

  Mirrors `jax_array_handlers._resolve_worker_primary_host`, which elects the
  worker primary host that writes shared metadata during the save. Given the
  same dispatcher and devices, both return the same worker.

  Args:
    dispatcher: The dispatcher that ran the save on TPU workers, if any.
    devices: The devices of the saved `jax.Array`s.
    primary_host: The configured primary host.

  Returns:
    The worker primary host, or `primary_host` unchanged if the save was not
    dispatched to TPU workers by a single controller.
  """
  if (
      dispatcher is None
      or primary_host is None
      or not devices
      or not _is_single_controller_dispatcher(dispatcher)
  ):
    return primary_host
  return pathways_multihost.worker_primary_host(
      dispatcher, devices, primary_host
  )


class MetadataManager:
  """Manages file-system and metadata persistence for PyTree checkpoints."""

  def __init__(
      self,
      *,
      primary_host: int | None = 0,
      pytree_metadata_options: tree_metadata.PyTreeMetadataOptions = (
          tree_metadata.PYTREE_METADATA_OPTIONS
      ),
      array_metadata_store: Optional[array_metadata_store_lib.Store] = None,
      array_metadata_validator: array_metadata_store_lib.Validator = (
          array_metadata_store_lib.Validator()
      ),
      use_zarr3: bool = False,
      enable_post_merge_validation: bool = True,
  ):
    """Initializes MetadataManager.

    Args:
      primary_host: The process index of the primary host.
      pytree_metadata_options: `PyTreeMetadataOptions` to manage metadata.
      array_metadata_store: Optional `Store` instance for ArrayMetadata.
      array_metadata_validator: `Validator` for ArrayMetadata.
      use_zarr3: If True, use Zarr ver3 otherwise Zarr ver2.
      enable_post_merge_validation: If True, enables validation of the
        parameters after the finalize step.
    """
    self._primary_host = primary_host
    self._pytree_metadata_options = pytree_metadata_options
    self._array_metadata_store = array_metadata_store
    if self._array_metadata_store is not None:
      self._array_metadata_store.set_primary_host(self._primary_host)
    self._array_metadata_validator = array_metadata_validator
    self._use_zarr3 = use_zarr3
    self._enable_post_merge_validation = enable_post_merge_validation

  @property
  def primary_host(self) -> int | None:
    return self._primary_host

  @property
  def pytree_metadata_options(self) -> tree_metadata.PyTreeMetadataOptions:
    return self._pytree_metadata_options

  @property
  def array_metadata_store(self) -> Optional[array_metadata_store_lib.Store]:
    return self._array_metadata_store

  @property
  def array_metadata_validator(self) -> array_metadata_store_lib.Validator:
    return self._array_metadata_validator

  @property
  def use_zarr3(self) -> bool:
    return self._use_zarr3

  @property
  def enable_post_merge_validation(self) -> bool:
    return self._enable_post_merge_validation


  async def get_param_infos_with_write_shape(
      self,
      param_infos: Any,
      checkpoint_dir: epath.Path,
      *,
      dispatcher: dispatchers.Dispatcher | None = None,
      devices: tuple[jax.Device, ...] = (),
  ) -> Any:
    """Returns `param_infos` updated with `write_shape`.

    Args:
      param_infos: The PyTree of `ParamInfo` to update.
      checkpoint_dir: The checkpoint directory holding `array_metadatas/`.
      dispatcher: The dispatcher that ran the save on TPU workers, if any.
      devices: The devices of the saved `jax.Array`s.
    """
    if self._array_metadata_store is None:
      return param_infos
    if not multihost.is_primary_host(self._primary_host):
      return param_infos
    # In the single-controller setting the controller is always process 0 and
    # each TPU worker writes its own `ArrayMetadata`. Read the worker primary
    # host's: worker 0, unless it was not part of the save (e.g. Pathways
    # replica resize with slice 0 down) and another worker was elected.
    # Otherwise, read the current process's `ArrayMetadata`.
    if _is_single_controller_dispatcher(dispatcher) and devices:
      read_process_index = _resolve_worker_primary_host(
          dispatcher, devices, self._primary_host
      )
    else:
      read_process_index = multihost.process_index()
    if read_process_index is None:
      read_process_index = multihost.process_index()
    array_metadatas = await self._array_metadata_store.read(
        checkpoint_dir, process_index=read_process_index
    )
    if array_metadatas is None:
      jax_array_param_info = type_handlers.any_jax_array_param_info(param_infos)
      if jax_array_param_info is not None:
        raise ValueError(
            f'No ArrayMetadata found for process_index={read_process_index} in'
            f' the checkpoint directory: {checkpoint_dir}. But input PyTree'
            ' contains at least one jax.Array param_info:'
            f' {jax_array_param_info}.'
        )
      return param_infos

    assert isinstance(array_metadatas, list)
    array_metadatas_cache = {
        array_metadata.param_name: array_metadata
        for array_metadata in array_metadatas
    }

    def update_param_info(param_info: types.ParamInfo) -> types.ParamInfo:
      if not type_handlers.represents_jax_array(param_info):
        return param_info
      if param_info.name not in array_metadatas_cache:
        raise ValueError(
            f'No ArrayMetadata found for param_info: {param_info}, checkpoint'
            f' directory: {checkpoint_dir},'
            f' process_index={read_process_index}.'
        )
      return param_info.replace(
          write_shape=array_metadatas_cache[param_info.name].write_shape
      )

    return jax.tree.map(update_param_info, param_infos)

  async def write_metadata_file(
      self,
      directory: epath.Path,
      internal_tree_metadata: tree_metadata.InternalTreeMetadata,
  ) -> None:
    """Writes the pytree metadata file (`_METADATA`)."""
    if multihost.is_primary_host(self._primary_host):
      metadata_write_start_time = time.time()
      path = directory / format_utils.PYTREE_METADATA_FILE

      logging.vlog(
          1,
          'Writing pytree metadata file: %s with pytree_metadata_options: %s',
          path,
          self._pytree_metadata_options,
      )
      await async_path.write_text(
          path,
          json.dumps(internal_tree_metadata.to_json()),
      )
      jax.monitoring.record_event_duration_secs(
          '/jax/checkpoint/write/async/metadata_write_duration_secs',
          time.time() - metadata_write_start_time,
      )
      jax.monitoring.record_event_duration_secs(
          '/jax/orbax/write/background_meta_write_secs',
          time.time() - metadata_write_start_time,
      )

  async def read_metadata_file(
      self,
      directory: epath.Path,
      *,
      pytree_metadata_options: Optional[
          tree_metadata.PyTreeMetadataOptions
      ] = None,
  ) -> tree_metadata.InternalTreeMetadata:
    """Reads metadata file and returns internal tree metadata."""
    path = directory / format_utils.PYTREE_METADATA_FILE
    if not await async_path.exists(path):
      raise FileNotFoundError(
          f'Metadata file (named {format_utils.PYTREE_METADATA_FILE}) does not'
          f' exist at {directory}.'
      )
    options = (
        pytree_metadata_options
        if pytree_metadata_options is not None
        else self._pytree_metadata_options
    )
    logging.vlog(
        1,
        'Reading pytree metadata file: %s with pytree_metadata_options: %s',
        path,
        options,
    )
    metadata = tree_metadata.InternalTreeMetadata.from_json(
        json.loads(await async_path.read_text(path)),
        pytree_metadata_options=options,
    )

    # Log the read event for the checkpoint to the DM log.
    event_tracking.record_read_metadata_event(directory)

    return metadata


  async def finalize_async(
      self,
      directory: epath.Path,
  ) -> None:
    """Finalizes checkpoint save (merging OCDBT and validating ArrayMetadata)."""
    start_time = time.time()
    finalize_coros = []
    if self._array_metadata_store is not None:
      if self._primary_host is None:
        logging.log_first_n(
            logging.INFO,
            '[process=%s] Skipped cross-host ArrayMetadata validation'
            ' because all hosts are primary (e.g. local storage).',
            1,  # log only once
            multihost.process_index(),
        )
      elif multihost.is_primary_host(self._primary_host):
        finalize_coros.append(
            array_metadata_store_lib.validate_all_array_metadatas(
                self._array_metadata_validator,
                self._array_metadata_store,
                directory,
            )
        )

    async def merge_ocdbt_per_process_files():
      merge_start_time = time.time()
      ts_context = ts_utils.get_ts_context(use_ocdbt=True)
      await ocdbt_utils.merge_ocdbt_per_process_files(
          directory,
          ts_context=ts_context,
          use_zarr3=self._use_zarr3,
          enable_validation=self._enable_post_merge_validation,
      )
      jax.monitoring.record_event_duration_secs(
          '/jax/checkpoint/write/async/ocdbt_merge_duration_secs',
          time.time() - merge_start_time,
      )
      jax.monitoring.record_event_duration_secs(
          '/jax/orbax/write/background_ocdbt_merge_secs',
          time.time() - merge_start_time,
      )

    finalize_coros.append(merge_ocdbt_per_process_files())

    await asyncio.gather(*finalize_coros)
    end_time = time.time()
    logging.info(
        '[process=%s][thread=%s] Pytree save finalize (merge_ocdbt +'
        ' ArrayMetadata validation) completed. Time taken: %fs. use_zarr3=%s,'
        ' enable_post_merge_validation=%s, directory=%s',
        multihost.process_index(),
        threading.current_thread().name,
        end_time - start_time,
        self._use_zarr3,
        self._enable_post_merge_validation,
        directory,
    )
