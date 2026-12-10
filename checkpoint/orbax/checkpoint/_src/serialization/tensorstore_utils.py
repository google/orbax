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

"""TensorStore serialization helper functions."""

import base64
from collections.abc import Mapping, Sequence
import copy
import dataclasses
import enum
import functools
import json
import math
import os
import re
from typing import Any, TypeAlias

from absl import flags
from absl import logging
from etils import epath
import jax
import jax.numpy as jnp
import numpy as np
from orbax.checkpoint._src.arrays import subchunking
from orbax.checkpoint._src.arrays import types as arrays_types
from orbax.checkpoint._src.metadata import array_metadata
from orbax.checkpoint._src.metadata import sharding as sharding_metadata
from orbax.checkpoint._src.metadata import value as value_metadata
from orbax.checkpoint._src.path import async_path
from orbax.checkpoint._src.path import gcs_utils
from orbax.checkpoint._src.serialization import ocdbt_process_spec as ocdbt_process_spec_lib
from orbax.checkpoint._src.serialization import types
import tensorstore as ts

JsonSpec: TypeAlias = dict[str, Any]
Shape: TypeAlias = arrays_types.Shape
DType: TypeAlias = arrays_types.DType
ArrayMetadata: TypeAlias = array_metadata.ArrayMetadata
Compression: TypeAlias = value_metadata.Compression
ExtMetadata: TypeAlias = array_metadata.ExtMetadata
SerializedArrayMetadata: TypeAlias = array_metadata.SerializedArrayMetadata

OcdbtProcessSpec: TypeAlias = ocdbt_process_spec_lib.OcdbtProcessSpec

FILE_DRIVER = 'file'
DEFAULT_DRIVER = FILE_DRIVER


@functools.cache
def _is_kvstore_driver_registered(driver: str) -> bool:
  """Returns whether TensorStore has the KvStore driver `driver`."""
  try:
    ts.KvStore.Spec({'driver': driver, 'path': '/'})
  except ValueError:
    return False
  return True


def _local_driver() -> str:
  """Returns the KvStore driver for local (non-GCS) paths.

  `DEFAULT_DRIVER`, or `FILE_DRIVER` if TensorStore doesn't have a driver
  registered under that name. Checked on first use rather than at import time.
  """
  if DEFAULT_DRIVER != FILE_DRIVER and not _is_kvstore_driver_registered(
      DEFAULT_DRIVER
  ):
    _warn_local_driver_fallback(DEFAULT_DRIVER)
    return FILE_DRIVER
  return DEFAULT_DRIVER


@functools.cache
def _warn_local_driver_fallback(driver: str) -> None:
  logging.warning(
      'TensorStore has no %r KvStore driver; using the %r driver for local'
      ' paths.',
      driver,
      FILE_DRIVER,
  )


PROCESS_SUBDIR_PREFIX = ocdbt_process_spec_lib.PROCESS_PREFIX
REPLICA_SUBDIR_SUFFIX = ocdbt_process_spec_lib.REPLICA_SUFFIX

# OCDBT-specific options.

_DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE = 2**31  # 2 GiB
_GCS_OCDBT_TARGET_DATA_FILE_SIZE = 400 * 2**20  # 400 MiB
# By default, OCDBT stores both values (i.e. kvstore values, which are
# .zarray metadata files and array chunk data files) and OCDBT B-tree metadata
# (version tree nodes, b-tree nodes and inlined values) in the same data files
# under 'd/' subdirectory. When store_ocdbt_metadata_and_values_separately
# is enabled in ArrayWriteSpec, B-tree metadata will be stored in separate files
# under 'ocdbt_meta/' subdirectory, while values will be stored in files under
# 'ocdbt_data/' subdirectory.
_OCDBT_DEFAULT_DATA_PREFIX = 'd/'
_OCDBT_SPLIT_VALUE_DATA_PREFIX = 'ocdbt_data/'
_OCDBT_SPLIT_META_DATA_PREFIX = 'ocdbt_meta/'
_OCDBT_TMP_METADATA_PREFIX = 'ocdbt_tmp_meta/'

ZARR_VER2 = 'zarr'
ZARR_VER3 = 'zarr3'

# Even if the data is equal to the fill value, we still want to write it
# to the checkpoint. This results in unnecessary writes in some edge
# cases, but it allows us to verify that data was actually written when
# later restoring.
# Must match `store_data_equal_to_fill_value` property in Orbax
# metadata.
STORE_ARRAY_DATA_EQUAL_TO_FILL_VALUE = True


# How many TS data files can be buffered at once. We may expect that the number
# of files being concurrently written to be less than this limit.
_BASE_TS_CONTEXT = {
    'file_io_concurrency': {'limit': 128},
}
_DEFAULT_OCDBT_TS_CONTEXT = {
    **_BASE_TS_CONTEXT,
    # Provide cache pool for B-tree nodes to avoid repeated reads.
    # 100MB limit.
    **{'cache_pool#ocdbt': {'total_bytes_limit': 100000000}},
}

# Context resource of TensorStore's `file` KvStore driver that configures
# retries of transient I/O errors.
_FILE_IO_RETRIES_RESOURCE = 'file_io_retries'

# Retries of local file operations that fail with a transient I/O error (EIO),
# such as a write to a GCSFuse mount whose upload stalls. The flags below
# configure them. When enabled, the retries apply to every context returned by
# `get_ts_context`, which Orbax creates for each save and restore, so they
# cover array data and OCDBT metadata. They do not cover files that Orbax
# writes without TensorStore, such as `_METADATA`. String leaves written by
# `type_handlers.StringHandler` only get the default values of the flags,
# because that handler's context is usually created at import time, before
# flags are parsed.
#
# TensorStore needs positive delays, which are passed to it in whole
# milliseconds, hence the lower bound of the delay flags.
#
# The flags are referred to by name, rather than through the `FlagHolder`s that
# `DEFINE_*` returns, to also work with absl versions whose validators do not
# accept `FlagHolder`s.
_FILE_IO_MAX_RETRIES_FLAG = 'orbax_file_io_max_retries'
_FILE_IO_RETRY_INITIAL_DELAY_FLAG = 'orbax_file_io_retry_initial_delay_secs'
_FILE_IO_RETRY_MAX_DELAY_FLAG = 'orbax_file_io_retry_max_delay_secs'

flags.DEFINE_integer(
    _FILE_IO_MAX_RETRIES_FLAG,
    0,
    'Maximum number of times TensorStore retries a local file read, write or'
    ' delete that fails with a transient I/O error (EIO), e.g. a write to a'
    ' GCSFuse mount whose upload stalls. 0 disables retries. Only applies to'
    ' paths that Orbax accesses through the TensorStore "file" driver. Ignored,'
    ' with a warning, by TensorStore versions that cannot retry file I/O.',
    lower_bound=0,
)
flags.DEFINE_float(
    _FILE_IO_RETRY_INITIAL_DELAY_FLAG,
    1.0,
    'Upper bound, in seconds, of the backoff delay before the first retry'
    f' enabled by --{_FILE_IO_MAX_RETRIES_FLAG}. The bound doubles on each'
    f' further retry, up to --{_FILE_IO_RETRY_MAX_DELAY_FLAG}. Each delay is'
    ' random, between half of the bound and the bound.',
    lower_bound=0.001,
)
flags.DEFINE_float(
    _FILE_IO_RETRY_MAX_DELAY_FLAG,
    32.0,
    'Largest upper bound, in seconds, of the backoff delay between retries'
    f' enabled by --{_FILE_IO_MAX_RETRIES_FLAG}. Must not be less than'
    f' --{_FILE_IO_RETRY_INITIAL_DELAY_FLAG}.',
    lower_bound=0.001,
)

_REMOTE_URL_PREFIXES = ['gs://', 's3://']
_REMOTE_DRIVER_VALIDATIONS = [
    {'driver': 'gcs', 'path_regex': None},
    {'driver': 'gcs_grpc', 'path_regex': None},
    {'driver': 's3', 'path_regex': None},
]



@functools.cache
def _is_context_resource_registered(resource: str) -> bool:
  """Returns whether TensorStore has the context resource `resource`."""
  try:
    ts.Context({resource: {}})
  except ValueError:
    return False
  return True


def _file_io_retry_delays_are_ordered(delays: Mapping[str, float]) -> bool:
  """Returns whether the maximum retry delay is at least the initial one."""
  return (
      delays[_FILE_IO_RETRY_MAX_DELAY_FLAG]
      >= delays[_FILE_IO_RETRY_INITIAL_DELAY_FLAG]
  )


# The validator rejects bad delays when flags are parsed or assigned, rather
# than at the first save or restore.
flags.register_multi_flags_validator(
    [_FILE_IO_RETRY_INITIAL_DELAY_FLAG, _FILE_IO_RETRY_MAX_DELAY_FLAG],
    _file_io_retry_delays_are_ordered,
    message=(
        f'--{_FILE_IO_RETRY_MAX_DELAY_FLAG} must not be less than'
        f' --{_FILE_IO_RETRY_INITIAL_DELAY_FLAG}.'
    ),
)


@functools.cache
def _warn_file_io_retries_unsupported() -> None:
  logging.warning(
      'TensorStore has no "%s" context resource, so it cannot retry file I/O,'
      ' and --%s is ignored. The resource is provided by the "file" KvStore'
      ' driver of TensorStore versions that support retries, so this'
      ' TensorStore is either too old or built without that driver.',
      _FILE_IO_RETRIES_RESOURCE,
      _FILE_IO_MAX_RETRIES_FLAG,
  )


@functools.cache
def _log_file_io_retries(
    max_retries: int, initial_delay: str, max_delay: str
) -> None:
  logging.info(
      'TensorStore retries transient local file I/O errors: max_retries=%d,'
      ' initial_delay=%s, max_delay=%s.',
      max_retries,
      initial_delay,
      max_delay,
  )


def _flag_value(name: str) -> Any:
  """Returns the current value of a flag, whether or not flags were parsed."""
  # `flags.FLAGS.<name>` and `FlagHolder.value` raise while absl flags are not
  # parsed, which is the case when Orbax creates a context at import time and
  # in programs that do not use `absl.app`. Reading the `Flag` object works in
  # both cases and keeps a value that was assigned programmatically.
  return flags.FLAGS[name].value


def _file_io_retries() -> JsonSpec | None:
  """Returns the `file_io_retries` context resource configured through flags.

  Returns:
    The resource spec, or `None` if retries are disabled or TensorStore cannot
    retry file I/O. In both cases the context must stay unchanged.
  """
  max_retries = _flag_value(_FILE_IO_MAX_RETRIES_FLAG)
  if not max_retries:
    return None
  if not _is_context_resource_registered(_FILE_IO_RETRIES_RESOURCE):
    # Not an error, so that a positive default of the flag cannot break
    # programs that use a TensorStore version without retries.
    _warn_file_io_retries_unsupported()
    return None
  # TensorStore parses durations such as "1500ms", but not floats.
  initial_delay_ms = round(
      _flag_value(_FILE_IO_RETRY_INITIAL_DELAY_FLAG) * 1000
  )
  max_delay_ms = round(_flag_value(_FILE_IO_RETRY_MAX_DELAY_FLAG) * 1000)
  initial_delay = f'{initial_delay_ms}ms'
  max_delay = f'{max_delay_ms}ms'
  _log_file_io_retries(max_retries, initial_delay, max_delay)
  return {
      'max_retries': max_retries,
      'initial_delay': initial_delay,
      'max_delay': max_delay,
  }


def get_ts_context(
    *,
    use_ocdbt: bool = True,
    file_io_concurrency_limit: int | None = None,
    data_copy_concurrency_limit: int | None = None,
) -> ts.Context:
  """Creates a TensorStore context object.

  For use with Orbax serialization APIs, or when directly opening a
  `TensorStore` object.

  If the `--orbax_file_io_max_retries` flag is positive and TensorStore can
  retry file I/O, the context also retries local file operations that fail with
  a transient I/O error.

  Args:
    use_ocdbt: Whether to use OCDBT driver. Adds options specific to OCDBT if
      True.
    file_io_concurrency_limit: Optionally overrides the thread pool size for
      file I/O.
    data_copy_concurrency_limit: Optionally overrides the thread pool size for
      compressing and copying data.

  Returns:
    A TensorStore context object.
  """
  context: JsonSpec = copy.deepcopy(
      _DEFAULT_OCDBT_TS_CONTEXT if use_ocdbt else _BASE_TS_CONTEXT
  )
  if file_io_concurrency_limit is not None:
    context.setdefault('file_io_concurrency', {})[
        'limit'
    ] = file_io_concurrency_limit
  if data_copy_concurrency_limit is not None:
    context.setdefault('data_copy_concurrency', {})[
        'limit'
    ] = data_copy_concurrency_limit
  file_io_retries = _file_io_retries()
  if file_io_retries is not None:
    context[_FILE_IO_RETRIES_RESOURCE] = file_io_retries
  return ts.Context(context)


### Building KvStore specs.


@enum.unique
class OcdbtWriteMode(enum.Enum):
  """OCDBT write mode.

  Allows to express whether the target OCDBT KvStore will be written to, so it
  could be configured with appropriate write options.

  Attributes:
    WRITE: Used when writing checkpoint data.
    MERGE: Used for child (per-process source) and parent (target) KvStores
      when merging per-process OCDBT metadata (from persistent subdirectories
      or a consolidated temporary directory).
    COMMIT_TEMPORARY: Used when committing metadata accumulated in a temporary
      metadata directory to its target persistent location.
  """

  WRITE = 'write'
  MERGE = 'merge'
  COMMIT_TEMPORARY = 'commit_temporary'


@dataclasses.dataclass(frozen=True)
class OcdbtKvStoreWriteOptions:
  """Options specific to OCDBT KvStore in writing modes.

  Attributes:
    mode: The OCDBT write mode. Required.
    target_data_file_size: The target data file size for OCDBT KvStore. If not
      set, a default value will be used, based on the underlying storage type.
    store_ocdbt_metadata_and_values_separately: Whether to store OCDBT metadata
      and values separately.
  """

  mode: OcdbtWriteMode
  target_data_file_size: int | None = None
  store_ocdbt_metadata_and_values_separately: bool = False


@dataclasses.dataclass(frozen=True)
class OcdbtTemporaryMetadataContext:
  """Context for handling OCDBT temporary metadata.

  OCDBT kvstore configuration supports storing per-process OCDBT metadata
  (manifest file and B-tree and version tree nodes) in a separate, local
  temporary directory (e.g., backed by an in-memory filesystem) while writing
  value files directly to persistent storage. This achieves atomic OCDBT
  metadata writes without relying on a single long-lived TensorStore
  transaction across array writes.

  Callers must choose between two mutually exclusive finalization routes at
  write time, setting `process_spec` during writes if and only if using the
  direct-merge route:

  1) Commit via persistent storage (`process_spec=None` during writes):
     - Write arrays using `OcdbtTemporaryMetadataContext(path=...)` with
       `process_spec=None`.
     - Call `ocdbt_utils.commit_temporary_ocdbt_metadata` on each writer to
       atomically commit its temporary metadata to persistent storage.
     - Merge metadata from persistent per-process subdirectories via
       `ocdbt_utils.merge_ocdbt_per_process_files` (with
       `temporary_metadata_context=None`).

  2) Direct merge from temporary storage (`process_spec` set during writes):
     - Write arrays using
       `OcdbtTemporaryMetadataContext(path=..., process_spec=...)`, which
       isolates all temporary metadata for that process (both manifest and
       B-tree/version-tree node files) under `<path>/<process_spec>/`.
     - Consolidate all processes' `<process_spec>/` subdirectories under a
       single shared temporary directory without calling
       `commit_temporary_ocdbt_metadata`.
     - Call `ocdbt_utils.merge_ocdbt_per_process_files` with
       `OcdbtTemporaryMetadataContext(path=..., process_spec=None)` to merge
       directly into the persistent checkpoint root.

  Attributes:
    path: The path to the temporary metadata directory. In-memory or local
      filesystem are recommended for performance.
    process_spec: Per-process OCDBT spec for `WRITE` mode; pass this if and only
      if temporary metadata will be merged directly via
      `merge_ocdbt_per_process_files` (route 2 above). Must be `None` when
      committing via `commit_temporary_ocdbt_metadata` and on the context passed
      to `merge_ocdbt_per_process_files` itself. When set, value file paths
      recorded in B-tree leaf nodes are prefixed with `f'{process_spec}/'` while
      `kvstack` strips that prefix when writing value files to `directory`,
      allowing `MERGE` to share a single temporary metadata `kvstack` layer
      across all processes. Note that this does not append `process_spec` to
      `directory`: callers passing the checkpoint root must still pass
      `ocdbt_process_spec` (or `process_id`).
  """

  path: epath.Path
  process_spec: OcdbtProcessSpec | None = None


def _use_gcs_driver(directory: str) -> bool:
  """Returns whether to use TensorStore's native GCS driver for `directory`."""
  if directory.startswith('gs://'):
    return True
  return False


def _normalize_path(path: str) -> str:
  """Normalizes a path, removing trailing slashes."""
  # In GCS case, we need to fix to add back the stripped '/' so that the path
  # remains valid.
  return os.path.normpath(path).replace('gs:/', 'gs://')




@dataclasses.dataclass(frozen=True)
class _OcdbtKvSpecParameters:
  """OCDBT KvStore spec key parameters.

  Attributes:
    base_driver_spec: The spec of the underlying (base) kvstore driver, pointing
      to the target storage path (or using kvstack driver to support separate
      storage of metadata in temporary path and values in the target path)
    manifest_spec_override: [Optional] The manifest spec override of the
      KvStore.
    metadata_prefix_override: [Optional] The metadata prefix override of the
      KvStore. If set, `btree_node_data_prefix` and
      `version_tree_node_data_prefix` will be set to this value.
    value_prefix_override: [Optional] The value prefix override of the KvStore.
      If set, `value_data_prefix` will be set to this value.
    base_layer_prefix: [Optional] Prefix to set on the primary persistent layer
      in `kvstack`. When set, `kvstack` strips this prefix before forwarding
      value reads/writes to `base_driver_spec`.
    kvstack_layers: Additional prefix-routed layers to mount on top of
      `base_driver_spec` in a `kvstack` driver. In `kvstack`, later layers take
      precedence when key ranges overlap.
  """

  base_driver_spec: JsonSpec
  manifest_spec_override: JsonSpec | str | None = None
  metadata_prefix_override: str | None = None
  value_prefix_override: str | None = None
  base_layer_prefix: str | None = None
  kvstack_layers: Sequence[JsonSpec] = ()


def _override_ocdbt_kvspec_parameters_for_temporary_metadata(
    temporary_metadata_context: OcdbtTemporaryMetadataContext | None,
    write_mode: OcdbtWriteMode | None,
    process_spec: OcdbtProcessSpec | None,
    current_parameters: _OcdbtKvSpecParameters,
) -> _OcdbtKvSpecParameters:
  """Returns KvStore spec parameters with overrides for temporary metadata."""
  if temporary_metadata_context is None:
    if write_mode == OcdbtWriteMode.COMMIT_TEMPORARY:
      raise ValueError(
          'OCDBT commit mode requires temporary metadata context.'
      )
    return current_parameters

  context_process_spec = temporary_metadata_context.process_spec
  if context_process_spec is not None:
    if write_mode == OcdbtWriteMode.COMMIT_TEMPORARY:
      raise ValueError(
          'OCDBT commit_temporary mode does not support per-process temporary'
          ' metadata context (process_spec must be None during both writes and'
          ' commit; for direct merge, skip commit_temporary_ocdbt_metadata and'
          ' pass a context with process_spec=None to'
          ' merge_ocdbt_per_process_files).'
      )
    if write_mode == OcdbtWriteMode.MERGE:
      raise ValueError(
          'OCDBT merge mode does not support per-process temporary metadata'
          ' context; pass an OcdbtTemporaryMetadataContext without'
          ' process_spec to merge_ocdbt_per_process_files.'
      )
  if (
      process_spec is not None
      and context_process_spec is not None
      and process_spec != context_process_spec
  ):
    raise ValueError(
        f'Conflicting process_spec ({process_spec}) and'
        f' temporary_metadata_context.process_spec ({context_process_spec}).'
    )

  manifest_spec = current_parameters.manifest_spec_override
  metadata_prefix = current_parameters.metadata_prefix_override
  value_prefix = current_parameters.value_prefix_override
  base_layer_prefix = current_parameters.base_layer_prefix

  base_tmp_dir_spec = f'{_local_driver()}://{temporary_metadata_context.path}/'
  temporary_metadata_layers = [{
      'prefix': _OCDBT_TMP_METADATA_PREFIX,
      'base': base_tmp_dir_spec,
  }]

  is_merge = write_mode == OcdbtWriteMode.MERGE
  # In `WRITE`/`READ`, per-process isolation is opted into via
  # `context_process_spec`. In `MERGE`, `temporary_metadata_context` points to
  # the shared consolidated directory (`context_process_spec=None`) and each
  # merge child supplies its `process_spec` (while the merge parent has `None`).
  temp_process_spec = process_spec if is_merge else context_process_spec
  temp_process_prefix = (
      f'{temp_process_spec}/' if temp_process_spec is not None else ''
  )

  # Target layout under `<tmp>/` when `temp_process_spec` is set (isolating all
  # files for a process under `<tmp>/<process_spec>/`; omit `<process_spec>/`
  # when `temp_process_spec` is `None`):
  #   - manifest: `<tmp>/<process_spec>/ocdbt_tmp_meta/manifest.ocdbt`
  #   - B-tree / version-tree nodes: `<tmp>/<process_spec>/<node_id>`
  #
  # `<process_spec>/` and `ocdbt_tmp_meta/` appear in opposite orders below
  # because only node files route through `kvstack`:
  #   1) `manifest` is a standalone KvStore outside `base` (`kvstack`), so its
  #      path maps directly to `<tmp>/<process_spec>/ocdbt_tmp_meta/`.
  #      (`COMMIT_TEMPORARY` and the `MERGE` parent keep their persistent
  #      `manifest` so the final manifest is written to `directory`.)
  if write_mode != OcdbtWriteMode.COMMIT_TEMPORARY and not (
      is_merge and process_spec is None
  ):
    manifest_spec = (
        f'{base_tmp_dir_spec}{temp_process_prefix}{_OCDBT_TMP_METADATA_PREFIX}'
    )

  #   2) Node keys go through `base` (`kvstack`): key
  #      `ocdbt_tmp_meta/<process_spec>/<node_id>` matches the shared
  #      `'ocdbt_tmp_meta/' -> '<tmp>/'` layer, which strips the leading
  #      `ocdbt_tmp_meta/` routing prefix and writes `<process_spec>/<node_id>`
  #      under `<tmp>/` (landing at `<tmp>/<process_spec>/<node_id>`).
  if write_mode == OcdbtWriteMode.WRITE:
    metadata_prefix = f'{_OCDBT_TMP_METADATA_PREFIX}{temp_process_prefix}'

  if context_process_spec is not None:
    # Per-process temporary metadata mode (for direct merge from temporary
    # metadata): prefix the persistent base layer and `value_data_prefix` with
    # `f'{context_process_spec}/'` so B-tree leaf nodes record
    # `ocdbt.process_X/...` while `kvstack` strips that prefix when writing
    # value files to the per-process persistent directory.
    base_layer_prefix = f'{context_process_spec}/'
    if write_mode == OcdbtWriteMode.WRITE:
      base_value_prefix = value_prefix or _OCDBT_DEFAULT_DATA_PREFIX
      value_prefix = f'{context_process_spec}/{base_value_prefix}'

  return dataclasses.replace(
      current_parameters,
      manifest_spec_override=manifest_spec,
      metadata_prefix_override=metadata_prefix,
      value_prefix_override=value_prefix,
      base_layer_prefix=base_layer_prefix,
      kvstack_layers=[
          *current_parameters.kvstack_layers,
          *temporary_metadata_layers,
      ],
  )


def _build_ocdbt_kvstore_tspec(
    directory: str,
    name: str | None = None,
    *,
    process_spec: OcdbtProcessSpec | None = None,
    write_options: OcdbtKvStoreWriteOptions | None = None,
    temporary_metadata_context: OcdbtTemporaryMetadataContext | None = None,
) -> JsonSpec:
  """Constructs a spec for a Tensorstore OCDBT KvStore.

  Args:
    directory: Base path (key prefix) of the KvStore, used by the underlying
      file driver.
    name: Name (filename) of the parameter.
    process_spec: OCDBT process spec (defines per-process subdirectory
      name).
    write_options: Options specific to OCDBT KvStore write modes. Should be
      provided when the kvstore will be used for writing or merging.
    temporary_metadata_context: Context for local temporary metadata directory.
      See `OcdbtTemporaryMetadataContext` for more details.

  Returns:
    A Tensorstore KvStore spec in dictionary form.
  """
  directory = _normalize_path(directory)
  is_gcs_path = _use_gcs_driver(directory)

  if not is_gcs_path and not os.path.isabs(directory):
    raise ValueError(f'Checkpoint path should be absolute. Got {directory}')

  write_mode = None if write_options is None else write_options.mode
  is_merge_child = (
      write_mode == OcdbtWriteMode.MERGE and process_spec is not None
  )
  # Use `kvstack` when metadata needs a separate KvStore layer from value data
  # (e.g., for local temporary metadata storage).
  use_kvstack = temporary_metadata_context is not None

  # During `MERGE` (`experimental_copy_range_to`), parent and child `kvstack`
  # drivers must share identical `layers`, so `directory` stays at the
  # checkpoint root instead of `process_directory`. When merging from persistent
  # storage, `process_directory` is still used for the child's per-process
  # `manifest` (outside `base`), and the child's subdirectory is set via
  # `kvstack.path` below instead.
  process_directory = (
      os.path.join(directory, str(process_spec))
      if process_spec is not None
      else directory
  )
  if not (is_merge_child and use_kvstack):
    directory = process_directory

  # Base KVStore spec (nested within OCDBT KVStore spec).
  if is_gcs_path:
    base_driver_spec = gcs_utils.get_kvstore_for_gcs(
        f'{directory}/' if use_kvstack else directory
    )
  else:
    base_driver_spec = {
        'driver': _local_driver(),
        # Explicit slash required for kvstack but is no-op otherwise.
        'path': f'{directory}/',
    }

  # For OCDBT on local filesystems (including GCSFuse), we can safely use
  # non-atomic writes for data files to avoid expensive renames. However,
  # the manifest file still requires atomic writes to avoid corruption.
  # We achieve this by splitting the spec into 'base' (for data files) and
  # 'manifest'.
  try:
    resolved_base_spec = ts.KvStore.Spec(base_driver_spec).to_json()
  except Exception:  # pylint: disable=broad-except
    logging.warning(
        'Failed to resolve base spec %r, falling back to default.',
        base_driver_spec,
        exc_info=True,
    )
    resolved_base_spec = base_driver_spec

  kvspec_params = _OcdbtKvSpecParameters(base_driver_spec=base_driver_spec)

  if (
      not is_merge_child
      and write_options is not None
      and write_options.store_ocdbt_metadata_and_values_separately
  ):
    kvspec_params = dataclasses.replace(
        kvspec_params,
        metadata_prefix_override=_OCDBT_SPLIT_META_DATA_PREFIX,
        value_prefix_override=_OCDBT_SPLIT_VALUE_DATA_PREFIX,
    )

  if (
      isinstance(resolved_base_spec, dict)
      and resolved_base_spec.get('driver') == 'file'
  ):
    kvspec_params = dataclasses.replace(
        kvspec_params,
        base_driver_spec={
            **resolved_base_spec,
            'file_io_locking': {'mode': 'non_atomic'},
        },
        manifest_spec_override=resolved_base_spec,
    )

  kvspec_params = _override_ocdbt_kvspec_parameters_for_temporary_metadata(
      temporary_metadata_context=temporary_metadata_context,
      write_mode=write_mode,
      process_spec=process_spec,
      current_parameters=kvspec_params,
  )

  if use_kvstack:
    # Assemble the `kvstack` driver from the persistent base layer and the
    # collected prefix-scoped override layers (later layers shadow earlier
    # ones). When merging from persistent storage (`temporary_metadata_context`
    # is `None`), set `path` to `f'{process_spec}/'` on the child's `kvstack` so
    # `layers` remain identical to the merge parent; when merging from
    # `temporary_metadata_context`, value file paths recorded in B-tree leaves
    # already include `f'{process_spec}/'` from `WRITE` time.
    base_layer: JsonSpec = {'base': kvspec_params.base_driver_spec}
    if kvspec_params.base_layer_prefix is not None:
      base_layer['prefix'] = kvspec_params.base_layer_prefix
    kvspec_params = dataclasses.replace(
        kvspec_params,
        base_driver_spec={
            'driver': 'kvstack',
            'layers': [
                base_layer,
                *kvspec_params.kvstack_layers,
            ],
            **(
                {'path': f'{process_spec}/'}
                if is_merge_child and temporary_metadata_context is None
                else {}
            ),
        },
    )

  kv_spec = {'driver': 'ocdbt', 'base': kvspec_params.base_driver_spec}

  if kvspec_params.manifest_spec_override is not None:
    kv_spec['manifest'] = kvspec_params.manifest_spec_override
  if kvspec_params.metadata_prefix_override is not None:
    kv_spec['btree_node_data_prefix'] = kvspec_params.metadata_prefix_override
    kv_spec['version_tree_node_data_prefix'] = (
        kvspec_params.metadata_prefix_override
    )
  if kvspec_params.value_prefix_override is not None:
    kv_spec['value_data_prefix'] = kvspec_params.value_prefix_override

  if write_options is not None and not is_merge_child:
    _add_ocdbt_write_options(
        kv_spec,
        target_data_file_size=write_options.target_data_file_size,
    )

  if name is not None:
    kv_spec['path'] = name

  kv_spec.update({
      # References the cache specified in ts.Context.
      'cache_pool': 'cache_pool#ocdbt',
  })

  if is_remote_storage(kv_spec):
    kv_spec.update({  # pyrefly: ignore[no-matching-overload]
        # Enable read coalescing.  This feature merges adjacent read_ops into
        # one, which could reduce I/O ops by a factor of 10. This is
        # especially beneficial for unstacked models.
        'experimental_read_coalescing_threshold_bytes': 1000000,
        'experimental_read_coalescing_merged_bytes': 500000000000,
        'experimental_read_coalescing_interval': '1ms',
    })

  return kv_spec


def _build_non_ocdbt_kvstore_tspec(
    directory: str,
    name: str | None = None,
) -> JsonSpec:
  """Constructs a spec for a Tensorstore KvStore, non-OCDBT."""
  directory = _normalize_path(directory)
  is_gcs_path = _use_gcs_driver(directory)

  if name is None:
    path = str(directory)
  else:
    path = os.path.join(directory, name)
  if is_gcs_path:
    kv_spec = gcs_utils.get_kvstore_for_gcs(path)
  else:
    kv_spec = {'driver': _local_driver(), 'path': path}

  return kv_spec


def build_kvstore_tspec(
    directory: str,
    name: str | None = None,
    *,
    use_ocdbt: bool = True,
    ocdbt_process_spec: OcdbtProcessSpec | None = None,
    ocdbt_write_options: OcdbtKvStoreWriteOptions | None = None,
    ocdbt_temporary_metadata_context: (
        OcdbtTemporaryMetadataContext | None
    ) = None,
) -> JsonSpec:
  """Constructs a spec for a Tensorstore KvStore.

  Args:
    directory: Base path (key prefix) of the KvStore, used by the underlying
      file driver.
    name: Name (filename) of the parameter.
    use_ocdbt: Whether to use OCDBT driver.
    ocdbt_process_spec: OCDBT process spec (defines per-process subdirectory
      name).
    ocdbt_write_options: Options specific to OCDBT KvStore write modes. Should
      be provided when the kvstore will be used for writing or merging.
    ocdbt_temporary_metadata_context: Context for local temporary metadata
      directory. See `OcdbtTemporaryMetadataContext` for more details.

  Returns:
    A Tensorstore KvStore spec in dictionary form.
  """
  if use_ocdbt:
    return _build_ocdbt_kvstore_tspec(
        directory=directory,
        name=name,
        process_spec=ocdbt_process_spec,
        write_options=ocdbt_write_options,
        temporary_metadata_context=ocdbt_temporary_metadata_context,
    )

  return _build_non_ocdbt_kvstore_tspec(directory=directory, name=name)


def _get_backend_ocdbt_target_data_file_size(
    kvstore_spec: JsonSpec | None,
) -> int:
  """Gets OCDBT target data file size based on kvstore spec."""
  if kvstore_spec is None:
    return _DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE
  base = kvstore_spec.get('base')

  if isinstance(base, str):
    # OCDBT base is generally a string when it's a GCS path.
    if gcs_utils.is_gcs_path(epath.Path(base)):
      return _GCS_OCDBT_TARGET_DATA_FILE_SIZE
  elif isinstance(base, dict):
    # OCDBT base can also be a dict with 'driver' and 'path' keys, or a kvstack
    # where `layers[0]` is the primary persistent value storage layer.
    if base.get('driver') in ('gcs', 'gcs_grpc'):
      return _GCS_OCDBT_TARGET_DATA_FILE_SIZE
    if base.get('driver') == 'kvstack' and base.get('layers'):
      return _get_backend_ocdbt_target_data_file_size(base['layers'][0])
    path_str = base.get('path')
    if path_str and gcs_utils.is_gcs_path(epath.Path(path_str)):
      return _GCS_OCDBT_TARGET_DATA_FILE_SIZE

  return _DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE


def _add_ocdbt_write_options(
    kvstore_tspec: JsonSpec,
    target_data_file_size: int | None = None,
) -> None:
  """Adds write-specific options to a TensorStore OCDBT KVStore spec."""
  if target_data_file_size is None:
    target_data_file_size = _get_backend_ocdbt_target_data_file_size(
        kvstore_tspec
    )
  # TODO: b/354139177 - Disallow too small values, too.
  if target_data_file_size < 0:
    raise ValueError(
        'OCDBT target_data_file_size must be >= 0, where 0 means no limit'
        f'; got {target_data_file_size}'
    )
  kvstore_tspec['target_data_file_size'] = target_data_file_size

  kvstore_tspec['config'] = {
      # Store .zarray metadata inline but not large chunks.
      # If separate storage for OCDBT metadata is enabled, this will mean that
      # Zarr metadata will be stored in tree metadata files and not in the data
      # files.
      'max_inline_value_bytes': 1024,
      # Large value allows a single root node to support faster traversal.
      'max_decoded_node_bytes': 100000000,
      # There won't be any concurrent writes by multiple machines to the same
      # OCDBT database.  Therefore, we can use the simpler and more efficient
      # single-file manifest format in all cases.
      'manifest_kind': 'single',
  }
  # assume_config avoids writing an initial empty manifest to ensure a
  # consistent configuration, since Orbax never writes to the same OCDBT
  # database concurrently from multiple processes.
  kvstore_tspec.update(assume_config=True)


async def open_kv_store(
    kvstore_tspec: JsonSpec,
    ts_context: ts.Context,
) -> ts.KvStore:
  """Opens a TensorStore KvStore from a spec."""
  return await ts.KvStore.open(
      ts.KvStore.Spec(kvstore_tspec),
      context=ts_context,
  )


### Building Zarr array metadata.

CompressionSpec = types.CompressionSpec
NoCompression = types.NoCompression
ZstdCompression = types.ZstdCompression
BLOSC_MAX_BUFFERSIZE = types.BLOSC_MAX_BUFFERSIZE
BLOSC_MAX_BLOCKSIZE = types.BLOSC_MAX_BLOCKSIZE
BloscShuffle = types.BloscShuffle
BloscCompression = types.BloscCompression


def _build_zarr2_metadata(
    global_shape: Shape,
    chunk_shape: Shape,
    compression_spec: CompressionSpec,
) -> JsonSpec:
  """Constructs Zarr v2 metadata."""
  return {
      'shape': global_shape,
      'chunks': chunk_shape,
      'compressor': compression_spec.zarr2_compressor(),
  }


def _build_zarr3_metadata(
    global_shape: Shape,
    chunk_shape: Shape,
    compression_spec: CompressionSpec,
) -> JsonSpec:
  """Constructs Zarr v3 metadata."""
  codecs: list[JsonSpec] = [{
      'name': 'sharding_indexed',
      'configuration': {
          'chunk_shape': chunk_shape,
          'codecs': [
              {'name': 'bytes', 'configuration': {'endian': 'little'}},
          ],
          'index_codecs': [
              {'name': 'bytes', 'configuration': {'endian': 'little'}},
              {'name': 'crc32c'},
          ],
          'index_location': 'end',
      },
  }]
  if (codec := compression_spec.zarr3_codec()) is not None:
    codecs[0]['configuration']['codecs'].append(codec)

  return {
      'shape': global_shape,
      'chunk_grid': {
          'name': 'regular',
          'configuration': {'chunk_shape': chunk_shape},
      },
      'codecs': codecs,
  }


def _build_zarr_shard_and_chunk_metadata(
    *,
    global_shape: Shape,
    shard_shape: Shape,
    compression_spec: CompressionSpec = ZstdCompression(),
    use_zarr3: bool,
    chunk_shape: Shape,
) -> tuple[JsonSpec, str, int | None]:
  """Constructs Zarr metadata for TensorStore array write spec."""
  # TODO: b/354139177 - Consider if using write shape equal to shard shape and
  # read shape equal to chosen chunk shape would be a better setting.
  del shard_shape  # Currently unused.
  if use_zarr3:
    metadata = _build_zarr3_metadata(
        global_shape, chunk_shape, compression_spec
    )
  else:
    metadata = _build_zarr2_metadata(
        global_shape, chunk_shape, compression_spec
    )
  return (
      metadata,
      compression_spec.algorithm,
      compression_spec.resolved_level(use_zarr3=use_zarr3),
  )


def _clamp_chunk_byte_size(
    write_shape: Shape,
    dtype: DType,
    *,
    chunk_byte_size: int | None,
    max_chunk_byte_size: int | None,
) -> int | None:
  """Clamps `chunk_byte_size` so chunks do not exceed `max_chunk_byte_size`.

  Args:
    write_shape: Shape of the shard being written by the current process.
    dtype: Storage dtype of the array.
    chunk_byte_size: Requested target chunk size in bytes, or `None` if unset.
    max_chunk_byte_size: Upper bound on chunk size in bytes, or `None` if
      unbounded.

  Returns:
    The clamped chunk byte size, or `None` when no subchunking limit applies
    (either both `chunk_byte_size` and `max_chunk_byte_size` are `None`, or
    `chunk_byte_size` is `None` and the write shard fits within
    `max_chunk_byte_size`).
  """
  if max_chunk_byte_size is None:
    return chunk_byte_size
  if chunk_byte_size is None:
    write_nbytes = math.prod(write_shape) * dtype.itemsize
    if write_nbytes > max_chunk_byte_size:
      return max_chunk_byte_size
    return None
  return min(chunk_byte_size, max_chunk_byte_size)


def calculate_chunk_byte_size(
    write_shape: Shape,
    dtype: DType,
    *,
    chunk_byte_size: int | None,
    ocdbt_target_data_file_size: int | None = None,
    kvstore_spec: JsonSpec | None = None,
) -> int | None:
  """Selects chunk byte size to fit both target data file and chunk sizes."""
  # Check if the chunk size would exceed ocdbt target file size.
  if ocdbt_target_data_file_size is None:
    ocdbt_target_data_file_size = _get_backend_ocdbt_target_data_file_size(
        kvstore_spec
    )

  if ocdbt_target_data_file_size == 0:
    # No limit.
    return chunk_byte_size

  return _clamp_chunk_byte_size(
      write_shape,
      dtype,
      chunk_byte_size=chunk_byte_size,
      max_chunk_byte_size=ocdbt_target_data_file_size,
  )


### Building TensorStore array specs.


def _maybe_add_cast_to_write_spec(
    array_tspec: JsonSpec,
    *,
    dtype: DType,
    target_dtype: DType,
) -> JsonSpec:
  """Adds cast driver to a write array TensorStore spec, if needed."""
  if target_dtype == dtype:
    array_tspec['dtype'] = jnp.dtype(dtype).name
    return array_tspec

  array_tspec = {
      'base': array_tspec,
      'driver': 'cast',
  }
  # Origin dtype.
  array_tspec['dtype'] = jnp.dtype(dtype).name
  # Destination dtype.
  array_tspec['base']['dtype'] = jnp.dtype(target_dtype).name
  return array_tspec


def _maybe_add_cast_to_read_spec(
    array_tspec: JsonSpec,
    *,
    dtype: DType,
) -> JsonSpec:
  """Adds cast driver to a read array TensorStore spec, if needed."""
  if not jax.dtypes.issubdtype(
      dtype, jax.dtypes.prng_key
  ):
    array_tspec = {
        'base': array_tspec,
        'driver': 'cast',
        'dtype': jnp.dtype(dtype).name,
    }
  return array_tspec


class ArrayReadSpec:
  """Full TensorStore spec for reading an array."""

  def __init__(
      self,
      directory: str,
      relative_array_filename: str,
      use_zarr3: bool,
      *,
      use_ocdbt: bool,
      metadata_key: str | None = None,
      raise_array_data_missing_error: bool = True,
      target_dtype: DType | None = None,
  ):
    """Builds a TensorStore spec for reading an array."""
    kvstore_tspec = build_kvstore_tspec(
        directory,
        name=relative_array_filename,
        use_ocdbt=use_ocdbt,
    )

    tspec = {
        'driver': ZARR_VER3 if use_zarr3 else ZARR_VER2,
        'kvstore': kvstore_tspec,
        'recheck_cached_data': False,
        'recheck_cached_metadata': False,
        # Raise error if data is missing.
        'fill_missing_data_reads': not raise_array_data_missing_error,
    }
    if metadata_key is not None:
      tspec['metadata_key'] = metadata_key
    if target_dtype is not None:
      tspec = _maybe_add_cast_to_read_spec(
          tspec,
          dtype=target_dtype,
      )
    self._json_spec = tspec

  @property
  def json(self) -> JsonSpec:
    """Spec to be used to open a TensorStore for reading the array."""
    return self._json_spec


class ArrayWriteSpec:
  """Full TensorStore spec for writing an array."""

  def __init__(
      self,
      directory: str,
      relative_array_filename: str,
      *,
      global_shape: Shape,
      write_shape: Shape,
      dtype: DType,
      target_dtype: DType | None = None,
      chunk_byte_size: int | None = None,
      shard_axes: tuple[int, ...] = (),
      # Deprecated: prefer compression_spec.
      use_compression: bool | None = None,
      compression_spec: CompressionSpec | None = None,
      use_zarr3: bool = False,
      use_ocdbt: bool,
      ocdbt_target_data_file_size: int | None = None,
      process_id: int | str | None = None,
      metadata_key: str | None = None,
      replica_separate_folder: bool = False,
      ext_metadata: ExtMetadata | None = None,
      store_ocdbt_metadata_and_values_separately: bool = False,
      ocdbt_temporary_metadata_context: (
          OcdbtTemporaryMetadataContext | None
      ) = None,
  ):
    """Builds a TensorStore spec for writing an array."""
    # Construct the underlying KvStore spec.
    ocdbt_process_spec = None
    if process_id is not None:
      ocdbt_process_spec = OcdbtProcessSpec(
          process_id=str(process_id),
          use_replica_suffix=replica_separate_folder,
      )
    kvstore_tspec = build_kvstore_tspec(
        directory,
        name=relative_array_filename,
        use_ocdbt=use_ocdbt,
        ocdbt_process_spec=ocdbt_process_spec,
        ocdbt_write_options=OcdbtKvStoreWriteOptions(
            mode=OcdbtWriteMode.WRITE,
            target_data_file_size=ocdbt_target_data_file_size,
            store_ocdbt_metadata_and_values_separately=(
                store_ocdbt_metadata_and_values_separately
            ),
        ),
        ocdbt_temporary_metadata_context=ocdbt_temporary_metadata_context,
    )
    # Construct the top-level array spec.
    tspec = {
        'driver': ZARR_VER3 if use_zarr3 else ZARR_VER2,
        'kvstore': kvstore_tspec,
        'recheck_cached_data': False,
        'recheck_cached_metadata': False,
        'store_data_equal_to_fill_value': STORE_ARRAY_DATA_EQUAL_TO_FILL_VALUE,
    }
    if metadata_key is not None:
      tspec['metadata_key'] = metadata_key

    target_storage_dtype = target_dtype or dtype

    compression_spec = types.resolve_compression_spec(
        compression_spec=compression_spec,
        use_compression=use_compression,
    )

    # Choose target file and chunk byte sizes.
    if use_ocdbt:
      chunk_byte_size = calculate_chunk_byte_size(
          write_shape,
          target_storage_dtype,
          chunk_byte_size=chunk_byte_size,
          ocdbt_target_data_file_size=ocdbt_target_data_file_size,
          kvstore_spec=tspec['kvstore'],
      )
    chunk_byte_size = _clamp_chunk_byte_size(
        write_shape,
        target_storage_dtype,
        chunk_byte_size=chunk_byte_size,
        max_chunk_byte_size=compression_spec.max_chunk_byte_size,
    )
    # Choose chunk shape.
    chunk_shape = subchunking.choose_chunk_shape(
        global_shape,
        write_shape,
        target_storage_dtype,
        chunk_byte_size,
        shard_axes=shard_axes,
    )
    if chunk_shape != write_shape:
      logging.info(
          'Array name: %r, global shape: %r, write shape: %r, chosen chunk'
          ' shape: %r',
          relative_array_filename,
          global_shape,
          write_shape,
          chunk_shape,
      )
    # Construct Zarr chunk metadata.
    tspec['metadata'], algo, level = _build_zarr_shard_and_chunk_metadata(
        global_shape=global_shape,
        shard_shape=write_shape,
        compression_spec=compression_spec,
        use_zarr3=use_zarr3,
        chunk_shape=chunk_shape,
    )

    # Keep the metadata in a separate field.
    self._metadata = ArrayMetadata(
        param_name=relative_array_filename,
        shape=global_shape,
        dtype=target_storage_dtype,
        write_shape=write_shape,
        chunk_shape=chunk_shape,
        use_ocdbt=use_ocdbt,
        use_zarr3=use_zarr3,
        ext_metadata=ext_metadata,
        compression_algorithm=algo,
        compression_level=level,
    )
    # Wrap spec into `cast` driver if needed, and keep it in a separate field.
    self._json_spec = _maybe_add_cast_to_write_spec(
        tspec,
        dtype=dtype,
        target_dtype=target_storage_dtype,
    )

  @property
  def json(self) -> JsonSpec:
    """Spec to be used to open a TensorStore for writing the array."""
    return self._json_spec

  @property
  def metadata(self) -> ArrayMetadata:
    """Checkpoint-relevant TensorStore metadata of the array."""
    return self._metadata


def is_remote_storage(tspec: dict[str, Any] | str) -> bool:
  """Detect if user is using remote storages.

  This can detect common defines and unable to detect some corner cases such as
  using gcsfuse.

  Args:
    tspec: Tensorstore spec.

  Returns:
    True if the spec is using remote storage.
  """
  if isinstance(tspec, str):
    # KvStoreUrl
    if re.match(rf'^({"|".join(_REMOTE_URL_PREFIXES)})', tspec):
      return True
    else:
      return False

  for key in ('base', 'kvstore'):
    if key in tspec:
      return is_remote_storage(tspec[key])

  if tspec.get('driver') == 'kvstack':
    return any(is_remote_storage(layer) for layer in tspec.get('layers', ()))

  if 'driver' in tspec:
    for rule in _REMOTE_DRIVER_VALIDATIONS:
      if tspec['driver'] == rule['driver']:
        if rule['path_regex'] is None:
          return True

        # check if path matches the regex.
        if re.match(rule['path_regex'], tspec['path']):
          return True

  return False


def get_sharding_tensorstore_spec(
    directory: str, param_name: str
) -> dict[str, Any]:
  kvstore_tspec = build_kvstore_tspec(
      directory, name='_sharding', use_ocdbt=False
  )
  param_name = base64.urlsafe_b64encode(param_name.encode()).decode('utf-8')
  return {
      'driver': 'json',
      'kvstore': kvstore_tspec,
      'json_pointer': f'/{param_name}',
  }


async def assert_parameter_files_exist(
    param_dir: epath.Path, metadata_key: str | None, use_zarr3: bool = False
):
  """Checks for existence of parameter subdir and .zarray file."""
  exists = await async_path.exists(param_dir)
  if not exists:
    raise FileNotFoundError(
        f'Individual parameter subdirectory not found at path: {param_dir}.'
    )
  if metadata_key is None:
    metadata_key = 'zarr.json' if use_zarr3 else '.zarray'
  metadata_path = param_dir / metadata_key
  exists = await async_path.exists(metadata_path)
  if not exists:
    raise FileNotFoundError(
        f'File not found: {metadata_path}. In many cases, this results from'
        ' copying a checkpoint without using the `-a` flag.'
    )


# TS functions
def _get_json_tspec(
    info: types.ParamInfo,
    use_ocdbt: bool,
    *,
    metadata_key: str | None = None,
    raise_array_data_missing_error: bool = True,
) -> dict[str, Any]:
  """Gets Tensorstore spec in JSON format."""
  return build_array_read_spec(
      info,
      use_ocdbt=use_ocdbt,
      metadata_key=metadata_key,
      raise_array_data_missing_error=raise_array_data_missing_error,
  ).json


# TODO: b/354139177 - Rename this to `build_array_tspec_read`.
# Keep the existing name for backward compatibility but mark as deprecated.
def get_json_tspec_read(
    info: types.ParamInfo,
    use_ocdbt: bool,
    metadata_key: str | None = None,
    raise_array_data_missing_error: bool = True,
) -> dict[str, Any]:
  """Gets Tensorstore spec for reading."""
  return build_array_read_spec(
      info,
      use_ocdbt=use_ocdbt,
      metadata_key=metadata_key,
      raise_array_data_missing_error=raise_array_data_missing_error,
  ).json


# TODO: b/354139177 - Replace usages of this with `build_array_tspec_write`
# and remove it.
def get_json_tspec_write(
    info: types.ParamInfo,
    use_ocdbt: bool,
    global_shape: tuple[int, ...],
    local_shape: tuple[int, ...],
    dtype: jnp.dtype | np.dtype,
    process_index: int | str | None = None,
    metadata_key: str | None = None,
    arg: types.SaveArgs | None = None,
) -> dict[str, Any]:
  """Gets Tensorstore spec for writing."""
  return build_array_write_spec(
      info,
      arg=arg,
      global_shape=global_shape,
      local_shape=local_shape,
      dtype=dtype,
      use_ocdbt=use_ocdbt,
      process_index=process_index,
      metadata_key=metadata_key,
  ).json


def build_array_read_spec(
    info: types.ParamInfo,
    *,
    use_ocdbt: bool,
    metadata_key: str | None = None,
    raise_array_data_missing_error: bool = True,
    target_dtype: DType | None = None,
) -> ArrayReadSpec:
  """Gets ArrayReadSpec for reading."""
  if info.name is None or info.parent_dir is None:
    raise ValueError('Must provide info.name and info.parent_dir.')
  return ArrayReadSpec(
      directory=info.parent_dir.as_posix(),
      relative_array_filename=info.name,
      use_zarr3=info.use_zarr3,  # pyrefly: ignore[bad-argument-type]
      use_ocdbt=use_ocdbt,
      metadata_key=metadata_key,
      raise_array_data_missing_error=raise_array_data_missing_error,
      target_dtype=target_dtype,
  )


def build_array_write_spec(
    info: types.ParamInfo,
    arg: types.SaveArgs | None = None,
    *,
    global_shape: arrays_types.Shape,
    local_shape: arrays_types.Shape,
    dtype: jnp.dtype | np.dtype,
    use_ocdbt: bool,
    process_index: int | str | None = None,
    replica_separate_folder: bool = False,
    metadata_key: str | None = None,
    ext_metadata: dict[str, Any] | None = None,
) -> ArrayWriteSpec:
  """Gets ArrayWriteSpec for writing."""
  if info.name is None or info.parent_dir is None:
    raise ValueError('Must provide info.name and info.parent_dir.')
  parent_dir = info.parent_dir
  assert parent_dir is not None
  directory = parent_dir.as_posix()

  return ArrayWriteSpec(
      directory,
      relative_array_filename=info.name,
      global_shape=global_shape,
      write_shape=local_shape,
      dtype=dtype,
      target_dtype=(arg.dtype if arg is not None else None),
      chunk_byte_size=(arg.chunk_byte_size if arg is not None else None),
      shard_axes=(arg.shard_axes if arg is not None else tuple()),
      compression_spec=info.compression_spec,
      use_zarr3=info.use_zarr3,  # pyrefly: ignore[bad-argument-type]
      use_ocdbt=use_ocdbt,
      process_id=process_index,
      replica_separate_folder=replica_separate_folder,
      ocdbt_target_data_file_size=info.ocdbt_target_data_file_size,
      metadata_key=metadata_key,
      ext_metadata=ext_metadata,
  )


def get_cast_tspec_serialize(
    tspec: dict[str, Any], value: Any, args: types.SaveArgs
) -> dict[str, Any]:
  """Creates a Tensorstore spec for casting a param during serialize."""
  tspec = {
      'base': tspec,
      'driver': 'cast',
  }
  # Origin dtype.
  tspec['dtype'] = jnp.dtype(value.dtype).name
  # Destination dtype.
  if args.dtype is None:
    tspec['base']['dtype'] = jnp.dtype(value.dtype).name
  else:
    tspec['base']['dtype'] = jnp.dtype(args.dtype).name
  return tspec


def get_cast_tspec_deserialize(
    tspec: dict[str, Any], args: types.RestoreArgs
) -> dict[str, Any]:
  """Creates a Tensorstore spec for casting a param during deserialize."""

  # Cast is not needed dtype is None or JAX random key type
  if args.dtype is not None and not jax.dtypes.issubdtype(
      args.dtype, jax.dtypes.prng_key
  ):
    tspec = {
        'base': tspec,
        'driver': 'cast',
        'dtype': jnp.dtype(args.dtype).name,
    }
  return tspec


def zarr_metadata_from_tensorstore(
    store: ts.TensorStore,
) -> value_metadata.ZarrMetadata | None:
  """Extracts Zarr metadata from an open TensorStore spec without storage I/O.

  Args:
    store: Open TensorStore array to inspect.

  Returns:
    Parsed `ZarrMetadata`, or None if Zarr v2/v3 metadata is unavailable or
    cannot be parsed.
  """
  try:
    while store.base is not None:
      store = store.base
    return value_metadata.ZarrMetadata.from_json(
        store.spec().to_json().get('metadata')
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.debug('Zarr metadata unavailable (best-effort): %s', e)
    return None


def array_metadata_from_tensorstore(
    t: Any,
    info: types.ParamInfo,
    sharding: sharding_metadata.ShardingMetadata | None = None,
) -> value_metadata.ArrayMetadata:
  """Extracts ArrayMetadata and StorageMetadata from an open TensorStore.

  Args:
    t: Open TensorStore array to inspect.
    info: Parameter info providing the name, directory and write shape.
    sharding: Sharding metadata to attach; None if unsharded or unknown.

  Returns:
    ArrayMetadata with shape, dtype and storage (incl. Zarr) metadata.
  """
  zarr_metadata = zarr_metadata_from_tensorstore(t)
  return value_metadata.ArrayMetadata(
      name=info.name,
      directory=info.parent_dir,
      shape=t.shape,
      dtype=jnp.dtype(t.dtype.name),
      sharding=sharding,
      storage=value_metadata.StorageMetadata(
          chunk_shape=t.chunk_layout.read_chunk_template.shape,
          write_shape=info.write_shape,
          zarr_metadata=zarr_metadata,
      ),
  )


def get_tensorstore_raw_bytes(
    direction: types.IoDirection = types.IoDirection.WRITE,
) -> int:
  """Collects and returns total raw bytes read or written by TensorStore."""
  suffix = (
      '/bytes_written'
      if direction == types.IoDirection.WRITE
      else '/bytes_read'
  )
  # Querying `/tensorstore/kvstore/` returns only a few kvstore driver
  # metrics (e.g. file, gcs, s3), making metric collection and
  # extraction fast without scanning all TensorStore metrics.
  metrics: Sequence[dict[str, Any]] = ts.experimental_collect_matching_metrics(
      '/tensorstore/kvstore/'
  )

  # Sum the metric values for the given suffix.
  total = 0
  for m in metrics:
    if not isinstance(m, dict):
      continue
    name = m.get('name', '')
    if name.endswith(suffix):
      for val in m.get('values', []):
        if isinstance(val, dict):
          total += val.get('value', 0)
  return total


def resolve_compression_settings(
    metadatas: Sequence[ArrayMetadata | SerializedArrayMetadata | Compression],
) -> tuple[str, str]:
  """Extracts (algorithm, level) strings across array or Zarr metadata.

  Args:
    metadatas: Sequence of array metadata or `Compression` objects.

  Returns:
    A `(algorithm, level)` tuple (`('none', 'None')` when empty, or
    `('mixed', 'mixed')` when settings differ across items).
  """
  if not metadatas:
    return ('none', 'None')
  compression_settings = {
      (m.algorithm, m.level)
      if isinstance(m, Compression)
      else (m.compression_algorithm, m.compression_level)
      for m in metadatas
  }
  if len(compression_settings) == 1:
    algo, level = next(iter(compression_settings))
    return (str(algo), str(level))

  # this should be rare.
  return ('mixed', 'mixed')


def print_ts_debug_data(key: str | None, infos: Sequence[types.ParamInfo]):
  """Log Tensorstore related metrics."""
  ts_metrics = ts.experimental_collect_matching_metrics('/tensorstore')
  ts_metrics += ts.experimental_collect_matching_metrics('/mallocz')
  ts_metrics += ts.experimental_collect_matching_metrics('/tcmalloc/')
  ts_metrics += [
      {'key': key},
      {'infos': [f'{info.name}' for info in infos]},
  ]

  for metrics in ts_metrics:
    logging.vlog(1, 'ts_metric: %s', metrics)

  return json.dumps(ts_metrics)
