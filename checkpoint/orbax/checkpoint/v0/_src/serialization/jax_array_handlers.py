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

"""Provides handlers for Jax Arrays."""

from __future__ import annotations

import asyncio
import collections
from collections.abc import Mapping, MutableMapping
import copy
import dataclasses
import functools
import itertools
import os
import time
from typing import Any, Callable, Dict, Iterable, Iterator, Sequence, Set, TypeAlias, Union, cast
import warnings

from absl import logging
from etils import epath
import humanize
import jax
import jax.numpy as jnp
import numpy as np
from orbax.checkpoint.v0._src import asyncio_utils
from orbax.checkpoint.v0._src import sharding_utils
from orbax.checkpoint.v0._src.futures import future
from orbax.checkpoint.v0._src.metadata import array_metadata as array_metadata_lib
from orbax.checkpoint.v0._src.metadata import array_metadata_store as array_metadata_store_lib
from orbax.checkpoint.v0._src.metadata import sharding as sharding_metadata
from orbax.checkpoint.v0._src.metadata import value as value_metadata
from orbax.checkpoint.v0._src.multihost import colocated_transport
from orbax.checkpoint.v0._src.multihost import dispatchers
from orbax.checkpoint.v0._src.multihost import multihost
from orbax.checkpoint.v0._src.multihost import multislice
from orbax.checkpoint.v0._src.multihost import pathways as pathways_multihost
from orbax.checkpoint.v0._src.path import async_path
from orbax.checkpoint.v0._src.path import utils as path_utils
from orbax.checkpoint.v0._src.serialization import jax_array_restore_args
from orbax.checkpoint.v0._src.serialization import limits
from orbax.checkpoint.v0._src.serialization import ocdbt_utils
from orbax.checkpoint.v0._src.serialization import replica_slices
from orbax.checkpoint.v0._src.serialization import serialization
from orbax.checkpoint._src.serialization import tensorstore_utils as ts_utils
from orbax.checkpoint._src.serialization import types
from orbax.checkpoint.v0._src.serialization import worker_memory_utils
from orbax.checkpoint.v0._src.tree import utils as tree_utils
import tensorstore as ts

Pytree: TypeAlias = Any
ArrayRestoreArgs = jax_array_restore_args.ArrayRestoreArgs
SingleReplicaArrayRestoreArgs = (
    jax_array_restore_args.SingleReplicaArrayRestoreArgs
)
# An array to serialize, with its `ParamInfo` and `SaveArgs`.
_ArrayToSerialize: TypeAlias = tuple[
    jax.Array, types.ParamInfo, types.SaveArgs
]


_SHARDING_FILE_NAME = '_sharding'
# Memory kinds of host-offloaded arrays.
_HOST_MEMORY_KINDS = frozenset({'pinned_host', 'unpinned_host'})


def check_array_values(
    values: Sequence[Union[jax.Array, np.ndarray]],
    infos: Sequence[types.ParamInfo],
    raise_error: bool = True,
):
  """Checks array values for zero size."""
  for v, info in zip(values, infos):
    if v.size == 0:
      if raise_error:
        raise ValueError(
            f'Cannot save arrays with zero size: ParamInfo: [name={info.name},'
            f'value_typestr={info.value_typestr}]'
        )
      else:
        logging.warning(
            'Saving array with zero size: ParamInfo: [name=%s,'
            ' value_typestr=%s]',
            info.name,
            info.value_typestr,
        )


JAX_ARRAY_TYPE_STR = 'jax.Array'


def represents_jax_array(param_info: types.ParamInfo) -> bool:
  """Returns True if the param_info represents a jax.Array."""
  assert (
      param_info.value_typestr is not None
  ), f'ParamInfo.value_typestr cannot be None: {param_info}'
  return param_info.value_typestr == JAX_ARRAY_TYPE_STR


def any_jax_array_param_info(param_infos: Pytree) -> types.ParamInfo | None:
  """Returns any jax.Array param_info in the PyTree, or None."""
  return jax.tree_util.tree_reduce(
      lambda found_jax_array, param_info: (
          found_jax_array
          or (param_info if represents_jax_array(param_info) else None)
      ),
      tree=param_infos,
      initializer=None,
  )


def _has_prng_key_dtype(arg: Any) -> bool:
  """Returns True if the dtype of arg is a PRNG key dtype."""
  return arg.dtype is not None and jax.dtypes.issubdtype(
      arg.dtype, jax.dtypes.prng_key
  )


def _physical_read_spec(
    arg: types.RestoreArgs, sharding: jax.sharding.Sharding
) -> tuple[tuple[int, ...] | None, Any, jax.sharding.Sharding]:
  """Returns the shape, dtype and sharding the stored array is read with.

  PRNG keys are stored as their key data: unsigned integers with trailing
  dimensions. A key's logical shape and partition spec from the restore args
  are translated to that form. Other arrays pass through unchanged.

  Args:
    arg: restore args for the parameter.
    sharding: sharding requested for the parameter.

  Returns:
    Shape (None when the restore args carry none), dtype and sharding.
  """
  shape = arg.global_shape if hasattr(arg, 'global_shape') else None
  if not _has_prng_key_dtype(arg):
    return shape, arg.dtype, sharding
  key_data = jax.eval_shape(
      jax.random.key_data, jax.ShapeDtypeStruct(shape or (), arg.dtype)
  )
  if shape is None:
    return None, key_data.dtype, sharding
  if isinstance(sharding, jax.sharding.NamedSharding):
    # Extend PartitionSpec with None dims for key trailing shape
    # instead of forcing replicated, so local-mode reads work.
    trailing = [None] * (len(key_data.shape) - len(shape))
    sharding = jax.sharding.NamedSharding(
        sharding.mesh, jax.sharding.PartitionSpec(*sharding.spec, *trailing)
    )
  return key_data.shape, key_data.dtype, sharding


@functools.lru_cache(maxsize=4096)
def _is_replicated_sharding(sharding: jax.sharding.Sharding) -> bool:
  """Returns True if the sharding is replicated.

  This is to provide a quick check to decide whether to the sharding would
  produce replicated data. For namedsharding, if any axis is not specified in
  the PartitionSpec, it is considered as replicated.  This function doesn't take
  in the array shape into account as the shape isn't know at the point of
  deserialization.

  We can cache results because we typically expect `save` to be called
  repeatedly on the same model (with changing array values).

  Args:
    sharding: The sharding to check.

  Returns:
    True if the sharding is replicated.
  """
  if isinstance(sharding, jax.sharding.NamedSharding):
    pspec = sharding.spec
    pspec_len = len(pspec)
    mesh_len = len(sharding.mesh.axis_names)
    if mesh_len > pspec_len or not pspec or any((i is None for i in pspec)):
      # replica
      return True
    else:
      return False
  elif isinstance(sharding, jax.sharding.SingleDeviceSharding):
    return True
  else:
    logging.warning(
        'Unsupported sharding type, assuming not replicated: %s', sharding
    )
    return False


_SHARDING_WRITE_MAX_CONCURRENCY = 64


def _serialize_sharding_cached(
    sharding: jax.sharding.Sharding,
    cache: MutableMapping[jax.sharding.Sharding, str | None],
) -> str | None:
  """Serializes `sharding` once per unique value using a call-local `cache`.

  Most arrays in a checkpoint share a small set of `NamedSharding` values, while
  `from_jax_sharding()` + `to_serialized_string()` walks and JSON-encodes the
  full device mesh on every call. Caching by `sharding` avoids redundant mesh
  encoding across repeated shardings.

  Examples:
    (s0, {})            -> encodes s0, sets cache[s0]=json_s0, returns json_s0
    (s0, {s0: json_s0}) -> returns json_s0 without calling from_jax_sharding()
    (unsupported, {})   -> sets cache[unsupported]=None, returns None

  Args:
    sharding: JAX sharding to serialize.
    cache: Call-local mapping from `Sharding` to its serialized JSON string (or
      `None` if unsupported); mutated on cache miss for hashable shardings.

  Returns:
    The serialized sharding string, or `None` if `sharding` has no metadata
    representation.
  """
  try:
    return cache[sharding]
  except KeyError:
    is_hashable = True
  except TypeError:
    is_hashable = False

  serialized_sharding = None
  sharding_metadata_value = sharding_metadata.from_jax_sharding(sharding)
  if sharding_metadata_value is not None:
    serialized_sharding = sharding_metadata_value.to_serialized_string()
  if is_hashable:
    cache[sharding] = serialized_sharding
  return serialized_sharding


async def _write_sharding_entry(
    parent_dir: epath.Path,
    info: types.ParamInfo,
    serialized_sharding: str,
    txn: ts.Transaction,
) -> None:
  """Stages one `<info.name>: <serialized_sharding>` entry into `txn`."""
  tspec_sharding = ts_utils.get_sharding_tensorstore_spec(
      parent_dir.as_posix(), info.name
  )
  # OCDBT is not used for sharding metadata.
  sharding_store = await ts.open(
      tspec_sharding,
      open=True,
      context=info.ts_context,
  )
  await sharding_store.with_transaction(txn).write(serialized_sharding)


async def _async_serialize_shardings(
    shardings: Sequence[jax.sharding.Sharding | None],
    infos: Sequence[types.ParamInfo],
    *,
    primary_host: int | None,
) -> None:
  """Serializes sharding metadata into `<parent_dir>/_sharding`.

  Awaits path creation and validates `info.parent_dir` across all hosts, then on
  the primary host deduplicates sharding JSON encoding across identical
  shardings and stages TensorStore JSON writes concurrently into a single
  isolated transaction.

  Example:
    shardings: [s0, s0, s1, None]
    names:     ['p0', 'p1', 'p2', 'p3']
    result:    2 JSON encodings (s0, s1); writes 3 entries ('p0', 'p1', 'p2')
               into `<parent_dir>/_sharding` and skips 'p3'.

  Args:
    shardings: Per-parameter JAX shardings (or `None` to skip).
    infos: Per-parameter `ParamInfo` entries aligned with `shardings`.
    primary_host: Primary host index responsible for writing `_sharding`, or
      `None` to write on every host.

  Raises:
    ValueError: If any non-`None` sharding has `info.parent_dir is None`.
  """
  active_pairs = [
      (sharding, info)
      for sharding, info in zip(shardings, infos, strict=True)
      if sharding is not None
  ]
  if not active_pairs:
    return

  validated_entries: list[
      tuple[jax.sharding.Sharding, epath.Path, types.ParamInfo]
  ] = []
  for sharding, info in active_pairs:
    await info.await_path_creation()
    parent_dir = info.parent_dir
    if parent_dir is None:
      raise ValueError('parent_dir cannot be None')
    validated_entries.append((sharding, parent_dir, info))

  if not multihost.is_primary_host(primary_host):
    return

  serialized_by_sharding: dict[jax.sharding.Sharding, str | None] = {}
  staged_writes: list[tuple[epath.Path, types.ParamInfo, str]] = []
  for sharding, parent_dir, info in validated_entries:
    serialized_sharding = _serialize_sharding_cached(
        sharding, serialized_by_sharding
    )
    if serialized_sharding is not None:
      staged_writes.append((parent_dir, info, serialized_sharding))

  if not staged_writes:
    return

  sharding_metadata_txn = ts.Transaction()
  await asyncio_utils.gather_bounded(
      (
          _write_sharding_entry(
              parent_dir,
              info,
              serialized_sharding,
              sharding_metadata_txn,
          )
          for parent_dir, info, serialized_sharding in staged_writes
      ),
      max_concurrency=_SHARDING_WRITE_MAX_CONCURRENCY,
  )
  commit_future = sharding_metadata_txn.commit_async()
  await asyncio_utils.cancellable(commit_future)


def _get_replica_slices(
    arrays: Sequence[jax.Array],
    replica_ids: Sequence[int | None],
    use_replica_parallel: bool,
    min_slice_bytes_for_replica_parallel: int | None = None,
    max_replicas_for_replica_parallel: int | None = None,
) -> Sequence[replica_slices.ReplicaSlices]:
  """Returns ReplicaSlices for arrays."""
  if len(replica_ids) != len(arrays):
    raise ValueError(
        f'Expected {len(arrays)} replica_ids, got {len(replica_ids)}'
    )

  rslices_per_array = [
      replica_slices.get_replica_slices(
          arr,
          arr_replica_id,
          use_replica_parallel,
          min_slice_bytes_for_replica_parallel,
          max_replicas_for_replica_parallel,
      )
      for arr, arr_replica_id in zip(arrays, replica_ids)
  ]
  # D2H copy is performed automatically as part of dispatcher call, but
  # we must set properties correctly to pass later consistency checks.
  return [
      dataclasses.replace(
          rslices,
          is_on_host=True,
          replica_slices=[
              dataclasses.replace(
                  rslice,
                  unsliced_data=np.asarray(rslice.data()),
                  slice_args=None,
              )
              for rslice in rslices.replica_slices
          ],
      )
      for rslices in rslices_per_array
  ]


def _record_logical_metrics(
    direction: types.IoDirection,
    logical_bytes: int,
    duration: float,
    storage_type: str,
    custom_prefix: str = '',
):
  """Records logical bytes, throughput, and duration to JAX monitoring."""
  logical_throughput = logical_bytes / duration if duration > 0 else None

  logging.info(
      '[process=%d] %s throughput: %s/s (total gbytes: %s) (time elapsed: %s s)'
      ' (per-host)%s',
      multihost.process_index(),
      f'/jax/orbax/{direction.value}/worker/io/requested',
      humanize.naturalsize(logical_throughput, binary=True, format='%.3f')
      if logical_throughput is not None
      else 'N/A',
      humanize.naturalsize(logical_bytes, binary=True),
      duration,
      f' (prefix: {custom_prefix})' if custom_prefix else '',
  )

  jax.monitoring.record_event_duration_secs(
      f'/jax/orbax/{direction.value}/worker/total_duration_secs',
      duration,
      storage_type=storage_type,
      custom_prefix=custom_prefix,
  )

  jax.monitoring.record_scalar(
      f'/jax/orbax/{direction.value}/worker/io/requested/gbytes',
      logical_bytes / (1024**3),
      storage_type=storage_type,
      custom_prefix=custom_prefix,
  )

  if logical_throughput is not None:
    jax.monitoring.record_scalar(
        f'/jax/orbax/{direction.value}/worker/io/requested/throughput/gbytes_per_sec',
        logical_throughput / (1024**3),
        storage_type=storage_type,
        custom_prefix=custom_prefix,
    )


def _record_compression_metrics(
    direction: types.IoDirection,
    logical_bytes: int,
    raw_bytes: int,
    storage_type: str,
    custom_prefix: str = '',
    metadatas: (
        Sequence[ts_utils.ArrayMetadata | ts_utils.SerializedArrayMetadata]
        | None
    ) = None,
) -> None:
  """Logs and records compression ratio and metrics."""
  if logical_bytes <= 0 or raw_bytes <= 0:
    return
  ratio = float(logical_bytes) / raw_bytes
  algo_str = 'none'
  level_str = 'None'
  if metadatas is not None:
    algo_str, level_str = ts_utils.resolve_compression_settings(metadatas)
  logging.info(
      '[process=%d] %s ratio (logical/raw): %.3f (%s / %s), algo=%s, level=%s',
      multihost.process_index(),
      direction.value.capitalize(),
      ratio,
      humanize.naturalsize(logical_bytes, binary=True),
      humanize.naturalsize(raw_bytes, binary=True),
      algo_str,
      level_str,
  )
  jax.monitoring.record_scalar(
      f'/jax/orbax/{direction.value}/worker/io/compression_ratio',
      ratio,
      storage_type=storage_type,
      custom_prefix=custom_prefix,
      compression_algorithm=algo_str,
      compression_level=level_str,
  )


def _record_raw_metrics(
    direction: types.IoDirection,
    logical_bytes: int,
    duration: float,
    storage_type: str,
    initial_raw_bytes: int | None = None,
    custom_prefix: str = '',
    metadatas: (
        Sequence[ts_utils.ArrayMetadata | ts_utils.SerializedArrayMetadata]
        | None
    ) = None,
):
  """Records raw metrics collected from TensorStore."""
  if initial_raw_bytes is None:
    return

  final_raw_bytes = ts_utils.get_tensorstore_raw_bytes(direction)
  raw_bytes = max(0, final_raw_bytes - initial_raw_bytes)
  if raw_bytes <= 0:
    return

  raw_throughput = raw_bytes / duration if duration > 0 else None
  logging.info(
      '[process=%d] Raw %s throughput: %s/s (total gbytes: %s) (time elapsed:'
      ' %s s) (per-host)%s',
      multihost.process_index(),
      f'/jax/orbax/{direction.value}/worker/io/raw',
      humanize.naturalsize(raw_throughput, binary=True, format='%.3f')
      if raw_throughput is not None
      else 'N/A',
      humanize.naturalsize(raw_bytes, binary=True),
      duration,
      f' (prefix: {custom_prefix})' if custom_prefix else '',
  )
  algo_str = 'none'
  level_str = 'None'
  if metadatas is not None:
    algo_str, level_str = ts_utils.resolve_compression_settings(metadatas)
  # raw/gbytes records the actual physical raw bytes transferred to/from the
  # storage backend, including compression (e.g. zstd) when enabled or
  # uncompressed chunk bytes when disabled.
  jax.monitoring.record_scalar(
      f'/jax/orbax/{direction.value}/worker/io/raw/gbytes',
      raw_bytes / (1024**3),
      storage_type=storage_type,
      custom_prefix=custom_prefix,
      compression_algorithm=algo_str,
      compression_level=level_str,
  )
  if raw_throughput is not None:
    jax.monitoring.record_scalar(
        f'/jax/orbax/{direction.value}/worker/io/raw/throughput/gbytes_per_sec',
        raw_throughput / (1024**3),
        storage_type=storage_type,
        custom_prefix=custom_prefix,
    )

  _record_compression_metrics(
      direction,
      logical_bytes,
      raw_bytes,
      storage_type,
      custom_prefix=custom_prefix,
      metadatas=metadatas,
  )


def _log_io_metrics(
    direction: types.IoDirection,
    logical_bytes: int,
    start_time: float,
    parent_dir: epath.Path,
    initial_raw_bytes: int | None = None,
    custom_prefix: str = '',
    metadatas: (
        Sequence[ts_utils.ArrayMetadata | ts_utils.SerializedArrayMetadata]
        | None
    ) = None,
):
  """Logs and records IO telemetry metrics for array serialization/deserialization."""
  duration = time.time() - start_time
  storage_type = path_utils.get_storage_type(parent_dir)

  _record_logical_metrics(
      direction,
      logical_bytes,
      duration,
      storage_type,
      custom_prefix=custom_prefix,
  )
  _record_raw_metrics(
      direction,
      logical_bytes,
      duration,
      storage_type,
      initial_raw_bytes=initial_raw_bytes,
      custom_prefix=custom_prefix,
      metadatas=metadatas,
  )


def _worker_serialize_arrays(
    arrays: Sequence[jax.Array],
    infos: Sequence[types.ParamInfo],
    args: Sequence[types.SaveArgs],
    replica_id: int,
    use_replica_parallel: bool,
    min_slice_bytes_for_replica_parallel: int | None,
    max_replicas_for_replica_parallel: int | None,
    primary_host: int | None,
    metadata_key: str | None,
    array_metadata_store: array_metadata_store_lib.Store | None,
    enable_replica_parallel_separate_folder: bool,
    ext_metadata: Dict[str, Any],
    replica_ids: Sequence[int] | None = None,
):
  """Worker function to serialize arrays."""
  initial_raw_bytes = ts_utils.get_tensorstore_raw_bytes(
      types.IoDirection.WRITE
  )
  total_start_time = time.time()
  # `replica_ids` is only dispatched when balancing arrays across replicas; see
  # `_serialize_arrays`.
  if replica_ids is None:
    replica_ids = [replica_id] * len(arrays)
  # By keyword, so that a by-value copy of this function running against an
  # older `_get_replica_slices` raises instead of silently skipping arrays.
  rslices_per_array = _get_replica_slices(
      arrays,
      replica_ids=replica_ids,
      use_replica_parallel=use_replica_parallel,
      min_slice_bytes_for_replica_parallel=min_slice_bytes_for_replica_parallel,
      max_replicas_for_replica_parallel=max_replicas_for_replica_parallel,
  )

  array_metadatas = asyncio_utils.run_sync(
      _async_serialize_replica_slices(
          rslices_per_array,
          infos,
          args,
          primary_host=primary_host,
          metadata_key=metadata_key,
          array_metadata_store=array_metadata_store,
          enable_replica_parallel_separate_folder=enable_replica_parallel_separate_folder,
          use_replica_parallel=use_replica_parallel,
          ext_metadata=ext_metadata,
      )
  )
  if infos:
    total_io_bytes = sum(v.nbytes for v in rslices_per_array)
    _log_io_metrics(
        direction=types.IoDirection.WRITE,
        logical_bytes=total_io_bytes,
        start_time=total_start_time,
        parent_dir=infos[0].parent_dir,
        initial_raw_bytes=initial_raw_bytes,
        metadatas=array_metadatas,
    )


def _get_deprioritized_batches_to_serialize(
    deprioritized_params: Sequence[_ArrayToSerialize],
    *,
    device_host_max_bytes: int | None,
    replica_ids: Sequence[int | None],
    dispatcher: dispatchers.Dispatcher | None,
) -> Iterator[
    tuple[
        Sequence[jax.Array], Sequence[types.ParamInfo], Sequence[types.SaveArgs]
    ]
]:
  """Yields batches of arrays, infos, and args within the memory budget.

  Without a budget, all params form a single batch.

  Batches are planned eagerly, and this generator drops its references to the
  arrays of a batch when yielding it. Callers that also drop their references
  (to `deprioritized_params` and to each yielded batch once it has been
  transferred to host) thereby allow the device buffers of completed batches to
  be freed while later batches are still pending.

  Args:
    deprioritized_params: The (array, info, args) tuples to batch.
    device_host_max_bytes: Per-worker budget for in-flight D2H bytes, if any.
    replica_ids: See `worker_memory_utils.next_memory_budgeted_batch`.
    dispatcher: See `worker_memory_utils.next_memory_budgeted_batch`.
  """
  if device_host_max_bytes is not None:
    logging.info(
        'Option `device_host_max_bytes` was set to %s. Using memory-limited'
        ' saving. Note that this feature may impact saving speed.',
        humanize.naturalsize(device_host_max_bytes, binary=True),
    )
  if not deprioritized_params:
    return
  total_arrays = len(deprioritized_params)
  if device_host_max_bytes is None:
    batches = collections.deque([tuple(zip(*deprioritized_params))])
  else:
    batches = collections.deque(
        tuple(zip(*batch))
        for batch in worker_memory_utils.next_memory_budgeted_batch(
            deprioritized_params,
            device_host_max_bytes,
            replica_ids=replica_ids,
            dispatcher=dispatcher,
        )
    )
  del deprioritized_params
  arrays_saved_count = 0
  while batches:
    batch_infos = batches[0][1]
    logging.info(
        'Scheduling serialization of %d deprioritized arrays. Already'
        ' completed %d / %d arrays. Included keys: %s',
        len(batch_infos),
        arrays_saved_count,
        total_arrays,
        [tree_utils.str_keypath(info.keypath) for info in batch_infos],
    )
    # Pop before yielding so that this frame does not keep the batch alive.
    yield batches.popleft()
    logging.info(
        'Serialization of %d deprioritized jax.Array completed.',
        len(batch_infos),
    )
    arrays_saved_count += len(batch_infos)

  assert arrays_saved_count == total_arrays


def _on_batch_callback(
    infos: Sequence[types.ParamInfo],
    callback_fn: Callable[..., None],
) -> None:
  """Launches callback for each info."""
  for info in infos:
    callback_fn(info.keypath)


def _log_no_prioritized_params(
    deprioritized: Sequence[_ArrayToSerialize],
) -> None:
  """Logs that no array is transferred to host before returning."""
  if any(
      info.copy_device_arrays_for_async_transfer for _, info, _ in deprioritized
  ):
    logging.info(
        'Device arrays were copied on device. D2H for all values will be'
        ' scheduled asynchronously.'
    )
  else:
    logging.warning(
        'No prioritized params found for saving. D2H for all values will be'
        ' scheduled asynchronously.'
    )


def _iter_deprioritized_batches(
    deprioritized_params: Sequence[_ArrayToSerialize],
    *,
    device_host_max_bytes: int | None,
    deprioritized_replica_ids: Sequence[int | None],
    use_replica_parallel: bool,
    dispatcher: dispatchers.Dispatcher | None,
) -> Iterator[
    tuple[
        Sequence[jax.Array],
        Sequence[types.ParamInfo],
        Sequence[types.SaveArgs],
        Sequence[int | None],
    ]
]:
  """Yields `(arrays, infos, args, replica_ids)` batches within budget.

  Callers should `del` their reference to `deprioritized_params` right after
  creating this iterator so completed batches' device arrays can be freed as
  soon as they are transferred to host.

  Args:
    deprioritized_params: The (array, info, args) tuples to batch.
    device_host_max_bytes: Per-worker budget for in-flight D2H bytes, if any.
    deprioritized_replica_ids: Per-array replica IDs aligned with
      `deprioritized_params`.
    use_replica_parallel: Whether replica-parallel slicing is enabled.
    dispatcher: Dispatcher used for worker serialization, if any.

  Yields:
    `(arrays, infos, args, replica_ids)` for each batch.
  """
  num_deprioritized = len(deprioritized_params)
  # TODO(b/436858989): We overestimate memory usage for now if replica
  # parallel is enabled without a dispatcher, as each host has a non-trivial
  # calculation for bytes transferred to host.
  budget_replica_ids = (
      [None] * num_deprioritized
      if dispatcher is None and use_replica_parallel
      else deprioritized_replica_ids
  )
  batches = _get_deprioritized_batches_to_serialize(
      deprioritized_params,
      device_host_max_bytes=device_host_max_bytes,
      replica_ids=budget_replica_ids,
      dispatcher=dispatcher,
  )
  del deprioritized_params
  offset = 0
  # Pop from a temporary holder inside `yield` so this generator frame retains
  # no reference to the batch arrays while suspended.
  pending: list[
      tuple[
          Sequence[jax.Array],
          Sequence[types.ParamInfo],
          Sequence[types.SaveArgs],
      ]
  ] = []
  for batch in batches:
    pending.append(batch)
    del batch
    batch_len = len(pending[0][0])
    b_replica_ids = deprioritized_replica_ids[offset : offset + batch_len]
    offset += batch_len
    yield (*pending.pop(), b_replica_ids)
  assert offset == num_deprioritized


def _serialize_arrays_batches_without_dispatcher(
    prioritized: Sequence[_ArrayToSerialize],
    deprioritized: Sequence[_ArrayToSerialize],
    device_host_max_bytes: int | None,
    use_replica_parallel: bool,
    min_slice_bytes_for_replica_parallel: int | None,
    max_replicas_for_replica_parallel: int | None,
    primary_host: int | None,
    metadata_key: str | None,
    array_metadata_store: array_metadata_store_lib.Store | None,
    enable_replica_parallel_separate_folder: bool,
    ext_metadata: Dict[str, Any],
    enable_pinned_host_transfer: bool,
    callback: types.SerializationStatusCallback,
    prioritized_replica_ids: Sequence[int | None],
    deprioritized_replica_ids: Sequence[int | None],
) -> future.Future:
  """Serializes arrays batches without dispatcher."""
  # Complete D2H transfer in parallel for each array for prioritized values.
  replica_slices_transfer_arrays_to_host = functools.partial(
      replica_slices.transfer_arrays_to_host,
      use_replica_parallel=use_replica_parallel,
      enable_pinned_host_transfer=enable_pinned_host_transfer,
      min_slice_bytes_for_replica_parallel=min_slice_bytes_for_replica_parallel,
      max_replicas_for_replica_parallel=max_replicas_for_replica_parallel,
  )
  async_serialize_replica_slices_batch = functools.partial(
      _async_serialize_replica_slices,
      primary_host=primary_host,
      metadata_key=metadata_key,
      array_metadata_store=array_metadata_store,
      enable_replica_parallel_separate_folder=enable_replica_parallel_separate_folder,
      use_replica_parallel=use_replica_parallel,
      ext_metadata=ext_metadata,
  )
  prioritized_values_on_host = []
  prioritized_infos = []
  prioritized_args = []
  if prioritized:
    logging.info(
        'Scheduling D2H of %d prioritized jax.Array.',
        len(prioritized),
    )
    prioritized_arrays, prioritized_infos, prioritized_args = zip(*prioritized)
    prioritized_values_on_host = replica_slices_transfer_arrays_to_host(
        prioritized_arrays,
        prioritized_replica_ids,
    )
    _on_batch_callback(prioritized_infos, callback.on_transfer_end)
  else:
    _log_no_prioritized_params(deprioritized)
  info_sample = next(
      (info for _, info, _ in itertools.chain(prioritized, deprioritized)), None
  )

  # `deprioritized_params` is passed as an argument rather than captured, so
  # that the coroutine frame is the only owner of the device arrays and can
  # release each batch as soon as it has been transferred to host.
  async def _serialize_without_dispatcher(
      deprioritized_params: Sequence[_ArrayToSerialize],
  ):
    if info_sample is None:
      return
    initial_raw_bytes = ts_utils.get_tensorstore_raw_bytes(
        types.IoDirection.WRITE
    )
    total_start_time = time.time()
    logical_bytes = 0
    all_array_metadatas: list[ts_utils.ArrayMetadata] = []

    async def _write_batch(
        values_on_host: Sequence[replica_slices.ReplicaSlices],
        batch_infos: Sequence[types.ParamInfo],
        batch_args: Sequence[types.SaveArgs],
    ) -> int:
      b_metadatas = await async_serialize_replica_slices_batch(
          values_on_host,
          batch_infos,
          batch_args,
      )
      if b_metadatas:
        all_array_metadatas.extend(b_metadatas)
      _on_batch_callback(batch_infos, callback.on_write_end)
      return sum(v.nbytes for v in values_on_host)

    if prioritized_values_on_host:
      logical_bytes += await _write_batch(
          prioritized_values_on_host,
          prioritized_infos,
          prioritized_args,
      )
    if deprioritized_params:
      batches = _iter_deprioritized_batches(
          deprioritized_params,
          device_host_max_bytes=device_host_max_bytes,
          deprioritized_replica_ids=deprioritized_replica_ids,
          use_replica_parallel=use_replica_parallel,
          dispatcher=None,
      )
      del deprioritized_params
      for b_arrays, b_infos, b_args, b_replica_ids in batches:
        b_arrays_on_host = replica_slices_transfer_arrays_to_host(
            b_arrays,
            b_replica_ids,
        )
        # Release the device buffers before awaiting the (slower) write.
        del b_arrays
        _on_batch_callback(b_infos, callback.on_transfer_end)
        logical_bytes += await _write_batch(b_arrays_on_host, b_infos, b_args)

    _log_io_metrics(
        direction=types.IoDirection.WRITE,
        logical_bytes=logical_bytes,
        start_time=total_start_time,
        parent_dir=info_sample.parent_dir,
        initial_raw_bytes=initial_raw_bytes,
        metadatas=all_array_metadatas,
    )

  return future.CommitFutureAwaitingContractedSignals(
      _serialize_without_dispatcher(deprioritized),
      name='array_type_handler',
  )


def _copy_device_arrays(
    params: Sequence[_ArrayToSerialize],
    replica_ids: Sequence[int | None],
    *,
    use_array_mesh: bool = False,
) -> tuple[
    list[_ArrayToSerialize],
    list[int | None],
    list[_ArrayToSerialize],
    list[int | None],
]:
  """Copies the device-resident arrays of `params` on device.

  Args:
    params: The arrays to copy, with their infos and args.
    replica_ids: The replica id corresponding to each element of `params`.
    use_array_mesh: Whether to copy `NamedSharding` arrays under their own
      mesh context, avoiding device-assignment mismatches when arrays were
      restricted to replica sub-meshes while a different context mesh is active.

  Returns:
    `(copied, copied_ids, on_host, on_host_ids)`: the params whose arrays were
    replaced by on-device copies (with their replica IDs), and the params that
    already reside in host memory (copying those would not free any device
    memory) and are left unchanged with their replica IDs.
  """
  copied: list[_ArrayToSerialize] = []
  copied_ids: list[int | None] = []
  on_host: list[_ArrayToSerialize] = []
  on_host_ids: list[int | None] = []
  for (value, info, arg), r_id in zip(params, replica_ids, strict=True):
    if sharding_utils.is_in_device_memory(value):
      if (
          use_array_mesh
          and isinstance(value.sharding, jax.sharding.NamedSharding)
          and isinstance(value.sharding.mesh, jax.sharding.Mesh)
      ):
        # A sub-mesh array cannot be copied under a full-mesh context mesh.
        with jax.sharding.set_mesh(value.sharding.mesh):
          value = jnp.copy(value)
      else:
        value = jnp.copy(value)
      copied.append((value, info, arg))
      copied_ids.append(r_id)
    else:
      on_host.append((value, info, arg))
      on_host_ids.append(r_id)
  return copied, copied_ids, on_host, on_host_ids


_BatchGroup: TypeAlias = tuple[
    Sequence[types.ParamInfo],
    Sequence[types.SaveArgs],
    Sequence[jax.Array],
    Sequence[int | None],
]
_MutableBatchGroup: TypeAlias = tuple[
    list[types.ParamInfo],
    list[types.SaveArgs],
    list[jax.Array],
    list[int | None],
]


def _group_by_device_list(
    batch_infos: Sequence[types.ParamInfo],
    batch_args: Sequence[types.SaveArgs],
    batch_arrays: Sequence[jax.Array],
    batch_replica_ids: Sequence[int | None],
) -> list[_BatchGroup]:
  """Groups a batch by device list so each dispatch uses one device list."""
  groups: dict[tuple[jax.Device, ...], _MutableBatchGroup] = (
      collections.defaultdict(lambda: ([], [], [], []))
  )
  groups_by_mesh: dict[
      jax.sharding.Mesh | jax.sharding.AbstractMesh, _MutableBatchGroup
  ] = {}
  groups_by_sharding: dict[jax.sharding.Sharding, _MutableBatchGroup] = {}
  for idx, (info, arg, arr) in enumerate(
      zip(batch_infos, batch_args, batch_arrays)
  ):
    sharding = arr.sharding
    if isinstance(sharding, jax.sharding.NamedSharding):
      mesh = sharding.mesh
      group = groups_by_mesh.get(mesh)
      if group is None:
        device_key = (
            tuple(mesh.devices.flatten())
            if isinstance(mesh, jax.sharding.Mesh)
            else ()
        )
        group = groups[device_key]
        groups_by_mesh[mesh] = group
    elif isinstance(sharding, jax.sharding.Sharding):
      group = groups_by_sharding.get(sharding)
      if group is None:
        device_key = tuple(sorted(sharding.device_set, key=lambda d: d.id))
        group = groups[device_key]
        groups_by_sharding[sharding] = group
    else:
      group = groups[()]
    group_infos, group_args, group_arrays, group_replica_ids = group
    group_infos.append(info)
    group_args.append(arg)
    group_arrays.append(arr)
    group_replica_ids.append(batch_replica_ids[idx])
  if len(groups) <= 1:
    return [(batch_infos, batch_args, batch_arrays, batch_replica_ids)]
  return list(groups.values())


def _get_worker_sharding(
    dispatcher: dispatchers.Dispatcher, sharding: jax.sharding.Sharding
) -> jax.sharding.Sharding:
  """Returns `sharding` as seen by the workers of `dispatcher`.

  Workers split an array across replicas based on the sharding it has when it
  reaches them. Colocated Python hands arrays to workers in default CPU memory,
  where e.g. small `pinned_host` shards become safe to slice.

  Args:
    dispatcher: The dispatcher that hands arrays to the workers.
    sharding: The sharding of an array on the controller.
  """
  if isinstance(dispatcher, dispatchers.ColocatedPythonDispatcher):
    return colocated_transport.colocated_cpu_sharding(sharding)
  return sharding


def _serialize_arrays(
    arrays: Sequence[jax.Array],
    infos: Sequence[types.ParamInfo],
    args: Sequence[types.SaveArgs],
    dispatcher: dispatchers.Dispatcher | None,
    replica_id: int | None,
    use_replica_parallel: bool,
    min_slice_bytes_for_replica_parallel: int | None,
    max_replicas_for_replica_parallel: int | None,
    primary_host: int | None,
    metadata_key: str | None,
    array_metadata_store: array_metadata_store_lib.Store | None,
    enable_replica_parallel_separate_folder: bool,
    ext_metadata: Dict[str, Any],
    callback: types.SerializationStatusCallback,
    balance_arrays_across_replicas: bool = False,
) -> future.Future:
  """D2H transfer and serialize arrays using dispatcher if provided."""

  device_host_max_bytes = None
  if byte_limiter := infos[0].device_host_byte_limiter:
    if isinstance(byte_limiter, limits.LimitInFlightBytes):
      device_host_max_bytes = byte_limiter.max_bytes
  prioritized, prioritized_async, deprioritized = _partition_arrays_by_priority(
      arrays, infos, args, callback, device_host_max_bytes
  )
  deprioritized = prioritized_async + deprioritized
  prioritized_replica_ids, deprioritized_replica_ids = _assign_replica_ids(
      prioritized,
      deprioritized,
      replica_id=replica_id,
      balance_arrays_across_replicas=balance_arrays_across_replicas,
      use_replica_parallel=use_replica_parallel,
      min_slice_bytes_for_replica_parallel=min_slice_bytes_for_replica_parallel,
      max_replicas_for_replica_parallel=max_replicas_for_replica_parallel,
  )


  # Per-device-list dispatch grouping, a worker primary host per dispatch, and
  # controller `ArrayMetadata` persistence activate only when on-device
  # single-replica restriction runs (`any_single_replica_selected=True`, i.e. at
  # least one replicated array is restricted to one replica's sub-mesh). Saves
  # with no restricted arrays (such as `num_replicas=1`-only PyTrees) preserve
  # single-dispatch behavior unchanged.
  any_single_replica_selected = False
  if balance_arrays_across_replicas and dispatcher is not None:
    all_arrays = [v for v, _, _ in prioritized] + [
        v for v, _, _ in deprioritized
    ]
    all_replica_ids = prioritized_replica_ids + deprioritized_replica_ids
    single_replica_shardings = [
        replica_slices.get_single_replica_sharding(
            arr,
            replica_id=arr_replica_id,
            use_replica_parallel=use_replica_parallel,
            min_slice_bytes_for_replica_parallel=(
                min_slice_bytes_for_replica_parallel
            ),
            max_replicas_for_replica_parallel=max_replicas_for_replica_parallel,
        )
        for arr, arr_replica_id in zip(all_arrays, all_replica_ids)
    ]
    if any(s is not None for s in single_replica_shardings):
      any_single_replica_selected = True
      selected_arrays = replica_slices.select_single_replicas_on_device(
          all_arrays, single_replica_shardings
      )
      prioritized = [
          (v, info, arg)
          for v, (_, info, arg) in zip(
              selected_arrays[: len(prioritized)], prioritized
          )
      ]
      deprioritized = [
          (v, info, arg)
          for v, (_, info, arg) in zip(
              selected_arrays[len(prioritized) :], deprioritized
          )
      ]
      # Each restricted array is now the sole replica (replica 0) on its
      # sub-mesh; unselected arrays keep their balanced replica assignment.
      all_replica_ids = [
          0 if s is not None else r
          for s, r in zip(single_replica_shardings, all_replica_ids)
      ]
      prioritized_replica_ids = all_replica_ids[: len(prioritized)]
      deprioritized_replica_ids = all_replica_ids[len(prioritized) :]

  if infos[0].copy_device_arrays_for_async_transfer:
    # Instead of transferring device arrays to host before returning, copy them
    # on device now and transfer the copies in the background, so that the
    # caller may donate or mutate the originals as soon as we return.
    (
        prioritized,
        deprioritized,
        prioritized_replica_ids,
        deprioritized_replica_ids,
    ) = _offload_device_arrays(
        prioritized,
        deprioritized,
        prioritized_replica_ids,
        deprioritized_replica_ids,
        use_array_mesh=any_single_replica_selected,
    )

  if dispatcher is None:
    return _serialize_arrays_batches_without_dispatcher(
        prioritized,
        deprioritized,
        device_host_max_bytes,
        use_replica_parallel,
        min_slice_bytes_for_replica_parallel,
        max_replicas_for_replica_parallel,
        primary_host,
        metadata_key,
        array_metadata_store,
        enable_replica_parallel_separate_folder,
        ext_metadata,
        infos[0].enable_pinned_host_transfer,
        callback,
        prioritized_replica_ids=prioritized_replica_ids,
        deprioritized_replica_ids=deprioritized_replica_ids,
    )
  return _serialize_arrays_with_dispatcher(
      prioritized,
      deprioritized,
      arrays,
      infos,
      args,
      dispatcher=dispatcher,
      device_host_max_bytes=device_host_max_bytes,
      replica_id=replica_id,
      use_replica_parallel=use_replica_parallel,
      min_slice_bytes_for_replica_parallel=min_slice_bytes_for_replica_parallel,
      max_replicas_for_replica_parallel=max_replicas_for_replica_parallel,
      primary_host=primary_host,
      metadata_key=metadata_key,
      array_metadata_store=array_metadata_store,
      enable_replica_parallel_separate_folder=(
          enable_replica_parallel_separate_folder
      ),
      ext_metadata=ext_metadata,
      callback=callback,
      balance_arrays_across_replicas=balance_arrays_across_replicas,
      any_single_replica_selected=any_single_replica_selected,
      prioritized_replica_ids=prioritized_replica_ids,
      deprioritized_replica_ids=deprioritized_replica_ids,
  )


def _dispatch_serialize_batch(
    dispatcher: dispatchers.Dispatcher,
    batch_arrays: Sequence[jax.Array],
    batch_infos: Sequence[types.ParamInfo],
    batch_args: Sequence[types.SaveArgs],
    batch_replica_ids: Sequence[int | None],
    *,
    replica_id: int | None,
    use_replica_parallel: bool,
    min_slice_bytes_for_replica_parallel: int | None,
    max_replicas_for_replica_parallel: int | None,
    primary_host: int | None,
    metadata_key: str | None,
    array_metadata_store: array_metadata_store_lib.Store | None,
    enable_replica_parallel_separate_folder: bool,
    ext_metadata: Dict[str, Any],
    callback: types.SerializationStatusCallback,
    balance_arrays_across_replicas: bool,
    any_single_replica_selected: bool = False,
    devices: tuple[jax.Device, ...] = (),
    devices_by_name: dict[str, set[jax.Device]] | None = None,
    d2h_start_time: float | None = None,
) -> None:
  """Dispatches one host-staged batch to workers and awaits completion."""
  # On-device restriction places arrays onto different replica sub-meshes,
  # whereas colocated Python requires a single device list per dispatch.
  if any_single_replica_selected:
    grouped_batches = _group_by_device_list(
        batch_infos, batch_args, batch_arrays, batch_replica_ids
    )
  else:
    grouped_batches = [
        (batch_infos, batch_args, batch_arrays, batch_replica_ids)
    ]

  rets = []
  for (
      group_infos,
      group_args,
      group_arrays,
      group_replica_ids,
  ) in grouped_batches:
    group_primary_host = primary_host
    if devices_by_name:
      # A group runs on the workers of its own devices only, which may not
      # include `primary_host`: elect the worker primary host of the group in
      # the same way, from the devices that its arrays shared before the
      # transfer to host.
      group_primary_host = _resolve_worker_primary_host(
          dispatcher,
          devices,
          primary_host,
          group_devices=devices_by_name[group_infos[0].name],
      )
    func_kwargs: dict[str, Any] = {
        'infos': group_infos,
        'args': group_args,
        'replica_id': replica_id,
        'use_replica_parallel': use_replica_parallel,
        'min_slice_bytes_for_replica_parallel': (
            min_slice_bytes_for_replica_parallel
        ),
        'max_replicas_for_replica_parallel': (
            max_replicas_for_replica_parallel
        ),
        'primary_host': group_primary_host,
        'metadata_key': metadata_key,
        'array_metadata_store': array_metadata_store,
        'enable_replica_parallel_separate_folder': (
            enable_replica_parallel_separate_folder
        ),
        'ext_metadata': ext_metadata,
    }
    # Per-array replica ids are only dispatched when balancing assigns at least
    # one array in this group to a non-default replica, keeping kwargs unchanged
    # otherwise for users who wrap the dispatcher to split calls into smaller
    # batches or run against older worker sidecars. The worker defaults to
    # saving every array with `replica_id`.
    if balance_arrays_across_replicas and any(
        r != replica_id for r in group_replica_ids
    ):
      func_kwargs['replica_ids'] = group_replica_ids
    rets.append(
        dispatcher.dispatch(
            _worker_serialize_arrays,
            input_arrays=group_arrays,
            func_kwargs=func_kwargs,
        )
    )
  if d2h_start_time is not None:
    jax.block_until_ready(batch_arrays)
    _log_io_metrics(
        direction=types.IoDirection.WRITE,
        logical_bytes=sum(v.nbytes for v in batch_arrays),
        start_time=d2h_start_time,
        parent_dir=batch_infos[0].parent_dir,
        custom_prefix='d2h',
    )

  _on_batch_callback(batch_infos, callback.on_transfer_end)

  jax.block_until_ready(rets)

  _on_batch_callback(batch_infos, callback.on_write_end)


def _is_single_controller_dispatcher(
    dispatcher: dispatchers.Dispatcher,
) -> bool:
  """Returns whether `dispatcher` runs work on TPU workers of a controller."""
  if isinstance(dispatcher, dispatchers.ColocatedPythonDispatcher):
    return True
  return False


def _resolve_worker_primary_host(
    dispatcher: dispatchers.Dispatcher,
    devices: tuple[jax.Device, ...],
    primary_host: int | None,
    *,
    group_devices: Iterable[jax.Device] | None = None,
) -> int | None:
  """Returns the worker primary host for a single-controller save.

  In the single-controller setting (e.g. Pathways), the controller is always
  process 0. After the save is dispatched to TPU workers, one worker acts as the
  worker primary host: it creates TensorStore metadata (`create=True`) and the
  `array_metadatas/` directory. That is `primary_host` (typically worker 0),
  unless that worker holds none of `devices` (e.g. its slice is down during
  Pathways replica resize). In that case the lowest worker process index among
  `devices` is elected.

  Args:
    dispatcher: The dispatcher that runs the save on TPU workers.
    devices: The accelerator devices holding the arrays being saved.
    primary_host: The configured primary host.
    group_devices: The devices, among `devices`, of arrays that are dispatched
      on their own, e.g. those restricted to one replica. If given, the worker
      primary host of that dispatch is returned instead, elected in the same way
      among the workers that hold `group_devices`.

  Returns:
    The worker primary host, or `primary_host` unchanged if the save is not
    dispatched to TPU workers by a single controller.
  """
  if (
      primary_host is None
      or not devices
      or not _is_single_controller_dispatcher(dispatcher)
  ):
    return primary_host
  return pathways_multihost.worker_primary_host(
      dispatcher, devices, primary_host, group_devices=group_devices
  )


def _serialize_arrays_with_dispatcher(
    prioritized: Sequence[_ArrayToSerialize],
    deprioritized: Sequence[_ArrayToSerialize],
    all_arrays: Sequence[jax.Array],
    all_infos: Sequence[types.ParamInfo],
    all_args: Sequence[types.SaveArgs],
    *,
    dispatcher: dispatchers.Dispatcher,
    device_host_max_bytes: int | None,
    replica_id: int | None,
    use_replica_parallel: bool,
    min_slice_bytes_for_replica_parallel: int | None,
    max_replicas_for_replica_parallel: int | None,
    primary_host: int | None,
    metadata_key: str | None,
    array_metadata_store: array_metadata_store_lib.Store | None,
    enable_replica_parallel_separate_folder: bool,
    ext_metadata: Dict[str, Any],
    callback: types.SerializationStatusCallback,
    balance_arrays_across_replicas: bool,
    any_single_replica_selected: bool = False,
    prioritized_replica_ids: Sequence[int | None],
    deprioritized_replica_ids: Sequence[int | None],
) -> future.Future:
  """Serializes arrays in batches via `dispatcher`."""

  # Enqueue D2H operation for prioritized values before returning so concurrent
  # donation or mutation by the caller cannot corrupt them.
  d2h_start_time = None
  prioritized_arrays: Sequence[jax.Array] = ()
  prioritized_infos: Sequence[types.ParamInfo] = ()
  prioritized_args: Sequence[types.SaveArgs] = ()
  # Colocated Python rejects saves whose arrays use more than one device list
  # (see `ArrayHandler.serialize`), so the worker primary host is elected once
  # per save. It is elected from the devices of the arrays as the caller passed
  # them, from which `MetadataManager` resolves it to read the `ArrayMetadata`.
  # Devices are captured before the D2H transfer moves the arrays to host
  # memory.
  devices = worker_memory_utils._active_devices(  # pylint: disable=protected-access
      all_arrays
  )
  # Arrays restricted to one replica are dispatched to the workers of that
  # replica only, so each dispatch elects a worker primary host of its own from
  # the devices that its arrays have here, before the D2H transfer.
  devices_by_name: dict[str, set[jax.Device]] = {}
  if any_single_replica_selected:
    devices_by_name = {
        info.name: v.sharding.device_set
        for v, info, _ in itertools.chain(prioritized, deprioritized)
    }
  if prioritized:
    logging.info(
        'Scheduling D2H of %d prioritized jax.Array.',
        len(prioritized),
    )
    prioritized_arrays, prioritized_infos, prioritized_args = zip(*prioritized)
    d2h_start_time = time.time()
    prioritized_arrays = dispatcher.device_to_host(prioritized_arrays)
  else:
    _log_no_prioritized_params(deprioritized)

  all_arrays_meta = []
  if any_single_replica_selected and array_metadata_store is not None:
    # Each local shape must be the one that workers save the array with, which
    # follows from the sharding that they see.
    all_arrays_meta = [
        (
            arr.shape,
            replica_slices.get_local_shape(
                arr,
                use_replica_parallel=use_replica_parallel,
                min_slice_bytes_for_replica_parallel=(
                    min_slice_bytes_for_replica_parallel
                ),
                max_replicas_for_replica_parallel=(
                    max_replicas_for_replica_parallel
                ),
                sharding=_get_worker_sharding(dispatcher, arr.sharding),
            ),
            arr.dtype,
        )
        for arr in all_arrays
    ]

  # See `_serialize_arrays_batches_without_dispatcher` for why
  # `deprioritized_params` is an argument rather than a captured variable.
  async def _serialize(deprioritized_params: Sequence[_ArrayToSerialize]):
    for info in all_infos:
      await info.await_path_creation()
    worker_primary_host = _resolve_worker_primary_host(
        dispatcher, devices, primary_host
    )
    # Restricted dispatches get no store: the controller writes all
    # ArrayMetadata entries itself (see below).
    worker_metadata_store = (
        None if any_single_replica_selected else array_metadata_store
    )
    if (
        worker_metadata_store is not None
        and worker_primary_host != worker_metadata_store.primary_host
    ):
      # Workers get a copy so that the shared store is not mutated.
      worker_metadata_store = copy.copy(worker_metadata_store)
      worker_metadata_store.set_primary_host(worker_primary_host)
    dispatch_batch = functools.partial(
        _dispatch_serialize_batch,
        replica_id=replica_id,
        use_replica_parallel=use_replica_parallel,
        min_slice_bytes_for_replica_parallel=(
            min_slice_bytes_for_replica_parallel
        ),
        max_replicas_for_replica_parallel=max_replicas_for_replica_parallel,
        primary_host=worker_primary_host,
        metadata_key=metadata_key,
        array_metadata_store=worker_metadata_store,
        enable_replica_parallel_separate_folder=(
            enable_replica_parallel_separate_folder
        ),
        ext_metadata=ext_metadata,
        callback=callback,
        balance_arrays_across_replicas=balance_arrays_across_replicas,
        any_single_replica_selected=any_single_replica_selected,
        devices=devices,
        devices_by_name=devices_by_name,
    )
    # Restricted dispatches run only on each replica's sub-mesh workers, which
    # would leave per-worker metadata files incomplete; write all
    # ArrayMetadata entries once from the controller instead.
    if any_single_replica_selected and array_metadata_store is not None:
      array_metadatas = [
          ts_utils.build_array_write_spec(
              info=info,
              arg=arg,
              global_shape=global_shape,
              local_shape=local_shape,
              dtype=dtype,
              use_ocdbt=bool(info.is_ocdbt_checkpoint),
              process_index=ocdbt_utils.get_process_index_for_subdir(
                  bool(info.is_ocdbt_checkpoint)
              ),
              replica_separate_folder=False,
              metadata_key=metadata_key,
              ext_metadata=ext_metadata.get(info.name),
          ).metadata
          for (global_shape, local_shape, dtype), info, arg in zip(
              all_arrays_meta, all_infos, all_args
          )
      ]
      # `MetadataManager` reads the `ArrayMetadata` of the worker primary host
      # of a single-controller save, and of its own process otherwise.
      metadata_process_index = multihost.process_index()
      if (
          _is_single_controller_dispatcher(dispatcher)
          and worker_primary_host is not None
      ):
        metadata_process_index = worker_primary_host
      # Workers get no store, so the controller creates `array_metadatas/`
      # itself instead of waiting for the worker primary host to.
      controller_metadata_store = copy.copy(array_metadata_store)
      controller_metadata_store.set_primary_host(multihost.process_index())
      await controller_metadata_store.write(
          checkpoint_dir=all_infos[0].parent_dir,
          array_metadatas=array_metadatas,
          process_index=metadata_process_index,
      )
    if prioritized_infos:
      dispatch_batch(
          dispatcher,
          prioritized_arrays,
          prioritized_infos,
          prioritized_args,
          prioritized_replica_ids,
          d2h_start_time=d2h_start_time,
      )
    if deprioritized_params:
      batches = _iter_deprioritized_batches(
          deprioritized_params,
          device_host_max_bytes=device_host_max_bytes,
          deprioritized_replica_ids=deprioritized_replica_ids,
          use_replica_parallel=use_replica_parallel,
          dispatcher=dispatcher,
      )
      del deprioritized_params
      for b_arrays, b_infos, b_args, b_replica_ids in batches:
        b_d2h_start_time = time.time()
        b_arrays_on_host = dispatcher.device_to_host(b_arrays)
        # Release the device buffers before blocking on the (slower) write.
        del b_arrays
        dispatch_batch(
            dispatcher,
            b_arrays_on_host,
            b_infos,
            b_args,
            b_replica_ids,
            d2h_start_time=b_d2h_start_time,
        )

  return future.CommitFutureAwaitingContractedSignals(
      _serialize(deprioritized),
      name='array_type_handler',
  )


def _partition_arrays_by_priority(
    arrays: Sequence[jax.Array],
    infos: Sequence[types.ParamInfo],
    args: Sequence[types.SaveArgs],
    callback: types.SerializationStatusCallback,
    device_host_max_bytes: int | None,
) -> tuple[
    list[_ArrayToSerialize],
    list[_ArrayToSerialize],
    list[_ArrayToSerialize],
]:
  """Partitions arrays into synchronous, prioritized async, and deprioritized."""
  prioritized: list[_ArrayToSerialize] = []
  prioritized_async: list[_ArrayToSerialize] = []
  deprioritized: list[_ArrayToSerialize] = []

  if device_host_max_bytes is None:
    return list(zip(arrays, infos, args)), prioritized_async, deprioritized

  for info, arg, value in zip(infos, args, arrays):
    prioritization = types.validate_transfer_priority(
        callback.key_priority(info.keypath),  # pyrefly: ignore[bad-argument-type]
        keypath=info.keypath,
    )
    if prioritization is None:
      # The callback abstains: transfer synchronously, which is always safe.
      prioritization = types.TransferPriority.SYNCHRONOUS
    if prioritization == types.TransferPriority.SYNCHRONOUS:
      prioritized.append((value, info, arg))
    elif prioritization == types.TransferPriority.ASYNCHRONOUS_PRIORITIZED:
      prioritized_async.append((value, info, arg))
    elif prioritization == types.TransferPriority.ASYNCHRONOUS_DEPRIORITIZED:
      deprioritized.append((value, info, arg))

  return prioritized, prioritized_async, deprioritized


def _assign_replica_ids(
    prioritized: Sequence[_ArrayToSerialize],
    deprioritized: Sequence[_ArrayToSerialize],
    *,
    replica_id: int | None,
    balance_arrays_across_replicas: bool,
    use_replica_parallel: bool,
    min_slice_bytes_for_replica_parallel: int | None,
    max_replicas_for_replica_parallel: int | None,
) -> tuple[list[int | None], list[int | None]]:
  """Assigns per-array replica IDs for prioritized and deprioritized arrays."""
  all_arrays = [v for v, _, _ in prioritized] + [v for v, _, _ in deprioritized]
  if balance_arrays_across_replicas:
    if replica_id is None:
      raise ValueError(
          '`balance_arrays_across_replicas` is incompatible with local'
          ' checkpointing'
      )
    all_replica_ids: list[int | None] = list(
        replica_slices.get_balanced_replica_ids(
            all_arrays,
            use_replica_parallel,
            min_slice_bytes_for_replica_parallel,
            max_replicas_for_replica_parallel,
        )
    )
  else:
    all_replica_ids = [replica_id] * len(all_arrays)
  split = len(prioritized)
  return all_replica_ids[:split], all_replica_ids[split:]




def _offload_device_arrays(
    prioritized: Sequence[_ArrayToSerialize],
    deprioritized: Sequence[_ArrayToSerialize],
    prioritized_replica_ids: Sequence[int | None],
    deprioritized_replica_ids: Sequence[int | None],
    *,
    use_array_mesh: bool = False,
) -> tuple[
    list[_ArrayToSerialize],
    list[_ArrayToSerialize],
    list[int | None],
    list[int | None],
]:
  """Copies device-resident arrays on device so they can transfer async.

  Arrays that already reside in host memory keep their scheduling.

  Args:
    prioritized: Synchronous arrays to serialize.
    deprioritized: Asynchronous arrays to serialize.
    prioritized_replica_ids: Per-array replica IDs for `prioritized`.
    deprioritized_replica_ids: Per-array replica IDs for `deprioritized`.
    use_array_mesh: Whether to copy `NamedSharding` arrays under their own
      mesh context.

  Returns:
    Updated `(prioritized, deprioritized, prioritized_replica_ids,
    deprioritized_replica_ids)`.
  """
  copied_prio, copied_prio_ids, prio_host, prio_host_ids = _copy_device_arrays(
      prioritized, prioritized_replica_ids, use_array_mesh=use_array_mesh
  )
  copied_deprio, copied_deprio_ids, deprio_host, deprio_host_ids = (
      _copy_device_arrays(
          deprioritized,
          deprioritized_replica_ids,
          use_array_mesh=use_array_mesh,
      )
  )
  return (
      prio_host,
      copied_prio + copied_deprio + deprio_host,
      prio_host_ids,
      copied_prio_ids + copied_deprio_ids + deprio_host_ids,
  )


@dataclasses.dataclass(frozen=True)
class _PreparedArrayWrite:
  """Prepared array slice and TensorStore write spec."""

  value: replica_slices.ReplicaSlices
  info: types.ParamInfo
  tspec: ts_utils.JsonSpec


def _partition_ocdbt_transaction_batches(
    writes: Sequence[_PreparedArrayWrite],
    max_transaction_bytes: int,
) -> Sequence[tuple[bool, Sequence[_PreparedArrayWrite]]]:
  """Groups array writes into byte-bounded OCDBT batches.

  Uses strict `< max_transaction_bytes` to match `LimitInFlightBytes`, which
  admits at most `max_bytes - 1` bytes concurrently. A single array with
  `nbytes >= max_transaction_bytes` is placed in its own non-transactional
  batch (`use_transaction=False`) so per-fragment `LimitInFlightBytes`
  backpressure still bounds host writeback memory.

  Args:
    writes: Prepared array writes to partition in order.
    max_transaction_bytes: Exclusive upper bound on total `value.nbytes` per
      transactional batch.

  Returns:
    Consecutive `(use_transaction, batch)` pairs of non-empty
    `_PreparedArrayWrite` sequences.
  """
  batches: list[tuple[bool, list[_PreparedArrayWrite]]] = []
  current_batch: list[_PreparedArrayWrite] = []
  current_bytes = 0
  for write in writes:
    item_bytes = write.value.nbytes
    if item_bytes >= max_transaction_bytes:
      if current_batch:
        batches.append((True, current_batch))
        current_batch = []
        current_bytes = 0
      batches.append((False, [write]))
      continue
    if (
        current_batch
        and current_bytes > 0
        and item_bytes > 0
        and current_bytes + item_bytes >= max_transaction_bytes
    ):
      batches.append((True, current_batch))
      current_batch = []
      current_bytes = 0
    current_batch.append(write)
    current_bytes += item_bytes
  if current_batch:
    batches.append((True, current_batch))
  return batches


def _resolve_ocdbt_transaction_batches(
    writes: Sequence[_PreparedArrayWrite],
) -> Sequence[tuple[bool, Sequence[_PreparedArrayWrite]]]:
  """Determines OCDBT transaction usage and partitions writes into batches."""
  if not writes:
    return []
  if not all(w.info.is_ocdbt_checkpoint for w in writes):
    return [(False, writes)]
  max_bytes_limits: list[int] = []
  for write in writes:
    byte_limiter = write.info.byte_limiter
    if byte_limiter is None or isinstance(
        byte_limiter, limits.UnlimitedInFlightBytes
    ):
      continue
    if isinstance(byte_limiter, limits.LimitInFlightBytes):
      max_bytes_limits.append(byte_limiter.max_bytes)
    else:
      # Custom ByteLimiter without a known max_bytes: stay non-transactional so
      # we do not bypass its rate limiting.
      return [(False, writes)]
  if not max_bytes_limits:
    return [(True, writes)]
  return _partition_ocdbt_transaction_batches(writes, min(max_bytes_limits))


async def _prepare_array_writes(
    values: Sequence[replica_slices.ReplicaSlices],
    infos: Sequence[types.ParamInfo],
    args: Sequence[types.SaveArgs],
    *,
    metadata_key: str | None,
    enable_replica_parallel_separate_folder: bool,
    use_replica_parallel: bool,
    ext_metadata: Mapping[str, Any],
) -> tuple[Sequence[_PreparedArrayWrite], Sequence[ts_utils.ArrayMetadata]]:
  """Awaits path creation and builds write specs and metadata for each array."""
  prepared_writes: list[_PreparedArrayWrite] = []
  array_metadatas: list[ts_utils.ArrayMetadata] = []
  for value, info, arg in zip(values, infos, args, strict=True):
    replica_separate_folder = False
    if use_replica_parallel and enable_replica_parallel_separate_folder:
      if info.is_ocdbt_checkpoint:
        replica_separate_folder = _is_replicated_sharding(value.sharding)
      else:
        logging.log_first_n(
            logging.WARNING,
            'Replica_separate_folder is disabled as OCDBT is not enabled.',
            1,
        )
    await info.await_path_creation()
    array_write_spec = ts_utils.build_array_write_spec(
        info=info,
        arg=arg,
        global_shape=value.global_shape,
        local_shape=value.local_shape,
        dtype=value.dtype,
        use_ocdbt=info.is_ocdbt_checkpoint,  # pyrefly: ignore[bad-argument-type]
        process_index=ocdbt_utils.get_process_index_for_subdir(
            info.is_ocdbt_checkpoint  # pyrefly: ignore[bad-argument-type]
        ),
        replica_separate_folder=replica_separate_folder,
        metadata_key=metadata_key,
        ext_metadata=ext_metadata.get(info.name),
    )
    tspec = array_write_spec.json
    if logging.vlog_is_on(1):
      logging.vlog(1, 'info: %s', info)
      logging.vlog(1, 'arg: %s', arg)
      logging.vlog(
          1,
          'value.global_shape: %s, value.sharding: %s',
          value.global_shape,
          value.sharding,
      )
      logging.vlog(1, 'tspec: %s', tspec)
    prepared_writes.append(
        _PreparedArrayWrite(value=value, info=info, tspec=tspec)
    )
    array_metadatas.append(array_write_spec.metadata)
  return prepared_writes, array_metadatas


async def _serialize_write_batch(
    batch: Sequence[_PreparedArrayWrite],
    *,
    primary_host: int | None,
    use_transaction: bool,
) -> None:
  """Serializes one batch of prepared writes, committing if transactional."""
  ocdbt_transaction = ts.Transaction(atomic=True) if use_transaction else None
  write_tasks = [
      asyncio.ensure_future(
          serialization.async_serialize_from_host(
              write.value,
              write.tspec,
              primary_host=primary_host,
              context=write.info.ts_context,
              transaction=ocdbt_transaction,
              byte_limiter=write.info.byte_limiter,
          )
      )
      for write in batch
  ]
  try:
    await asyncio_utils.cancellable(
        asyncio.gather(*write_tasks),
        message='[process=%s] Array handler gather was cancelled.',
        process_index=multihost.process_index(),
    )
    if ocdbt_transaction is not None:
      commit_future = ocdbt_transaction.commit_async()
      await asyncio_utils.cancellable(
          commit_future,
          message='[process=%s] OCDBT transaction commit was cancelled.',
          process_index=multihost.process_index(),
      )
  except BaseException:
    for task in write_tasks:
      if not task.done():
        task.cancel()
    if ocdbt_transaction is not None:
      logging.info(
          '[process=%s] Aborting OCDBT transaction', multihost.process_index()
      )
      ocdbt_transaction.abort()
    await asyncio.gather(*write_tasks, return_exceptions=True)
    raise


async def _serialize_write_batches(
    batches: Sequence[tuple[bool, Sequence[_PreparedArrayWrite]]],
    *,
    primary_host: int | None,
) -> None:
  """Serializes prepared array write batches sequentially.

  Because TensorStore releases per-fragment `byte_limiter` reservations upon
  transaction staging before `commit_async()`, sequential execution enforces
  `LimitInFlightBytes.max_bytes` per `ArrayHandler` serialization call rather
  than across concurrent tasks sharing a limiter.

  Args:
    batches: Sequence of `(use_transaction, batch)` pairs to serialize in order.
    primary_host: Primary host index for serialization, or `None`.
  """
  if logging.vlog_is_on(1):
    txn_batches = sum(1 for use_txn, _ in batches if use_txn)
    if txn_batches:
      logging.vlog(
          1,
          '[process=%s] Serializing %d arrays in %d OCDBT batch(es)'
          ' (%d transactional).',
          multihost.process_index(),
          sum(len(batch) for _, batch in batches),
          len(batches),
          txn_batches,
      )
  for batch_idx, (use_transaction, batch) in enumerate(batches):
    if logging.vlog_is_on(1):
      batch_bytes = sum(w.value.nbytes for w in batch)
      logging.vlog(
          1,
          '[process=%s] Starting OCDBT batch %d/%d (transactional=%s):'
          ' %d array(s), %s.',
          multihost.process_index(),
          batch_idx + 1,
          len(batches),
          use_transaction,
          len(batch),
          humanize.naturalsize(batch_bytes, binary=True),
      )
    await _serialize_write_batch(
        batch,
        primary_host=primary_host,
        use_transaction=use_transaction,
    )


async def _async_serialize_replica_slices(
    values: Sequence[replica_slices.ReplicaSlices],
    infos: Sequence[types.ParamInfo],
    args: Sequence[types.SaveArgs],
    *,
    primary_host: int | None,
    metadata_key: str | None,
    array_metadata_store: array_metadata_store_lib.Store | None,
    enable_replica_parallel_separate_folder: bool,
    use_replica_parallel: bool,
    ext_metadata: Mapping[str, Any],
) -> Sequence[ts_utils.ArrayMetadata]:
  """This function contains the logic from ArrayHandler._background_serialize."""
  if not infos:
    return []
  prepared_writes, array_metadatas = await _prepare_array_writes(
      values,
      infos,
      args,
      metadata_key=metadata_key,
      enable_replica_parallel_separate_folder=(
          enable_replica_parallel_separate_folder
      ),
      use_replica_parallel=use_replica_parallel,
      ext_metadata=ext_metadata,
  )
  batches = _resolve_ocdbt_transaction_batches(prepared_writes)

  if array_metadata_store is None:
    await _serialize_write_batches(batches, primary_host=primary_host)
    return array_metadatas

  # Write array_metadatas concurrently with the data batches so non-primary
  # hosts do not block waiting for primary host data commits to create the
  # `array_metadatas/` directory.
  tasks = [
      asyncio.create_task(
          _serialize_write_batches(batches, primary_host=primary_host)
      ),
      asyncio.create_task(
          array_metadata_store.write(
              checkpoint_dir=infos[0].parent_dir,
              array_metadatas=array_metadatas,
              process_index=multihost.process_index(),
          )
      ),
  ]
  try:
    await asyncio.gather(*tasks)
  except BaseException:
    for task in tasks:
      if not task.done():
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    raise
  return array_metadatas


def _wrap_random_key_data(
    array_metadatas: Any,
    infos: Sequence[types.ParamInfo],
    deserialized_arrays: list[jax.Array],
) -> Sequence[jax.Array]:
  """Parse array_metadatas and wrap deserialized_arrays as random keys."""

  logging.vlog(1, 'array_metadatas = %s', array_metadatas)
  if isinstance(array_metadatas, Dict):
    # use the first available array_metadata
    target_metadatas = next(iter(array_metadatas.values()), ())
  elif isinstance(array_metadatas, (list, tuple)):
    target_metadatas = array_metadatas
  else:
    raise ValueError(
        'Expecting array_metadatas to be a "Dict" or sequence, but got'
        f' {type(array_metadatas)}.'
    )

  array_metadatas_cache = {
      array_metadata.param_name: array_metadata
      for array_metadata in target_metadatas
  }

  for i, (info, v) in enumerate(zip(infos, deserialized_arrays)):
    if meta := array_metadatas_cache.get(info.name):
      assert isinstance(
          meta, array_metadata_lib.SerializedArrayMetadata
      ), f'Expecting SerializedArrayMetadata but got {type(meta)}.'
      if meta.ext_metadata is None or not isinstance(meta.ext_metadata, dict):
        continue

      if impl := meta.ext_metadata.get(array_metadata_lib.RANDOM_KEY_IMPL):
        deserialized_arrays[i] = jax.random.wrap_key_data(v, impl=impl)
        logging.vlog(
            1,
            '%s: recreated as a random key: %s',
            info.name,
            deserialized_arrays[i],
        )

  return deserialized_arrays


def _wrap_key_data_with_dtype(arr: jax.Array, key_dtype: Any) -> jax.Array:
  """Wraps raw PRNG key data into a typed PRNG key array.

  Uses the public `dtype=` argument on JAX >= 0.10.1 and falls back to
  `KeyTy._impl` on older supported JAX versions (`jax >= 0.6.0`).

  Args:
    arr: Physical `uint32` array of PRNG key data bits.
    key_dtype: Target typed `jax.dtypes.prng_key` dtype.

  Returns:
    Typed PRNG key array with `dtype == key_dtype`.
  """
  if jax.__version_info__ >= (0, 10, 1):
    return jax.random.wrap_key_data(arr, dtype=key_dtype)
  # pylint: disable-next=protected-access
  return jax.random.wrap_key_data(arr, impl=key_dtype._impl)


def _wrap_prng_keys_from_restore_args(
    arrays: Sequence[jax.Array],
    args: Sequence[types.RestoreArgs],
) -> Sequence[jax.Array]:
  """Wraps unwrapped PRNG key data arrays using dtypes from `args`.

  When `array_metadata_store` is `None` or the checkpoint has no
  `array_metadatas/` entries for a PRNG key, deserialization returns raw
  physical `uint32` key data. If `args` specifies a typed `jax.dtypes.prng_key`
  dtype, this wraps the raw bits back into a typed PRNG key array while leaving
  already-wrapped keys (e.g. from `array_metadata_store`) untouched so stored
  `random_key_impl` metadata takes precedence.

  Example:
    arrays: [uint32[4],       key<rbg>[],      float32[8]]
    args:   [dtype=key<rbg>,  dtype=key<fry>,  dtype=float32]
    output: [key<rbg>[],      key<rbg>[],      float32[8]]

  Args:
    arrays: Deserialized arrays aligned with `args`.
    args: Restore args whose `dtype` may specify a typed `prng_key` dtype.

  Returns:
    Sequence of arrays with any unwrapped PRNG key data re-wrapped.
  """
  if not any(_has_prng_key_dtype(arg) for arg in args):
    return arrays
  ret = list(arrays)
  for i, (arr, arg) in enumerate(zip(ret, args, strict=True)):
    if _has_prng_key_dtype(arg) and not jax.dtypes.issubdtype(
        arr.dtype, jax.dtypes.prng_key
    ):
      ret[i] = _wrap_key_data_with_dtype(arr, arg.dtype)
  return ret


def _validate_ocdbt_settings(infos: Sequence[types.ParamInfo]) -> bool:
  """Checks that all parameters have matching OCDBT flags set."""
  assert infos
  use_ocdbt = infos[0].is_ocdbt_checkpoint
  for info in infos:
    if info.is_ocdbt_checkpoint != use_ocdbt:
      raise ValueError(
          f"OCDBT settings for parameter {info.name} don't match those for the"
          f' rest of parameters: got ({info.is_ocdbt_checkpoint=}, expected'
          f' {use_ocdbt=}.'
      )
  if use_ocdbt is None:
    raise ValueError('Setting of `use_ocdbt` may not be None.')
  return use_ocdbt


async def _validate_non_ocdbt_files(
    infos: Sequence[types.ParamInfo], metadata_key: str
):
  await asyncio.gather(*[
      ts_utils.assert_parameter_files_exist(  # pylint: disable=protected-access
          info.parent_dir / info.name, metadata_key, info.use_zarr3  # pyrefly: ignore[bad-argument-type]
      )
      for info in infos
  ])


async def _deserialize_shardings(
    infos: Sequence[types.ParamInfo],
    args: Sequence[types.RestoreArgs],
    sharding_file_exists: bool,
) -> Sequence[Any]:
  """Deserializes shardings from file or infers from args."""
  shardings = []
  for info, arg in zip(infos, args):
    sharding = None
    if (
        isinstance(arg, ArrayRestoreArgs)
        and arg.mesh is not None
        and arg.mesh_axes is not None
    ):
      sharding = jax.sharding.NamedSharding(arg.mesh, arg.mesh_axes)
    elif isinstance(arg, ArrayRestoreArgs) and arg.sharding is not None:
      if isinstance(arg.sharding, sharding_metadata.ShardingMetadata):
        sharding = arg.sharding.to_jax_sharding()
      else:
        sharding = arg.sharding
    elif sharding_file_exists:
      warnings.warn(
          'Sharding info not provided when restoring. Populating sharding'
          ' info from sharding file. Please note restoration time will be'
          ' slightly increased due to reading from file. Note also that this'
          ' option is unsafe when restoring on a different topology than the'
          ' checkpoint was saved with.'
      )
      assert info.parent_dir is not None
      if info.name is not None:
        tspec_sharding = ts_utils.get_sharding_tensorstore_spec(
            info.parent_dir.as_posix(), info.name
        )
        t = await ts.open(
            tspec_sharding,
            # OCDBT is not used for sharding metadata.
            context=info.ts_context,
            open=True,
            read=True,
        )
        serialized_string = await t.read()
        if serialized_string:
          sharding = sharding_metadata.get_sharding_or_none(serialized_string)
      else:
        raise ValueError('Unable to deserialize sharding.')
    else:
      raise ValueError(
          'Sharding of jax.Array cannot be None. Provide `mesh`'
          ' and `mesh_axes` OR `sharding`'
      )
    shardings.append(sharding)
  return shardings


async def _deserialize_arrays(
    infos: Sequence[types.ParamInfo],
    args: Sequence[types.RestoreArgs],
    shardings: Sequence[jax.sharding.Sharding],
    metadata_key: str | None,
    array_metadata_store: array_metadata_store_lib.Store | None,
    *,
    array_metadatas: (
        Sequence[array_metadata_lib.SerializedArrayMetadata] | None
    ) = None,
) -> Sequence[jax.Array]:
  """Deserializes arrays and applies array_metadata if available."""
  initial_raw_bytes = ts_utils.get_tensorstore_raw_bytes(
      types.IoDirection.READ
  )
  total_start_time = time.time()

  async def _async_deserialize(
      infos: Sequence[types.ParamInfo],
      args: Sequence[types.RestoreArgs],
      shardings: Sequence[jax.sharding.Sharding],
      *,
      metadata_key: str | None,
  ) -> tuple[list[jax.Array], int]:
    """This function contains the core TensorStore read logic from ArrayHandler.deserialize."""
    use_ocdbt = _validate_ocdbt_settings(infos)
    if not use_ocdbt:
      await _validate_non_ocdbt_files(infos, metadata_key)  # pyrefly: ignore[bad-argument-type]
    deserialize_ops = []
    for info, arg, sharding in zip(infos, args, shardings):
      array_read_spec = ts_utils.build_array_read_spec(
          info,
          use_ocdbt=use_ocdbt,
          metadata_key=metadata_key,
          raise_array_data_missing_error=info.raise_array_data_missing_error,
          target_dtype=arg.dtype,
      )
      tspec = array_read_spec.json

      arg_global_shape, dtype, sharding_for_read = _physical_read_spec(
          arg, sharding
      )
      if _has_prng_key_dtype(arg):
        # Read the stored key data as-is rather than casting to it.
        dtype = None

      if logging.vlog_is_on(1):
        logging.vlog(1, 'tspec = %s', tspec)
        logging.vlog(1, 'info = %s', info)
        logging.vlog(1, 'arg = %s', arg)
        logging.vlog(1, 'dtype = %s', dtype)
        logging.vlog(1, 'sharding = %s', sharding_for_read)
      deserialize_ops.append(
          serialization.async_deserialize(
              sharding_for_read,
              tspec,
              global_shape=arg_global_shape,
              dtype=dtype,
              byte_limiter=info.byte_limiter,
              context=info.ts_context,
              strict=arg.strict if hasattr(arg, 'strict') else True,
          )
      )
    results = await asyncio.gather(*deserialize_ops)
    deserialized_arrays = []
    total_io_bytes = 0
    for arr, io_bytes in results:
      deserialized_arrays.append(arr)
      total_io_bytes += io_bytes
    return deserialized_arrays, total_io_bytes

  resolved_metadatas: (
      dict[int, list[array_metadata_lib.SerializedArrayMetadata]]
      | Sequence[array_metadata_lib.SerializedArrayMetadata]
      | None
  ) = array_metadatas
  if resolved_metadatas is None and array_metadata_store is not None:
    (ret, logical_bytes), resolved_metadatas = await asyncio.gather(
        _async_deserialize(
            infos,
            args,
            shardings,
            metadata_key=metadata_key,
        ),
        array_metadata_store.read(
            checkpoint_dir=infos[0].parent_dir,
        ),
    )
  else:
    ret, logical_bytes = await _async_deserialize(
        infos,
        args,
        shardings,
        metadata_key=metadata_key,
    )

  flat_metadatas = None
  if resolved_metadatas:
    ret = _wrap_random_key_data(resolved_metadatas, infos, ret)
    if isinstance(resolved_metadatas, dict):
      all_metadatas = list(
          itertools.chain.from_iterable(resolved_metadatas.values())
      )
    elif isinstance(resolved_metadatas, (list, tuple)):
      all_metadatas = list(resolved_metadatas)
    else:
      all_metadatas = []
    param_names = {info.name for info in infos if info.name}
    flat_metadatas = [
        metadata
        for metadata in all_metadatas
        if metadata.param_name in param_names
    ]

  if infos:
    _log_io_metrics(
        direction=types.IoDirection.READ,
        logical_bytes=logical_bytes,
        start_time=total_start_time,
        parent_dir=infos[0].parent_dir,
        initial_raw_bytes=initial_raw_bytes,
        metadatas=flat_metadatas,
    )
  return ret


def _sync_deserialize_arrays(
    infos: Sequence[types.ParamInfo],
    args: Sequence[types.RestoreArgs],
    shardings: Sequence[jax.sharding.Sharding],
    metadata_key: str | None,
    array_metadata_store: array_metadata_store_lib.Store | None,
    array_metadatas: (
        Sequence[array_metadata_lib.SerializedArrayMetadata] | None
    ) = None,
) -> Sequence[jax.Array]:
  """Deserializes arrays and applies array_metadata if available."""


  ret = asyncio_utils.run_sync(
      _deserialize_arrays(
          infos,
          args,
          shardings,
          metadata_key,
          array_metadata_store,
          array_metadatas=array_metadatas,
      )
  )
  # Wrap on the worker so outputs match logical PRNG key `result_specs` when
  # `global_shape` is explicit (kept out of `_deserialize_arrays` because
  # `SingleReplicaArrayHandler` broadcasts physical key data before wrapping).
  return _wrap_prng_keys_from_restore_args(ret, args)


async def _read_dispatcher_array_metadatas(
    array_metadata_store: array_metadata_store_lib.Store,
    checkpoint_dir: epath.Path,
    primary_host: int | None,
) -> Sequence[array_metadata_lib.SerializedArrayMetadata] | None:
  """Reads one process's `SerializedArrayMetadata` for a dispatcher restore."""
  read_metadatas = await array_metadata_store.read(
      checkpoint_dir=checkpoint_dir,
      process_index=primary_host,
  )
  if read_metadatas is None and primary_host is not None:
    # Single-controller saves excluding `primary_host` (e.g. replica resize or
    # sub-mesh saves) write `ArrayMetadata` under an elected worker index.
    read_metadatas = await array_metadata_store.read(
        checkpoint_dir=checkpoint_dir,
    )
  if isinstance(read_metadatas, dict):
    return read_metadatas[min(read_metadatas)] if read_metadatas else None
  return read_metadatas


async def _get_abstract_arrays(
    args: Sequence[types.RestoreArgs],
    shardings: Sequence[jax.sharding.Sharding],
    array_metadata_store: array_metadata_store_lib.Store | None = None,
    infos: Sequence[types.ParamInfo] | None = None,
    *,
    array_metadatas: (
        Sequence[array_metadata_lib.SerializedArrayMetadata] | None
    ) = None,
) -> Sequence[jax.ShapeDtypeStruct]:
  """Returns result specs for dispatchers.

  Computes ShapeDtypeStruct specs that describe the expected output of the
  dispatched worker function. For PRNG key parameters (detected via
  array_metadata_store), the specs use PRNG key dtypes and logical shapes.
  The colocated_python framework handles the PRNG key <-> physical
  conversion at the IFRT boundary.

  Args:
    args: ArrayRestoreArgs for each parameter.
    shardings: Shardings for each parameter.
    array_metadata_store: Store to read PRNG key impl metadata from.
    infos: ParamInfo for each parameter.
    array_metadatas: Optional prefetched `SerializedArrayMetadata` entries; when
      provided, `array_metadata_store` is not queried.

  Returns:
    Sequence of ShapeDtypeStruct result specs for the dispatcher.
  """
  metadatas_cache: dict[str, Any] = {}
  target_metadatas = array_metadatas
  if (
      target_metadatas is None
      and array_metadata_store is not None
      and infos
      and infos[0].parent_dir is not None
  ):
    target_metadatas = await _read_dispatcher_array_metadatas(
        array_metadata_store,
        infos[0].parent_dir,
        array_metadata_store.primary_host,
    )
  if target_metadatas:
    metadatas_cache = {meta.param_name: meta for meta in target_metadatas}

  abstract_arrays: list[jax.ShapeDtypeStruct] = []
  for i, (arg, sharding) in enumerate(zip(args, shardings)):
    assert isinstance(arg, ArrayRestoreArgs)
    assert arg.global_shape is not None
    assert arg.dtype is not None
    if sharding is None:
      raise ValueError('Sharding of jax.Array cannot be None.')

    shape = arg.global_shape
    dtype = arg.dtype

    if infos and (meta := metadatas_cache.get(infos[i].name)) is not None:
      if meta.ext_metadata and isinstance(meta.ext_metadata, dict):
        if (
            impl := meta.ext_metadata.get(array_metadata_lib.RANDOM_KEY_IMPL)
        ) is not None:
          prng_key_dtype = jax.random.key(0, impl=impl).dtype

          if jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key):
            # arg.dtype is already a PRNG key dtype, so arg.global_shape
            # is already the logical shape. Use it as-is.
            dtype = prng_key_dtype
          else:
            # arg.dtype is physical (e.g. uint32), so arg.global_shape
            # is the physical shape. Convert to logical shape.
            dtype = prng_key_dtype
            key_trailing_shape = jax.eval_shape(
                jax.random.key_data,
                jax.ShapeDtypeStruct(shape=(), dtype=prng_key_dtype),
            ).shape
            key_trailing_ndim = len(key_trailing_shape)
            shape = shape[:-key_trailing_ndim] if key_trailing_ndim else shape

          # Fix rank mismatch between logical shape and physical sharding.
          if isinstance(sharding, jax.sharding.NamedSharding):
            original_spec = sharding.spec
            # Drop trailing dims to match the rank of the logical shape.
            logical_spec = jax.sharding.PartitionSpec(
                *original_spec[: len(shape)]
            )
            sharding = jax.sharding.NamedSharding(sharding.mesh, logical_spec)

          logging.vlog(
              1,
              '_get_abstract_arrays: PRNG key parameter %s: impl=%s,'
              ' logical shape=%s, dtype=%s, sharding=%s',
              infos[i].name,
              impl,
              shape,
              dtype,
              sharding,
          )

    abstract_arrays.append(
        jax.ShapeDtypeStruct(shape=shape, dtype=dtype, sharding=sharding)
    )
  return abstract_arrays


def _get_default_use_replica_parallel():
  platform = os.environ.get('JAX_PLATFORMS', '').lower()
  if 'gpu' in platform or 'cuda' in platform:
    return False
  return True




class ArrayHandler(types.TypeHandler):
  """An implementation of TypeHandler for jax.Array."""

  def __init__(
      self,
      metadata_key: str | None = None,
      primary_host: int | None = 0,
      replica_id: int | None = 0,
      use_replica_parallel: bool | None = None,
      min_slice_bytes_for_replica_parallel: int | None = (
          replica_slices.DEFAULT_MIN_SLICE_BYTES_FOR_REPLICA_PARALLEL
      ),
      max_replicas_for_replica_parallel: int | None = None,
      enable_write_sharding_file: bool = True,
      array_metadata_store: array_metadata_store_lib.Store | None = None,
      enable_replica_parallel_separate_folder: bool = False,
      dispatcher: dispatchers.Dispatcher | None = None,
      callback: types.SerializationStatusCallback | None = None,
      balance_arrays_across_replicas: bool | None = None,
      *,
      dispatcher_restore_concurrent_bytes: int | None = None,
  ):
    """Constructor.

    Args:
      metadata_key: name to give to Tensorstore metadata files.
      primary_host: the host id of the primary host.  Default to 0.  If it's set
        to None, then all hosts will be considered as primary.  It's useful in
        the case that all hosts are only working with local storage.
      replica_id: The replica that saves each array by default. Defaults to 0.
        Orbax may override this per array: with `use_replica_parallel`, an
        array may instead be split across multiple replicas that save it
        concurrently; with `balance_arrays_across_replicas`, an array that is
        not saved replica-parallel may instead be saved whole by a replica
        other than `replica_id`, chosen to balance the bytes saved per replica.
        If None, each process uses the replica id of its first addressable
        shard, which is useful when all hosts only work with local storage;
        this is incompatible with both `use_replica_parallel` and
        `balance_arrays_across_replicas`.
      use_replica_parallel: Whether to parallelize saving across replicas.
      min_slice_bytes_for_replica_parallel: Minimum number of bytes per replica
        slice. Only uses replica-parallel when the amount of data written per
        replica is greater than or equal to this number. Defaults to 1 MiB to
        avoid per-leaf slicing overhead and tiny OCDBT chunks on small tensors;
        set to None to allow unconditional slicing.
      max_replicas_for_replica_parallel: Maximum number of replicas over which
        saving will be parallelized if `use_replica_parallel` is True, or
        across which whole-array saves will be balanced if
        `balance_arrays_across_replicas` is True.
      enable_write_sharding_file: whether to write sharding file, defaults to
        True.
      array_metadata_store: Store to manage per host ArrayMetadata. To disable
        ArrayMetadata persistence, set it to None.
      enable_replica_parallel_separate_folder: If True, save replica and sharded
        arrays in separate folders when use_replica_parallel is active.
      dispatcher: The dispatcher to use for executing operations on the workers.
      callback: The callback to use for executing operations in handlers.
      balance_arrays_across_replicas: If True, each array that is not saved
        replica-parallel is saved whole by one replica, chosen to balance the
        bytes saved per replica (e.g. per slice), instead of by `replica_id`,
        which must not be None. If None (default), enabled automatically when
        `use_replica_parallel` is active, `replica_id` is not None, and
        `dispatcher` is None.
      dispatcher_restore_concurrent_bytes: Max bytes of `jax.Array`s that a
        worker may materialize at once when restoring through `dispatcher` (e.g.
        Pathways colocated Python). Restores are split into consecutive
        `dispatcher.dispatch` batches under this per-worker budget (an array
        that alone reaches or exceeds the budget is restored in its own batch).
        Ignored when `dispatcher` is None or by `SingleReplicaArrayHandler`. If
        None, all arrays are restored in a single dispatch.
    """
    if dispatcher_restore_concurrent_bytes is not None and not (
        isinstance(dispatcher_restore_concurrent_bytes, int)
        and not isinstance(dispatcher_restore_concurrent_bytes, bool)
        and dispatcher_restore_concurrent_bytes > 0
    ):
      raise ValueError(
          'dispatcher_restore_concurrent_bytes must be a positive int or None,'
          f' got {dispatcher_restore_concurrent_bytes!r}.'
      )
    self._metadata_key = metadata_key
    self._primary_host = primary_host
    self._replica_id = replica_id
    self._enable_write_sharding_file = enable_write_sharding_file
    self._use_replica_parallel = (
        _get_default_use_replica_parallel()
        if use_replica_parallel is None
        else use_replica_parallel
    )
    self._min_slice_bytes_for_replica_parallel = (
        min_slice_bytes_for_replica_parallel
    )
    self._max_replicas_for_replica_parallel = max_replicas_for_replica_parallel
    if balance_arrays_across_replicas is None:
      self._balance_arrays_across_replicas = (
          self._use_replica_parallel
          and self._replica_id is not None
          and dispatcher is None
      )
    else:
      self._balance_arrays_across_replicas = balance_arrays_across_replicas
    if self._balance_arrays_across_replicas and self._replica_id is None:
      raise ValueError(
          '`balance_arrays_across_replicas` is incompatible with local'
          ' checkpointing'
      )
    self._array_metadata_store = array_metadata_store
    self._enable_replica_parallel_separate_folder = (
        enable_replica_parallel_separate_folder
    )
    self._ext_metadata = dict()
    self._dispatcher = dispatcher
    self._dispatcher_restore_concurrent_bytes = (
        dispatcher_restore_concurrent_bytes
    )
    self._callback = (
        callback
        if callback is not None
        else types.DefaultSerializationStatusCallback()
    )

    logging.vlog(
        1,
        'Created `%s` with primary_host=%s, replica_id=%s,'
        ' use_replica_parallel=%s, balance_arrays_across_replicas=%s,'
        ' array_metadata_store=%s, dispatcher=%s',
        self.__class__.__qualname__,
        self._primary_host,
        self._replica_id,
        self._use_replica_parallel,
        self._balance_arrays_across_replicas,
        self._array_metadata_store,
        self._dispatcher,
    )

    jax.monitoring.record_event(
        '/jax/orbax/array_handler/init',
        type=self.__class__.__qualname__,
        dispatcher=self._dispatcher.__class__.__qualname__
        if self._dispatcher
        else 'none',
        use_replica_parallel=self._use_replica_parallel,
        enable_replica_parallel_separate_folder=self._enable_replica_parallel_separate_folder,
    )

    if self._primary_host is None and jax.__version_info__ <= (0, 4, 25):  # pylint:disable=unreachable
      raise ValueError(
          'Setting `primary_host` to None requires JAX version > 0.4.25.'
      )

  def has_dispatcher(self) -> bool:
    return self._dispatcher is not None

  @property
  def dispatcher(self) -> dispatchers.Dispatcher | None:
    """The dispatcher that runs (de)serialization on workers, if any."""
    return self._dispatcher

  def typestr(self) -> str:
    return JAX_ARRAY_TYPE_STR

  async def metadata(
      self, infos: Sequence[types.ParamInfo]
  ) -> Sequence[value_metadata.ArrayMetadata]:
    open_ops = []
    sharding_open_ops = []
    shardings = []
    await asyncio.gather(*[info.await_path_creation() for info in infos])
    if infos[0].parent_dir is None:
      raise ValueError('parent_dir cannot be None')
    sharding_file_path = infos[0].parent_dir / _SHARDING_FILE_NAME
    sharding_file_exists = await async_path.exists(sharding_file_path)
    for info in infos:
      # Use OCDBT flag from the existing checkpoint.
      use_ocdbt = info.is_ocdbt_checkpoint
      array_read_spec = ts_utils.build_array_read_spec(
          info,
          use_ocdbt=use_ocdbt,  # pyrefly: ignore[bad-argument-type]
          metadata_key=self._metadata_key,
          raise_array_data_missing_error=info.raise_array_data_missing_error,
      )
      tspec = array_read_spec.json
      open_ops.append(
          ts.open(ts.Spec(tspec), open=True, context=info.ts_context)
      )

      assert info.parent_dir is not None
      sharding_op = None
      if info.name is not None:
        tspec_sharding = ts_utils.get_sharding_tensorstore_spec(
            info.parent_dir.as_posix(), info.name
        )
        if sharding_file_exists:
          sharding_op = ts.open(
              tspec_sharding,
              open=True,
              read=True,
              # OCDBT is not used for sharding metadata.
              context=info.ts_context,
          )
      sharding_open_ops.append(sharding_op)

    tensorstores = await asyncio.gather(*open_ops)

    if sharding_file_exists:
      sharding_tensorstores = await asyncio.gather(*sharding_open_ops)
      for sharding_tensorstore in sharding_tensorstores:
        if sharding_tensorstore:
          sharding_string = await sharding_tensorstore.read()
          if not sharding_string.item():
            shardings.append(None)
            continue
          deserialized = sharding_metadata.from_serialized_string(
              sharding_string.item()
          )
          shardings.append(deserialized)
        else:
          shardings.append(None)
    else:
      shardings = [None] * len(tensorstores)
    return [
        ts_utils.array_metadata_from_tensorstore(t, info, sharding)
        for (t, info, sharding) in zip(tensorstores, infos, shardings)
    ]

  async def serialize(
      self,
      values: Sequence[jax.Array],
      infos: Sequence[types.ParamInfo],
      args: Sequence[types.SaveArgs] | None = None,
  ) -> Sequence[future.Future]:
    """See superclass documentation."""
    args = args or [types.SaveArgs()] * len(values)
    types.check_input_arguments(values, infos, args)
    # TODO(b/461467565): Raise error when saving zero sized arrays on pathways
    # as well.
    check_array_values(values, infos, raise_error=not self.has_dispatcher())

    self._ext_metadata = dict()
    arrays = []
    for v, info in zip(values, infos):
      if (
          isinstance(v, jax.Array)
          and jax.process_count() > 1
          and v.is_fully_addressable
      ):
        debug_param_info = (
            f'ParamInfo=[name={info.name},value_typestr={info.value_typestr}]'
        )
        debug_array = (
            f'jax.Array=[value={v},shape={v.shape},dtype={v.dtype},'
            f'sharding={v.sharding},device={v.device}]'
        )
        raise ValueError(
            f'Cannot serialize host local jax.Array ({debug_param_info},'
            f' {debug_array}) in multi-host setting. Arrays like this are'
            ' typically obtained using pmap. Consider using'
            ' fully_replicated_host_local_array_to_global_array in'
            ' orbax/checkpoint/utils.py to convert your arrays into'
            f' serializable objects. Array.sharding: {v.sharding}'
        )

      logging.vlog(
          1,
          'serialize: param %s, dtype=%s, shape=%s, sharding=%s',
          info.name,
          v.dtype,
          v.shape,
          getattr(v, 'sharding', None),
      )
      if jax.dtypes.issubdtype(v.dtype, jax.dtypes.prng_key):
        # a JAX random key
        logging.vlog(
            1,
            'serialize: PRNG key param %s, logical shape=%s, sharding=%s',
            info.name,
            v.shape,
            v.sharding,
        )
        key_data = jax.random.key_data(v)
        logging.vlog(
            1,
            'serialize: PRNG key param %s, physical shape=%s, sharding=%s',
            info.name,
            key_data.shape,
            key_data.sharding,
        )
        arrays.append(key_data)
        self._ext_metadata[info.name] = {
            array_metadata_lib.RANDOM_KEY_IMPL: str(jax.random.key_impl(v))
        }
      else:
        # regular array
        arrays.append(v)

    assert all([info.enable_pinned_host_transfer for info in infos]) or all(
        [not info.enable_pinned_host_transfer for info in infos]
    )
    if isinstance(self._dispatcher, dispatchers.ColocatedPythonDispatcher):
      # Validate all arrays upfront (symmetric with `deserialize`) before any
      # sharding file write or D2H copy so saves cannot silently produce
      # mixed-device-list checkpoints that fail to restore.
      colocated_transport.validate_single_device_list(
          arrays, [info.name for info in infos]
      )

    future_list = []
    if self._enable_write_sharding_file:
      future_list.append(
          future.CommitFutureAwaitingContractedSignals(
              asyncio_utils.cancellable(
                  _async_serialize_shardings(
                      shardings=[arr.sharding for arr in arrays],
                      infos=infos,
                      primary_host=self._primary_host,
                  ),
                  message=(
                      '[process=%s] Sharding metadata commit was safely'
                      ' cancelled.'
                  ),
                  process_index=multihost.process_index(),
                  reraise=False,
              ),
              name='serialize_shardings',
          )
      )
    future_list.append(
        _serialize_arrays(
            arrays=arrays,
            infos=infos,
            args=args,
            dispatcher=self._dispatcher,
            primary_host=self._primary_host,
            replica_id=self._replica_id,
            use_replica_parallel=self._use_replica_parallel,
            min_slice_bytes_for_replica_parallel=self._min_slice_bytes_for_replica_parallel,
            max_replicas_for_replica_parallel=self._max_replicas_for_replica_parallel,
            enable_replica_parallel_separate_folder=self._enable_replica_parallel_separate_folder,
            metadata_key=self._metadata_key,
            ext_metadata=self._ext_metadata,
            array_metadata_store=self._array_metadata_store,
            callback=self._callback,
            balance_arrays_across_replicas=self._balance_arrays_across_replicas,
        )
    )

    return future_list

  async def _maybe_read_metadata_and_update_restore_args(
      self,
      infos: Sequence[types.ParamInfo],
      args: Sequence[types.RestoreArgs],
  ) -> Sequence[ArrayRestoreArgs]:
    """Reads metadata and updates restore args."""
    if any(
        not isinstance(arg, ArrayRestoreArgs)
        or arg.global_shape is None
        or arg.dtype is None
        for arg in args
    ):
      result: list[ArrayRestoreArgs] = []
      logging.warning(
          '`global_shape` and `dtype` are required for efficient restoration on'
          ' Pathways. Automatically restoring metadata from disk to obtain'
          ' these properties, which involves lightweight reading of metadata'
          ' files, but please provide these properties for optimal restoration.'
      )
      metadatas = await self.metadata(infos)
      for arg, meta in zip(args, metadatas):
        if not isinstance(arg, ArrayRestoreArgs):
          arg = ArrayRestoreArgs()
        if meta is not None:
          physical_shape = getattr(meta, 'write_shape', None) or getattr(
              meta, 'shape', None
          )
          dtype = getattr(meta, 'dtype', None)

          if arg.global_shape is None:
            arg = dataclasses.replace(
                arg, global_shape=physical_shape, shape=physical_shape
            )
            # Keep dtype physical to match physical_shape from metadata;
            # array_metadata_store re-wraps keys (matching non-Pathways).
            if _has_prng_key_dtype(arg):
              arg = dataclasses.replace(arg, dtype=dtype)
          if arg.dtype is None:
            arg = dataclasses.replace(arg, dtype=dtype)
        result.append(arg)
      return result
    else:
      return [cast(ArrayRestoreArgs, arg) for arg in args]

  async def deserialize(
      self,
      infos: Sequence[types.ParamInfo],
      args: Sequence[types.RestoreArgs] | None = None,
  ) -> Sequence[jax.Array]:
    """See superclass documentation.

    Args:
      infos: ParamInfo.
      args: must be of type `ArrayRestoreArgs`.

    Returns:
      The deserialized parameter.

    Raises:
      ValueError if `args` is not provided.
      ValueError if `args.sharding` is not provided or `args.mesh` and
      `args.mesh_axes` are not provided.
    """
    if args is None:
      raise ValueError('Must provide ArrayRestoreArgs to restore as jax.Array.')
    types.check_input_arguments(infos, args)
    await asyncio.gather(*[info.await_path_creation() for info in infos])
    if infos[0].parent_dir is None:
      raise ValueError('parent_dir cannot be None')
    sharding_file_path = infos[0].parent_dir / _SHARDING_FILE_NAME
    sharding_file_exists = await async_path.exists(sharding_file_path)
    shardings = await _deserialize_shardings(infos, args, sharding_file_exists)

    original_args = args
    if self._dispatcher is None:
      ret = await _deserialize_arrays(
          infos,
          args,
          shardings,
          self._metadata_key,
          self._array_metadata_store,
      )
    else:
      args = await self._maybe_read_metadata_and_update_restore_args(
          infos, args
      )
      array_metadatas = None
      if self._array_metadata_store is not None:
        array_metadatas = await _read_dispatcher_array_metadatas(
            self._array_metadata_store,
            infos[0].parent_dir,
            self._primary_host,
        )
      result_specs = await _get_abstract_arrays(
          args, shardings, infos=infos, array_metadatas=array_metadatas
      )
      if isinstance(self._dispatcher, dispatchers.ColocatedPythonDispatcher):
        colocated_transport.validate_single_device_list(
            result_specs, [info.name for info in infos]
        )
      # Bound worker memory by restoring in batches, each reaching its final
      # sharding before the next one starts.
      batches: Iterable[list[int]] = [list(range(len(infos)))]
      if self._dispatcher_restore_concurrent_bytes is not None:
        batches = worker_memory_utils.next_memory_budgeted_batch_indices(
            result_specs,
            self._dispatcher_restore_concurrent_bytes,
            dispatcher=self._dispatcher,
        )
      elif isinstance(
          self._dispatcher, dispatchers.ColocatedPythonDispatcher
      ) and any(
          spec.sharding.memory_kind in _HOST_MEMORY_KINDS
          for spec in result_specs
      ):
        logging.warning(
            'Restoring host-offloaded jax.Arrays through colocated Python'
            ' without a worker memory budget. Workers stage every array being'
            ' restored in host memory before moving it to its final memory,'
            ' which can exhaust host memory. Pass'
            ' `dispatcher_restore_concurrent_bytes` to'
            ' `ocp.pathways.register_type_handlers` (or `ArrayHandler`) to'
            ' restore in memory-budgeted batches.'
        )
      metadatas_by_name = {
          meta.param_name: meta for meta in array_metadatas or ()
      }
      ret = []
      for batch in batches:
        batch_infos = [infos[i] for i in batch]
        func_kwargs: dict[str, Any] = {
            'infos': batch_infos,
            'args': [args[i] for i in batch],
            'shardings': [shardings[i] for i in batch],
            'metadata_key': self._metadata_key,
            'array_metadata_store': None,
        }
        batch_metadatas = [
            meta
            for info in batch_infos
            if (meta := metadatas_by_name.get(info.name)) is not None
        ]
        if batch_metadatas:
          func_kwargs['array_metadatas'] = batch_metadatas
        batch_ret = self._dispatcher.dispatch(
            _sync_deserialize_arrays,
            result_specs=[result_specs[i] for i in batch],
            func_kwargs=func_kwargs,
        )
        jax.block_until_ready(batch_ret)
        ret.extend(batch_ret)
    # Use `original_args` because `_maybe_read_metadata_and_update_restore_args`
    # rewrites PRNG key dtypes to physical `uint32` when `global_shape` is None.
    ret = _wrap_prng_keys_from_restore_args(ret, original_args)
    if logging.vlog_is_on(1):
      for a in ret:
        logging.vlog(
            1,
            'restored jax.Array.shape = %s, jax.array.dtype = %s,'
            ' jax.array.format = %s',
            getattr(a, 'shape', None),
            getattr(a, 'dtype', None),
            getattr(a, 'format', None),
        )
      ts_utils.print_ts_debug_data(self._metadata_key, infos)

    return ret


def _is_host_for_primary_replica(primary_replica_ids: set[int]) -> bool:
  return multihost.process_index() in primary_replica_ids


class InvalidShardingError(ValueError):
  """Error raised when sharding is not valid."""


def _validate_sharding_and_get_primary_replica_processes(
    replica_axis_index: int,
    primary_replica_id: int,
    sharding: jax.sharding.Sharding,
) -> Set[int]:
  """Validates sharding for restoration."""
  if not isinstance(sharding, jax.sharding.NamedSharding):
    raise InvalidShardingError(
        'The provided sharding is not a NamedSharding. Please use'
        ' NamedSharding instead.'
    )
  primary_replica_device_ids, primary_replica_pids = (
      multislice.get_primary_replica_ids_and_pids(
          replica_axis_idx=replica_axis_index,
          mesh=sharding.mesh,  # pyrefly: ignore[bad-argument-type]
          primary_replica_id=primary_replica_id,
      )
  )
  if len(primary_replica_device_ids) == sharding.mesh.devices.size:
    raise InvalidShardingError(
        'All devices are in the primary replica. There are no non-primary'
        ' replicas to broadcast to.'
    )
  replica_axis_name = sharding.mesh.axis_names[replica_axis_index]
  if any(
      replica_axis_name in axis
      if isinstance(axis, tuple)
      else axis == replica_axis_name
      for axis in sharding.spec
  ):
    raise InvalidShardingError(
        f'Replica axis {replica_axis_name!r} (index {replica_axis_index}) must'
        ' not be present in sharding.spec, as the array must be replicated'
        f' across replicas. Got sharding.spec={sharding.spec}.'
    )

  return primary_replica_pids


def _single_replica_abstract_arrays(
    args: Sequence[SingleReplicaArrayRestoreArgs],
    single_replica_shardings: Sequence[jax.sharding.Sharding],
) -> tuple[jax.ShapeDtypeStruct, ...] | None:
  """Returns the leaves the broadcast will receive, or None if not knowable.

  Args:
    args: restore args for each parameter.
    single_replica_shardings: sharding each parameter is read with on the
      primary replica.

  Returns:
    One `jax.ShapeDtypeStruct` per parameter in the form the read produces,
    or None when any parameter lacks a shape or dtype.
  """
  abstract_arrays = []
  for arg, sharding in zip(args, single_replica_shardings):
    shape, dtype, sharding = _physical_read_spec(arg, sharding)
    if shape is None or dtype is None:
      return None
    abstract_arrays.append(
        jax.ShapeDtypeStruct(shape, dtype, sharding=sharding)
    )
  return tuple(abstract_arrays)


async def _single_replica_deserialize_and_broadcast(
    infos: Sequence[types.ParamInfo],
    args: Sequence[SingleReplicaArrayRestoreArgs],
    shardings: Sequence[jax.sharding.Sharding],
    single_replica_shardings: Sequence[jax.sharding.Sharding],
    replica_axis_index: int,
    primary_replica_id: int,
    metadata_key: str | None,
    broadcast_memory_limit_bytes: int | None,
    broadcast_memory_scaling_factor: float | None,
    broadcast_dcn_arena_bytes_per_host: int,
) -> Sequence[jax.Array]:
  """Deserializes and broadcasts a single replica."""
  primary_replica_pids = _validate_sharding_and_get_primary_replica_processes(
      replica_axis_index=replica_axis_index,
      primary_replica_id=primary_replica_id,
      sharding=shardings[0],
  )
  global_mesh = cast(jax.sharding.NamedSharding, shardings[0]).mesh
  abstract_arrays = _single_replica_abstract_arrays(
      args, single_replica_shardings
  )
  warmup_ops = []
  if abstract_arrays is not None:
    # Compile the merge programs alongside the primary replica's read, so the
    # compile is off the critical path and every host enters it at the same
    # time rather than when its own read happens to finish.
    warmup_ops.append(
        asyncio.to_thread(
            multislice.precompile_broadcast,
            abstract_arrays,
            global_mesh,  # pyrefly: ignore[bad-argument-type]
            replica_axis_index,
            memory_limit_bytes=broadcast_memory_limit_bytes,
            memory_scaling_factor=broadcast_memory_scaling_factor,
            dcn_arena_bytes_per_host=broadcast_dcn_arena_bytes_per_host,
        )
    )
  if _is_host_for_primary_replica(primary_replica_pids):
    start_deserialization = time.time()
    deserialized, *_ = await asyncio.gather(
        _deserialize_arrays(
            infos,
            args,
            single_replica_shardings,
            metadata_key,
            None,
        ),
        *warmup_ops,
    )
    deserialization_elapsed_s = time.time() - start_deserialization
    jax.monitoring.record_event_duration_secs(
        '/jax/checkpoint/read/primary_replica_deserialization_duration_secs',
        deserialization_elapsed_s,
    )
    logging.info(
        'Finished primary replica deserialization in %.2f seconds',
        deserialization_elapsed_s,
    )
  else:
    if abstract_arrays is None:
      raise ValueError(
          'Restoring outside the primary replica requires `global_shape` and'
          ' `dtype` on every `SingleReplicaArrayRestoreArgs`.'
      )
    # Hosts outside the primary replica contribute zeros, which the broadcast
    # allocates per device itself; only the shapes are needed here.
    await asyncio.gather(*warmup_ops)
    deserialized = abstract_arrays

  deserialized = tuple(deserialized)
  start_broadcast = time.time()
  shared_state, _ = multislice.broadcast_one_replica_to_all(
      deserialized,
      global_mesh,  # pyrefly: ignore[bad-argument-type]
      replica_axis_index,
      _is_host_for_primary_replica(primary_replica_pids),
      memory_limit_bytes=broadcast_memory_limit_bytes,
      memory_scaling_factor=broadcast_memory_scaling_factor,
      dcn_arena_bytes_per_host=broadcast_dcn_arena_bytes_per_host,
  )
  broadcast_elapsed_s = time.time() - start_broadcast
  jax.monitoring.record_event_duration_secs(
      '/jax/checkpoint/read/broadcast_duration_secs', broadcast_elapsed_s
  )
  logging.info('Finished broadcasting in %.2f seconds', broadcast_elapsed_s)

  return shared_state


def _single_replica_deserialize_on_worker(
    _,
    infos: Sequence[types.ParamInfo],
    args: Sequence[SingleReplicaArrayRestoreArgs],
    single_replica_shardings: Sequence[jax.sharding.Sharding],
    metadata_key: str | None,
):
  """Deserializes a single replica on a worker."""
  return asyncio_utils.run_sync(
      _deserialize_arrays(
          infos,
          args,
          single_replica_shardings,
          metadata_key,
          None,
      )
  )


class SingleReplicaArrayHandler(ArrayHandler):
  """An implementation TypeHandler for jax.

  ArrayHandler that optimizes checkpoint read performance during multi-pod or
  multihost training. Normally each host reads relevant data from the
  checkpoint, even if other hosts are reading the exact same data. This can be
  very inefficient with large number of pods/hosts and large checkpoint size.
  With SingleReplicaArrayHandler the data is read only on hosts that have
  devices in the primary replica. Then these hosts broadcast the data to the
  other replicas. The mesh must have more than one replica along
  `replica_axis_index`, and the array must be replicated along the replica axis
  (i.e., the replica axis name must not appear in the `PartitionSpec`).

  This TypeHandler can be registered by running::

    ocp.type_handlers.register_type_handler(
        jax.Array,
        type_handlers.SingleReplicaArrayHandler(),
        override=True)

  Example usage can be found in MaxText (TO BE MERGED).
  https://github.com/google/maxtext/blob/main/MaxText/checkpointing.py
  """

  def __init__(
      self,
      replica_axis_index: int | None = 0,
      primary_replica_id: int | None = 0,
      broadcast_memory_limit_bytes: int | None = None,
      broadcast_memory_scaling_factor: float | None = 0.75,
      broadcast_dcn_arena_bytes_per_host: int = (
          multislice.DEFAULT_DCN_ARENA_BYTES_PER_HOST
      ),
      **kwargs,
  ):
    """Constructor.

    Args:
      replica_axis_index: Defines the axis of the global mesh along which
        replicas are defined. E.g. all devices in
        global_mesh.devices[replica_axis_index] are part of the same replica.
      primary_replica_id: The id of the replica that is used to load and
        broadcast the checkpoint.
      broadcast_memory_limit_bytes: Specifies the memory size (in bytes) used
        for broadcasting data.
      broadcast_memory_scaling_factor: Specifies the fraction of available
        memory to use for broadcasting data.
      broadcast_dcn_arena_bytes_per_host: Size of the host's DCN transfer arena
        (--megascale_grpc_premap_memory_bytes), which also bounds broadcast
        rounds across slices.
      **kwargs: Look at `ArrayHandler` for documentation of other arguments.
    """

    super(SingleReplicaArrayHandler, self).__init__(
        **kwargs,
    )
    self.replica_axis_index = replica_axis_index
    self.primary_replica_id = primary_replica_id
    self.broadcast_memory_limit_bytes = broadcast_memory_limit_bytes
    self.broadcast_memory_scaling_factor = broadcast_memory_scaling_factor
    self.broadcast_dcn_arena_bytes_per_host = broadcast_dcn_arena_bytes_per_host

  def _construct_single_replica_sharding(
      self, sharding: jax.sharding.Sharding
  ) -> jax.sharding.Sharding:
    """Constructs a single replica sharding for the primary replica."""
    assert isinstance(sharding, jax.sharding.NamedSharding)
    replica_devices = multislice.replica_devices(
        sharding.mesh,  # pyrefly: ignore[bad-argument-type]
        replica_id=self.primary_replica_id,  # pyrefly: ignore[bad-argument-type]
        replica_axis_index=self.replica_axis_index,  # pyrefly: ignore[bad-argument-type]
    )
    replica_devices = np.expand_dims(  # pyrefly: ignore[no-matching-overload]
        replica_devices, axis=self.replica_axis_index
    )
    replica_mesh = jax.sharding.Mesh(
        replica_devices,
        sharding.mesh.axis_names,
    )
    return jax.sharding.NamedSharding(replica_mesh, sharding.spec)

  async def deserialize(  # pyrefly: ignore[bad-override]
      self,
      infos: Sequence[types.ParamInfo],
      args: Sequence[SingleReplicaArrayRestoreArgs] | None = None,
  ) -> Sequence[jax.Array]:
    """Deserializing in case of single replica broadcasting.

    Args:
      infos: ParamInfo.
      args: must be of type `SingleReplicaArrayRestoreArgs`.

    Returns:
      Deserialized parameters.
    Raises:
      ValueError if `args` is not provided.
      ValueError if `args.sharding` is not provided or `args.mesh` and
      `args.mesh_axes` or `single_replica_pids` or `single_replica_ids` are
      not provided.
    """
    if args is None:
      raise ValueError(
          'Must provide SingleReplicaArrayRestoreArgs to restore as jax.Array.'
      )
    types.check_input_arguments(infos, args)
    for arg in args:
      if not isinstance(arg, SingleReplicaArrayRestoreArgs):
        raise ValueError(
            'Must provide `SingleReplicaArrayRestoreArgs`, but got'
            f' {type(arg)}.'
        )
      if arg.sharding is None:
        raise ValueError(
            'Must provide `sharding` to restore with'
            ' `SingleReplicaArrayHandler`.'
        )

    # arg.single_replica_sharding is not required to be passed.
    single_replica_shardings = [
        arg.single_replica_sharding
        if arg.single_replica_sharding
        else self._construct_single_replica_sharding(arg.sharding)  # pyrefly: ignore[bad-argument-type]
        for arg in args
    ]
    shardings = [arg.sharding for arg in args]

    if self._dispatcher is None:
      ret = await _single_replica_deserialize_and_broadcast(
          infos,
          args,
          shardings,  # pyrefly: ignore[bad-argument-type]
          single_replica_shardings,
          self.replica_axis_index,  # pyrefly: ignore[bad-argument-type]
          self.primary_replica_id,  # pyrefly: ignore[bad-argument-type]
          self._metadata_key,
          self.broadcast_memory_limit_bytes,
          self.broadcast_memory_scaling_factor,
          self.broadcast_dcn_arena_bytes_per_host,
      )
    else:
      primary_replica_devices = multislice.replica_devices(
          shardings[0].mesh,  # pyrefly: ignore[missing-attribute]
          replica_id=self.primary_replica_id,  # pyrefly: ignore[bad-argument-type]
          replica_axis_index=self.replica_axis_index,  # pyrefly: ignore[bad-argument-type]
      ).flatten()
      dummy_input_array = dispatchers.get_dummy_input_array(
          primary_replica_devices  # pyrefly: ignore[bad-argument-type]
      )
      result_specs = _single_replica_abstract_arrays(
          args, single_replica_shardings
      )
      if result_specs is None:
        raise ValueError(
            'Restoring with a dispatcher requires `global_shape` and `dtype` on'
            ' every `SingleReplicaArrayRestoreArgs`.'
        )
      # Step 1: Deserialize arrays on a single replica.
      ret = self._dispatcher.dispatch(
          _single_replica_deserialize_on_worker,
          input_arrays=dummy_input_array,
          result_specs=list(result_specs),
          func_kwargs={
              'infos': infos,
              'args': args,
              'single_replica_shardings': single_replica_shardings,
              'metadata_key': self._metadata_key,
          },
      )
      # Step 2: Use `jax.device_put` to broadcast/reshard the data to all
      # devices according to the final desired sharding. This is the equivalent
      # of multislice.broadcast_one_replica_to_all in non-dispatcher based
      # implementation.
      physical_shardings = [
          _physical_read_spec(arg, sharding)[2]  # pyrefly: ignore[bad-argument-type]
          for arg, sharding in zip(args, shardings)
      ]
      ret = jax.tree.map(jax.device_put, ret, physical_shardings)
      jax.block_until_ready(ret)

    if self._array_metadata_store is not None:
      array_metadatas = await self._array_metadata_store.read(
          checkpoint_dir=infos[0].parent_dir,
      )
      if array_metadatas:
        ret = _wrap_random_key_data(array_metadatas, infos, list(ret))

    return _wrap_prng_keys_from_restore_args(ret, args)
