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

"""Types and constructs for PyTree metadata and serialization."""

from __future__ import annotations

import abc
from collections.abc import Mapping
import copy
import dataclasses
import enum
import types
from typing import Any, Callable, Optional, Protocol, Sequence, TypeAlias

from absl import logging
from etils import epath
import jax
import jax.numpy as jnp
import numpy as np
from orbax.checkpoint._src.arrays import types as arrays_types
from orbax.checkpoint._src.futures import future
from orbax.checkpoint._src.metadata import empty_values
from orbax.checkpoint._src.metadata import pytree_metadata_options as pytree_metadata_options_lib
from orbax.checkpoint._src.metadata import value as value_metadata
from orbax.checkpoint._src.path import types as path_types
from orbax.checkpoint._src.serialization import limits
from orbax.checkpoint._src.tree import types as tree_types
import tensorstore as ts

PyTreeMetadataOptions = pytree_metadata_options_lib.PyTreeMetadataOptions


class TransferPriority(enum.Enum):
  """Prioritization of arrays for device-to-host transfer during saving.

  .. note::
    For ``ASYNCHRONOUS_*`` priorities, array transfers happen in the background
    after the blocking save call returns. Values may be corrupted if updated or
    donated concurrently before their transfer completes.

  Attributes:
    SYNCHRONOUS: The device-to-host transfer is scheduled and executed
      synchronously before returning to the caller. This ensures values are
      never corrupted by concurrent updates or donations, and bypasses the
      device-to-host concurrency limit (intended for lightweight arrays).
    ASYNCHRONOUS_PRIORITIZED: The device-to-host transfer is scheduled
      asynchronously in the background, prioritized ahead of deprioritized
      transfers, subject to the device-to-host concurrency limit.
    ASYNCHRONOUS_DEPRIORITIZED: The device-to-host transfer is scheduled
      asynchronously in the background after all prioritized transfers have
      completed, subject to the device-to-host concurrency limit.
    UNKNOWN: The transfer priority is unknown or unspecified (raises
      ``ValueError`` if returned during serialization).
  """

  SYNCHRONOUS = 0
  ASYNCHRONOUS_PRIORITIZED = 1
  ASYNCHRONOUS_DEPRIORITIZED = 2
  UNKNOWN = 3


def validate_transfer_priority(
    priority: TransferPriority | None,
    *,
    keypath: tree_types.PyTreePath | None = None,
) -> TransferPriority | None:
  """Validates a ``key_priority`` return value and returns it unchanged.

  Args:
    priority: Value returned by ``SerializationStatusCallback.key_priority``: a
      ``TransferPriority``, or ``None`` to abstain from assigning a priority.
    keypath: Optional PyTree keypath used in error messages.

  Returns:
    ``priority``.

  Raises:
    ValueError: If ``priority`` is ``TransferPriority.UNKNOWN``, or is neither a
      ``TransferPriority`` nor ``None``.
  """
  if priority is None:
    return None
  if not isinstance(priority, TransferPriority):
    raise ValueError(
        f'Invalid transfer priority {priority!r} for key {keypath}: expected a'
        ' TransferPriority or None.'
    )
  if priority == TransferPriority.UNKNOWN:
    raise ValueError(f'Prioritization is unknown for key {keypath}.')
  return priority


class IoDirection(enum.Enum):
  READ = 'read'
  WRITE = 'write'


class SerializationStatusCallback(Protocol):
  """Callback for tracking and prioritizing serialization of PyTree parameters.

  .. note::
    Callback methods can be called concurrently from parallel background
    threads. Implementations must ensure thread safety (for example, using a
    ``threading.Lock``) if they access or modify shared state.

  Implement this protocol to control device-to-host transfer prioritization per
  keypath and receive per-parameter completion notifications for transfers and
  storage writes.

  Example usage::

    import jax
    from orbax.checkpoint import v1 as ocp

    class MyCallback(ocp.options.SerializationStatusCallback):
      def key_priority(self, keypath):
        if 'opt_state' in jax.tree_util.keystr(keypath):
          return ocp.options.TransferPriority.ASYNCHRONOUS_DEPRIORITIZED
        return ocp.options.TransferPriority.ASYNCHRONOUS_PRIORITIZED

      def on_transfer_start(self, keypath):
        pass

      def on_transfer_end(self, keypath):
        print(f'Transfer ended for {jax.tree_util.keystr(keypath)}')

      def on_write_start(self, keypath):
        pass

      def on_write_end(self, keypath):
        print(f'Write ended for {jax.tree_util.keystr(keypath)}')

    ctx = ocp.Context()
    ctx.memory.transfer_concurrent_bytes = 4 * 1024**3
    ctx.memory.serialization_status_callback = MyCallback()

  With the V0 API, pass the callback to the ``jax.Array`` type handler instead::

    import orbax.checkpoint as ocp_v0

    ocp_v0.type_handlers.register_type_handler(
        jax.Array,
        ocp_v0.type_handlers.ArrayHandler(callback=MyCallback()),
        override=True,
    )
  """

  def key_priority(
      self, keypath: tree_types.PyTreePath
  ) -> TransferPriority | None:
    """Returns the transfer priority for a parameter.

    Called during save initialization when a device-to-host transfer concurrency
    limit is configured (via ``transfer_concurrent_bytes`` or
    ``regulator_options``).

    Returning ``None`` abstains from assigning a priority to ``keypath``. A
    parameter that no callback assigns a priority to is transferred with
    ``TransferPriority.SYNCHRONOUS``, which preserves buffer donation safety.

    Args:
      keypath: The PyTree keypath of the parameter being checked.

    Returns:
      A :py:class:`TransferPriority` indicating how the transfer should be
      scheduled, or ``None`` to abstain.
    """
    ...

  def on_transfer_start(self, keypath: tree_types.PyTreePath) -> None:
    """Callback for when the parameter transfer to host starts.

    .. note::
      Currently not wired up. Reserved for future use.

    Args:
      keypath: The PyTree keypath of the parameter being transferred.
    """
    ...

  def on_transfer_end(self, keypath: tree_types.PyTreePath) -> None:
    """Callback invoked after the parameter's device-to-host transfer ends.

    Once invoked for a parameter, its device buffer is no longer needed by the
    in-flight save and may safely be mutated or donated.

    Args:
      keypath: The PyTree keypath of the parameter whose transfer has ended.
    """
    ...

  def on_write_start(self, keypath: tree_types.PyTreePath) -> None:
    """Callback for when the parameter write starts.

    .. note::
      Currently not wired up. Reserved for future use.

    Args:
      keypath: The PyTree keypath of the parameter being written.
    """
    ...

  def on_write_end(self, keypath: tree_types.PyTreePath) -> None:
    """Callback invoked after the parameter's storage write completes.

    Note that checkpoint finalization may still be in progress after all
    ``on_write_end`` callbacks fire; always await the save response before
    assuming the checkpoint is committed on storage.

    Args:
      keypath: The PyTree keypath of the parameter whose write has ended.
    """
    ...


class DefaultSerializationStatusCallback(SerializationStatusCallback):
  """Default callback returning ``TransferPriority.SYNCHRONOUS`` with no-op hooks.

  Subclass this when you only need to override a subset of
  :py:class:`SerializationStatusCallback` methods.
  """

  def key_priority(self, _: tree_types.PyTreePath) -> TransferPriority | None:
    """Callback for when the parameter is checked for transfer priority."""
    return TransferPriority.SYNCHRONOUS

  def on_transfer_start(self, _: tree_types.PyTreePath) -> None:
    """Callback for when the parameter transfer to host starts."""
    pass

  def on_transfer_end(self, _: tree_types.PyTreePath) -> None:
    """Callback for when the parameter transfer to host ends."""
    pass

  def on_write_start(self, _: tree_types.PyTreePath) -> None:
    """Callback for when the parameter write starts."""
    pass

  def on_write_end(self, _: tree_types.PyTreePath) -> None:
    """Callback for when the parameter write ends."""
    pass


SerializationStatusCallbacks: TypeAlias = (
    SerializationStatusCallback | Sequence[SerializationStatusCallback] | None
)


def _overrides_method(
    obj: Any,
    base_cls: type[Any],
    method_name: str,
) -> bool:
  """Returns True if `obj` overrides `base_cls.<method_name>`."""
  cls_attr = getattr(type(obj), method_name, None)
  base_attr = getattr(base_cls, method_name, None)
  if cls_attr is not None and cls_attr is not base_attr:
    return True
  obj_dict = getattr(obj, '__dict__', None)
  return (
      isinstance(obj_dict, dict)
      and method_name in obj_dict
      and obj_dict[method_name] is not None
  )


def overrides_key_priority(callback: SerializationStatusCallback) -> bool:
  """Returns whether `callback` defines a custom `key_priority` method."""
  return _overrides_method(
      callback, DefaultSerializationStatusCallback, 'key_priority'
  )


def normalize_serialization_status_callbacks(
    callback: SerializationStatusCallbacks,
) -> tuple[SerializationStatusCallback, ...]:
  """Normalizes `None`, a single callback, or a sequence into a tuple."""
  if callback is None:
    return ()
  if isinstance(callback, Sequence):
    return tuple(callback)
  return (callback,)


def resolve_callbacks_key_priority(
    callbacks: Sequence[SerializationStatusCallback],
    keypath: tree_types.PyTreePath,
) -> TransferPriority:
  """Resolves the effective `TransferPriority` across `callbacks`.

  Consults each callback that overrides `key_priority`, ignores callbacks that
  abstain (`None`), and returns the most urgent priority (the lowest
  `TransferPriority.value`) among the remaining votes. Falls back to
  `TransferPriority.SYNCHRONOUS`, which is always safe, when no callback
  overrides `key_priority` or all callbacks abstain.

  Args:
    callbacks: Status callbacks to consult.
    keypath: PyTree keypath of the parameter being scheduled.

  Returns:
    The resolved `TransferPriority`.
  """
  best: TransferPriority | None = None
  for cb in callbacks:
    if not overrides_key_priority(cb):
      continue
    priority = validate_transfer_priority(
        cb.key_priority(keypath), keypath=keypath
    )
    if priority is None:
      continue
    if best is None or priority.value < best.value:
      best = priority
  if best is None:
    return TransferPriority.SYNCHRONOUS
  return best


def is_supported_type(
    value: Any,
    pytree_metadata_options: PyTreeMetadataOptions = (
        pytree_metadata_options_lib.PYTREE_METADATA_OPTIONS
    ),
) -> bool:
  """Determines if the `value` is supported without custom TypeHandler."""
  return isinstance(
      value,
      (str, int, float, np.number, np.ndarray, bytes, jax.Array),
  ) or empty_values.is_supported_empty_value(value, pytree_metadata_options)


def check_input_arguments(*args):
  l = None
  for arg in args:
    if l == 0:
      raise ValueError('Cannot pass TypeHandler input of length 0.')
    if l is None:
      l = len(arg)
    elif len(arg) != l:
      raise ValueError('Found input args with mismatched lengths.')


JsonSpec: TypeAlias = dict[str, Any]


class CompressionSpec(abc.ABC):
  """Base class for Zarr array compression configurations."""

  @property
  @abc.abstractmethod
  def algorithm(self) -> str:
    """Returns the compression algorithm name."""
    raise NotImplementedError()

  @abc.abstractmethod
  def resolved_level(self, *, use_zarr3: bool) -> int | None:
    """Returns the compression level used for the given Zarr version."""
    raise NotImplementedError()

  @abc.abstractmethod
  def zarr2_compressor(self) -> JsonSpec | None:
    """Returns the Zarr v2 compressor spec."""
    raise NotImplementedError()

  @abc.abstractmethod
  def zarr3_codec(self) -> JsonSpec | None:
    """Returns the Zarr v3 codec spec."""
    raise NotImplementedError()

  @property
  def max_chunk_byte_size(self) -> int | None:
    """Maximum uncompressed chunk byte size, or `None` if unbounded."""
    return None


@dataclasses.dataclass(frozen=True)
class NoCompression(CompressionSpec):
  """Disables array compression."""

  @property
  def algorithm(self) -> str:
    return 'none'

  def resolved_level(self, *, use_zarr3: bool) -> int | None:
    del use_zarr3
    return None

  def zarr2_compressor(self) -> JsonSpec | None:
    return None

  def zarr3_codec(self) -> JsonSpec | None:
    return None


@dataclasses.dataclass(frozen=True)
class ZstdCompression(CompressionSpec):
  """Zstd compression configuration.

  Attributes:
    level: Zstd compression level. If None, uses TensorStore's default level
      for the Zarr version (1 for Zarr v2, 3 for Zarr v3).
  """

  level: int | None = None

  @property
  def algorithm(self) -> str:
    return 'zstd'

  def resolved_level(self, *, use_zarr3: bool) -> int:
    if self.level is not None:
      return self.level
    # Use default levels straight from TensorStore.
    return 3 if use_zarr3 else 1

  def zarr2_compressor(self) -> JsonSpec:
    return {'id': 'zstd', 'level': self.resolved_level(use_zarr3=False)}

  def zarr3_codec(self) -> JsonSpec:
    return {
        'name': 'zstd',
        'configuration': {'level': self.resolved_level(use_zarr3=True)},
    }


class BloscShuffle(str, enum.Enum):
  """Shuffle mode for Blosc compression."""

  AUTO = 'auto'
  NOSHUFFLE = 'noshuffle'
  SHUFFLE = 'shuffle'
  BITSHUFFLE = 'bitshuffle'

  @property
  def zarr2_value(self) -> int:
    """Integer shuffle code for Zarr v2 Blosc compressor metadata (`-1..2`)."""
    return _BLOSC_SHUFFLE_ZARR2[self]

  @property
  def zarr3_value(self) -> str | None:
    """Shuffle string for Zarr v3 Blosc codec config, or `None` for `AUTO`."""
    return None if self is BloscShuffle.AUTO else self.value


_BLOSC_SHUFFLE_ZARR2: Mapping[BloscShuffle, int] = types.MappingProxyType({
    BloscShuffle.AUTO: -1,
    BloscShuffle.NOSHUFFLE: 0,
    BloscShuffle.SHUFFLE: 1,
    BloscShuffle.BITSHUFFLE: 2,
})

_VALID_BLOSC_CNAMES: frozenset[str] = frozenset({
    'blosclz',
    'lz4',
    'lz4hc',
    'snappy',
    'zlib',
    'zstd',
})

# Constants mirrored from C-Blosc `blosc.h` (v1 wire format uses signed 32-bit
# buffer and block sizes: 2,147,483,631 and 715,827,542 bytes respectively).
_INT32_MAX = 2**31 - 1
_BLOSC_MAX_OVERHEAD = 16
_BLOSC_MAX_TYPESIZE = 255
BLOSC_MAX_BUFFERSIZE = _INT32_MAX - _BLOSC_MAX_OVERHEAD
BLOSC_MAX_BLOCKSIZE = (_INT32_MAX - _BLOSC_MAX_TYPESIZE * 4) // 3


@dataclasses.dataclass(frozen=True)
class BloscCompression(CompressionSpec):
  """Blosc meta-compressor configuration.

  Attributes:
    cname: Underlying compressor name ('blosclz', 'lz4', 'lz4hc', 'snappy',
      'zlib', or 'zstd'). Defaults to 'lz4'.
    clevel: Compression level in [0, 9]. Defaults to 5.
    shuffle: Byte or bit shuffle filter mode. Defaults to `BloscShuffle.AUTO`.
    blocksize: Requested size of compressed blocks in bytes in
      `[0, BLOSC_MAX_BLOCKSIZE]` (0 = automatic).
  """

  cname: str = 'lz4'
  clevel: int = 5
  shuffle: BloscShuffle = BloscShuffle.AUTO
  blocksize: int = 0

  def __post_init__(self):
    if self.cname not in _VALID_BLOSC_CNAMES:
      raise ValueError(
          f'Blosc cname must be one of {sorted(_VALID_BLOSC_CNAMES)},'
          f' got {self.cname!r}.'
      )
    if not 0 <= self.clevel <= 9:
      raise ValueError(
          f'Blosc clevel must be in [0, 9], got {self.clevel}.'
      )
    if not 0 <= self.blocksize <= BLOSC_MAX_BLOCKSIZE:
      raise ValueError(
          f'Blosc blocksize must be in [0, {BLOSC_MAX_BLOCKSIZE}],'
          f' got {self.blocksize}.'
      )

  @property
  def algorithm(self) -> str:
    return f'blosc_{self.cname}'

  def resolved_level(self, *, use_zarr3: bool) -> int:
    del use_zarr3
    return self.clevel

  def zarr2_compressor(self) -> JsonSpec:
    return {
        'id': 'blosc',
        'cname': self.cname,
        'clevel': self.clevel,
        'shuffle': self.shuffle.zarr2_value,
        'blocksize': self.blocksize,
    }

  def zarr3_codec(self) -> JsonSpec:
    config: JsonSpec = {
        'cname': self.cname,
        'clevel': self.clevel,
        'blocksize': self.blocksize,
    }
    if self.shuffle.zarr3_value is not None:
      config['shuffle'] = self.shuffle.zarr3_value
    return {
        'name': 'blosc',
        'configuration': config,
    }

  @property
  def max_chunk_byte_size(self) -> int:
    return BLOSC_MAX_BUFFERSIZE


def resolve_compression_spec(
    *,
    compression_spec: CompressionSpec | None = None,
    use_compression: bool | None = None,
) -> CompressionSpec:
  """Resolves `compression_spec` and deprecated `use_compression` into a spec.

  Args:
    compression_spec: Explicit compression configuration, if provided.
    use_compression: Deprecated boolean toggle (`True` -> `ZstdCompression()`,
      `False` -> `NoCompression()`).

  Returns:
    The resolved `CompressionSpec` (defaults to `ZstdCompression()` when both
    arguments are `None`).

  Raises:
    ValueError: If both `use_compression` and `compression_spec` are provided.
  """
  if use_compression is not None and compression_spec is not None:
    raise ValueError(
        'Cannot specify both use_compression and compression_spec.'
    )
  if compression_spec is not None:
    return compression_spec
  return (
      ZstdCompression()
      if (use_compression is None or use_compression)
      else NoCompression()
  )


class ParamInfo:
  """Information describing a parameter in a PyTree.

  Note that ParamInfo is distinct from SaveArgs and RestoreArgs in that in
  represents information not provided by a user, and should be computed
  internally.

  Attributes:
    name: Name of the parameter.
    parent_dir: A path providing location where all files under the same
      checkpoint should be saved under. All ParamInfo provided to a given
      TypeHandler should have the same parent_dir. The parent_dir is assumed to
      be a directory. Accessing this property raises ValueError if the
      underlying path is a PathAwaitingCreation that has not been resolved via
      await_path_creation().
    path: Automatically set to parent_dir / name. Accessing this property raises
      ValueError if the underlying path is a PathAwaitingCreation that has not
      been resolved via await_path_creation().
    skip_deserialize: If specified, skips deserialization of the given parameter
      using the TypeHandler.
    byte_limiter: Object to limit the number of bytes that can be read or
      written in parallel.
    device_host_byte_limiter: Object to limit the number of bytes that can be
      transferred from device to host memory in parallel.
    is_ocdbt_checkpoint: Indicates whether the checkpoint path uses OCDBT format
      or not. Only used for restoration.
    use_compression: Deprecated. When True, turns on zstd compression. Prefer
      `compression_spec`.
    compression_spec: Compression configuration for saving arrays. Defaults to
      `ZstdCompression()`.
    use_zarr3: If True, use Zarr ver3 otherwise ver2.
    ocdbt_target_data_file_size: Specifies the target size (in bytes) of each
      OCDBT data file.
    ts_context: Tensorstore context to use for reading/writing.
    value_typestr: Stores the original value's typestr (from TypeHandler).
    enable_pinned_host_transfer: If False, disables transfer to pinned host.
    raise_array_data_missing_error: Only used for restoring.
    write_shape: Shape of the array shard. Used in the subchunking context.
    is_prioritized_key_fn: See ``IsPrioritizedKeyFn`` definition.
    copy_device_arrays_for_async_transfer: If True, device arrays are copied on
      device and the copies are transferred to host in the background, so that
      the caller may donate or mutate the originals before the transfer runs.
    keypath: Tuple of keys identifying the parameter's position in the PyTree.
  """

  def __init__(
      self,
      *,
      name: str,
      parent_dir: epath.Path | path_types.PathAwaitingCreation,
      path: epath.Path | path_types.PathAwaitingCreation | None = None,
      keypath: tree_types.PyTreePath | None = None,
      skip_deserialize: Optional[bool] = None,
      byte_limiter: Optional[limits.ByteLimiter] = None,
      device_host_byte_limiter: Optional[limits.ByteLimiter] = None,
      is_ocdbt_checkpoint: Optional[bool] = None,
      use_compression: bool | None = None,
      compression_spec: CompressionSpec | None = None,
      use_zarr3: Optional[bool] = False,
      ocdbt_target_data_file_size: Optional[int] = None,
      ts_context: Optional[ts.Context] = None,
      value_typestr: Optional[str] = None,
      enable_pinned_host_transfer: bool = False,
      raise_array_data_missing_error: bool = True,
      write_shape: arrays_types.Shape | None = None,
      is_prioritized_key_fn: Optional[IsPrioritizedKeyFn] = None,
      copy_device_arrays_for_async_transfer: bool = False,
  ):
    self.name = name
    self._parent_dir = parent_dir
    self._path = path if path is not None else parent_dir / name
    self.keypath = keypath
    self.skip_deserialize = skip_deserialize
    self.byte_limiter = byte_limiter
    self.device_host_byte_limiter = device_host_byte_limiter
    self.is_ocdbt_checkpoint = is_ocdbt_checkpoint
    self.compression_spec = resolve_compression_spec(
        compression_spec=compression_spec,
        use_compression=use_compression,
    )
    self.use_zarr3 = use_zarr3
    self.ocdbt_target_data_file_size = ocdbt_target_data_file_size
    if ts_context is None:
      logging.warning(
          'ParamInfo(name=%r) created with ts_context=None. Passing unshared or'
          ' default TensorStore contexts across multiple parameters can'
          ' duplicate OCDBT driver and B-tree node caches in memory.',
          name,
      )
    self.ts_context = ts_context
    self.value_typestr = value_typestr
    self.enable_pinned_host_transfer = enable_pinned_host_transfer
    self.raise_array_data_missing_error = raise_array_data_missing_error
    self.write_shape = write_shape
    self.is_prioritized_key_fn = is_prioritized_key_fn
    self.copy_device_arrays_for_async_transfer = (
        copy_device_arrays_for_async_transfer
    )

  @property
  def use_compression(self) -> bool:
    return not isinstance(self.compression_spec, NoCompression)

  @property
  def parent_dir(self) -> epath.Path:
    if isinstance(self._parent_dir, path_types.PathAwaitingCreation):
      raise ValueError(
          'parent_dir is a PathAwaitingCreation and has not been resolved yet. '
          'Call `await info.await_path_creation()` first.'
      )
    return self._parent_dir

  @parent_dir.setter
  def parent_dir(self, value: epath.Path | path_types.PathAwaitingCreation):
    self._parent_dir = value

  @property
  def path(self) -> epath.Path:
    if isinstance(self._path, path_types.PathAwaitingCreation):
      raise ValueError(
          'path is a PathAwaitingCreation and has not been resolved yet. '
          'Call `await info.await_path_creation()` first.'
      )
    if self._path is None:
      raise ValueError('path is None.')
    return self._path

  @path.setter
  def path(self, value: epath.Path | path_types.PathAwaitingCreation | None):
    self._path = value  # pyrefly: ignore[bad-assignment]

  def replace(self, **kwargs) -> ParamInfo:
    """Returns a shallow copy with the specified attributes updated."""
    if 'use_compression' in kwargs or 'compression_spec' in kwargs:
      resolved = resolve_compression_spec(
          compression_spec=kwargs.get('compression_spec'),
          use_compression=kwargs.get('use_compression'),
      )
      kwargs = {
          k: v
          for k, v in kwargs.items()
          if k not in ('use_compression', 'compression_spec')
      }
      kwargs['compression_spec'] = resolved
    new = copy.copy(self)
    for k, v in kwargs.items():
      setattr(new, k, v)
    return new

  async def await_path_creation(self) -> None:
    if isinstance(self._parent_dir, path_types.PathAwaitingCreation):
      resolved_path = await self._parent_dir.await_creation()
      self._parent_dir = resolved_path
      self._path = resolved_path / self.name


@dataclasses.dataclass
class SaveArgs:
  """Extra arguments that can be provided for saving.

  aggregate:
    Deprecated, please use custom TypeHandler
    (https://orbax.readthedocs.io/en/latest/api_reference/checkpoint.type_handlers.html#typehandler)
    or contact Orbax team to migrate before August 1st, 2024. If true, saves the
    given
    parameter in an aggregated tree format rather than individually. See
    AggregateHandler.
  dtype:
    If provided, casts the parameter to the given dtype before saving.
    Note that the parameter must be compatible with the given type (e.g.
    jnp.bfloat16 is not compatible with np.ndarray).
  chunk_byte_size:
    This is an experimental feature that automatically chooses the largest chunk
    shape possible, while keeping the chunk byte size less than or equal to the
    specified chunk_byte_size. Both the write_chunk_shape and read_chunk_shape
    are automatically set to the chosen shape. This uses a greedy algorithm that
    prioritizes splitting the largest dimensions first.
  shard_axes: An optional list of axes that should be prioritized when
      sharding array for storage. If empty, storage sharding implementation will
      prioritize axes which are already sharded.
  """

  aggregate: bool = False
  dtype: Optional[jnp.dtype] = None
  chunk_byte_size: Optional[int] = None
  shard_axes: tuple[int, ...] = tuple()

  def __post_init__(self):
    if self.aggregate:
      jax.monitoring.record_event('/jax/orbax/deprecation/aggregate')
      logging.log_every_n_seconds(
          logging.WARNING,
          'The `aggregate` option is deprecated and will be ignored.',
          n_seconds=12 * 60 * 60,  # once every 12 hours
      )


@dataclasses.dataclass
class RestoreArgs:
  """Extra arguments that can be provided for restoration.

  restore_type:
    Specifies the object type of the restored parameter. The type
    must have a corresponding TypeHandler for restoration. Ignored if the
    parameter is restored from an aggregated checkpoint file.
  dtype:
    If provided, casts the parameter to the given dtype after restoring.
    Note that the parameter must be compatible with the given type (e.g.
    jnp.bfloat16 is not compatible with np.ndarray).
  """

  restore_type: Optional[Any] = None
  dtype: Optional[jnp.dtype] = None


class TypeHandler(abc.ABC):
  """Interface for reading and writing a PyTree leaf."""

  @abc.abstractmethod
  def typestr(self) -> str:
    """A string representation of the type.

    Cannot conflict with other types.

    Returns:
      The type as a string.
    """
    pass

  @abc.abstractmethod
  async def metadata(
      self, infos: Sequence[ParamInfo]
  ) -> Sequence[value_metadata.Metadata]:
    """Constructs object metadata from a stored parameter location.

    Args:
      infos: sequence of ParamInfo

    Returns:
      Sequence of Metadata for each provided ParamInfo.
    """
    pass

  @abc.abstractmethod
  async def serialize(
      self,
      values: Sequence[Any],
      infos: Sequence[ParamInfo],
      args: Optional[Sequence[SaveArgs]] = None,
  ) -> Sequence[future.Future]:
    """Writes the parameter to a storage location.

    This method is responsible for copying the parameter from a remote device in
    a synchronous fashion (if applicable). It should then return a list of
    futures which can be later awaited to complete the final commit operation
    to a storage location.

    Note: Any operations writing to storage location should be done by using
    `future.CommitFutureAwaitingContractedSignals` to wait for the directories
    to be created.

    The function can be used in a multihost setting, but should not implement
    extra logic to ensure atomicity.

    Args:
      values: a sequence of parameters to save.
      infos: a sequence of ParamInfo containing relevant information for
        serialization of each value.
      args: a sequence of additional arguments for serialization, provided by
        the user.

    Returns:
      Sequence of commit futures which can be awaited to complete the save
      operation.
    """
    pass

  @abc.abstractmethod
  async def deserialize(
      self,
      infos: Sequence[ParamInfo],
      args: Optional[Sequence[RestoreArgs]] = None,
  ) -> Sequence[Any]:
    """Reads the parameter from a storage location.

    Args:
      infos: Sequence of ParamInfo for deserialization.
      args: Sequence of user-provided restoration information.

    Returns:
      The deserialized parameters.
    """
    pass

  def finalize(self, directory: epath.Path):
    """Performs any logic to finalize parameter files written by this class.

    By default, does nothing.

    Args:
      directory: A path to the location of the checkpoint. This corresponds to
        `param_info.parent_dir`.
    """
    pass


class TypeHandlerRegistry(Protocol):
  """A registry for TypeHandlers.

  This internal base class is used for the global registry which serves as a
  default for any type not found in a local registry. It is also accessed
  through the module function get/set/has_type_handler.
  """

  def add(
      self,
      ty: Any,
      handler: TypeHandler,
      func: Optional[Callable[[Any], bool]] = None,
      override: bool = False,
      ignore_warnings: bool = False,
  ):
    """Registers a type for serialization/deserialization with a given handler.

    Note that it is possible for a type to match multiple different entries in
    the registry, each with a different handler. In this case, only the first
    match is used.

    Args:
      ty: A type to register.
      handler: a TypeHandler capable of reading and writing parameters of type
        `ty`.
      func: A function that accepts a type and returns True if the type should
        be handled by the provided TypeHandler. If this parameter is not
        specified, defaults to `lambda t: issubclass(t, ty)`.
      override: if True, will override an existing mapping of type to handler.
      ignore_warnings: if True, will ignore warnings when replacing an existing
        handler.

    Raises:
      ValueError if a type is already registered and override is False.
    """
    ...

  def get(self, ty: Any) -> TypeHandler:
    """Returns the handler registered for a given type, if available.

    Args:
      ty: an object type (or string representation of the type.)

    Returns:
      The TypeHandler that is registered for the given type.

    Raises:
      ValueError if the given type has no registered handler.
    """
    ...

  def has(self, ty: Any) -> bool:
    """Checks if a type is registered.

    Args:
      ty: an object type (or string representation of the type.)

    Returns:
      A boolean indicating if ty is registered.
    """
    ...


class IsPrioritizedKeyFn(Protocol):
  """Protocol for checking the transfer prioritization of a key.

  The function accepts a PyTree keypath (obtained
  using jax.tree.map_with_path) and returns a TransferPriority enum value
  indicating how the D2H transfer should be scheduled.

  For SYNCHRONOUS keys, the D2H transfer is scheduled before returning
  to the caller, so the values will never be corrupted by a concurrent update
  or donation.

  For the rest of the keys, the D2H transfer is scheduled asynchronously and
  the function returns immediately. ASYNCHRONOUS_PRIORITIZED keys will be
  scheduled
  before ASYNCHRONOUS_DEPRIORITIZED keys. Keys that are not prioritized will not
  be scheduled for transfer until all prioritized keys have been fully
  written to the checkpoint. This means that these values may be altered
  if the values are updated concurrently.

  Callers should take care to call
  `wait_until_finished` before updating array values (e.g.
  `apply_gradients`) if some keys are not prioritized. Note that any
  synchronously transferred keys are assumed to be lightweight, and
  `save_device_host_concurrent_gb` will be ignored for them.
  """

  def __call__(self, keypath: tree_types.PyTreePath) -> TransferPriority:
    """Returns the prioritization of the key."""
