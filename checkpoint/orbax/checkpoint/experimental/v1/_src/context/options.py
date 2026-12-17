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

"""Global configuration options."""

from __future__ import annotations

from collections.abc import Callable
import contextvars
import copy
import dataclasses
import enum
from typing import Any, Protocol

from etils import epath
import numpy as np
from orbax.checkpoint import options as v0_options_lib
from orbax.checkpoint.v0._src.metadata import array_metadata_store as array_metadata_store_lib
from orbax.checkpoint.v0._src.metadata import tree as tree_metadata
from orbax.checkpoint.v0._src.serialization import memory_regulator as memory_regulator_lib
from orbax.checkpoint.v0._src.serialization import pathways_types
from orbax.checkpoint.v0._src.serialization import replica_slices
from orbax.checkpoint.experimental.v1._src.handlers import registration
from orbax.checkpoint.experimental.v1._src.path import types as path_types
from orbax.checkpoint.experimental.v1._src.serialization import types as serialization_types
from orbax.checkpoint.experimental.v1._src.tree import types as tree_types


FROZEN_IDS: contextvars.ContextVar[frozenset[int]] = contextvars.ContextVar(
    'orbax_frozen_option_ids', default=frozenset()
)


class _ActiveContextGuard:
  """Base class to guard against mutating options attached to an active context.

  In Orbax, `Context` objects and their child option dataclasses (e.g.,
  `ArrayOptions`, `AsyncOptions`) serve two distinct roles: standalone
  configuration templates (buildable/mutable in memory) and active execution
  policies when bound to a context manager (`with ctx:`).

  This base class ensures that once a `Context` enters a `with` block, its
  entire tree of option dataclasses is frozen against mutation. By checking
  `FROZEN_IDS` (which tracks the memory IDs of all active context components
  in the current thread/coroutine), it prevents mid-execution side effects or
  race conditions while allowing independent, non-active `Context` templates
  to be configured freely.
  """

  def __setattr__(self, name: str, value: Any) -> None:
    """Intercepts attribute assignment to enforce context immutability.

    Checks if the memory ID of this option instance is currently registered in
    the thread-local `FROZEN_IDS` set. A match indicates that this instance
    belongs to an active `Context` currently in use by an ongoing checkpointing
    operation; mutating configuration values during active execution is strictly
    prohibited.

    Args:
      name: The name of the attribute being assigned.
      value: The new value to assign to the attribute.

    Raises:
      RuntimeError: If this option instance belongs to an active context.
    """
    if id(self) in FROZEN_IDS.get():
      raise RuntimeError(
          'Cannot mutate options of an active context. '
          'Configure before entering the `with` block.'
      )
    object.__setattr__(self, name, value)


@dataclasses.dataclass(kw_only=True)
class AsyncOptions(_ActiveContextGuard):
  """Options used to configure async behavior.

  This dataclass defines the configuration parameters for asynchronous
  checkpoint saving operations within the Orbax framework.

  Example:
    Initialize async configuration with a custom timeout and callback::

      from orbax.checkpoint.v1.options import AsyncOptions

      def my_callback():
          print("Async save successfully finalized.")

      options = AsyncOptions(
          timeout_secs=300,
          post_finalization_callback=my_callback,
          create_directories_asynchronously=False
      )

  Attributes:
    timeout_secs: The timeout in seconds for the async save operation.
    post_finalization_callback: A function that is called after the async save
      operation is complete.
    create_directories_asynchronously: If True, creates directories
      asynchronously in the background.
  """

  timeout_secs: int = 1200  # 20 minutes.
  post_finalization_callback: Callable[[], None] | None = None
  create_directories_asynchronously: bool = True

  def v0(self) -> v0_options_lib.AsyncOptions:
    return v0_options_lib.AsyncOptions(
        timeout_secs=self.timeout_secs,
        post_finalization_callback=self.post_finalization_callback,
        create_directories_asynchronously=(
            self.create_directories_asynchronously
        ),
    )


AtomicityMode = v0_options_lib.AtomicityMode


@dataclasses.dataclass(kw_only=True)
class AtomicityOptions(_ActiveContextGuard):
  """Options used to configure checkpoint save atomicity protocol.

  NOTE: Do not use these options unless you fully understand the performance
  implications of the chosen mode.
  """

  mode: AtomicityMode = AtomicityMode.AUTO
  allow_legacy_atomic_rename: bool = False

  def v0(self) -> v0_options_lib.AtomicityOptions:
    return v0_options_lib.AtomicityOptions(
        mode=self.mode,
        allow_legacy_atomic_rename=self.allow_legacy_atomic_rename,
    )


@dataclasses.dataclass(kw_only=True)
class MultiprocessingOptions(_ActiveContextGuard):
  """Options used to configure multiprocessing behavior.

  NOTE: These options are generally dangerous to mess with unless you know what
  you're doing.

  This dataclass defines the configuration parameters for multiprocessing
  checkpoint saving operations and deletion coordination within Orbax.

  Example:
    Configure a multi-host setup where process 1 is designated as the primary
    host, only a subset of processes are active, and a custom barrier key is
    used to prevent collisions with other concurrent checkpointers::

      from orbax.checkpoint.v1.options import MultiprocessingOptions

      options = MultiprocessingOptions(
          primary_host=1,
          active_processes={1, 2, 3},
          barrier_sync_key_prefix="model_a_sync_"
      )

  Attributes:
    primary_host: The host id of the primary host.  Default to 0.  If it's set
      to None, then all hosts will be considered as primary.  It's useful in the
      case that all hosts are only working with local storage.
    active_processes:
      A set of process indices (corresponding to :py:func:`.process_index`) over
      which :py:class:`~.v1.training.Checkpointer` is expected to be called.
      This makes it possible to have a :py:class:`~.v1.training.Checkpointer`
      instance that runs over a subset of processes, rather than all processes
      as it is normally expected to do. If specified, `primary_host` must belong
      to `active_processes`.
    barrier_sync_key_prefix: A string to be prepended to the barrier sync key
      used to synchronize processes. This is useful to avoid collisions with
      other barrier syncs if another :py:class:`~.v1.training.Checkpointer` is
      being used concurrently.
  """

  primary_host: int | None = 0
  active_processes: set[int] | None = None
  barrier_sync_key_prefix: str | None = None

  def v0(self) -> v0_options_lib.MultiprocessingOptions:
    return v0_options_lib.MultiprocessingOptions(
        primary_host=self.primary_host,
        active_processes=self.active_processes,
        barrier_sync_key_prefix=self.barrier_sync_key_prefix,
    )


# pyformat: disable
@dataclasses.dataclass(kw_only=True)
class FileOptions(_ActiveContextGuard):
  """Options used to configure checkpoint directories and files.

  This dataclass defines the configuration parameters for creating and managing
  checkpoint directories and files on disk.

  Example:
    Configure checkpoint files to use strict directory permissions (e.g.,
    read/write/execute for owner, read/execute for group)::

      from orbax.checkpoint.v1.options import FileOptions

      options = FileOptions(
          path_permission_mode=0o750
      )

  Attributes:
    path_permission_mode:
      Path permission mode for step directories, user metadata files. e.g.
      0o750. Please check
      https://github.com/google/etils/blob/main/etils/epath/backend.py if your
      path is supported.
    path_class:
      The implementation of :py:class:`~.v1.path.Path` to use.  Defaults to
      `etils.epath.Path`, but may be overridden to some other subclass of
      :py:class:`~.v1.path.Path`.
    skip_sync_file_validations:
      If True and `AsyncOptions.create_directories_asynchronously=True`, async
      saves check for and remove an existing destination in the background
      directory-creation thread instead of in the blocking phase. With
      `overwrite=False`, an existing destination then raises when the save is
      awaited. Default is True. Deletion recovery records are still checked
      to prevent overwriting an unfinished partial deletion.
  """

  path_permission_mode: int | None = None
  path_class: type[path_types.Path] = epath.Path
  skip_sync_file_validations: bool = True

  def v0(self) -> v0_options_lib.FileOptions:
    """Converts this :py:class:`~.v1.options.FileOptions` to a v0 :py:class:`~orbax.checkpoint.options.FileOptions`."""
    return v0_options_lib.FileOptions(
        path_permission_mode=self.path_permission_mode,
        skip_sync_file_validations=self.skip_sync_file_validations,
    )


# pyformat: enable


@dataclasses.dataclass(kw_only=True)
class PyTreeOptions(_ActiveContextGuard):
  """Options used to configure PyTree saving and loading.

  This dataclass defines the configuration parameters for creating and managing
  PyTree saving and loading on disk.

  Attributes:
    saving: Options for saving PyTrees.
    loading: Options for loading PyTrees.
  """

  @dataclasses.dataclass(kw_only=True)
  class Saving(_ActiveContextGuard):
    """Options for saving PyTrees.

    pytree_metadata_options: Options for managing PyTree metadata.
    """

    pytree_metadata_options: tree_metadata.PyTreeMetadataOptions = (
        dataclasses.field(default_factory=tree_metadata.PyTreeMetadataOptions)
    )

  @dataclasses.dataclass(kw_only=True)
  class Loading(_ActiveContextGuard):
    """Options for loading PyTrees.

    partial_load: If True, only restore the parameters that are specified
      in the abstract PyTree.
    """

    partial_load: bool = False

  saving: Saving = dataclasses.field(default_factory=Saving)
  loading: Loading = dataclasses.field(default_factory=Loading)


@dataclasses.dataclass(kw_only=True)
class ArrayOptions(_ActiveContextGuard):
  """Options used to configure array saving and loading.

  This dataclass defines the high-level configuration parameters for array
  checkpointing operations within the Orbax framework. Because it is defined
  as a keyword-only dataclass, instances map mutable option dimensions.

  Example:
    To configure array options with specific saving formats and loading
    behaviors we can do so like this::

      from orbax.checkpoint import v1 as ocp

      ctx = ocp.Context()
      ctx.array.saving.use_zarr3 = True
      ctx.array.saving.use_compression = False
      ctx.array.loading.enable_padding_and_truncation = True

    To save certain leaves in float16, while others in float32, we can use
    `scoped_storage_options_creator` like so::

      import jax
      import jax.numpy as jnp
      from orbax.checkpoint import v1 as ocp

      def create_opts_fn(keypath, value):
        if 'small' in jax.tree_util.keystr(keypath):
          return ocp_options.ArrayOptions.Saving.StorageOptions(
              dtype=jnp.float16
          )
        return None  # Fall back to global `storage_options`

      ctx = ocp.Context()
      ctx.array.saving.storage_options.dtype = jnp.float32
      ctx.array.saving.scoped_storage_options_creator = create_opts_fn

  Attributes:
    saving: Options for saving arrays.
    loading: Options for loading arrays.
  """

  @dataclasses.dataclass(kw_only=True)
  class Saving(_ActiveContextGuard):
    """Options for saving arrays.

    Attributes:
      storage_options: Options used to customize array storage behavior for all
        leaves at a global level. See below.
      use_ocdbt: Enables OCDBT format.
      use_zarr3: If True, use Zarr3 format.
      use_compression: If True, use ZSTD compression.
      ocdbt_target_data_file_size: Specifies the target size (in bytes) of each
        OCDBT data file. It only applies when OCDBT is enabled and Zarr3 must be
        turned on. If left unspecified, default size is 2GB.  A value of 0
        indicates no maximum file size limit.  For best results, ensure
        chunk_byte_size is smaller than this value.  For more details, refer to
        https://google.github.io/tensorstore/kvstore/ocdbt/index.html#json-kvstore/ocdbt.target_data_file_size
      enable_pinned_host_transfer: Whether to use pinned_host memory for the
        transfer from device to host memory. Passing None will enable
        pinned_host memory depending on the platform used (currently only
        enables it for the GPU backend).
      enable_post_merge_validation: If True, enables validation of the
        parameters after the finalize step.
      use_replica_parallel: Whether to parallelize saving across replicas.
      min_slice_bytes_for_replica_parallel: Minimum number of bytes per replica
        slice. Only uses replica-parallel when the amount of data written per
        replica is greater than or equal to this number.
      max_replicas_for_replica_parallel: Maximum number of replicas over which
        saving will be parallelized if use_replica_parallel is True.
      enable_replica_parallel_separate_folder: Whether to save replica data in
        separate folders.
      enable_write_sharding_file: whether to write sharding file, defaults to
        True.
      array_metadata_store: Store to manage per host ArrayMetadata. To disable
        ArrayMetadata persistence, set it to None.
      scoped_storage_options_creator: A function that, when dealing with
        PyTrees, is applied to every leaf. If it returns an
        :py:class:`ArrayOptions.Saving.StorageOptions`, its fields take
        precedence when merging if they are set to non-None or non-default
        values with respect to `storage_options`. If it returns `None`,
        `storage_options` is used as a default for all fields. It is called
        similar to: `jax.tree.map_with_path(scoped_storage_options_creator,
        pytree_to_save)`.
    """

    class ScopedStorageOptionsCreator(Protocol):

      def __call__(
          self, key: tree_types.PyTreeKeyPath, value: Any
      ) -> ArrayOptions.Saving.StorageOptions | None:
        ...

    @dataclasses.dataclass(kw_only=True)
    class StorageOptions(_ActiveContextGuard):
      """Options used to customize array storage behavior for individual leaves.

      dtype:
        If provided, casts the parameter to the given dtype before saving.
        Note that the parameter must be compatible with the given type (e.g.,
        `jnp.bfloat16` is not compatible with `np.ndarray`).
      chunk_byte_size:
        This is an experimental feature that automatically chooses the largest
        possible chunk shape while keeping the chunk byte size less than or
        equal to the specified `chunk_byte_size`. Both `write_chunk_shape` and
        `read_chunk_shape` are automatically set to the chosen shape. This uses
        a greedy algorithm that prioritizes splitting the largest dimensions
        first.
      shard_axes:
        An optional list of axes that should be prioritized when sharding an
        array for storage. If empty, the storage sharding implementation will
        prioritize axes which are already sharded.
      """

      dtype: np.typing.DTypeLike | None = None
      chunk_byte_size: int | None = None
      shard_axes: tuple[int, ...] | None = None

    storage_options: StorageOptions = dataclasses.field(
        default_factory=StorageOptions
    )
    use_ocdbt: bool = True
    use_zarr3: bool = True
    use_compression: bool = True
    ocdbt_target_data_file_size: int | None = None
    enable_pinned_host_transfer: bool | None = None
    enable_post_merge_validation: bool = True
    use_replica_parallel: bool | None = None
    min_slice_bytes_for_replica_parallel: int | None = (
        replica_slices.DEFAULT_MIN_SLICE_BYTES_FOR_REPLICA_PARALLEL
    )
    max_replicas_for_replica_parallel: int | None = None
    enable_replica_parallel_separate_folder: bool = False
    enable_write_sharding_file: bool = True
    array_metadata_store: array_metadata_store_lib.Store | None = (
        array_metadata_store_lib.Store()
    )
    scoped_storage_options_creator: ScopedStorageOptionsCreator | None = None

  @dataclasses.dataclass(kw_only=True)
  class Loading(_ActiveContextGuard):
    """Options for loading arrays.

    enable_padding_and_truncation:
      If True, restoration allows silent truncating/padding of arrays if the
      stored array shape does not match the target shape. Otherwise, raises an
      error.
    raise_array_data_missing_error:
      If True, raises an error if array data is missing. Otherwise allows
      returning zeros from an array range that was not necessarily written to.
    use_load_and_broadcast: Whether to use load-and-broadcast for multi-replica
      loading. This is useful when the model has multiple replicas across
      different sets of devices (commonly across multiple TPU slices, but also
      applies to data-parallel model replicas within a single slice). Array
      shardings must be structured so that the mesh has a dimension on which
      all model weights are replicated. The checkpoint will then be loaded only
      on the hosts and devices taken from replica `primary_replica_id` along the
      `replica_axis_index` dimension. It will then be broadcast to all other
      replicas.
    """

    @dataclasses.dataclass(kw_only=True)
    class LoadAndBroadcastOptions(_ActiveContextGuard):
      """Used to configure load-and-broadcast behavior in multi-replica loading.

      replica_axis_index: Defines the axis of the global mesh along which
        replicas are defined. E.g. all devices in
        global_mesh.devices[replica_axis_index] are part of the same replica.
      primary_replica_id: The id of the replica that is used to load and
        broadcast the checkpoint.
      broadcast_memory_limit_bytes: Specifies the memory size (in bytes) used
        for broadcasting data.
      broadcast_memory_scaling_factor: Specifies the fraction of available
        memory to use for broadcasting data.
      """

      replica_axis_index: int | None = 0
      primary_replica_id: int | None = 0
      broadcast_memory_limit_bytes: int | None = None
      broadcast_memory_scaling_factor: float | None = 0.75

    enable_padding_and_truncation: bool = False
    raise_array_data_missing_error: bool = True
    use_load_and_broadcast: bool = False
    load_and_broadcast_options: LoadAndBroadcastOptions = dataclasses.field(
        default_factory=LoadAndBroadcastOptions
    )

  saving: Saving = dataclasses.field(default_factory=Saving)
  loading: Loading = dataclasses.field(default_factory=Loading)


@dataclasses.dataclass(kw_only=True)
class CheckpointablesOptions(_ActiveContextGuard):
  """Options used to configure `checkpointables` save/load behavior.

  Primarily intended for registering custom :py:class:`.CheckpointableHandler`
  classes via direct registry binding.
  For example::

    registry = ocp.handlers.local_registry()
    registry.add(FooHandler, checkpointable_name=None)
    registry.add(BarHandler, checkpointable_name='bar')

    context = ocp.Context()
    context.checkpointables.registry = registry
    with context:
      ocp.save_checkpointables(directory, dict(foo=Foo(...), bar=Bar(...)))

  In this example, `FooHandler` is registered generically, which means that any
  checkpointable that is handleable by `FooHandler` can be saved/loaded (a
  `Foo` object in this case). In contrast, `BarHandler` is explicitly tied to
  the name `bar`, which means that only a checkpointable that is both handleable
  by `BarHandler` and has the name `bar` can handled by this `BarHandler`.

  Recall that a global registry also exists, containing core handlers like
  :py:class:`.PyTreeHandler` and :py:class:`.JsonHandler`. Use
  `ocp.handlers.register_handler` to register a handler globally.

  Note that registration order matters. If multiple handlers are capable of
  handling an object, the handler registered last (most recently) takes
  precedence. For example, if saving a dict containing only strings, both
  :py:class:`.JsonHandler` and :py:class:`.PyTreeHandler` are capable of
  handling this object, but :py:class:`.PyTreeHandler` will be selected because
  it is registered after :py:class:`.JsonHandler` in the global registry.
  Similarly, any custom handlers added by the user will be registered after the
  global handlers, ensuring they take precedence.

  Attributes:
    registry: A :py:class:`.CheckpointableHandlerRegistry` that is used to
      resolve :py:class:`.CheckpointableHandler` classes for each provided
      `checkpointable` during saving and loading.
  """

  registry: registration.CheckpointableHandlerRegistry = dataclasses.field(
      default_factory=lambda: (
          registration.ReadOnlyCheckpointableHandlerRegistry(
              registration.local_registry(include_global_registry=True)
          )
      )
  )


@dataclasses.dataclass(kw_only=True)
class PathwaysOptions(_ActiveContextGuard):
  """Options used to configure Pathways saving and loading.

  Attributes:
    checkpointing_impl: The implementation mode to use for Pathways
      checkpointing.
  """

  checkpointing_impl: pathways_types.CheckpointingImpl | None = None


@dataclasses.dataclass(kw_only=True)
class DeletionOptions(_ActiveContextGuard):
  """Options used to configure checkpoint deletion behavior.

  Attributes:
    gcs_deletion_options: Deletion options specific to GCS.
  """

  @dataclasses.dataclass(kw_only=True)
  class GcsDeletionOptions(_ActiveContextGuard):
    """Deletion options specific to GCS.

    Attributes:
      todelete_full_path: A path relative to the bucket root for "soft-deleting"
        checkpoints on Google Cloud Storage (GCS). Instead of being permanently
        removed, checkpoints are moved to this new location within the same
        bucket. This is useful if direct deletion on GCS is time-consuming, as
        it allows an external component to manage the actual removal.

        This option gathers all "deleted" items in a centralized path at the
        bucket level for future cleanup.

        For instance, if a checkpoint is in
        gs://my-bucket/experiments/run1/, providing the value 'trash' will move
        a deleted step under gs://my-bucket/trash/ with a unique suffix. This
        gathers deleted items in a centralized path for future cleanup.

    """

    todelete_full_path: str | None = None


  gcs_deletion_options: GcsDeletionOptions = dataclasses.field(
      default_factory=GcsDeletionOptions
  )



MemoryProfiler = memory_regulator_lib.MemoryProfiler
SerializationStatusCallback = serialization_types.SerializationStatusCallback
TransferPriority = serialization_types.TransferPriority


@dataclasses.dataclass(kw_only=True)
class MemoryOptions(_ActiveContextGuard):
  """Options for configuring memory limits for save / load.

  Can help to reduce the possibility of OOMs when large checkpoints are
  saved or loaded.

  Attributes:
    write_concurrent_bytes: Max concurrent bytes that are allowed for writing
      (per host). This applies only to *additional* memory used beyond the
      baseline space required to hold the model weights in memory. E.g. if
      model weights require 100 GB of memory in RAM, a setting below 100 GB
      will not prevent 100 GB from being allocated, but will prevent
      additional memory from being used during the write to disk.
      ``None`` indicates no limit.
    read_concurrent_bytes:
      Max concurrent bytes that are allowed for reading.
      ``None`` indicates no limit.
    transfer_concurrent_bytes: Max concurrent bytes allowed for device-to-host
      transfers (per host). When the limit is reached, arrays must be finished
      writing to the checkpoint before a new array can start being
      transferred. E.g. if the limit is 100 GB, and model weights would
      require 120 GB of RAM, then the remaining 20 GB will not be able to
      start D2H transfer until the first 100 GB have finished being written to
      the checkpoint. Note that asynchronous saves may not be truly
      asynchronous with this option enabled, as we have to block on some array
      writes before beginning others. Also see ``serialization_status_callback``
      and ``is_prioritized_key_fn``. ``None`` indicates no limit.
    regulator_options: Optional :py:class:`MemoryOptions.RegulatorOptions` that
      dynamically regulates the device-to-host transfer concurrency limit across
      saves based on memory profiling feedback. When set, its regulated limit
      takes precedence over ``transfer_concurrent_bytes``. The limit applies per
      PyTree checkpointable, and only to arrays that
      ``serialization_status_callback`` schedules asynchronously (or arrays
      copied on device via ``copy_device_arrays_for_async_transfer``). Child
      contexts created with ``Context(parent)`` share the regulator state;
      assign a new ``RegulatorOptions`` to change parameters. Saves that share a
      regulator must not run concurrently. An asynchronous save is still running
      until its background phase finishes, so wait for it (e.g. with
      ``response.result()``) before starting the next save;
      ``training.Checkpointer`` already waits for its previous save. A save that
      starts earlier is not regulated: it logs a warning, keeps the current
      limit and is not profiled.
    expected_surge_bytes: Optional anticipated temporary increase in memory
      consumption (in bytes) for the save operation. When used with
      ``regulator_options``, preemptively reduces the regulated limit for that
      save by this amount to create headroom during the surge. Typically set on
      a child ``Context`` for the affected step. When ``None``, falls back to
      the profiler's expected surge.
    is_prioritized_key_fn: A function that accepts a PyTree keypath (obtained
      using ``jax.tree.map_with_path``) that should be scheduled for D2H
      transfer before other keys. The transfer is scheduled before returning to
      the caller, so the values will never be corrupted by a concurrent update.
      Keys that are not prioritized will not be scheduled for transfer until
      all prioritized keys have been fully written to the checkpoint. This
      means that these values may be altered if the values are updated
      concurrently. Callers should take care to wait until transfer/save
      completion before updating array values (e.g. ``apply_gradients``) if some
      keys are not prioritized. Note that any "prioritized" keys are assumed to
      be lightweight, and ``transfer_concurrent_bytes`` will be ignored for
      them.
    serialization_status_callback: A :py:class:`SerializationStatusCallback`
      instance invoked at key lifecycle points per PyTree keypath during saving,
      enabling per-key transfer prioritization and granular completion waiting.
    deepcopy_host_arrays: Whether to deepcopy host arrays before serialization.
      Defaults to ``True`` as a safety measure to guard against concurrent
      modification, but can be disabled to avoid excess memory consumption.
    copy_device_arrays_for_async_transfer: Whether to copy device arrays on
      device, instead of transferring them to host, before returning to the
      caller. The copies are transferred to host in the background (in batches
      of at most ``transfer_concurrent_bytes``, if set) and released as their
      transfers complete, so the caller may donate or mutate the originals
      without waiting for the transfer. Defaults to ``False``. Warning: this can
      double peak device memory usage, since a second copy of every array may
      be held until its transfer completes. Arrays that already reside in host
      memory (e.g. ``pinned_host``) are never copied, so the caller must not
      donate or mutate them until the save finishes, or the checkpoint may fail
      or be corrupted.
  """

  @dataclasses.dataclass(frozen=True, kw_only=True)
  class RegulatorOptions:
    """Options for configuring dynamic memory regulation during save.

    Configures a PID controller that, before each save, adjusts the
    device-to-host transfer concurrency limit based on the peak host memory that
    ``profiler`` measured during the previous save.

    Instances are immutable. To change parameters, assign a new instance (e.g.
    created with ``dataclasses.replace``), which starts a new regulator.

    For setting up the PID coefficients, we have the following guidelines:

    .. list-table::
       :header-rows: 1

       * - Coefficient
         - Suggested Range
         - Effect
       * - ``kp``
         - 0.30-0.60
         - Moderately scales the limit based on current headroom.
       * - ``ki``
         - <= 0.08
         - Kept low to mitigate integral windup.
       * - ``kd``
         - 0.10-0.30
         - Acts as a brake against rapid memory growth.

    Attributes:
      max_memory_limit_gib: The maximum transfer limit in GiB.
      profiler: A :py:class:`MemoryProfiler` that measures peak host memory
        during each save, including the background phase of asynchronous saves,
        to provide feedback to the regulator.
      target_ratio: The fraction of total host memory to target for peak memory
        usage.
      min_memory_limit_gib: The minimum transfer limit in GiB, which is also the
        initial limit.
      kp: Proportional coefficient.
      ki: Integral coefficient.
      kd: Derivative coefficient.
    """

    max_memory_limit_gib: float
    profiler: MemoryProfiler
    target_ratio: float = 0.80
    min_memory_limit_gib: float = 10.0
    kp: float = 0.4
    ki: float = 0.05
    kd: float = 0.1
    _regulator: memory_regulator_lib.MemoryRegulator = dataclasses.field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self):
      if self.profiler is None:
        raise ValueError('RegulatorOptions requires a `profiler`.')
      object.__setattr__(
          self,
          '_regulator',
          memory_regulator_lib.MemoryRegulator(
              max_memory_limit_gib=self.max_memory_limit_gib,
              target_ratio=self.target_ratio,
              min_memory_limit_gib=self.min_memory_limit_gib,
              kp=self.kp,
              ki=self.ki,
              kd=self.kd,
              profiler=self.profiler,
          ),
      )

    def __deepcopy__(
        self, memo: dict[int, Any]
    ) -> MemoryOptions.RegulatorOptions:
      """Returns a shallow copy that shares the regulator with this instance."""
      result = copy.copy(self)
      memo[id(self)] = result
      return result

    @property
    def regulator(self) -> memory_regulator_lib.MemoryRegulator:
      """Returns the underlying ``MemoryRegulator`` instance."""
      return self._regulator

  write_concurrent_bytes: int | None = None
  read_concurrent_bytes: int | None = None
  transfer_concurrent_bytes: int | None = None
  regulator_options: RegulatorOptions | None = None
  expected_surge_bytes: int | float | None = None
  is_prioritized_key_fn: serialization_types.IsPrioritizedKeyFn | None = None
  serialization_status_callback: SerializationStatusCallback | None = None
  deepcopy_host_arrays: bool = True
  copy_device_arrays_for_async_transfer: bool = False


@dataclasses.dataclass(kw_only=True)
class SafetensorsOptions(_ActiveContextGuard):
  """Options for configuring Safetensors loading.

  In-flight read bytes are bounded by `MemoryOptions.read_concurrent_bytes`,
  shared with the rest of restore (the loader falls back to a 2 GiB default
  when it is unset, since its streaming path needs a finite budget).

  Attributes:
    max_over_read_ratio: Maximum tolerated `block_size / needed_bytes` when
      coalescing per-host byte runs from one file into a single read. A higher
      value collapses more requests at the cost of more over-read; a value of
      1.0 disables any over-read. Worst-case per-host bytes from one file are
      bounded at `max_over_read_ratio * ideal_bytes`. `None` (the default) picks
      the ratio per file from the planned reads: no over-read when the target
      sharding already maps to few contiguous ranges, whole-span reads when the
      plan would otherwise fragment into a very large number of small strided
      requests (a warning reports the over-read cost of the sharding in that
      case).
    read_chunk_bytes: Target size of one ranged read. Coalesced blocks are split
      at this size and the pieces are read concurrently, so it trades storage
      request count against read parallelism: larger values issue fewer requests
      (gentler on request-rate quotas), smaller values fetch with more parallel
      streams. The effective chunk never exceeds the in-flight budget
      (`MemoryOptions.read_concurrent_bytes`), which also caps concurrent
      requests at `budget / read_chunk_bytes` per host. `None` selects an
      implementation default (currently 128 MiB).
  """

  max_over_read_ratio: float | None = None
  read_chunk_bytes: int | None = None


class CheckpointLayout(enum.Enum):
  """The layout of the checkpoint.

  By default, Orbax saves and loads checkpoints with its own layout. However,
  support for other layouts is available, as a means of supporting
  interoperatibility with other checkpointing libraries.

  The Safetensors format, commonly used by checkpoints on HuggingFace,
  is supported by Orbax for loading as a tree of `jax.Array`. Standard Orbax
  usages apply, where a tree of `jax.ShapeDtypeStruct` may be specified to
  dictate shardings. An abstract state is required when loading in a multi-host
  setting; if not specified in a single-host setting, arrays will be loaded in
  memory as numpy arrays.

  Example usage for loading a Safetensors checkpoint::

    ctx = ocp.Context()
    ctx.checkpoint_layout = 'safetensors'
    with ctx:
      ocp.load(path, ...)



  Currently supported layouts are:
    AUTO: Automatically detects layout from filesystem markers when
      loading. Resolves to ORBAX on save. Opt-in; default remains ORBAX.
    ORBAX: Orbax's own layout.
    SAFETENSORS: https://huggingface.co/docs/safetensors/en/index
  """

  ORBAX = 'orbax'
  SAFETENSORS = 'safetensors'
  AUTO = 'auto'
