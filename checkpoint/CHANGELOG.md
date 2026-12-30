# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Enable byte-bounded atomic OCDBT transactions when `LimitInFlightBytes`
  (`save_concurrent_gb` / `write_concurrent_bytes`) is active, partitioning
  per-host array writes into sequential transactions strictly below
  `byte_limiter.max_bytes` (with single arrays `>= max_bytes` falling back to
  non-transactional per-fragment backpressure) to avoid repeated
  `manifest.ocdbt` updates while preserving host memory bounds.
- #v1 `load` and `load_checkpointables` now resolve `AbstractMesh` shardings
  to the active concrete mesh when given a `CheckpointMetadata` object, not
  only raw abstract PyTrees.
- `CheckpointManager` no longer calls `reached_preemption()` from the async
  finalize thread. That call could move JAX's preemption sync counter back to
  an older step, so a process could miss the preemption save step.

### Added

- #v1 `SafetensorsLayout` reads `F8_E8M0` tensors, such as the block scales
  stored with FP8 and FP4 weights.
- `SerializationStatusCallback.key_priority` may now return `None` to abstain
  from assigning a priority; the parameter is then transferred with
  `TransferPriority.SYNCHRONOUS`.
- `ContinuousCheckpointingPolicy(deferral_save_time_percentile=...)` opts in to
  deferring opportunistic saves before each `target_interval_steps` step when
  the time left is within that percentile of recent save durations (e.g. `0.9`).
  Deferral starts once 3 saves have completed. Off by default.
- #v1 Add `find_latest` in `orbax.checkpoint.v1.path.step` to find the latest
  committed checkpoint step metadata without initializing a `Checkpointer`.
- Added `CompressionPreset` (`NONE`, `ZSTD`) to `orbax.checkpoint.options`,
  and added `compression` options to `PyTreeCheckpointHandler` and
  `PyTreeCheckpointer` (deprecating `use_compression: bool`).
- `ReplicatorCheckpointManager.all_steps()` works with colocated Python
  (`use_colocated_python=True`) instead of raising `NotImplementedError`. It
  returns the steps present on every worker, from at most each worker's latest
  128 (`MAX_TRACKED_STEPS`). `read=True` still raises in that mode, as
  `reload()` does.
- #v1 Add `cancel()` to `v1.training.pathways.Snapshotter` to discard queued
  and in-flight snapshots while keeping the latest completed backup.

### Changed

- #v1 Remove the `step` argument from `training.Checkpointer.cancel()`; it
  always cancels the single in-flight save and cleans up its state.
- #v1 Change `v1.training.pathways.Snapshotter.load()` to return `None` when no
  snapshot is saved or no active snapshot replica is available (instead of
  raising `RuntimeError`), and wait for the reset snapshot transfer when
  `reset_snapshot_state=True`.
- #v1 SafeTensors loads are faster. File headers are reused across loads of
  an unchanged file, read threads copy their own data, and each tensor goes to
  its devices as soon as its bytes have arrived.
- The preemption `duration_lost_secs` metric for
  `ContinuousCheckpointingPolicy` now reports why the save was skipped
  (`save_in_progress`, `deferred_for_target_step` or
  `minimum_interval_not_met`).
- `ReplicatorCheckpointManager` no longer compresses local checkpoints with
  zstd. Compression ran in the background during training and used host CPU
  that slowed the steps after each save. Local checkpoints are larger;
  checkpoints written with compression still restore.
- `ArrayHandler(..., balance_arrays_across_replicas=True)` now caps whole-array
  balancing to `max_replicas_for_replica_parallel` when specified, and when a
  `Dispatcher` (such as `ColocatedPythonDispatcher`) is configured, selects each
  array's assigned replica shards on device before host transfer (avoiding
  redundant D2H copies on unselected replicas). On Pathways, upgrade Orbax in
  the workload and `colocated-python-sidecar` images together before enabling
  `balance_arrays_across_replicas=True`.
- `ArrayHandler.deserialize()` now falls back to `restore_args.dtype` to wrap
  typed `jax.dtypes.prng_key` arrays when `array_metadata_store` is disabled or
  `array_metadatas/` is absent from the checkpoint (matching
  `SingleReplicaArrayHandler.deserialize()`). Stored `array_metadata_store`
  metadata still takes precedence when present.
- `FileOptions.skip_sync_file_validations` (V0 and #v1) now defaults to `True`:
  async saves check for and remove an existing destination in the background
  directory-creation thread. With `force=False` / `overwrite=False`, an
  existing destination raises when the save is awaited (e.g.
  `wait_until_finished()`) instead of from `save()`. Set it to `False` to
  restore the previous behavior. `emergency.CheckpointManager` keeps it
  disabled.
- `min_slice_bytes_for_replica_parallel` now defaults to 1 MiB (`1024 * 1024`)
  in both v0 `ArrayHandler` and v1 `ArrayOptions.Saving`, and
  `ArrayHandler.balance_arrays_across_replicas` now defaults to `True` whenever
  replica-parallel saving is enabled with a non-`None` `replica_id` and no
  `dispatcher` (Pathways workloads remain opt-in). The 1 MiB threshold applies
  to each device's post-split replica slice (`shard_bytes // replica_count`)
  rather than total array size; replicated arrays below this threshold are saved
  whole and balanced across replicas instead of sliced across all replicas
  (changing chunk shapes for those arrays). Pass
  `min_slice_bytes_for_replica_parallel=None` (v0/v1) and/or
  `balance_arrays_across_replicas=False` (v0 `ArrayHandler` only; v1
  `ArrayOptions.Saving` does not expose this field) to restore the previous
  behavior.

### Fixed

- `ArrayHandler.deserialize()` with a `Dispatcher` now reads only the primary
  host's `array_metadatas/process_<id>` file once on the controller (falling
  back to a controller-only full read if that file is absent) and passes
  per-batch entries to workers instead of opening every saved process's metadata
  file on both the controller and every worker (avoiding `O(num_workers^2)`
  metadata file opens on Pathways restores). On Pathways, upgrade Orbax in the
  workload and `colocated-python-sidecar` images together.

## [0.12.13] - 2026-11-30

### Added

- #v1 Export `MemoryProfiler`, `SerializationStatusCallback`, and
  `TransferPriority` in `orbax.checkpoint.v1.options`.
- #v1 Add `may_alias` to `v1.training.pathways.Snapshotter.save()` to allow
  aliasing inputs already in `pinned_host` memory instead of copying them.

### Changed

- `use_replica_parallel=True` with `replica_id=None` (local checkpointing) now
  raises `ValueError` for every `jax.Array`. Small `pinned_host` arrays
  previously fell back to single-replica saving.
- `CheckpointManager(create=True)` (and so `v1.training.Checkpointer`) now
  supports `MultiprocessingOptions.active_processes` instead of raising
  `NotImplementedError`: the primary host creates the root directory and only
  the active processes sync. It raises `ValueError` if `active_processes` is
  empty or excludes `primary_host`.
- Minimum `protobuf` dependency is now `>= 6.33.5`, required by generated
  code from edition-2024 `checkpoint_operation.proto`.

### Fixed

- Fix saving and restoring a `jax.Array` on a process that holds none of its
  shards (for example an array on a sub-mesh of other processes' devices),
  which previously raised `IndexError` during save and `ValueError` during
  restore.
- Normalize Zarr v2 endianness dtype strings (e.g. `<f4` to `float32`) in
  `Zarr2Metadata` and resolve multi-dimensional `'/'`-separated Zarr v2 chunk
  keys in `ocdbt_utils.get_tensor_raw_bytes`.
- #v1 Convert `SafetensorsLayout.metadata()` `commit_timestamp_nsecs` from
  seconds to nanoseconds.
- #v1 Recognize Zarr v3 `zarr.json` metadata with batched probing when
  validating TensorStore data files, materialize `async_path.iterdir`/`glob`
  off the event loop, and read PyTree/composite metadata asynchronously in
  parallel.

## [0.12.12] - 2026-11-18

### Added

- `ArrayHandler(dispatcher_restore_concurrent_bytes=...)` (configurable via
  `ocp.pathways.register_type_handlers`) bounds per-worker staging memory when
  restoring `jax.Array`s through a dispatcher (e.g. Pathways colocated Python)
  by restoring in memory-budgeted batches. It is off by default; colocated
  Python restores of host-offloaded arrays without it log a warning.

### Changed

- #v1 `v1.training.Checkpointer` now defaults `save_decision_policy` to
  `ContinuousCheckpointingPolicy()` alone (without `InitialSavePolicy` or
  `PreemptionCheckpointingPolicy`), and when `save_decision_policy` configures
  `ContinuousCheckpointingPolicy(target_interval_steps=...)` with no explicit
  `preservation_policy`, defaults `preservation_policy` to preserving all
  `target_interval_steps` checkpoints plus the latest 2 recovery checkpoints.
- `ContinuousCheckpointingPolicy` raises `ValueError` for a negative
  `minimum_interval_secs`. `EveryNSteps` raises `ValueError` for a `max_to_keep`
  below 1.
- Colocated Python dispatch: when the dispatched function's output is discarded
  (as in checkpoint saves), the dummy array that signals completion now keeps
  the device order of the input mesh if a single `NamedSharding` mesh covers
  all input devices, instead of sorting devices by id. On Pathways, upgrade
  Orbax in the workload and `colocated-python-sidecar` images together.
- Colocated Python now raises an error naming the affected parameters, instead
  of a generic JAX error, when arrays on different device lists are saved or
  restored together (even if save or restore batching would split them across
  calls).

### Fixed

- Pathways colocated (and remote) Python saves no longer stop responding when
  worker 0 is not among the TPU workers that run the save, e.g. during elastic
  replica resize with slice 0 down. The worker primary host, which creates
  TensorStore and `array_metadatas/` metadata, is elected once per save from the
  workers that run it, and the controller reads `write_shape` from that worker's
  `ArrayMetadata`. Saves that include worker 0 are unchanged.
- Colocated Python no longer copies accelerator memory kinds (e.g.
  `pinned_host` for host-offloaded arrays) onto colocated CPU shardings, which
  broke saving and restoring such arrays.

### Changed

- Warn once when `CheckpointManager` or `v1.training.Checkpointer` skips a save
  because a newer checkpoint step already exists in the directory, and document
  how to roll back to an earlier step.

## [0.12.11] - 2026-11-16

### Fixed

- Avoid `jax.devices()` calls in Pathways multihost backend detection,
  preemption/plugin checks, memory-budgeted worker batching, and colocated MTC
  initialization so Pathways workloads work when devices or slices are down
  during elasticity.
- Support `bool` and `float16` dtypes and validate sharding in
  `CloudPathwaysArrayHandler` persistence helper.

## [0.12.10] - 2026-11-12

### Added

- Multi-Tier Checkpointing: `ReplicatorCheckpointManager.save(..., backup=True)`
  asks for that step to be backed up to persistent storage (recorded as an
  empty `_BACKUP_REQUESTED` file in the local step directory). Requires a
  Multi-Tier Checkpointing release that supports `_BACKUP_REQUESTED`. On
  Pathways, upgrade Orbax in the workload and `colocated-python-sidecar`
  images together.
- Add `checkpoint_managers.continuous_checkpointing_options()` for continuous
  checkpointing. It saves at every multiple of `target_interval_steps` and, in
  between, whenever no write is running.

### Changed

- Multi-tier checkpointing: step 0 is now saved and restored like any other
  step. Requires checkpoint replicator v0.5.0 or later. On Pathways, upgrade
  Orbax in the workload and `colocated-python-sidecar` images together.

### Fixed

- `CheckpointManager` retains previously saved steps when an asynchronous save
  fails, instead of dropping them from `all_steps()` / `latest_step()`.
- Free intermediate globalized array buffers after each broadcast chunk in
  `multislice.broadcast_one_replica_to_all` to prevent HBM retention across
  multi-chunk single-replica restores.

## [0.12.9] - 2026-11-02

### Added

- Add support to GCS Rapid Bucket.

### Changed

- `FileOptions.skip_sync_file_validations=True` (V0 and #v1) now checks for and
  removes an existing destination in the background directory-creation thread
  (with `create_directories_asynchronously=True`) instead of only skipping the
  checks. With `force=False` / `overwrite=False`, an existing destination would
  raise an exception when the save is awaited (e.g. `wait_until_finished()`).

### Fixed

- #v1 Preserve existing checkpoints when an overwrite is skipped by the save
  decision policy.

## [0.12.8] - 2026-10-20

### Added

- #v1 Add `logger` parameter to `v1.training.Checkpointer` and log
  `RestoreStepStatistics` in `load_checkpointables`.
- #v1 Add `delete` and `delete_async` free functions and
  `training.Checkpointer.delete` / `delete_async` for deleting an entire
  checkpoint or a single named checkpointable.
- #v1 Add `regulator_options` (`MemoryOptions.RegulatorOptions`) and
  `expected_surge_bytes` to `v1.options.MemoryOptions` for dynamic D2H transfer
  memory regulation.

### Fixed

- Consolidate GCS `kvstore` spec generation and support `gcs_grpc` with OCDBT
  `kvstack`.
- Fix `CheckpointManager.wait_until_finished()` to only accumulate
  `wait_for_prev_duration_secs` when called from the main thread.

## [0.12.7] - 2026-10-06

### Added

- CheckpointManager.save() with async_checkpointer will skip validating existing
  folder if `skip_sync_file_validations` is set to `True`.

## [0.12.6] - 2026-09-25

### Added

- #v1 Add `CheckpointLayout.AUTO` to detect the checkpoint layout from
  filesystem markers when loading.
- Add `v1.training.pathways.Snapshotter` to public API and docs, which provides
  a simple mechanism for scale-up/scale-down recovery with large-scale Pathways
  training.

## [0.12.5] - 2026-09-17

### Added

- Add `FileOptions.skip_sync_file_validations` to skip synchronized file
  validation during async checkpointing.

## [0.12.4] - 2026-08-12

### Fixed

- Fix Pathways colocated typed-key transport and post-restore reconstruction for JAX 0.10.2 / PRNGKeyArray.

## [0.12.3] - 2026-08-11

### Added

- Add `AtomicityOptions` and `AtomicityMode` (`AUTO`, `COMMIT_FILE`,
  `ATOMIC_RENAME`) to configure the checkpoint save atomicity protocol in
  both v0 and v1.
- Write `commit_success.txt` on all newly finalized checkpoints across all
  storage backends, enabling cross-backend reading compatibility.
- Add `allow_legacy_atomic_rename` option to `AtomicityOptions` to opt into
  legacy fallback validation when reading legacy `AtomicRename` checkpoints
  missing `commit_success.txt`.
- Add `multi_tier_checkpointing_backup_interval_steps` parameter

### Changed

- Deprecate `temporary_path_class` in `CheckpointManagerOptions` in favor of
  `atomicity_options` with `AtomicityMode`.

## [0.12.2] - 2026-07-30

### Added

- Reduce Memory Pressure from long held CPU buffers in Pathways MTC
- Support explicit devices for Pathways MTC init
- Avoid stale Pathways MTC worker dummy handles

### Changed

- #v1 Drive the safetensors load by the target sharding: each process reads
only the byte ranges its own devices need (coalesced under
`SafetensorsOptions.max_over_read_ratio`, picked per file from the planned
reads by default, fetched as concurrent ranged reads of
`SafetensorsOptions.read_chunk_bytes` each, bounded by
`MemoryOptions.read_concurrent_bytes`), replacing the transient-array
resharding load. Supports arbitrary shardings, including inner-dimension
partitions; a warning reports shardings whose fragmented byte layout forces
heavy over-read.

## [0.12.1] - 2026-06-24

### Added

- Support for `gcs_grpc` driver.
- #v1 Add stringent validation for state abstract and concrete leaf types.
- Update MTC w/ Pathways to Support Scale Elasticity.

## [0.12.0] - 2026-06-02

### Added

- Add `LatestDuration` preservation policy to support duration-based (TTL)
checkpoint retention.
- Add `EveryNStepsClosest` preservation policy, which preserves checkpoints at
  steps closest to multiples of `interval_steps`.
- Add `SerializationStatusCallback` for save operations to track transfer and
disk write events. While primarily intended as lightweight progress handles,
this callback system allows the potential to inject custom logic for
advanced monitoring and custom actions during checkpointing.

### Changed

- #v1 Rename `save/load_pytree` to `save/load`. Eliminate most user-facing
"pytree" terminology in favor of "state" as a more specific term.
Add `deprecations.py` for handling deprecated public functions.

### Fixed

- Fix Pathways MTC Colocated worker initialization and save/restore PyTree bugs.
- Fix bug where TensorStore transaction was never used, due to byte_limiter
always having a non-None value.

## [0.11.40] - 2026-05-18

### Removed

- #v1 Remove numpy and pytorch layouts, as these are insecure and not worth the
effort in maintaining. Safetensors is instead the recommended conversion case.
- #v1 Remove `LeafHandler` as a user-exposed layer (it remains as an internal layer).

### Added

- #v1 Allow a context to be default-configured for all `Checkpointer`
operations.
- #v1 Refactor Context to use a mutable namespace pattern. Introduces a new way
to configure Orbax checkpointing options using a mutable dot-notation style.

- Upgrade to TensorStore>=0.1.84 (and Python>=3.11 as a consequence.)

## [0.11.39] - 2026-05-06

### Added

- Tensorstore non-atomic file I/O locking on local/POSIX-compatible filesystems
to avoid unnecessary renames.
- Add loading source checkpoint with Pathways colocated-Python in Benchmark
suite.

## [0.11.38] - 2026-05-05

### Fixed

- moved grpcio-tools dep to project.optional-dependencies

## [0.11.37] - 2026-05-01

### Added

- Add colocated runtime helpers for Pathways MTC.
- #v1 Centralize `StorageOptions` into `ArrayOptions` and implement field-level
merging.
- Add Patch for Pathways CPU ids.
- Add sidecar MTC backend support
- Add Colocated Python Sidecar MTC Checkpoint Manager
- Add Colocated Python Orchestration handling
- #v1 Add `LeafHandler` as a `CheckpointableHandler`, so that ordinary PyTree
leaves can also be saved as individual checkpointables.
- Move MTC files to multi_tier_checkpointing and use local checkpoint engine

### Changed

- Reduced default OCDBT target file size from 2GiB to 400MiB for GCS paths.

## [0.11.36] - 2026-04-14

### Added

- #v1 Add auto loading functionality to `load_pytree` and `pytree_metadata`.

## [0.11.35] - 2026-04-13

### Added

- Add PyTorch DCP (Distributed Checkpoint) to the benchmark suite, with GCS
connector and fsspec options.
- Eliminate unadvertised flax dependency from tree/utils.

### Fixed

- #v1 Fix import path for `step` in `orbax.checkpoint.experimental.v1.path`.

## [0.11.34] - 2026-04-07

### Added

- #v1 Add `use_load_and_broadcast` option.
- #v1 #safetensors Implement `load_pytree_async`, allowed only for the
Safetensors format at the moment.
- #v1 Add `DeletionOptions` to configure V1 Checkpointer's checkpoint deletion
behavior.
- #v1 Add `cleanup_tmp_directories` setting to V1 Checkpointer to manage
temporary directory cleanup behavior.
- #v1 Add `lightweight_initialize` which allows skipping checkpoint step
metadata reading to improve initialization performance.
- #v1 Restructure memory-limiting options.
- #v1 Added compatibility testing to ensure v1 free functions can properly load
varying layouts of both v0 and v1 checkpoints.
- #v1 Add a `path` property to `CheckpointMetadata`.

### Removed

- #v1 Deleted `CompositeHandler` and refactored its functionality directly into
  `OrbaxLayout` internal handler resolution logic.

### Fixed

- Enforce the array shape and type check during Array restoration when
  `ArrayRestoreArgs.strict` is set but shape/dtype is not provided.
- On platforms where `uvloop` is not supported, fallback to `nest_asyncio`.

## [0.11.33] - 2026-02-17

### Added

- `uvloop` dependency for improved event loop performance
- Add option to disable for multi-tier checkpointing process id initialization

### Removed

- Removed `nest_asyncio` dependency and its usage, replacing it with `uvloop`
  and `asyncio.run_coroutine_threadsafe` to allow Orbax functions to be called
  from within async contexts. Stress testing indicates the new implementation
  could be ~5% slower due to overhead from starting and stopping the
  new thread

### Changed

- #v1 Make most V1 public concrete classes final.
- Allow restore+broadcast logic to not require a single-replica sharding
parameter, which is always constructed as a sharding over replica-local
devices anyway.
- Refactor `CheckpointLayout` splitting `load()` into `load_pytree()` and
`load_checkpointables()` each with their own dedicated loading logic
- Refactor v0 Pytree validation and metadata resolution and add `OrbaxV0Layout`
tests
- Refactor logic for handler resolution and loading checkpointables for
`OrbaxLayout` and `OrbaxV0Layout`, adding additional fallback capabilities for
non-standard checkpoint formats.

### Fixed

- #v1 Ensure `ArrayOptions.StorageOptions` are correctly propagated (previously
only the result of `PyTreeOptions.Saving.create_array_storage_options_fn` was
being propagated).

## [0.11.32] - 2026-01-20

### Changed

- #v1 Add a new implementation of async directory creation that starts the
operation entirely from the background thread rather than beginning it in the
main thread and carrying it into the background. Since the latter approach does
not play well with asyncio event loops, this approach is simpler to reason
about. It does have the disadvantage of slightly delaying async directory
creation scheduling, which may slow down background saving
(but not the blocking time). The change also improves the
`PathAwaitingCreation` interface so that any call to `await_creation` will
trigger creation if it has not already been started.
- Add new `OrbaxV0Layout` that will handle specific v0 checkpoint format logic.
- Add sharding fallback for target tree leaves in `StandardCheckpointHandler`
restore, removing sharding/topology warnings.

## [0.11.31] - 2025-12-11

### Added

- `use_ocdbt` property in PyTree metadata.
- Add more storage types into path.utils.get_storage_type()

### Changed

- Remove support for `jax.sharding.PmapSharding` from multihost dispatchers.
  `jax.sharding.PmapSharding` is deprecated as of JAX v0.8.1.

## [0.11.30] - 2025-11-26

### Fixed

- Roll back earlier change altering metadata format, which was observed to cause
breakages.

## [0.11.29] - 2025-11-25

### Fixed

- Fix `step_from_checkpoint_name` to allow the passed in checkpoint name to
  include an arbitrary `step_prefix` with any character(s) such as underscores.
- Fix CheckpointManager initial directory creation to use `file_options.path_permission_mode`.
- Fix using jax.eval_shape with StandardRestore

### Changed

- Validate checkpoints before writing merged OCDBT database using in-memory
  state, avoiding additional I/O to re-read metadata.
- add `support_format` to utils.to_shape_dtype_struct()
- Moved `register_pathways_handlers` to `ocp.pathways.register_type_handlers`.
- Replace usage of `get_json_tpec_read` and delegate functionality to new
  function `build_array_read_spec` which constructs and returns an
  `ArrayReadSpec`.

## [0.11.28] - 2025-11-06

### Added

- #v1 `Checkpointer.wait` method.
- Added `register_pathways_handlers` to `ocp.type_handlers`

## [0.11.27] - 2025-11-04

### Added

- #v1 Add Save option `enable_replica_parallel_separate_folder`
- #v1 Add Save option `min_slice_bytes_for_replica_parallel` and `max_replicas_for_replica_parallel`
- Add support for dispatchers in Jax Array Handlers.
- Add support to restore JAX random key with abstract representation such as
  `ShapeDtypeStruct`

### Changed

- #v1 Allow PyTree checkpointables to be automatically identified in
both `pytree_metadata` and `load_pytree`.

## [0.11.26] - 2025-10-22

### Added

- Added an option `use_compression` to `PyTreeCheckpointHandler` to
  control whether compression will be used. Default is kept `True`.
- v1 Added `ArrayOptions.Saving.use_compression` to control whether compression
  will be used. Default is kept `True`.
- Add `LocalPath` for testing process-local storage.
- Added new memory metrics into benchmark library
- Added `Dispatcher` interface with `ColocatedPythonDispatcher` implementations,
  enabling function execution on colocated CPU devices.
- Add `enable_replica_parallel_separate_folder` into type_handlers.ArrayHandler
  which will store replica data in separate folders.

### Changed

- #v1 Modify LeafHandler definitions so that `AbstractLeaf` or
`Type[AbstractLeaf]` are always accepted as valid abstract values.

## [0.11.25] - 2025-09-10

### Changed

- Move temporary path detection into `TemporaryPath` class. This class serves
as a natural place for encapsulating core temporary path detection logic.
- Simplify `find_step_path` logic by removing special casing for different
filesystems - instead depending on `TemporaryPath` to identify uncommitted
paths.
- Remove the `jax_pmap_no_rank_reduction=False` code path for
`utils.fully_replicated_host_local_array_to_global_array`.
`jax_pmap_no_rank_reduction=True` by default in JAX.
- Changed to minimum jax version requirement to v0.6.0

## [0.11.24] - 2025-08-28

### Added

- Add support to enable orbax internal metadata inside root metadata.

### Changed

- Broadcast max steps as well when using single_host_load_and_broadcast.
- Allow changing tensorstore backend through environment variable
  `TENSORSTORE_GCS_BACKEND`. The default is `gcs`. Utilizing `gcs_grpc` instead
  provides roughly double the GCS performance.

## [0.11.23] - 2025-08-18

### Added

- Add support for sharded loading from Safetensors checkpoints onto a JAX mesh.
- Ability to have unique per process signalling for directory creation.

## [0.11.22] - 2025-08-14

### Changed

- Allow ArrayMetadataStore to update existing metadatas.

### Added

- Orbax Emergency Checkpointer will now do single slice restore from persistent storage.

## [0.11.21] - 2025-08-07

### Fixed

- Fix incorrectly specified timeouts waiting for signals in background threads.
Decrease timeout to 60s.

### Changed

- #cleanup De-duplicate scattered implementations of async Path functions and
centralize definitions.

### Added

 - Add `metadata()` method for loading with SafeTensors checkpoint format.
Refactored `metadata/loading.py` to allow this change.
- Add options to control number of replicas and min bytes in replica-parallel.

## [0.11.20] - 2025-07-28

### Added

- Add support for loading SafeTensors checkpoints
- #v1 Add `is_orbax_checkpoint()` method for validation checks
- #v1 Add custom LeafHandler docs.
- #v1 Add leaves and abstract leaves validation before saving and loading.

### Changed

- Modify `loading.load_pytree()` method to automatically detect and handle
different formats
- #v1 Adjust v0/v1 compatibility with CheckpointLayout loading logic.
Require users to explicitly configure a layout if it is not Orbax.
- #v1 Update all V1 Codes work with V1 (De)SerializationParams and Metadata.
  Avoid mixing with V0 ones.
- #v1 Add LeafHandlerRegistry and make it as default for V1 codes
- #v1 Update LeafHandlerRegistry to work handler type only.

## [0.11.19] - 2025-07-08

### Added

- #v1 Add dummy `orbax.checkpoint` file to help identify checkpoints.
- #v1 Add StringLeafHandler

### Changed

- Additional fixes and temporary options for Cloud users.

## [0.11.18] - 2025-07-01

### Changed

- For JAX>=0.6.2, JAX layout.Layout renamed to layout.Format

## [0.11.17] - 2025-06-30

### Added

- #v1 Add `PreservationPolicy` support in Checkpointer.
- Fix rmtree behavior for GCS HNS enabled buckets.
- #v1 Update AbstractScalar as a simple `Type`

### Changed

- #v1 remove unnecessary warnings when leaf handlers are added into existing
type handler registry

## [0.11.16] - 2025-06-18

### Changed

- make sure the GitHub build.yml allow to install newer jax-version
- #v1 Modify saving code to eliminate cross-thread event loop sharing.

## [0.11.15] - 2025-06-13

### Changed

- #emergency-checkpoint Stop including barrier processes in barrier names. This
information should be redundant, since the barrier ID always corresponds 1:1
with the provided processes ('local_all_steps':
processes_excepting_primary_slice, 'find_complete_slice`: all_processes).
- #emergency-checkpoint Support a `keep_period` like the regular
`CheckpointManager`.
- #v1 Default using V1 LeafHandlers

## [0.11.14] - 2025-06-09

### Added

- #v1 Add metadata async write / read methods.
- #v1 Add `start_async_mkdir` that begins async directory creation and returns
a `PathAwaitingCreation`.
- #v1 Add ArrayLeafHandler.
- #v1 Add CompatibleTypeHandler to allow v1 ArrayLeafHandlers working with V0
  TypeHandlerRegistry.
- #v1 Add tests to cover v0 CheckpointManager->v1 Checkpointer migration use
 case.
- #v1 Add NumpyLeafHandler.
- #v1 Add NumpyLeafHandler into CompatibleTypeHandler.
- #v1 Add ScalarLeafHandler and it into CompatibleTypeHandler.

### Fixed

- Fix JAX random key restoration with StandardRestore.

### Changed

- #v1 Allow `load_pytree` to specify the checkpointable_name, with `pytree` as
 default value.
- #v1 Use an implementation of `load` independent of `v0.Checkpointer`.
- #v1 Use an implementation of `save` independent of `v0.Checkpointer`.
- #v1 Distinguish between `force` and `overwrite` save params.
- Enable `pinned_host_transfer` for GPU backend only.
- #perf Add/update logs with time logs for save paths.
- Simplify str of NameFormats.
- `LoadCheckpointFromOrbax()` expects correct `weight_names` and `weight_specs`.

## [0.11.13] - 2025-04-30

### Changed

- Support for `jax.sharding.PositionalSharding` has been removed since it has
  been deprecated in JAX and will be deleted in a future JAX release. Please
  use `jax.NamedSharding` instead.
- #v1 Reverse handler resolution order so that the most recently registered
handler is preferred when multiple handlers would do the job. This increases
convenience for users - if they are registering their own handlers then they
would want them to be preferred.

### Added

- #v1 Add `JsonHandler`.
- #v1 Add `training.Checkpointer`.
- #v1 Add checkpointables support for `training.Checkpointer`.
- `PartsOf` structure which holds a PyTree whose leaf nodes may be missing.
- #v1 Add compatibility tests for save-by-v0-load-by-v1 and also fix code.
- #v1 Enable v1 users to load v0 checkpoints without using contexts.
- #v1 Add `StatefulCheckpointable` and `GenericHandler`.

## [0.11.12] - 2025-04-09

### Added

- #v1 Add `checkpointables_metadata` function and simplify PyTree
metadata presentation.
- #v1 Add v1 to `orbax/checkpoint/__init__.py`.

## [0.11.11] - 2025-04-07

### Changed

- Asynchronous directory creation enabled by default.
- Remove `CheckpointInfo.is_locked` as it is not used anymore.

### Added

- #v1 Add metadata free functions.
- #v1 Add CheckpointableHandlerRegistry and handler resolution functions.
- #v1 Add `CompositeHandler`, similar to the current
`CompositeCheckpointHandler`, but different in the sense that it will not be
visible to the user and is solely a helper layer for save/load functions.
- #v1 Implement `save/load_checkpointables` in terms of V0 APIs. Resolve
handlers for checkpointables using V1 APIs.
- `ocp.PLACEHOLDER` for partial restoration.
- `tree_trim` utility function for matching PyTree structures.
- #v1 Add `ProtoHandler`.

### Changed

- Improve `NameFormat.find_all` performance using
 `single_host_load_and_broadcast` strategy.

## [0.11.10] - 2025-03-20

### Added

- Add `fallback_sharding` option to `StandardRestoreArgs` to support restoring
on different topologies easily.
- `Placeholder` value that can be used during `PyTreeCheckpointHandler` restoration to partially restore a PyTree.

### Fixed

- Fix pinned_host loading by ensuring `memory_kind` is carried through when creating in-memory buffers.

## [0.11.9] - 2025-03-17

### Added

- `ocp.tree.utils.tree_difference()` to compute differences between PyTrees.

### Changed

- Re-enable `replica_parallel` feature. This was previously disabled due to
performance concerns, but these have been identified as relating to the
`pinned_host_transfer` feature instead.
- #v1 Refactor `Context` and expand global options.
- #v1 Add `CheckpointMetadata` definitions.
- Enable `ArrayMetadata` persistence globally.
- #emergency-checkpoint Create root directory automatically.

## [0.11.8] - 2025-03-07

### Changed

- Set JAX version requirement back to >= 0.5.0.

## [0.11.7] - 2025-03-06

### Added

- V1: `PyTreeHandler`.
- V1: Introduce Context and its usage as a contextmanager.
- V1: Add `ArrayStorageOptions` to customize per-leaf saving behavior for
arrays (e.g. `dtype`).
- `PlaceholderHandler` type handler for partial restoration project. Placeholder
values will not be loaded during checkpoint restoration.

### Fixed

- Fix RESOURCE_EXHAUSTED while writing array_metadatas.
- Internal/external mirroring was temporarily broken and a few changes were not
pushed when intended (since 2-27). However, there are only a few such changes,
which are reflected in the CHANGELOG.
- Fix ReadTheDocs breakage and fix a number of formatting issues.
Refactor `orbax.checkpoint.logging` in service of this objective.

### Changed

- Improve `Cannot serialize host local jax.Array` error message.

### Added

- support saving and restoring jax.random.key() in PyTree.
- `CheckpointableHandler` for V1.
- Support single-slice checkpointing in `emergency.CheckpointManager`.

## [0.11.6] - 2025-02-20

### Added

- Allow concurrent CheckpointManager.save requests and wait_until_finished.
- `orbax.checkpoint.experimental.v1` code structure, particularly including core
types and save/load free functions.
- Introduce `AsyncResponse` in V1 library. This is not much different from
`ocp.Future`, but serves as a generic type representing a result from a
background task. It also incorporates typing, in contrast with its predecessor.

### Changed

- Move process_metadata to the checkpoint_num directory
- Updated default JAX version requirement to 0.5.0.

## [0.11.5] - 2025-02-10

### Fixed

- Enable OCDBT read coalescing for remote storage

### Added

- `ocp.metadata.get_step_metadata(path)` to public api.

## [0.11.4] - 2025-02-07

### Changed

- Updated orbax-checkpoint PyPI package to exclude tests.

### Fixed

- `AsyncCheckpointer` completion logging, to log on all hosts instead of just
the leader.

## [0.11.3] - 2025-02-06

### Changed

- Improve local file read by disabling OCDBT read coalescing

## [0.11.2] - 2025-02-04

### Added

- `custom_metadata` parameter to `Checkpointer.save()`,
`AsyncCheckpointer.save()`, and `CheckpointManager.save()`, which saves a custom
dict of user metadata to `StepMetadata`.

### Fixed

- Add a check to prevent zero-sized arrays from being saved. This behavior
already resulted in an error, but it was one that was difficult to parse.

## [0.11.1] - 2025-01-28

### Changed

- Add user-facing `TreeMetadata` object returned by
`PyTreeCheckpointHandler.metadata`. This object mimics an ordinary PyTree to
make the change unnoticeable to most users, but also has additional accessible
properties not included in any tree mapping operations.
- `Checkpointer.save()`, `AsyncCheckpointer.save()` also saves `StepMetadata`.
- Added Github actions CI testing using Python versions 3.10-3.13.
- Standardize naming of the "custom metadata" field (user-supplied metadata) as
`custom_metadata`.
- Add `SaveDecisionPolicy` to better encapsulate various options around choosing
whether or not to perform a save at a particular step.

### Added

- The ability to specify a custom `snapshot_dir` in `checkpoints_iterator`.
- `CommitFutureAwaitDirectorySignals`, `CommitFuture` and
`HandlerAwaitableSignal` for signalling between Checkpointing layers to enable
async directory creation.
- Added `AsyncOptions.create_directories_asynchronously` flag to enable creating
directories asynchronously.
- A policy that allows for checkpointing as often as possible, as long as a
save is not already in progress (continuous checkpointing).
- User-provided custom PyTree metadata.

### Fixed

- Fix a bug where snapshots are not released by `wait_for_new_checkpoint` when a
custom `snapshot_dir` is specified.
- Disable `raise_array_data_missing_error` in `PyTreeCheckpointHandler`
restoration code path.
- Partially revert `replica_parallel` feature, as performance regressions have
been observed. Note also that simply setting `use_replica_parallel=False` does
not fix the issue.
- Disable `enable_pinned_host_transfer` option as poor performance has been
observed.

## [0.11.0] - 2024-12-30

### Fixed

- Resolve default value of Handler.typestr if method missing.

### Added

- Add announcement for grain version compatibility. See
 https://github.com/google/orbax/issues/1456.


## [0.10.3] - 2024-12-19

### Added

- `HandlerTypeRegistry` that globally tracks all handler types, which will allow
`CompositeCheckpointHandler.metadata()` to retrieve item metadata by
default-constructing `CheckpointHandler`s when they're listed in the saved
`StepMetadata` but aren't found in the checkpoint.

### Fixed

- Ignore not-exists and not-dir errors while building step metadata in
 _StandardNameFormat.
- Fix `Self` import in `replicator_checkpoint_manager.py`.

### Changed

- Return `StepMetadata` from `CompositeCheckpointHandler.metadata()`.

## [0.10.2] - 2024-12-04

### Added
- Tests and documentation for `abstract_arrays`.
- [Experimental Feature] Support `empty NamedTuple` leaf when
 `PyTreeMetadataOptions.support_rich_types=true`.
 - Enable `replica_parallel` saving. Uses cache to avoid recomputing
`devices_indices_map` for arrays with identical shape/sharding.
- Add Layout support to args.StandardRestore
- [emergency checkpoint] Open-source emergency checkpointing integration test
script.

### Fixed
- Fix namedtuple empty value typestr when experimental support_rich_types is
 disabled again after enabling it.
- Fix metadata ser/deser of jax registered container nodes like flax.struct.
- [emergency checkpoint] Fix local restore by re-mapping device ids directly
instead of inferring them from how process indexes changed across restarts
with some false assumptions.
- Avoid duplicate reads of the same index when loading.
- Fixed a regression bug on restoration with custom Layout.

### Changed
- Coordination service now supports barrier reuse - eliminate some barrier name
complexity, including counters.


## [0.10.1] - 2024-11-22

### Added
- [emergency checkpoint] Add ReplicatorCheckpointManager implementation for
interoperating with replicator service provided by GKE (or theoretically,
any other similar service).

### Fixed
- Correct issue where emergency checkpoint debug logging was not OSS-ed.

## [0.10.0] - 2024-11-21

### Added
- Add `RootMetadata` and `StepMetadata` classes as ways for the user to
interface with checkpoint metadata at various levels.
- Add `root_metadata_serialization`, and `step_metadata_serialization` modules
that contain utilities to perform de/serialization for `RootMetadata` and
`StepMetadata`.
- `ReplicaSlice`/`ReplicaSlices` construct to facilitate saving replicated
arrays.
- Added restoring with custom jax.experimental.layout.Layout support
- Add experimental `PyTreeMetadataOptions` to manage rich types in pytree
 checkpoint metadata.
- Create a separate namespace package `orbax.checkpoint.testing` for exporting
 test objects.
- `replica_parallel` saving that allows arrays with replicated shards to be
saved cooperatively by multiple hosts.
- [Experimental Feature] Support `NamedTuple` and `Tuple` nodes in PyTree
 metadata.
- Add validation to prevent loading an array index that was never written to.
- Add logging to detect missing chunks to emergency checkpointing to facilitate
local checkpoint debugging.

### Changed
- Refactor metadata/tree_test.py and move common test types to
 `test_tree_utils.py` for better reusability.
- [emergency checkpoint] Break out mesh construction and process ID metadata
utils into a separate file.
- Rename `CheckpointMetadataStore` to `MetadataStore`, and change methods to
accept and return metadata as dictionaries.
- Move `Checkpointer` implementations to `_src`.
- Add/Update tests for `is_empty_or_leaf` and `is_empty_node`.
- Refactor and restructure constructs from `type_handlers.py` and `metadata`
 package to avoid circular dependencies.

## [0.9.1] - 2024-11-11

### Added
- Introduce `CheckpointManagerOptions.should_keep_fn` as an alternative to
 `CheckpointManagerOptions.keep_period`.

### Fixed
- Fix readthedoc build failures on source files in `_src`

## [0.9.0] - 2024-11-08

### Changed
- Create `Composite` class, which `CompositeArgs` now subclasses.
- Move `tree` to `_src`.
- Move `serialization` to `_src`.
- Move `type_handlers` to `_src/serialization`
- Add notes to Barrier error `XlaRuntimeError(DEADLINE_EXCEEDED)` with
 actionable info.
- Make `NameFormat.find_all` impls concurrent.
- Move `path` package under `_src` package.
- Updated readthedoc

### Fixed
- Emergency checkpoint: use JAX for global_max and combine multiple broadcasts
into one for `saved` bool broadcast. This should alleviate concerns about
broadcasting using the distributed system at large scale.
- Emergency checkpoint: compile broadcast function once at init.

### Fixed
- Fix emergency checkpointing issue arising when repeatedly restoring from a
local checkpoint. Process ID remapping may happen in different ways on
subsequent times, so we need to ensure new process metadata is saved with every
checkpoint, so we can recover the process ID mapping used to save that
checkpoint.

## [0.8.0] - 2024-10-29

### Fixed
- bytes_per_sec calculation needs different values for read and write.

### Added
- Add a `SaveArgs` option that allows disabling pinned host transfer on a
per-array basis. UPDATE: Modify `enable_pinned_host_transfer` option to be
provided once for the entire pytree, since it's not really reasonable to
customize this on a per-array level.

### Changed
- Rename `CheckpointManager._single_item` to `CheckpointManager._default_item`.
- Add `strict` option in `ArrayRestoreArgs`, defaulting to True. This prevents
arrays from being accidentally padded or truncated when restoring.
- Move `multihost` implementations to `_src`. Commonly used symbols are still
exported in the same way.
- Use `Fragments` for serialization.
- Set `AsyncOptions.timeout_secs` default value to 10 minutes.
- De-duplicate `get_ts_context` usages and move to ts_utils.
- Move `logging` to `_src`.
- Move `metadata` to `_src`.

## [0.7.0] - 2024-10-07

### Removed
- Support for Python 3.9.

### Changed
- Modernize type annotations using `from __future__ import annotations`.
- Adjust `CompositeCheckpointHandler` behavior for unregistered items and empty
  `args`. Now, `metadata` only returns entries for which an item actually
  exists in the checkpoint. `restore` will raise an error if a requested item
  does not exist, and will attempt to restore all existing items if empty `args`
  are provided.
- Allow registering an item in `DefaultCheckpointHandlerRegistry` without
  providing the actual handler, as long as the provided args correspond to a
  globally registered handler. This allows for slightly reduced verbosity if we
  just want to ensure an association between an item name and args/handler.
- Refactor to extract a separate module, `asyncio_utils`, for asyncio helper
 functions from `path/async_utils` module.
- Rename `CheckpointMetadata` to `StepMetadata`.

### Added
- Support nested `asyncio.run` with `nest_asyncio` library.
- Support empty tuple values in checkpointable params.


## [0.6.4] - 2024-09-17

### Fixed
- Return empty dict (instead of None) as metadata for *empty* Mapping typed
 unregistered types.
- Restore to user mesh after emergency checkpoint local restoration.

 ### Changed
- Removed `write_chunk_shape` and `read_chunk_shape` from `SaveArgs`.
- Rename `is_supported_empty_aggregation_type` and
  `is_supported_aggregation_type` functions.
- Adjust `CompositeCheckpointHandler` behavior for unregistered items and empty
  `args`. Now, `metadata` only returns entries for which an item actually
  exists in the checkpoint. `restore` will raise an error if a requested item
  does not exist, and will attempt to restore all existing items if empty `args`
  are provided.
- Use `CheckpointHandlerRegistry` when `CheckpointManager` is
  default-constructed, e.g. `CheckpointManager(directory)`. Previously this
  usage pattern would default to single-item mode, but the new behavior will
  default to lazy initialization. The change should be a no-op for existing
  users.


## [0.6.3] - 2024-09-10

## [0.6.2] - 2024-09-10

### Added
- Support for `replica_axis_index = 0,1` in `broadcast_one_replica_to_all`.

### Fixed
- Only allow main-thread to reset Save Finalize error.
- Allow Orbax save to run from a non-main thread but continue to support
 concurrent access to wait_until_finished().

### Changed
- Refactor `merge_ocdbt_per_process_files()` to return explicitly without
 merging if none of the child subdir names match `ocdbt.process_` pattern.
- Moved `_choose_chunk_shape` from `type_handlers.py` to a new internal module.

### Added
- Validate merged and saved checkpoint params by comparing it against its
 `.zarray` counterpart.
- Added private utilities to work with array fragments (`_src/arrays`).
- Log `orbax-checkpoint version` when Checkpointer instances are created.
- NamedShardingMetadata includes full device mesh which will be used for
  restoration when sharding in restore_args is not provided.

## [0.6.1] - 2024-08-22

### Added
- Common public types to annotate pytrees.
- Add utils that act as a heuristic for detecting standard Orbax checkpoints.
- Add memory-based rate limiting support during save.
- Metrics to track bytes/sec during save and restore.
- Added `handler_registration.HandlerRegistry` to store custom mappings between
  checkpointable items and checkpoint args to a checkpoint handler.
- Added `handler_registration.HandlerRegistry` argument to
  `CompositeCheckpointhandler`. This replaces the `item_names` and
  `items_and_handlers` arguments for configuring items and handlers.
- Added `handler_registration.HandlerRegistry` argument to
  `CheckpointManager`. This replaces the `checkpointers`, `item_names` and
  `items_and_handlers` arguments for configuring items and handlers.
- Raise error if `AsyncOptions.post_finalization_callback` is given but
 `CheckpointManager._checkpinter` is not async.
- Add Tensorstore memory debug logs when debug message is turned on, eg.
  `--vmodule=type_handlers=1`.


## [0.6.0] - 2024-08-19

### Fixed
- Fix callsites of handler.async_save to handle returned None.

### Changed
- Improve logging by adding jax_process, error logs in threads and more...
- Improvements to blocking save time, as a result of moving file open operations
into the background.
- Consolidate usages of `MultiprocessingOptions` and `AsyncOptions`.
- Formalize `StandardCheckpointer` as an `AsyncCheckpointer` that doesn't
require a `CheckpointArgs` object, and instead allows directly passing the
state and extra args (breaking change).
- Add log messages to improve debugging with jax process and threads.
- Improve logging to turn on DEBUG log per source file.
- Update bytes/sec metrics to be per-host.
- Parallelize many directory creations using asyncio. Also reduce the number
of `asyncio.run` calls by moving `async` functions higher in the stack.
- Allow CheckpointManager.wait_until_finished to be called concurrently.

### Added
- Add utils that act as a heuristic for detecting standard Orbax checkpoints.
- Add memory-based rate limiting support during save.
- Metrics to track bytes/sec during save and restore.

### Removed
- Preliminary concurrent creation of parameter directories from
`PyTreeCheckpointHandler` (in non-OCDBT case).


## [0.5.23] - 2024-07-26

### Changed
- In `CheckpointManager.restore`, allow specifying `step=None`, which
automatically restores from latest.
- Emergency checkpointing bug-fixes for CPU backend.

## [0.5.22] - 2024-07-19

### Changed
- Move `get_param_names` to tree utils.
- Move all work for `_write_metadata_file` into a background thread to avoid
O(n) computation in building metadata.

### Fixed
- Adjust user metadata construction so that older checkpoints with some values
in the msgpack file can still return metadata (though the metadata for these
entries will not return information about array properties).

## [0.5.21] - 2024-07-12

### Added
- Rolled forward change to improve TensorStore I/O efficiency.
- Memory efficient broadcasting from one model replica to others.

### Changed
- Allow one directory creation request per item rather than 1 per item per host.
- Make atomicity logic configurable, and encapsulate it within a class.

### Fixed
- Refactor ts.Context usage to be per-operation (save/restore) rather than a
  global object. This helps fix edge cases where a user repeatedly overwrites
  a single checkpoint.
- Move module-level counters to one place for greater compartmentalization.
  Add logic to the barrier-compatible test fixture that allows each test case to
  have its own module-level counter, to avoid problems that arise when
  multiprocess tests run in inconsistent orders.
- Ensure D2H transfers are parallelized.

## [0.5.20] - 2024-06-20

### Added
- Fork JAX serialization library into orbax/checkpoint.

## [0.5.19] - 2024-06-20

### Fixed
- updated required Jax version to fix PY3.9 build

## [0.5.18] - 2024-06-20

### Fixed

- Earlier change relying on a flag that was not available in all environments.

## [0.5.17] - 2024-06-18

### Fixed
- Rolled back change in previous release to improve TensorStore I/O efficiency.
  This change caused some unexpected failures on certain storage systems.
- Add memory-based rate limiting support during save.

## [0.5.16] - 2024-06-11

### Added
- Checkpoint format guide for RTD page.

### Changed
- Modify `_write_metadata_file` to Async.
- Added `tree` package to contain tree-related utilities.
- Improve TensorStore I/O efficiency through use of TensorStore
  transactions for the OCDBT storage format, and specify the new
  `can_reference_source_data_indefinitely=True` option to avoid a redundant copy
  when writing into the TensorStore chunk cache.
- Stop writing msgpack file for new checkpoints and update empty nodes handling
so that it no longer depends on this file.

## [0.5.15] - 2024-05-31

### Added
- Introduce `FileOptions` as CheckpointManagerOptions attribute.
- Support non blocking CheckpointMetadataStore.write.

### Fixed
- Deadlock observed when using multiple AsyncCheckpointers at once.

## [0.5.14] - 2024-05-23

### Changed
- Delegate to BasePyTreeCheckpointHandler rather than inheriting from it.

## [0.5.13] - 2024-05-23

### Changed
- Emergency checkpointing bug-fixes

## [0.5.12] - 2024-05-23

### Added
- Introduce `should_save_fn` in `OrbaxCheckpointManagerOptions`.
- Introduce `StepAlreadyExistsError` to be raised on save with existing step.

### Changed
- Modify `JsonCheckpointHandler` to Async.

### Fixed
- Fix empty metadata file error: Expecting value: line 1 column 1 (char 0)


## [0.5.11] - 2024-05-10

### Added
- Implement restoration in emergency.CheckpointManager.
- Separate `metadata` package to encapsulate metadata-related utils and
constructs.
- Add step utils to get metadata of latest checkpoint and from checkpoint path.
- Support checkpoint metadata at step level.
- Use checkpoint metadata module to store commit timestamp.

### Changed
- In `checkpoints_iterator`/`wait_for_new_checkpoint`, ensure that if steps are
present, they will be yielded even if `timeout_fn` already returns True.
- Refactor and move path and step utils to new path/utils and step modules
 respectively.
- Refactor Tensorstore-related codes in type_handlers.py.
- Update `NameFormat.find_step` logic to exclude uncommitted checkpoints.
- Abstract `jax.process_index` into `multihost.process_index`.
- Factor out core PyTree checkpointing logic into a
`PyTreeCheckpointHandlerImpl` class.
- Use unique count instead of timestamp in tmp directory construction.
- Tidy up `NameFormat` API: remove `build_metadata` and `find_metadata` methods
  from the public API.

### Removed
- `ocdbt_merge` option and unused `restore_with_serialized_types` option from
`PyTreeCheckpointHandler`.
- OCDBT coordinator code. These functions are no longer needed.
- `write_tree_metadata` option, as there is no real reason to disable this now.

## [0.5.10] - 2024-04-22

### Added
- Add path package to export symbols, also add Step rst docs.
- Create composite step `NameFormat`.
- Docs on working with PyTrees/arrays.

### Changed
- Improve step lookup error message by adding expected names to it.
- Error messages when sharding is not specified.
- For `broadcast_one_replica_to_all`, delete input arrays as soon as possible to
conserve memory.

### Fixed
- Added timeout_fn arg to `wait_for_new_checkpoint` and
`_wait_for_new_checkpoint`

## [0.5.9] - 2024-04-02

### Fixed
- Support for Python 3.9

## [0.5.8] - 2024-04-02

## Added
- Add CheckpointManagerOptions.enable_background_delete to avoid blocking
  the manager.save() code path
- `broadcast_one_to_some` function.
- Allow running Orbax code on a subset of processes.
Note that this currently does not work on async code.
- Add `SingleReplicaArrayRestoreArgs.primary_replica_index` to select which
replica to load checkpoint and broadcast when `SingleReplicaArrayHandler` is
used.

### Changed
- CheckpointManager is defined as a ContextManager directly
- `checkpoint_manager_context` is deprecated
- Checkpointer is defined as a ContextManager directly
- `checkpointer_context` is deprecated
- AsyncCheckpointer is defined as a ContextManager directly
- `async_checkpointer_context` is deprecated
- Refactored to create `multihost_utils` module.
- Remove unnecessary barriers in CheckpointHandlers.

## [0.5.7] - 2024-03-20

### Added
- Added Zarr3 support for numpy array
- Added PyTreeSaveArgs.ocdbt_target_data_file_size to control the
  target_data_file_size when OCDBT is enabled
- Expanded skeleton of `emergency.CheckpointManager`.

### Fixed
- Fix TypeHandler Registry errors for `empty ([], {}, None)` values with
 `SaveArgs(aggregate=False)`.

## [0.5.6] - 2024-03-14

### Added
- Add new `step` module with step naming and query support.
- Add new option `enable_background_delete` to CheckpointManager so that
 old checkpoints can be deleted in the background.

### Changed
- Use step `NameFormat` and `StandardNameFormat` in Orbax `CheckpointManager`,
 `utils` and `checkpoint_utils` modules.

## [0.5.5] - 2024-03-11

## Fixed
- Add JAX version guards to changes that require newer version of JAX

## [0.5.4] - 2024-03-08

### Fixed
- Issue in which `CompositeCheckpointHandler` would create item directories
repeatedly in parallel, resulting in multiple requests per host, for every host.

### Changed
- Log `SaveArgs.aggregate` deprecation warning message once in 12 hours.
- If CheckpointManagerOptions.read_only=True then automatically reset "write"
 options (instead of raising error).
- Modify `create_empty` to be `erase_and_create_empty` instead to make its
potential dangers a bit more apparent.

### Added
- Single replica broadcasting when training on multiple hosts/pods. By default,
replica zero along the first axis dimension reads the checkpoint then broadcasts
to other replicas.
- Added experimental_emergency_checkpoint
- `ShardingMetadata` class that represents `jax.sharding.Sharding` properties but does not require accessing real devices.

## [0.5.3] - 2024-02-05

### Fixed
- Fix broken logging issue.

### Added
- Add `reload` method in `CheckpointManager` which resets internal properties.
- Add checkpoint announcements RTD page.

### Changed
- Deprecate `read` option in `all_steps`.
- Deprecate `SaveArgs.aggregate`.
- Update copyright to use 2024. Also, allow notebook cells to continue if last
 cell raises error.
- Improve RTD by using `ocp.utils.to_shape_dtype_struct` instead of `jax.eval_shape`.

## [0.5.2] - 2024-01-26

### Fixed
- Ensure timeout passed via `AsyncCheckpointer` in `CheckpointManager` is
propagated, for legacy compatibility.
- Modified sharding file writes to use `tensorstore.Transaction` due to recent
tensorstore change. This resolves a slowdown in save speed recently observed.

### Added
- Add documentation associated with `item_handlers`, the new arguments
 introduced in `CheckpointManager` constructor.

### Changed
- Update documentation of the new `CheckpointArgs` based `CheckpointHandler` API.


## [0.5.1] - 2024-01-19

### Fixed
- Stop blocking on previous save when `should_save` is False.

### Added
- Expose `AsyncOptions` for `CheckpointManager` users.
- Introduce item_handlers to CheckpointManager ctor to allow configurable
 Handler setup.
- Add JaxRandomKeyCheckpointHandler to store Jax random key generated from
jax.random.key() or jax.random.PRNGKey()
- Add NumpyRandomKeyCheckpointHandler to store Numpy random state from
numpy.random.get_state()

## [0.5.0] - 2024-01-16

### Added
- Deprecation warning for users of the old `CheckpointManager` API.
- `CheckpointManager` API migration guide.
- New backwards-compatible API for `CheckpointManager` making use of
`CheckpointArgs` and `CompositeCheckpointHandler`.
- Documentation for new APIs.

### Changed
- Provide better support for custom `CheckpointHandler`s without registered
`CheckpointArgs` by providing a wrapper `CheckpointHandler` as a fallback. This
class is introduced for backwards compatibility, and will eventually be removed.

## [0.4.8] - 2023-12-14

### Added
- New parameter `chunk_byte_size` in `SaveArgs`.  A convenient way to choose
the write and read chunk shapes using Zarr3.

### Fixed
- Issues interpreting `ValueMetadata` in `construct_restore_args`.

## [0.4.7] - 2023-12-07

### Fixed
- Refactor bad `wait_until_finished` design in `CheckpointManager` where
`wait_until_finished` would try to join a thread, which itself called
`wait_until_finished`.

## [0.4.6] - 2023-12-06

### Added
- `CompositeCheckpointHandler` API. This will soon replace `CheckpointManager`'s
handling of distinct items, and allows users to work with separate items at the
`Checkpointer` layer.

### Changed
- `use_ocdbt` `PyTreeCheckpointHandler` option is no longer kept as a mutable
global state on type handlers and is now passed around with the state to save or
restore.

### Fixed
- Bug arising when an error occurs in the background thread, and we try to
remove a non-existent checkpoint from `_interval_preserved_checkpoints` in
`CheckpointManager`.

## [0.4.5] - 2023-12-04

### Added
- Zarr Version 3 allowing custom write and read chunk configurations

## [0.4.4] - 2023-11-29

### Fixed
- Bug where errors in the background thread of `AsyncCheckpointer` would not be
raised in `CheckpointManager`, causing later errors when trying to remove non-
existent checkpoints.

### Added
- Support for `CheckpointArgs` in core `CheckpointHandler` implementations.
Allowed specifying either `CheckpointArgs` or keyword args in `Checkpointer`.
- Introduce CheckpointManagerOptions.read_only to control save/delete behaviors.

### Changed
- Use `json` directly instead of `JsonCheckpointHandler` to write and read
`PyTreeCheckpointHandler`'s metadata.
- Enable OCDBT-Merge by default

## [0.4.3] - 2023-11-17

### Added
- Introduce CheckpointManagerOptions.todelete_subdir option to rename deletable dirs.
- Support jax.sharding.SingleDeviceSharding in self-describing PyTree checkpoints.
- `name` and `directory` properties in value `Metadata`.
- Introduce AbstractCheckpointManager protocol for the already existing
 CheckpointManager concrete class.

### Changed
- Turn on self-describing PyTree checkpoints by default.
- `CheckpointArgs` arguments for save and restore in `StandardCheckpointHandler`
and `PyTreeCheckpointHandler`.
- Return empty dict if the CheckpointManager level metadata is not available.
Currently it raises error due to missing metadata dir.
- Remove unfinalized checkpoint directory from previous runs for GCS.

## [0.4.2] - 2023-10-03

### Added
- Custom `finalize` callback for `CheckpointHandler`.
- Merge/finalize logic for Tensorstore when using OCDBT driver.

### Changed
- Barrier synchronization in `AsyncCheckpointer` refactored to allow plugging in
alternative implementations.
- Added `parent_dir` under `ParamInfo` and modified sharding file to be saved
under `ParamInfo.parent_dir`.
- In `all_steps`, minimize disk queries on non-leader processes.
- Put `all_steps` load on single host and broadcast feature behind an option that defaults to False.
- Rename StandardCheckpointHandler.save/restore named arg, 'state' to 'item'.

### Removed
- OCDBT coordinator.

## [0.4.1] - 2023-09-28

### Added
- `CompositeCheckpointHandler`
- `CheckpointArgs`

### Changed
- Forked `AsyncManager` into Orbax and replaced `AsyncCheckpointer`'s
inheritance from it with composition for easier customization.

## [0.4.0] - 2023-09-20

### Added
- Added support for automatically inferring sharding if not provided by
`RestoreArgs`.

### Fixed
- Fix sync error with removing old checkpoints.
- Fix missing checkpoint benchmarks images in RTD page.
https://orbax.readthedocs.io/en/latest/optimized_checkpointing.html#introducing-ocdbt

### Changed
- Use `nest_asyncio` by default. This allows users to make calls to orbax from
within `async` functions.
- Modified `StringHandler` serialization and deserialization to use Tensorstore
Json driver for async file reads and writes.
- Marked `transform_utils` as deprecated.
- Change `PytreeCheckpointHandler`'s parameter `use_ocdbt` default to `True`
- Modified sharding property in value_metadata to
`jax.sharding.Sharding`

## [0.3.5] - 2023-08-17

### Fixed
- User metadata when dealing with empty nodes that follow non-empty nodes in a
list.

### Changed
- Modify `_get_user_metadata` to exclude empty nodes.

### Fixed
- Fix GCS issue where an error would be encountered when trying to save a step
with the same number as an existing tmp directory. This scenario arises when
restarting after preemption, without enabling `cleanup_tmp_directories`
in `CheckpointManager`.
- Fix `create_coordinator_server_and_context()` breaking old codes that expect it to return a tuple.  The function also prints a deprecation warning.

## [0.3.4] - 2023-08-15

### Added
- `StandardCheckpointHandler`.

## [0.3.3] - 2023-08-12

### Fixed
- Fix concurrency issue when `are_locked` check lags behind checkpoint deletion.

## [0.3.2] - 2023-08-01

### Added
- Fully self-describing PyTree checkpoints with type information, stored in
metadata using JSON format (not currently enabled by default).
- PyTree leaf metadata returned by `metadata` function (dependent on the
above.)

### Fixed
- Correctly set TYPESTR_REGISTRY, to account for OCDBT option.

### Removed
- Deprecated `restore_args_from_target` function.


## [0.3.1] - 2023-07-27

### Added
- Option to not port `global_shape` to `ArrayRestoreArgs`.

### Removed
- Protobuf metadata saved by PyTreeCheckpointHandler.

## [0.3.0] - 2023-07-24

### Added
- `close` method for Checkpointer and CheckpointHandler.
- Context manager helper functions for Checkpointer and CheckpointManager.
- Protobuf metadata saved by PyTreeCheckpointHandler.

### Changed
- Allow calling `create_coordinator_server_and_context` without an initialized
JAX coordinator server and create TS metadata for numpy arrays on a single process.
- Refactor TypeHandler to operate over batches of values, rather than individual ones.
- Removed support for lazy restoration. Supported via transformations.

## [0.2.6] - 2023-06-28

### Added
- ProtoCheckpointHandler.

### Fixed
- Fix issue with `multi_value_fn` in restoration where an input value could be
loaded many times unnecessarily.
- Eliminates hosts sync on background thread and fixes issue with reading
lockfile before checkpoint is finalized.
- Fix unlocking function, which may fail if there are multiple evaluators
running concurrently.

## [0.2.6] - 2023-06-16

### Added
- Locking mechanism for `checkpoints_iterator` to prevent checkpoints from
being cleaned up by a `CheckpointManager` in another process while the are being
read.
- Allow saving the aggregated file asynchronously.

### Changed
- Slightly different behavior for `wait_for_new_checkpoint`, allowing it to
wait until a certain checkpoint, rather than strictly after a given step.
- Allow value_fn and multi_value_fn to accept RestoreArgs as an argument when they are used during restore, so that the user may customize the returned value based on what is requested by RestoreArgs.

### Fixed
- Support creating sharded array when ArrayRestoreArgs is passed and the value
was originally aggregated.

## [0.2.5] - 2023-06-09

### Added
- Support `max_to_keep=0`.
- Support for PyTree keys with '/' (à la Haiku).

### Fixed
- GCS error when `cleanup_tmp_directories=False` which caused an internal
assertion to be raised when saving over an existing temporary directory.

## [0.2.4] - 2023-06-01

### Added

- `merge_trees` function in `transform_utils`.

### Changed
- Explicit Python version support for 3.9, 3.10, 3.11
- Raise ValueError when trying to save jax.Array to the aggregate file if it is
not fully replicated.


## [0.2.3] - 2023-05-12

### Added

- Raise error message when the user tries to save host local arrays that are
typically obtained using pmap.

## [0.2.2] - 2023-05-08

### Added
- Option to allow users to disable automatic temporary directory cleanup upon
CheckpointManager initialization.
- Error message when metadata file ('.zarray') is missing.
- `reached_preemption` function to allow the user to detect if a preemption signal has been received.

### Changed
- Set `create` option to True by default.

### Fixed
- Msgpack encoding of tuples.

## [0.2.1] - 2023-04-14

### Fixed
- Asyncio issue affecting python<=3.9.

## [0.2.0] - 2023-04-10

### Added
- Tensorstore options to improve OCDBT performance.
- Add support for `value_fn` transformations during restore.
- Support for `multi_value_fn` transformations during restore.

### Changed
- Reworked transformations logic in restore to happen in a more intuitive order,
with lazy loading to avoid materializing unnecessary arrays.

### Fixed
- Slow repeated calls to check whether a checkpoint is OCDBT format or not.

## [0.1.8] - 2023-03-31

### Changed
- Increased minimum tensorstore version to what's needed for OCDBT.

## [0.1.7] - 2023-03-28

### Added
- `orbax-checkpoint` is introduced, a namespace package under `orbax`. Importing
this package takes the form `import orbax.checkpoint` or 'from orbax import
checkpoint`.
- Support for OCDBT driver in Tensorstore.

## [0.1.6] - 2023-03-22

### Fixed
- Small bug fixes.

## [0.1.5] - 2023-03-17

### Added
- Use a more precise timestamp when generating temporary directory names to
permit more than one concurrent checkpointing attempt per second.
- Automatic import of nest_asyncio.

## [0.1.4] - 2023-03-15

### Added
- Support for generic transformation function in PyTreeCheckpointHandler.
- Support n-digit checkpoint step format.

### Fixed
- Eliminate Flax dependency to fix circular dependency problem.

## [0.1.3] - 2023-03-03

### Added
- `sharding` option on `ArrayRestoreArgs

## [0.1.2] - 2023-02-17

### Added
- Add "standard user recipe" to documentation.
- Add unit tests using mock to simulate preemption.
- Logging to increase transparency around why checkpoints are kept vs. deleted.
- Expand on uses of restore_args in colab.
- Expose utils_test.
- Add msgpack_utils to move toward eliminating Flax dependency.
- CheckpointManager starts a background thread to finalize checkpoints so that
checkpoints are finalized as soon as possible in async case.

### Changed
- Remove CheckpointManager update API.
- Remove support for deprecated GDA.
- Add tmp suffix on step directory creation in CheckpointManager.save.

### Fixed
- Preemption when using keep_time_interval caused the most recent steps before
preemption to be kept, despite not falling on the keep time interval.

## [0.1.1] - 2023-01-30

### Added
- A util function that constructs restore_args from a target PyTree.
- CheckpointManager `delete` API, which allows deleting an existing step.
- Made dev dependencies optional to minimize import overhead.

### Changed
- Refactored higher-level utils in checkpoint_utils, which provides
user-convenience functions.
- Guard option to create top-level directory behind `create` option.
- Remove support for Python 3.7.

## [0.1.0] - 2023-01-04

### Added

- Check for metric file in addition to item directory in CheckpointManager.
- Additional logs to indicate save/restore completion.
- Support for None leaves in PyTree save/restore.
- ArrayCheckpointHandler for individual arrays/scalars.
- `read: bool` option on all_steps to force read from storage location instead
of using cached steps.
- Simplified "Getting Started" section in the docs.
- CheckpointManager creates the top level directory if it does not yet exist.
- Write msgpack bytes asynchronously.

### Changed
- Removed some unused test_utils methods for filtering empty nodes.
- Update docs on `PyTreeCheckpointHandler`.
- Removed unneeded AbstractCheckpointManager.

### Fixed

- Usage of bytes_limiter to prevent too many bytes from being read during a
single restore call.
- Temp checkpoint cleanup when using a step prefix (i.e. 'checkpoint_0').

## [0.0.23] - 2022-12-08

### Added

- Option to customize metadata file name for Tensorstore.

### Fixed

- Restore failure on GCS due to misidentification of checkpoint as
"not finalized".

## [0.0.22] - 2022-12-05

### Added

- Added CHANGELOG.md for version updates (additions and changes), ingested by
auto-publish functionality.

## [0.0.21] - 2022-12-05

### Changed

- Fix mistaken usages of placeholder "AGGREGATED" where "NOT-AGGREGATED" would
be more appropriate. Ensure backwards compatibility is maintained.
