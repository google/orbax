# Orbax v0 to v1 Checkpointer (Managed) Migration

This guide provides an overview of the Orbax v1 configuration model for
`ocp.training.Checkpointer` and a detailed mapping from v0 `CheckpointManager`
and `CheckpointManagerOptions`.

For standalone save, load, metadata, and deletion functions, checkpoint
layouts, and storage options, see
[Orbax v0 to v1 Free-Function Migration][free-migration]. For `Context`
scoping and inheritance, see the [Context Guide][context-guide].

---

## 1. Before & After: Migration Example

Migrating from `CheckpointManager` (v0) to `Checkpointer` (v1) means moving
away from the `CheckpointManagerOptions` dataclass.

### Before: CheckpointManager (v0)

```python
from orbax.checkpoint import (
    AsyncOptions,
    CheckpointManager,
    CheckpointManagerOptions,
    PyTreeCheckpointer,
)

options = CheckpointManagerOptions(
    save_interval_steps=10,
    max_to_keep=5,
    step_prefix='test_run',
    async_options=AsyncOptions(timeout_secs=60),
    lightweight_initialize=True,
    cleanup_tmp_directories=True,
)

manager = CheckpointManager(
    directory,
    {'params': PyTreeCheckpointer(), 'state': PyTreeCheckpointer()},
    options=options,
)

# Save & Restore
manager.save(step, {'params': params, 'state': state})
restored = manager.restore(step)
params, state = restored['params'], restored['state']
```

### After: Checkpointer (v1)

```python
from orbax.checkpoint import v1 as ocp

# 1. Environment/IO settings go in Context.
context = ocp.Context()
context.asynchronous.timeout_secs = 60

save_policies = ocp.training.save_decision_policies
# 2. Logic & Lifecycle settings are passed to the Checkpointer constructor.
# v0 CheckpointManagerOptions(save_interval_steps=10) implicitly enabled
# PreemptionCheckpointingPolicy() and InitialSavePolicy() alongside the interval.
with ocp.training.Checkpointer(
    directory,
    context=context,
    save_decision_policy=save_policies.AnySavePolicy([
        save_policies.FixedIntervalPolicy(interval=10),
        save_policies.PreemptionCheckpointingPolicy(),
        save_policies.InitialSavePolicy(),
    ]),
    preservation_policy=ocp.training.preservation_policies.LatestN(n=5),
    step_name_format=ocp.path.step.standard_name_format(
        step_prefix='test_run'
    ),
    lightweight_initialize=True,
    cleanup_tmp_directories=True,
) as ckptr:
  # Save
  ckptr.save_checkpointables(step, {'params': params, 'state': state})

  # Restore (using 'abstract_checkpointables' to define structure/sharding)
  restored = ckptr.load_checkpointables(
      step,
      abstract_checkpointables={'params': params, 'state': state},
  )
  params, state = restored['params'], restored['state']
```

---

## 2. Orbax v1 Configuration Overview

Orbax v1 moves away from the monolithic `CheckpointManagerOptions` in favor of
a modular approach where configuration is split between the `Checkpointer`
constructor and `ocp.Context`.

### Why the Change?

The v1 model is designed for **separation of concerns** and **explicitness**:

- **Separation of Logic from Environment**: High-level training logic (when to
  save, what to keep) is handled by the `Checkpointer` constructor, while
  environmental/IO settings (multiprocessing, async timeouts) are isolated in
  the `Context`.
- **Modularity**: Policy and Option objects make it easier to test and reuse
  specific behaviors independently.

### 2.1 The Checkpointer Constructor

The `Checkpointer` is the primary object used in your training loop. It accepts
high-level behavior policies and basic training session settings:

- **save_decision_policy**: Determines when a checkpoint should be saved (e.g.,
  at fixed intervals, during preemption). Use policies from
  `ocp.training.save_decision_policies`.
- **preservation_policy**: Determines which historical checkpoints to keep
  (e.g., latest N, every N steps). Use policies from
  `ocp.training.preservation_policies`.
- **step_name_format**: Defines the naming convention for step directories
  (e.g., simple integer, prefixed). Use Name Format from `ocp.path.step`.
- **custom_metadata**: A JSON dictionary for root-level metadata relevant to
  the entire sequence.

### 2.2 The Orbax Context

Environment-specific and detailed I/O settings are managed via `ocp.Context`.
This allows you to set configuration once for a training task without passing
it through every call.

The `Context` is composed of several specialized option namespaces:

- **`ctx.file`**: Parameters for creating and managing checkpoint directories
  and files (e.g., permissions and custom path implementations).
- **`ctx.atomicity`**: Atomic commit behavior for saves.
- **`ctx.deletion`**: Checkpoint deletion behavior.
- **`ctx.asynchronous`**: Asynchronous saving, including timeouts and
  post-finalization callbacks.
- **`ctx.multiprocessing`**: Multiprocessing behavior, such as designating the
  primary host and identifying active process subsets.
- **Component-specific options** (`ctx.pytree`, `ctx.array`, `ctx.memory`):
  Storage formats, dtypes, and concurrent I/O limits. See
  [Free-Function Migration][free-migration].
- **`ctx.pathways`**: Pathways-specific saving and loading implementations.

---

## 3. CheckpointManager to Checkpointer Method Mapping

Single-tree `ckptr.save` and `ckptr.load` default `checkpointable_name` to
`'state'` (unlike free `ocp.load`, `ckptr.load` does not use `AUTO` discovery).
In v0, single-item `CheckpointManager` (using non-`Composite` args or a single
`Checkpointer`/`CheckpointHandler`) wrote under `<step>/default/`, whereas
standalone `PyTreeCheckpointer` wrote flat without an item subdirectory. To
resume existing v0 single-item `CheckpointManager` checkpoints—or checkpoints
written with other item names such as `'pytree'` or `'items'`—pass
`checkpointable_name` explicitly (for example, `checkpointable_name='default'`)
or use `save_checkpointables` / `load_checkpointables`.

| v0 `CheckpointManager` | v1 `Checkpointer` | Notes |
| :--- | :--- | :--- |
| `save(step, args=Composite(...), metrics=...)` | `save_checkpointables(step, {name: value}, metrics=...)` | Pass values directly, not v0 `CheckpointArgs`. Returns `bool`. Sync (v0 `CheckpointManager.save` defaulted to async). |
| Async `save(...)` | `save_checkpointables_async(...)` | Returns `AsyncResponse[bool]`, or `None` if the policy declines the step. Matches v0 default async saving. |
| `restore(step, args=Composite(...))` | `load_checkpointables(step, {name: abstract})` | Returns a dict keyed by item name. |
| Single-item save / restore | `save(step, tree, checkpointable_name=...)` / `load(step, abstract, checkpointable_name=...)` | `load` returns the tree directly. |
| `latest_step()` | `latest` | `CheckpointMetadata` or `None`; step `0` is valid. |
| `all_steps()` | `[c.step for c in checkpoints]` | |
| `directory`, `reload()`, `should_save(step)`, `close()`, `is_saving_in_progress()` | Same names | |
| `wait_until_finished()` | `wait()` | Also waits for pending managed deletions. |
| `check_for_errors()` | `AsyncResponse.result()` | Call on the response returned by `save_*_async`. |
| `item_metadata(step)`, `metadata(step)` | `metadata(step)`, `checkpointables_metadata(step)` | |
| `metrics(step)` | `checkpointables_metadata(step).metrics` | |
| `metadata(None)` or `metadata()` | `root_metadata()` | |
| `delete(step)` | `delete(step)`, `delete_async(step)` | See section 5.4. |
| `best_step()` | Not available | Compute from `checkpoints[i].metrics` if needed. |
| `reached_preemption(step)` | Not available | See section 5.3. |
| `read_only=True` | Not available | `Checkpointer` creates its directory. Use `ocp.path.step.find_latest(dir)` (or `standard_name_format().find_all(dir)`) with free `ocp.load` for read-only access. |

`Checkpointer` is `@typing.final`; wrap it rather than subclassing.
`Checkpointer.load_async` and `load_checkpointables_async` currently raise
`NotImplementedError`.

---

## 4. v0 to v1 Option & Policy Mapping Guide

### Shift in Philosophy: Configuration vs. Composition

The most significant change in v1 is the move from **flat configuration
flags** to **structured policy composition**.

- **v0 (Configuration Flags)**: You passed many independent, flat arguments
  (like `save_interval_steps`, `max_to_keep`, `should_save_fn`) to the
  `CheckpointManager`. The manager used internal "builder" logic to decide
  which flags took priority and how to combine them. This often led to behavior
  where one flag would silently disable another.
- **v1 (Composition)**: You construct the exact logic tree you want using
  **Policy Objects** and pass those to the `Checkpointer`. The checkpointer has
  no hidden priority logic; it executes exactly what you compose. If you want
  multiple rules (e.g., "save every 10 steps" AND "save on preemption"), you
  **must** explicitly combine them using an `Any*Policy` wrapper.

### 4.1 Explicitly Managed in v1 (Checkpointer Args)

These options are passed directly to the `Checkpointer` constructor.

| v0 Option | v1 Equivalent | Description |
| :--- | :--- | :--- |
| `save_decision_policy` | `save_decision_policy` | Determines when a checkpoint should be saved. |
| `preservation_policy` | `preservation_policy` | Determines which checkpoints to preserve. |
| `step_name_format` | `step_name_format` | NameFormat to build or find steps under the root directory. |
| `metadata` (`CheckpointManager` arg) | `custom_metadata` | User-specified JSON metadata for the entire sequence. |
| `cleanup_tmp_directories` | `cleanup_tmp_directories` | Removes leftover temporary directories on initialization. |
| `lightweight_initialize` | `lightweight_initialize` | Skips reading per-step metadata on initialization. |
| `logger` | `logger` | `AbstractLogger` for checkpoint events. |

---

### 4.2 Mapped to SaveDecisionPolicy

In v0, these options were used when a `save_decision_policy` was not directly
provided. In v1, they are policies from `ocp.training.save_decision_policies`,
passed via `save_decision_policy`. Combine several conditions with
`AnySavePolicy`.

| v0 Option | v1 Migration Logic | Description |
| :--- | :--- | :--- |
| `save_interval_steps` | `FixedIntervalPolicy(interval=int)` | Saves when `step % interval == 0`. |
| `should_save_fn` | Implement `SaveDecisionPolicy` protocol | Must be a class implementing `should_save`. |
| `save_on_steps` | `SpecificStepsPolicy(steps=Container[int])` | Saves at the given steps. |
| Multiple save conditions | `AnySavePolicy([policy1, policy2])` | Saves if any child policy returns `True`. |

**Implicit `v0` Preemption & Initial Saves**: In `v0`, when `should_save_fn`
was provided, `save_interval_steps` and `save_on_steps` were silently ignored,
and `v0` always appended `PreemptionCheckpointingPolicy()` (plus
`InitialSavePolicy()` for interval/step configs) via `AnySavePolicy`. Include
them explicitly in `v1` when preserving preemption/first-step behavior.

**Default Behavior**: If no `save_decision_policy` is provided, Orbax v1
defaults to `ContinuousCheckpointingPolicy()`, which saves on the first step
and then as frequently as possible whenever no save is currently in progress.

This differs from `v0`, which defaulted to saving every step
(`save_interval_steps=1`) plus preemption and initial saves.

#### Custom SaveDecisionPolicy Example

If you have a custom saving rule, you can implement the `SaveDecisionPolicy`
protocol:

```python
import math
from collections.abc import Sequence
from orbax.checkpoint import v1 as ocp


class PrimeStepSavePolicy(
    ocp.training.save_decision_policies.SaveDecisionPolicy
):

  def _is_prime(self, n: int) -> bool:
    if n <= 1:
      return False
    for i in range(2, int(math.sqrt(n)) + 1):
      if n % i == 0:
        return False
    return True

  def should_save(
      self,
      step: ocp.training.CheckpointMetadata,
      previous_steps: Sequence[ocp.training.CheckpointMetadata],
      *,
      context: ocp.training.save_decision_policies.DecisionContext,
  ) -> bool:
    # Save checkpoint if step number is prime.
    return self._is_prime(step.step)


policy = PrimeStepSavePolicy()
ckptr = ocp.training.Checkpointer(directory, save_decision_policy=policy)
```

#### Aggregating Multiple Save Policies

Use `AnySavePolicy` to trigger a save if **any** of the underlying policies
evaluate to `True`.

```python
# Save every 1000 steps OR whenever a preemption is detected.
save_policy = ocp.training.save_decision_policies.AnySavePolicy([
    ocp.training.save_decision_policies.FixedIntervalPolicy(1000),
    ocp.training.save_decision_policies.PreemptionCheckpointingPolicy(),
])

ckptr = ocp.training.Checkpointer(directory, save_decision_policy=save_policy)
```

---

### 4.3 Mapped to PreservationPolicy

In v0, these options determined which checkpoints to keep. In v1, they are
policies from `ocp.training.preservation_policies`, passed via
`preservation_policy`. Combine several conditions with `AnyPreservationPolicy`.

| v0 Option | v1 Migration Logic | Description |
| :--- | :--- | :--- |
| `max_to_keep` | `LatestN(n=int)` | Number of most recent checkpoints to keep. If `None`, all are preserved. |
| `keep_period` | `EveryNSteps(interval_steps=int)` | Preserves checkpoints every n steps. |
| `keep_time_interval` | `EveryNSeconds(interval_secs=int)` | Preserves checkpoints at least the given interval apart. |
| `should_keep_fn` | Implement a custom `PreservationPolicy` | Must be a class implementing `should_preserve`. |
| `best_fn`, `best_mode`, `keep_checkpoints_without_metrics` | `BestN(get_metric_fn=..., n=..., reverse=..., keep_checkpoints_without_metrics=...)` | Keeps the best `n` by metric. Map `n` from `max_to_keep`; `reverse=True` for `best_mode='min'`. |
| Multiple preservation rules | `AnyPreservationPolicy([policy1, policy2])` | Preserves a checkpoint if any child policy does. |
| N/A (new in v1) | `LatestDuration(duration=datetime.timedelta)` | Deletes checkpoints older than the given duration. |
| N/A (new in v1) | `EveryNStepsClosest(interval_steps=int)` | Preserves checkpoints closest to multiples of `interval_steps`. |

**Shift to Explicit Global Preservation**: In v0, flags like `max_to_keep`,
`keep_period`, and `best_fn` were often **combined automatically**. In v1,
providing a single policy (e.g., `LatestN(5)`) means **that is the only
preservation logic active**. To keep the latest 5 AND every 1000 steps, use
`AnyPreservationPolicy`.

**Default Behavior**: If no `preservation_policy` is provided, Orbax v1 defaults
to `PreserveAll()`—except when `save_decision_policy` includes a
`ContinuousCheckpointingPolicy` with `target_interval_steps`, in which case it
preserves all `target_interval_steps` checkpoints plus the latest 2 checkpoints.

#### Custom PreservationPolicy Example

Implementing a custom preservation rule:

```python
import math
from collections.abc import Sequence
from orbax.checkpoint import v1 as ocp


class PrimeStepPreservationPolicy(
    ocp.training.preservation_policies.PreservationPolicy
):

  def _is_prime(self, n: int) -> bool:
    if n <= 1:
      return False
    for i in range(2, int(math.sqrt(n)) + 1):
      if n % i == 0:
        return False
    return True

  def should_preserve(
      self,
      checkpoints: Sequence[ocp.training.CheckpointMetadata],
      *,
      context: ocp.training.preservation_policies.PreservationContext,
  ) -> Sequence[bool]:
    # Return a boolean for each checkpoint indicating survival.
    return [self._is_prime(ckpt.step) for ckpt in checkpoints]


policy = PrimeStepPreservationPolicy()
ckptr = ocp.training.Checkpointer(directory, preservation_policy=policy)
```

#### Aggregating Multiple Preservation Policies

Use `AnyPreservationPolicy` to ensure a checkpoint is kept if **any** of the
underlying policies suggest preservation (OR logic).

```python
# Keep the latest 5 checkpoints OR any checkpoint saved every 5000 steps.
preserve_policy = ocp.training.preservation_policies.AnyPreservationPolicy([
    ocp.training.preservation_policies.LatestN(5),
    ocp.training.preservation_policies.EveryNSteps(5000),
])

ckptr = ocp.training.Checkpointer(
    directory, preservation_policy=preserve_policy
)
```

---

### 4.4 Mapped to step_name_format

Naming formats are imported from `ocp.path.step`.

| v0 Option | v1 Migration Logic | Description |
| :--- | :--- | :--- |
| `step_prefix`, `step_format_fixed_length`, `single_host_load_and_broadcast` | `standard_name_format(step_prefix=..., step_format_fixed_length=..., single_host_load_and_broadcast=...)` | `step_prefix` adds a prefix (e.g., `test_0`); `step_format_fixed_length` zero-pads (e.g., `000123`); `single_host_load_and_broadcast` lists steps on process 0 and broadcasts. |

**Default Behavior**: If no `step_name_format` is provided, Orbax v1 defaults
to `ocp.path.step.standard_name_format()`, which uses simple integer directory
names (e.g., `0`, `1`, `100`).

#### Aggregating Naming Formats (Composite)

The `composite_name_format` lets free functions (`find_all` / `find_step`)
search multiple step naming formats while writing a single format (pass the
same `write_name_format` instance inside `read_name_formats`):

```python
# Find existing 'checkpoint_100' or '100', and build new paths as 'checkpoint_100'.
write_fmt = ocp.path.step.standard_name_format(step_prefix='checkpoint')
name_format = ocp.path.step.composite_name_format(
    write_name_format=write_fmt,
    read_name_formats=[
        write_fmt,
        ocp.path.step.standard_name_format(step_prefix=None),
    ],
)

existing_step = name_format.find_step(directory, 100).path
```

Note that `Checkpointer` currently resolves step paths using `build_name`
(`write_name_format`) rather than `find_step`.

#### Resolving & Building Step Paths

Avoid manually concatenating `directory / str(step)` or formatting step names
as strings. Use `Checkpointer` (`ckptr.load(step)`, `ckptr.latest`,
`ckptr.checkpoints`), `ocp.path.step.find_latest`, or `step_name_format`:

```python
latest = ocp.path.step.find_latest(directory)
step_name_format = ocp.path.step.standard_name_format()
committed_steps = list(step_name_format.find_all(directory))
existing_step_path = step_name_format.find_step(directory, 100).path
new_step_path = epath.Path(directory) / step_name_format.build_name(100)
```

---

### 4.5 Managed via Orbax Context

Environmental `CheckpointManagerOptions` fields moved into `ocp.Context` (see
the [Context Guide][context-guide] for full namespaces and scoping):

| v0 `CheckpointManagerOptions` Field | v1 `Context` Path | Key Migration Delta |
| :--- | :--- | :--- |
| `async_options` | `ctx.asynchronous` | `barrier_sync_fn` is removed (managed automatically). |
| `multiprocessing_options` | `ctx.multiprocessing` | Set fields directly; do not pass v0 option objects. |
| `file_options` | `ctx.file` | Adds `path_class` to override `epath`. |
| `todelete_full_path` | `ctx.deletion.gcs_deletion_options.todelete_full_path` | GCS soft-delete path. |


Note: `Checkpointer` retains its constructor `Context`; a surrounding
`with ctx:` block overrides it for `save` and `load`, but not for `delete`.

---

### 4.6 Defaulted and Unsupported v0 Configuration Options

The following options have either been made default or are no longer
supported.

| v0 Option | v1 Behavior |
| :--- | :--- |
| `create` | Directory creation is enabled by default. |
| `save_root_metadata` | Root metadata management is internalized by default. |
| `prevent_write_metrics` | Metrics persistence is managed to ensure integrity. |
| `check_storage_locality` | Always checks and logs network locality. |
| `enable_background_delete` | Not configurable. Use `delete_async` for background deletion. |
| `read_only` | Unsupported. Use `ocp.path.step.find_latest` and free `ocp.load` for read-only access. |
| `enable_per_process_directory_creation` | Unsupported. |
| `enable_should_save_is_saving_in_progress_check` | Unsupported. |
| `temporary_path_class` | Unsupported. Orbax determines the atomicity protocol from the filesystem backend. |

---

### 4.7 Explicit Async Control

| v0 Option | v1 Equivalent |
| :--- | :--- |
| `enable_async_checkpointing` | Manual Delegation |

In v1, we avoid ambiguous "global" async flags. If you previously set
`enable_async_checkpointing=True`, use the `save_*_async` methods. They return
an `AsyncResponse` when a save is started, or `None` when the save policy skips
the step. Call `.result()` on the response to wait for the save and raise any
error from it; `ckptr.wait()` and `close()` wait for all pending saves. If you
previously set `enable_async_checkpointing=False`, use the synchronous `save_*`.

`Checkpointer` is not thread-safe. In multi-process runs, call its methods in
the same order on every process.

---

## 5. Saving, Duplicates, Preemption & Managed Deletion

### 5.1 Duplicate Steps (`StepAlreadyExistsError`), `force`, and `overwrite`

v0 returned `False` when asked to save a step that already existed. v1 raises
`ocp.training.errors.StepAlreadyExistsError`, and checks this before the save
policy runs. If your loop may save the same step twice (for example, a final
save on an interval step), catch that error.

`force=True` saves even if the policy would skip the step. `overwrite=True`
replaces an existing step.

### 5.2 Step `0` and `.latest`

`ckptr.latest` is `None` when there are no checkpoints. Step `0` is a valid
checkpoint, so check `ckptr.latest is not None` rather than the truthiness of
the step number. For read-only step discovery without creating a `Checkpointer`,
`ocp.path.step.find_latest(directory)` follows the same `is not None` contract.

### 5.3 Preemption Sync & Save Policy

`Checkpointer` has no `reached_preemption`. To save on preemption, include
`PreemptionCheckpointingPolicy()` in `save_decision_policy`. To coordinate loop
exit across hosts on preemption, use
`jax.experimental.multihost_utils.reached_preemption_sync_point(step)`.

### 5.4 Managed Deletion

Use `ckptr.delete` and `ckptr.delete_async` to delete checkpoints in a training
run. They wait for pending saves and keep `ckptr.checkpoints` up to date.

```python
ckptr.delete(step)
ckptr.delete_async(step).result()

# Delete one item and keep the rest of the step loadable.
ckptr.delete(step, checkpointable_name='optimizer')
```

- Both return `True` if something was deleted, and `False` if the target was
  already gone and `missing_ok=True`.
- Explicit deletion ignores `preservation_policy`.

---

## 6. Common Migration Pitfalls & Best Practices

### Common Migration Pitfalls

- **Keyword-only options**: v1 option classes (like `MultiprocessingOptions`)
  are `kw_only=True`. Use `MultiprocessingOptions(primary_host=0)` instead of
  `MultiprocessingOptions(0)`.
- **Modifying options in use**: Set `Context` options before entering
  `with ctx:` or passing it to `Checkpointer`. Changing them while the context
  is active raises `RuntimeError`.
- **Forgotten Preservation Policy**: Unless `save_decision_policy` configures
  `ContinuousCheckpointingPolicy(target_interval_steps=...)`, omitting
  `preservation_policy` preserves every saved checkpoint indefinitely.

### Best Practices for v1 Configuration

1. **Use `ocp.Context` for Environment-Level Settings**: Set async or
   multiprocessing options once at your task entry point.
2. **Explicitly Manage Policies**: Always pass explicit `SaveDecisionPolicy`
   and `PreservationPolicy` objects.
3. **Prefer Context Manager for `Checkpointer`**: Use
   `with ocp.training.Checkpointer(directory) as ckptr:` to ensure `close()`.

[free-migration]: https://orbax.readthedocs.io/en/latest/guides/checkpoint/v1/orbax_v0_to_v1_migration.html
[context-guide]: https://orbax.readthedocs.io/en/latest/guides/checkpoint/v1/context.html
