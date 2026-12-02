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

"""Defines a class for managing a sequence of checkpoints in a training loop."""

from __future__ import annotations

import dataclasses
import datetime
import operator
import time
import typing
from typing import Any, Callable, Iterable, Sequence

from absl import logging
from etils import epy
from orbax.checkpoint import checkpoint_manager
from orbax.checkpoint._src.logging import abstract_logger
from orbax.checkpoint._src.logging import standard_logger
from orbax.checkpoint._src.logging import step_statistics
from orbax.checkpoint._src.metadata import checkpoint_info
from orbax.checkpoint.experimental.v1._src.context import context as context_lib
from orbax.checkpoint.experimental.v1._src.deletion import execution as deletion_execution
from orbax.checkpoint.experimental.v1._src.deletion import validation as deletion_validation
import orbax.checkpoint.experimental.v1._src.handlers.global_registration  # pylint: disable=unused-import
from orbax.checkpoint.experimental.v1._src.layout import checkpoint_layout
from orbax.checkpoint.experimental.v1._src.loading import loading
from orbax.checkpoint.experimental.v1._src.loading import validation as loading_validation
from orbax.checkpoint.experimental.v1._src.metadata import loading as metadata_loading
from orbax.checkpoint.experimental.v1._src.metadata import types as metadata_types
from orbax.checkpoint.experimental.v1._src.path import step as path_step_lib
from orbax.checkpoint.experimental.v1._src.path import types as path_types
from orbax.checkpoint.experimental.v1._src.saving import saving
from orbax.checkpoint.experimental.v1._src.saving import validation as saving_validation
from orbax.checkpoint.experimental.v1._src.synchronization import thread_utils
from orbax.checkpoint.experimental.v1._src.synchronization import types as async_types
from orbax.checkpoint.experimental.v1._src.training import errors
from orbax.checkpoint.experimental.v1._src.training import preservation_policies
from orbax.checkpoint.experimental.v1._src.training import save_decision_policies
from orbax.checkpoint.experimental.v1._src.training.metadata import types as training_metadata_types
from orbax.checkpoint.experimental.v1._src.tree import types as tree_types
from typing_extensions import deprecated

CheckpointMetadata = training_metadata_types.CheckpointMetadata
RootMetadata = training_metadata_types.RootMetadata


STATE_CHECKPOINTABLE_KEY = checkpoint_layout.STATE_CHECKPOINTABLE_KEY


class _AsyncSaveResponse(async_types.AsyncResponse[bool]):
  """Response for asynchronous saving."""

  def __init__(self, manager: checkpoint_manager.CheckpointManager):

    async def _wait() -> bool:
      # If a background operation fails wait_until_finished() will re-raise the
      # exception back to caller.
      manager.wait_until_finished()
      return True

    self._thread_runner = thread_utils.BackgroundThreadRunner[bool](_wait())

  def result(self, timeout: float | None = None) -> bool:
    return self._thread_runner.result(timeout=timeout)

  def on_complete(self, callback: Callable[[bool], None]) -> None:
    self._thread_runner.on_complete(callback)


def _resolve_integer_step(
    step: int | CheckpointMetadata,
) -> int:
  if isinstance(step, int):
    return step
  return step.step


# Number of latest checkpoints preserved for recovery when continuous
# checkpointing with `target_interval_steps` is used without an explicit
# preservation policy.
_NUM_RECOVERY_CHECKPOINTS = 2


def _get_default_preservation_policy(
    save_decision_policy: save_decision_policies.SaveDecisionPolicy,
) -> (
    preservation_policies.PreserveAll
    | preservation_policies.AnyPreservationPolicy
):
  """Returns the preservation policy used if none is provided.

  If `save_decision_policy` is (or directly contains, via `AnySavePolicy`) a
  `ContinuousCheckpointingPolicy` with `target_interval_steps`, preserves all
  checkpoints at `target_interval_steps`, as well as the latest
  `_NUM_RECOVERY_CHECKPOINTS` checkpoints for recovery. Otherwise, preserves all
  checkpoints.

  Args:
    save_decision_policy: The resolved save decision policy.

  Raises:
    ValueError: If more than one `ContinuousCheckpointingPolicy` configures
      `target_interval_steps`.
  """
  if isinstance(save_decision_policy, save_decision_policies.AnySavePolicy):
    candidates = save_decision_policy.policies
  else:
    candidates = [save_decision_policy]
  target_intervals = [
      p.target_interval_steps
      for p in candidates
      if isinstance(p, save_decision_policies.ContinuousCheckpointingPolicy)
      and p.target_interval_steps is not None
  ]
  if len(target_intervals) > 1:
    raise ValueError(
        'At most one `ContinuousCheckpointingPolicy` may configure'
        f' `target_interval_steps`, got {target_intervals}.'
    )
  if not target_intervals:
    return preservation_policies.PreserveAll()
  return preservation_policies.AnyPreservationPolicy([
      preservation_policies.LatestN(_NUM_RECOVERY_CHECKPOINTS),
      preservation_policies.EveryNSteps(target_intervals[0]),
  ])


@typing.final
class Checkpointer(epy.ContextManager):
  """An object that manages a sequence of checkpoints in a training loop."""

  def __init__(
      self,
      directory: path_types.PathLike,
      *,
      context: context_lib.Context | None = None,
      save_decision_policy: (
          save_decision_policies.SaveDecisionPolicy | None
      ) = None,
      preservation_policy: (
          preservation_policies.PreservationPolicy | None
      ) = None,
      step_name_format: (
          path_step_lib.NameFormat[CheckpointMetadata[None]] | None
      ) = None,
      custom_metadata: tree_types.JsonType | None = None,
      cleanup_tmp_directories: bool = False,
      lightweight_initialize: bool = False,
      logger: abstract_logger.AbstractLogger | None = None,
  ):
    """Initializes a Checkpointer.

    IMPORTANT: This class is not thread safe. All APIs should be called across
    all available processes, from the main thread.

    The Checkpointer is intended for use in a training loop, where a sequence
    of checkpoints are saved at regular intervals. For a balance of training
    efficiency and checkpointing predictability, we recommend using "continuous
    checkpointing" to save at a predictable - *infrequent* - step interval (just
    enough for evals and worst-case rollbacks), while also saving more frequent
    recovery checkpoints. For more details, see `Choosing Checkpointing Policies
    <https://orbax.readthedocs.io/en/latest/guides/checkpoint/v1/training.html#choosing-checkpointing-policies>`_.

    Continuous checkpointing::

      policies = ocp.training.save_decision_policies
      save_decision_policy = policies.ContinuousCheckpointingPolicy(
          target_interval_steps=10000,
      )
      # preservation_policy automatically is set to preserve all checkpoints
      # at `target_interval_steps`, while also ensuring the latest 2 checkpoints
      # are available for recovery.

    Users may also have the flexibility to specify their own policies, for
    example::

      # Configure the frequency at which checkpoints are saved.
      save_decision_policies = ocp.training.save_decision_policies
      # Save every 1000 steps, or when a preemption is detected.
      save_decision_policy = save_decision_policies.AnySavePolicy([
          save_decision_policies.FixedIntervalPolicy(1000),
          save_decision_policies.PreemptionCheckpointingPolicy(),
      ])

      # Configure the checkpoints to preserve (avoid garbage collection).
      preservation_policies = ocp.training.preservation_policies
      # Avoid garbage collection on the latest 10, or every 10000 steps.
      preservation_policy = preservation_policies.AnyPreservationPolicy([
          preservation_policies.LatestN(10),
          preservation_policies.EveryNSteps(10000),
      ])

    Example usage::

      with ocp.training.Checkpointer(
          directory,
          save_decision_policy=save_decision_policy,
          preservation_policy=preservation_policy,
      ) as ckptr:
        if ckptr.latest is None:
          model_state = init_from_scratch(rng)
        else:
          model_state = ckptr.load()  # Loads latest checkpoint.
          # Note: prefer to specify the abstract tree if available.
          model_state = ckptr.load(
              ckptr.latest, abstract_state=abstract_model_state)
        start_step = ckptr.latest.step if ckptr.latest else 0
        for step in range(start_step, num_steps):
          model_state = train_step(model_state)
          # Saves a checkpoint if needed (according to `save_decision_policy`).
          ckptr.save(step, model_state)

    Prefer to use the context manager style as shown above, which ensures that
    the Checkpointer is closed properly and any outstanding async operations are
    completed.

    Args:
      directory: The root directory where checkpoints are stored. The directory
        will be created if it does not exist.
      context: A :py:class:`~orbax.checkpoint.v1.Context` object that will be
        used to wrap all function calls for this `Checkpointer`.
      save_decision_policy: A policy used to determine when a checkpoint should
        be saved. If not provided, defaults to `ContinuousCheckpointingPolicy`,
        which saves as often as possible (assuming no checkpoint is currently
        being saved).
      preservation_policy: A policy used to determine when a checkpoint should
        be preserved. Any checkpoints not preserved are garbage collected. If
        not provided, and `save_decision_policy` includes a
        `ContinuousCheckpointingPolicy` with `target_interval_steps`, all
        checkpoints at `target_interval_steps` are preserved, as well as the
        latest 2 checkpoints. Otherwise, all checkpoints are preserved.
      step_name_format: An object used to specify the format for step paths. By
        default, steps are rendered as simple integers, like
        `/root/directory/<step>`.
      custom_metadata: A JSON dictionary representing user-specified custom
        metadata. This should be information that is relevant to the entire
        sequence of checkpoints, rather than to any single checkpoint.
      cleanup_tmp_directories: If True, cleans up any existing temporary
        directories on Checkpointer creation.
      lightweight_initialize: If True, checkpoint step metadata is not read on
        Checkpointer initialization during checkpoint info loading. This is
        useful to improve init performance when there are O(1k) or more existing
        checkpoint steps present and checkpoint info properties like `time` and
        `metrics` are not needed.
      logger: A :py:class:`~orbax.checkpoint.logging.AbstractLogger` used to log
        checkpointing events (such as save and restore step statistics).
    """
    self._context = context_lib.Context(context or context_lib.get_context())
    self._logger = logger or standard_logger.StandardLogger()

    default_save_decision_policy = (
        save_decision_policies.ContinuousCheckpointingPolicy()
    )
    save_decision_policy = save_decision_policy or default_save_decision_policy  # pyrefly: ignore[bad-assignment]
    self._save_decision_policy: save_decision_policies.SaveDecisionPolicy = (
        save_decision_policy  # pyrefly: ignore[bad-assignment]
    )
    default_preservation_policy = _get_default_preservation_policy(
        self._save_decision_policy
    )
    preservation_policy = preservation_policy or default_preservation_policy  # pyrefly: ignore[bad-assignment]

    self._step_name_format = (
        step_name_format or path_step_lib.standard_name_format()
    )
    options = checkpoint_manager.CheckpointManagerOptions(
        save_decision_policy=save_decision_policy,  # pyrefly: ignore[bad-argument-type]
        preservation_policy=preservation_policy,  # pyrefly: ignore[bad-argument-type]
        step_name_format=step_name_format,  # pyrefly: ignore[bad-argument-type]
        cleanup_tmp_directories=cleanup_tmp_directories,
        lightweight_initialize=lightweight_initialize,
        max_to_keep=None,  # Unlimited.
        # The v0 step deleter must block so the v1 deletion response completes
        # only after files are removed.
        enable_background_delete=False,
        todelete_full_path=self._context.deletion_options.gcs_deletion_options.todelete_full_path,
        async_options=self._context.async_options.v0(),
        file_options=self._context.file_options.v0(),
        multiprocessing_options=self._context.multiprocessing_options.v0(),
        atomicity_options=self._context.atomicity.v0(),
        # Prevent the checkpoint manager from writing metrics on its own. This
        # class will take responsibility for writing metrics.
        prevent_write_metrics=True,
    )
    self._manager = checkpoint_manager.CheckpointManager(
        directory,
        options=options,
        metadata=custom_metadata,  # pyrefly: ignore[bad-argument-type]
        logger=self._logger,
    )
    self._pending_delete: async_types.AsyncResponse[bool] | None = None

  @property
  def directory(self) -> path_types.Path:
    """The root directory where checkpoint steps are located."""
    return self._manager.directory

  @property
  def latest(self) -> CheckpointMetadata[None] | None:
    """Returns the latest :py:class:`.CheckpointMetadata`, or None if no checkpoints exist.

    See `checkpoints` documentation below.

    Returns:
      The latest checkpoint, or None if no checkpoints exist.
    """
    if not self.checkpoints:
      return None
    return self.checkpoints[-1]

  @property
  def checkpoints(self) -> Sequence[CheckpointMetadata[None]]:
    """Returns a list of :py:class:`.CheckpointMetadata`, sorted ascending by step.

    The method returns a list of :py:class:`.CheckpointMetadata` objects, which
    contain selected properties describing the checkpoint. Contrast this with
    the methods :py:func:`.metadata` and
    :py:func:`.checkpointables_metadata`, which may perform a more expensive
    disk read to retrieve additional information. This method only returns
    cheap cacheable properties like step and timestamp. The return value is
    annotated as :py:class:`.CheckpointMetadata[None]` because the core
    `metadata` property is not retrieved, and is therefore `None`.

    The property is cached to avoid repeated disk reads. This is not a problem
    unless checkpoints are manually deleted, or deleted by some other job or
    class that `Checkpointer` is unaware of. Note that doing this is
    discouraged.

    Returns:
      A list of checkpoints, sorted ascending by step.
    """
    infos = sorted(self._manager._checkpoints, key=lambda info: info.step)  # pylint: disable=protected-access
    return [
        CheckpointMetadata[None](
            info.step,
            path=self.directory / self._step_name_format.build_name(info.step),
            metadata=None,
            metrics=info.metrics,
            commit_timestamp_nsecs=int(info.time.timestamp() * 1e9),
        )
        for info in infos
    ]

  def _resolve_existing_checkpoint(
      self, step: int | CheckpointMetadata | None
  ) -> CheckpointMetadata[None]:
    if step is None:
      latest = self.latest
      if latest is None:
        raise errors.StepNotFoundError(
            'Specified `step=None`, but no checkpoints were found.'
        )
      return latest
    step = _resolve_integer_step(step)
    for checkpoint in self.checkpoints:
      if checkpoint.step == step:
        return checkpoint
    raise errors.StepNotFoundError(f'No checkpoint found at step {step}.')

  def _record_preemption_save_skipped(
      self, step: int, current_time: datetime.datetime, reason: str
  ) -> None:
    """Records the same preemption telemetry as `CheckpointManager`."""
    self._manager._record_preemption_save_skipped(step, current_time, reason)  # pylint: disable=protected-access

  def _should_save(
      self,
      step: int,
      *,
      replacing: bool = False,
      cancel_in_progress_save: Callable[[], None] = lambda: None,
  ) -> bool:
    """Returns whether the save decision policy allows saving at `step`.

    Args:
      step: The step to evaluate.
      replacing: True only when `step` already exists and the caller passed
        `overwrite=True`. `step` is then excluded from the previous steps, so
        the decision is made as if `step` did not exist.
      cancel_in_progress_save: Callback invoked by the policy when an
        in-progress background save should be cancelled.
    """
    current_time = datetime.datetime.now(tz=datetime.timezone.utc)
    previous_steps = [
        info
        for info in self._manager._checkpoints  # pylint: disable=protected-access
        if not (replacing and info.step == step)
    ]
    # Steps are expected to increase; never save at or before the latest step.
    if previous_steps and previous_steps[-1].step >= step:
      latest_step = previous_steps[-1].step
      if latest_step > step:
        logging.log_first_n(
            logging.WARNING,
            'Skipping save at step %d because a newer checkpoint at step %d'
            ' already exists in %s. Until a step greater than %d is saved, a'
            ' restart restoring the latest step will resume step %d. To roll'
            ' back, start a new checkpoint directory or delete checkpoints'
            ' newer than the restored step before continuing training.',
            1,
            step,
            latest_step,
            self.directory,
            latest_step,
            latest_step,
        )
      if self._manager.reached_preemption(step):
        self._record_preemption_save_skipped(
            step, current_time, 'step_already_saved'
        )
      return False
    is_saving_in_progress = self._manager.is_saving_in_progress()
    reached_preemption = self._manager.reached_preemption(step)
    context = save_decision_policies.DecisionContext(
        is_saving_in_progress=is_saving_in_progress,
        in_progress_step=self._manager._in_progress_step(),  # pylint: disable=protected-access
        reached_preemption=reached_preemption,
        multiprocessing_options=self._context.multiprocessing_options.v0(),
        cancel_in_progress_save=cancel_in_progress_save,
    )
    current_step = checkpoint_info.CheckpointInfo(
        step=step,
        time=current_time,
        metrics=None,
    )
    should_save = self._save_decision_policy.should_save(
        current_step, previous_steps=previous_steps, context=context  # pyrefly: ignore[bad-argument-type]
    )
    if not should_save and reached_preemption:
      if is_saving_in_progress:
        reason = 'save_in_progress'
      elif context.skip_reason is not None:
        reason = context.skip_reason
      elif self._manager._is_continuous_checkpointing_enabled():  # pylint: disable=protected-access
        reason = 'minimum_interval_not_met'
      else:
        reason = 'policy_rejected'
      self._record_preemption_save_skipped(step, current_time, reason)
    return should_save

  def should_save(self, step: int) -> bool:
    """Returns whether a checkpoint should be saved at the given step.

    Evaluates the configured :py:class:`.SaveDecisionPolicy`. Steps are expected
    to strictly increase, so this always returns `False` when `step` is at or
    before the latest saved step.

    Args:
      step: The step number to check.
    """
    with context_lib.get_context(self._context):
      step = _resolve_integer_step(step)
      return self._should_save(step)

  def save(
      self,
      step: int,
      state: tree_types.PyTreeOf[tree_types.Leaf],  # pyrefly: ignore[bad-specialization]
      *,
      checkpointable_name: str = STATE_CHECKPOINTABLE_KEY,
      force: bool = False,
      overwrite: bool = False,
      metrics: tree_types.JsonType | None = None,
      custom_metadata: tree_types.JsonType | None = None,
  ) -> bool:
    """Saves a checkpoint, if dictated by :py:class:`.SaveDecisionPolicy`.

    This method behaves similarly to the standalone free function
    :py:func:`~orbax.checkpoint.v1.save` (see
    documentation), but performs additional tasks related to managing a sequence
    of checkpoint steps.

    It consists roughly of the following steps:
      - Check whether a checkpoint should be saved at the given step.
      - Check whether a save is already in progress. If so, wait for it to
        finish.
      - Save to a directory given by `root_directory / <step_format>`.
      - Perform garbage collection if necessary.
      - Return whether a checkpoint was saved or not.

    It is important to note that the `Checkpointer` never allows saving more
    than one checkpoint at a time. Depending on the
    :py:class:`.SaveDecisionPolicy`, a checkpoint may be saved or skipped at a
    given step, but if a save is initiated, as dictated by the policy, then it
    will proceed as normal as long as no other save is currently in progress. If
    a save is already in progress, the function will block until the previous
    save has finished.

    Example usage:
      1. Basic Usage:
         Save a PyTree at a specific training step. The checkpointer
         automatically manages the step-based directory structure inside your
         root folder::

           from orbax.checkpoint.v1 import training

           # Initialize the checkpointer for a directory
           ckptr = training.Checkpointer(directory)

           # Save the tree at step 0.
           saved = ckptr.save(step=0, state=tree)

           # Clean up background threads gracefully when the training loop ends
           ckptr.close()

      2. Advanced Saving with Metrics and Metadata:
         Attach JSON-serializable metrics (like loss/accuracy) and custom
         metadata to a specific step for thorough experiment tracking::

           from orbax.checkpoint.v1 import training

           ckptr = training.Checkpointer(directory)

           ckptr.save(
               step=1,
               state=tree,
               metrics={'loss': 0.12, 'accuracy': 0.95},
               custom_metadata={'description': 'Model after epoch 1'},
           )

           ckptr.close()


    Args:
      step: The step number to save.
      state: The PyTree to save.
      checkpointable_name: The name of the checkpointable to save a pytree
        under. Defaults to 'pytree'.
      force: If True, ignores all :py:class:`.SaveDecisionPolicy` checks and the
        requirement that steps strictly increase beyond the latest saved step,
        and always decides to save a checkpoint.
      overwrite: If True, replaces any existing checkpoint at the given step.
        Unless `force=True`, the save is still skipped if any checkpoint newer
        than `step` exists or if the :py:class:`.SaveDecisionPolicy` skips the
        save, leaving the existing checkpoint intact. Otherwise, raises an error
        if the checkpoint already exists.
      metrics: A PyTree of metrics to be saved with the checkpoint.
      custom_metadata: A JSON dictionary representing user-specified custom
        metadata. This should be information that is relevant to the checkpoint
        at the given step, rather than to the entire sequence of checkpoints.

    Returns:
      Whether a checkpoint was saved or not.
    """
    response = self.save_async(
        step,
        state,
        checkpointable_name=checkpointable_name,
        force=force,
        overwrite=overwrite,
        metrics=metrics,
        custom_metadata=custom_metadata,
    )
    if response is None:
      return False
    return response.result()

  def save_checkpointables(
      self,
      step: int,
      checkpointables: dict[str, Any],
      *,
      force: bool = False,
      overwrite: bool = False,
      metrics: tree_types.JsonType | None = None,
      custom_metadata: tree_types.JsonType | None = None,
  ) -> bool:
    """Saves a dictionary of checkpointable objects at the given step.

    This method saves a dictionary of checkpointable objects, mapping string
    names to values. See `the guide on Checkpointables
    <https://orbax.readthedocs.io/en/latest/guides/checkpoint/v1/checkpointables.html>`_
    for more details on checkpointables. Also see documentation for
    :py:func:`~orbax.checkpoint.v1.save`.

    Example:
      1. Basic Usage:
         Save multiple named items (checkpointables) at a specific step. The
         dictionary keys define the names of the saved components::

            from orbax.checkpoint.v1 import training

            # Initialize the checkpointer for a directory
            ckptr = training.Checkpointer(directory)

            # Save multiple items, such as model weights and optimizer state
            items_to_save = {
                'model': my_model_state,
                'optimizer': my_opt_state,
            }

            saved = ckptr.save_checkpointables(
                step=0,
                checkpointables=items_to_save
            )

            # Clean up background threads gracefully when the training loop ends
            ckptr.close()

      2. Advanced Saving with Metrics and Metadata:
         Attach JSON-serializable metrics and custom metadata to a specific step
         for thorough experiment tracking::

            from orbax.checkpoint.v1 import training

            ckptr = training.Checkpointer(directory)
            items_to_save = {'model': my_model_state}

            ckptr.save_checkpointables(
                step=1,
                checkpointables=items_to_save,
                metrics={'loss': 0.12, 'accuracy': 0.95},
                custom_metadata={'description': 'Model after epoch 1'},
            )

            ckptr.close()

    Args:
      step: The step number to save.
      checkpointables: A dictionary mapping string names to the corresponding
        objects (checkpointables) that need to be saved.
      force: If True, ignores all policy checks and the requirement that steps
        strictly increase beyond the latest saved step, and always decides to
        save a checkpoint.
      overwrite: If True, replaces any existing checkpoint at the given step.
        Unless `force=True`, the save is still skipped if any checkpoint newer
        than `step` exists or if the :py:class:`.SaveDecisionPolicy` skips the
        save, leaving the existing checkpoint intact. Otherwise, raises an error
        if the checkpoint already exists.
      metrics: A dictionary of metrics to be saved with the checkpoint. Must be
        JSON-serializable.
      custom_metadata: A JSON dictionary representing user-specified custom
        metadata relevant to the checkpoint at this specific step.

    Returns:
      bool: True if the checkpoint was successfully saved, False otherwise.
    """
    response = self.save_checkpointables_async(
        step,
        checkpointables,
        force=force,
        overwrite=overwrite,
        metrics=metrics,
        custom_metadata=custom_metadata,
    )
    if response is None:
      return False
    return response.result()

  def save_async(
      self,
      step: int,
      state: tree_types.PyTreeOf[tree_types.Leaf],  # pyrefly: ignore[bad-specialization]
      *,
      checkpointable_name: str = STATE_CHECKPOINTABLE_KEY,
      force: bool = False,
      overwrite: bool = False,
      metrics: tree_types.JsonType | None = None,
      custom_metadata: tree_types.JsonType | None = None,
  ) -> async_types.AsyncResponse[bool] | None:
    """Saves a checkpoint asynchronously.

    This function is the asynchronous equivalent of
    :py:meth:`~.save`. It accepts the exact same
    arguments; please refer to that method for detailed descriptions.

    This method executes mostly in the background, blocking the main thread for
    as little time as possible.

    Example:
      ::

        async_response = ckptr.save_async(step=0, state=tree)
        if async_response is not None:
          saved = async_response.result()

    Args:
      step: The step number to save.
      state: The PyTree to save.
      checkpointable_name: The name of the checkpointable to save a pytree
        under. Defaults to 'pytree'.
      force: See `save`.
      overwrite: See `save`.
      metrics: See `save`.
      custom_metadata: See `save`.

    Returns:
      An `AsyncResponse`, which can be awaited via `result()`, which returns a
      bool indicating whether a checkpoint was saved or not, or None if the save
      was skipped by policy.
    """
    saving_validation.validate_state(state)
    return self.save_checkpointables_async(
        step,
        {checkpointable_name: state},
        force=force,
        overwrite=overwrite,
        metrics=metrics,
        custom_metadata=custom_metadata,
    )

  def save_checkpointables_async(
      self,
      step: int,
      checkpointables: dict[str, Any],
      *,
      force: bool = False,
      overwrite: bool = False,
      metrics: tree_types.JsonType | None = None,
      custom_metadata: tree_types.JsonType | None = None,
  ) -> async_types.AsyncResponse[bool] | None:
    """Saves checkpointable objects asynchronously.

    This function is the asynchronous equivalent of
    :py:meth:`~.save_checkpointables`. Please refer to that
    method for detailed instructions and argument descriptions.

    Example:
      Save checkpointable objects asynchronously::

        async_response = ckptr.save_checkpointables_async(
            step=0,
            checkpointables=items_to_save
        )
        if async_response is not None:
          saved = async_response.result()

    Args:
      step: The step number to save.
      checkpointables: A dictionary mapping string names to objects to save.
      force: See `save_checkpointables`.
      overwrite: See `save_checkpointables`.
      metrics: See `save_checkpointables`.
      custom_metadata: See `save_checkpointables`.

    Returns:
      An object representing the background operation, or None if the save was
      skipped by policy. Call `.result()` on it to block and return a boolean
      indicating whether the checkpoint was successfully saved.

    Raises:
      StepAlreadyExistsError: If `overwrite` is False and a checkpoint at the
        target `step` already exists.
    """
    self._wait_for_deletion()
    saving_validation.validate_save_checkpointables(checkpointables)
    with context_lib.get_context(self._context):
      step_exists = step in self._manager.all_steps()
      if step_exists and not overwrite:
        raise errors.StepAlreadyExistsError(f'Step {step} already exists.')
      replacing = step_exists and overwrite

      cancel_in_progress = False

      def _request_cancel():
        nonlocal cancel_in_progress
        cancel_in_progress = True

      # Decide exactly once, before touching any existing checkpoint, so a
      # skipped save never deletes the step it would have replaced.
      if not force and not self._should_save(
          step, replacing=replacing, cancel_in_progress_save=_request_cancel
      ):
        return None

      if cancel_in_progress:
        self._manager.cancel()

      if replacing:
        logging.info(
            'Specified `overwrite`: deleting existing checkpoint %d.', step
        )
        self.delete(operator.index(step), missing_ok=True)

      checkpointer, args = saving.get_v0_checkpointer_and_args(
          checkpointables, metrics=metrics
      )
      self._manager._checkpointer = checkpointer  # pylint: disable=protected-access
      self._manager.save(
          step,
          args=args,
          metrics=metrics,
          force=True,
          custom_metadata=custom_metadata,  # pyrefly: ignore[bad-argument-type]
      )
      return _AsyncSaveResponse(self._manager)

  def cancel(self, step: int | CheckpointMetadata | None = None):
    """Cancels any ongoing background save processes and deletes saved files for the step."""
    self._wait_for_deletion()
    resolved_step = None
    if step is not None:
      try:
        resolved_step = self._resolve_existing_checkpoint(step).step
      except errors.StepNotFoundError:
        if isinstance(step, int):
          resolved_step = step
    logging.info('V1 Checkpointer.cancel() called.')
    self._manager.cancel()
    if resolved_step is not None:
      try:
        self._manager.delete(resolved_step)
      except FileNotFoundError:
        pass

  def load(
      self,
      step: int | CheckpointMetadata | None = None,
      abstract_state: (
          tree_types.PyTreeOf[tree_types.AbstractLeaf] | None  # pyrefly: ignore[bad-specialization]
      )=None,
      *,
      checkpointable_name: str = STATE_CHECKPOINTABLE_KEY,
  ) -> tree_types.PyTreeOf[tree_types.Leaf]:  # pyrefly: ignore[bad-specialization]
    """Loads a PyTree checkpoint at the given step.

    This method behaves similarly to the standalone free function
    :py:func:`~orbax.checkpoint.v1.load`.

    **Note:** Loading a PyTree without providing an `abstract_state` is
    provided purely for convenience. For serious or production use cases, it is
    STRONGLY recommended to always provide an `abstract_state` to ensure the
    restored PyTree strictly matches the expected shapes, dtypes, and sharding.

    Example:
      1. Basic Loading:
         Load a PyTree without providing an abstract structure. By passing
         `step=None` (or omitting it), it automatically loads the latest step::

           from orbax.checkpoint.v1 import training

           # Initialize the checkpointer for the directory
           ckptr = training.Checkpointer(directory)

           # Load the saved PyTree from latest step
           restored_tree = ckptr.load(step=None)

      2. Loading with an Abstract PyTree:
         Provide an abstract structure (such as target shapes and dtypes)
         to ensure the restored PyTree is safely and correctly formatted::

           import jax
           import jax.numpy as jnp
           from orbax.checkpoint.v1 import training

           ckptr = training.Checkpointer(directory)

           # Define the expected structure (shapes and dtypes) to restore into
           target_structure = {
               'weights': jax.ShapeDtypeStruct((128, 128), dtype=jnp.float32),
               'bias': jax.ShapeDtypeStruct((128,), dtype=jnp.float32)
           }

           # Restore exactly matching the target structure
           restored_tree = ckptr.load(
               step=1,
               abstract_state=target_structure
           )

    Args:
      step: The step number or :py:class:`.CheckpointMetadata` to load. If None,
        the checkpointer will attempt to resolve and load the latest existing
        checkpoint.
      abstract_state: The abstract PyTree to load.
      checkpointable_name: The name of the checkpointable to load a pytree
        under. Defaults to 'pytree'.

    Returns:
      The loaded PyTree.
    """
    loading_validation.validate_abstract_state(abstract_state)
    return self.load_checkpointables(
        step, {checkpointable_name: abstract_state}
    )[checkpointable_name]

  def load_checkpointables(
      self,
      step: int | CheckpointMetadata | None = None,
      abstract_checkpointables: dict[str, Any] | None = None,
  ) -> dict[str, Any]:
    """Loads a set of checkpointables at the given step.

    This method behaves similarly to the standalone free function
    :py:func:`~orbax.checkpoint.v1.load_checkpointables`.

    This function retrieves multiple named items (such as model weights or
    optimizer states) from a specific checkpoint directory. If no step is
    provided, it automatically resolves to and loads the most recently saved
    checkpoint.

    **Note:** Loading without providing an `abstract_checkpointables`
    dictionary is provided purely for convenience. For serious or production
    use cases, it is STRONGLY recommended to always provide
    `abstract_checkpointables` to ensure the restored items strictly match
    the exact nested structures, shapes, and data types expected.

    Example:
      1. Basic Loading:
         Load multiple named items (such as a model and optimizer) from a
         specific step. If step is omitted, it resolves to the latest
         available checkpoint::

           from orbax.checkpoint.v1 import training

           # Initialize the checkpointer for the directory
           ckptr = training.Checkpointer(directory)

           # Load all checkpointables saved at the latest step
           restored_items = ckptr.load_checkpointables(step=None)

           # Access the individual components by their original string keys
           my_model = restored_items["model"]
           my_opt = restored_items["optimizer"]

      2. Loading with Abstract Checkpointables (Recommended):
         Provide a dictionary of abstract structures to ensure the restored
         items strictly match your expected shapes and data types::

           import jax
           import jax.numpy as jnp
           from orbax.checkpoint.v1 import training

           ckptr = training.Checkpointer(directory)

           # Define the expected structure for each named item using JAX arrays
           target_items = {
               "model": {
                   'weights': jax.ShapeDtypeStruct((128, 128), jnp.float32),
                   'bias': jax.ShapeDtypeStruct((128,), jnp.float32)
               },
               "optimizer": {
                   'momentum': jax.ShapeDtypeStruct((128, 128), jnp.float32)
               }
           }

           # Restore exactly matching the target structures
           restored_items = ckptr.load_checkpointables(
               step=1,
               abstract_checkpointables=target_items
           )

      3. Partial Loading:
         If you only need to load a subset of checkpointables (e.g., loading
         model weights but omitting optimizer state), you can provide an
         `abstract_checkpointables` dictionary containing only the keys for the
         items you wish to restore::

           import jax
           import jax.numpy as jnp
           from orbax.checkpoint.v1 import training

           ckptr = training.Checkpointer(directory)

           # Define abstract structure for ONLY the items to load
           target_items = {
               "model": {
                   'weights': jax.ShapeDtypeStruct((128, 128), jnp.float32),
                   'bias': jax.ShapeDtypeStruct((128,), jnp.float32)
               },
           }

           # Load only "model", omitting "optimizer"
           restored_items = ckptr.load_checkpointables(
               step=1,
               abstract_checkpointables=target_items
           )
           my_model = restored_items["model"]
           # my_opt = restored_items["optimizer"]

    Args:
      step: The step number or :py:class:`.CheckpointMetadata` to load. If None,
        the checkpointer will attempt to resolve and load the latest existing
        checkpoint.
      abstract_checkpointables: A dictionary mapping string names to their
        corresponding abstract structures (e.g., target PyTrees). This guides
        the loading process to ensure shape and type compliance. If provided, it
        can be used to load only a subset of checkpointables by providing only a
        subset of keys.

    Returns:
      dict[str, Any]: A dictionary containing the loaded checkpointable objects,
        keyed by string names. If `abstract_checkpointables` was specified,
        returns only the keys specified in that dict, otherwise returns all
        keys saved with `save_checkpointables`.
    """
    with context_lib.get_context(self._context):
      step_stats = step_statistics.RestoreStepStatistics()
      step_stats.checkpoint_manager_start_time = time.time()
      step_stats.directory = str(self.directory)
      step = self._resolve_existing_checkpoint(step).step
      step_stats.step = step
      restore_directory = (
          self.directory / self._step_name_format.build_name(step)
      )
      # TODO(b/568044767): Update RestoreStepStatistics field naming for V1 or
      # replace with trace-level telemetry.
      step_stats.checkpointer_start_time = time.time()
      restored = loading.load_checkpointables(
          restore_directory,
          abstract_checkpointables,
      )
      step_stats.checkpointer_duration_secs = (
          time.time() - step_stats.checkpointer_start_time
      )
      step_stats.checkpoint_manager_duration_secs = (
          time.time() - step_stats.checkpoint_manager_start_time
      )
      self._logger.log_entry(dataclasses.asdict(step_stats))
      return restored

  def load_async(
      self,
      step: int | CheckpointMetadata | None = None,
      abstract_state: (
          tree_types.PyTreeOf[tree_types.AbstractLeaf] | None  # pyrefly: ignore[bad-specialization]
      )=None,
  ) -> async_types.AsyncResponse[tree_types.PyTreeOf[tree_types.Leaf]]:  # pyrefly: ignore[bad-specialization]
    """Not yet supported."""
    raise NotImplementedError()

  def load_checkpointables_async(
      self,
      step: int | CheckpointMetadata | None = None,
      abstract_checkpointables: dict[str, Any] | None = None,
  ) -> async_types.AsyncResponse[dict[str, Any]]:
    """Loads a set of checkpointables asynchronously at the given step."""
    raise NotImplementedError()

  def metadata(
      self, step: int | CheckpointMetadata | None = None
  ) -> training_metadata_types.CheckpointMetadata[
      metadata_types.PyTreeMetadata
  ]:
    """Returns checkpoint metadata for the given step.

    Retrieves metadata describing the structure of the PyTree stored at the
    given step. If no step is provided, the method resolves to the latest
    available checkpoint.

    Args:
      step: The step number to retrieve metadata for. If `None`, the latest step
        is used. Can also be a :py:class:`.CheckpointMetadata` object, from
        which the step is extracted.

    Returns:
      A :py:class:`.CheckpointMetadata` object containing
      :py:class:`.PyTreeMetadata`, along with checkpoint timestamp and metrics
      information.
    """
    with context_lib.get_context(self._context):
      checkpoint = self._resolve_existing_checkpoint(step)
      del step
      checkpoint_metadata = metadata_loading.metadata(
          self._manager.directory
          / self._step_name_format.build_name(checkpoint.step)
      )
      return training_metadata_types.CheckpointMetadata[
          metadata_types.PyTreeMetadata
      ](
          step=checkpoint.step,
          path=checkpoint_metadata.path,
          metadata=checkpoint_metadata.metadata,
          init_timestamp_nsecs=checkpoint_metadata.init_timestamp_nsecs,
          commit_timestamp_nsecs=checkpoint_metadata.commit_timestamp_nsecs,
          custom_metadata=checkpoint_metadata.custom_metadata,
          metrics=checkpoint.metrics,
      )

  def checkpointables_metadata(
      self, step: int | CheckpointMetadata | None = None
  ) -> training_metadata_types.CheckpointMetadata[dict[str, Any]]:
    """Returns checkpoint metadata for the given step.

    Retrieves metadata describing the structure of the checkpointables stored at
    the given step. If no step is provided, the method resolves to the latest
    available checkpoint.

    Args:
      step: The step number to retrieve metadata for. If `None`, the latest step
        is used. Can also be a :py:class:`.CheckpointMetadata` object, from
        which the step is extracted.

    Returns:
      A :py:class:`.CheckpointMetadata` object containing a `dict[str, Any]`
      describing the checkpointables, along with checkpoint timestamp and
      metrics information.
    """
    with context_lib.get_context(self._context):
      checkpoint = self._resolve_existing_checkpoint(step)
      del step
      checkpoint_metadata = metadata_loading.checkpointables_metadata(
          self._manager.directory
          / self._step_name_format.build_name(checkpoint.step)
      )
      return training_metadata_types.CheckpointMetadata[dict[str, Any]](
          step=checkpoint.step,
          path=checkpoint_metadata.path,
          metadata=checkpoint_metadata.metadata,
          init_timestamp_nsecs=checkpoint_metadata.init_timestamp_nsecs,
          commit_timestamp_nsecs=checkpoint_metadata.commit_timestamp_nsecs,
          custom_metadata=checkpoint_metadata.custom_metadata,
          metrics=checkpoint.metrics,
      )

  def root_metadata(
      self,
  ) -> training_metadata_types.RootMetadata:
    with context_lib.get_context(self._context):
      metadata = self._manager.metadata(None)
      return RootMetadata(
          directory=self.directory, custom_metadata=metadata.custom_metadata
      )

  def _wait_for_deletion(self) -> None:
    """Waits for the pending deletion, if any, and reports its failure once."""
    pending, self._pending_delete = self._pending_delete, None
    if pending is not None:
      pending.result()

  def delete(
      self,
      step: int | CheckpointMetadata,
      *,
      checkpointable_name: str | None = None,
      missing_ok: bool = False,
  ) -> bool:
    """Deletes a checkpoint, or a single checkpointable, at the given step.

    This method behaves similarly to the standalone free function
    :py:func:`~orbax.checkpoint.v1.delete` (see documentation), but performs
    additional tasks related to managing a sequence of checkpoint steps.

    It consists roughly of the following steps:
      - Wait for any save or deletion already in progress to finish.
      - Delete the checkpoint (or checkpointable) in the directory given by
        `root_directory / <step_format>`.
      - If the entire checkpoint was deleted, remove the step from
        :py:attr:`.checkpoints`.
      - Return whether a deletion occurred.

    The step is always deleted when requested, regardless of the
    :py:class:`.PreservationPolicy`. The operation blocks until complete. For
    improved performance, consider using :py:meth:`.delete_async` instead.

    If `checkpointable_name` is None, the entire checkpoint at the step is
    deleted. Otherwise, only the checkpointable with that name is deleted, and
    the rest of the checkpoint remains loadable. Deletion is not atomic. If it
    is interrupted (e.g. by preemption), call this method again with the same
    arguments to finish the deletion.

    By default, files are permanently removed. To instead move deleted files to
    a separate location, for cleanup by an external process, configure
    :py:class:`~orbax.checkpoint.v1.options.DeletionOptions` in the `context`
    provided to the `Checkpointer`.

    Example usage:
      1. Basic Usage:
         Delete the entire checkpoint at a specific step::

           from orbax.checkpoint.v1 import training

           ckptr = training.Checkpointer(directory)
           ckptr.save(step=0, state=tree)

           deleted = ckptr.delete(step=0)

           ckptr.close()

      2. Deleting a Single Checkpointable:
         Delete one named checkpointable (e.g. optimizer state) while keeping
         the rest of the checkpoint loadable::

           from orbax.checkpoint.v1 import training

           ckptr = training.Checkpointer(directory)
           ckptr.save_checkpointables(
               step=0,
               checkpointables={'model': my_model_state, 'optimizer': my_opt},
           )

           ckptr.delete(step=0, checkpointable_name='optimizer')

           # 'model' can still be loaded.
           restored_items = ckptr.load_checkpointables(step=0)
           assert 'model' in restored_items
           assert 'optimizer' not in restored_items

           ckptr.close()

    Args:
      step: The step number or :py:class:`.CheckpointMetadata` to delete.
      checkpointable_name: The name of the checkpointable to delete. If None,
        the entire checkpoint is deleted.
      missing_ok: If True, does not raise an error if the checkpoint or
        checkpointable does not exist.

    Returns:
      True if a deletion occurred (including finishing an interrupted
      deletion). False if the target did not exist and `missing_ok` is True.

    Raises:
      StepNotFoundError: If the step does not exist and `missing_ok` is False.
      FileNotFoundError: If the checkpointable does not exist and `missing_ok`
        is False.
      ValueError: If `checkpointable_name` is invalid, or is the only remaining
        checkpointable in the checkpoint. Delete the entire step instead.
      DeletionRecoveryError: If a previously interrupted deletion of this
        checkpoint conflicts with this request.
    """
    response = self.delete_async(
        step, checkpointable_name=checkpointable_name, missing_ok=missing_ok
    )
    self._wait_for_deletion()
    return response.result()

  def delete_async(
      self,
      step: int | CheckpointMetadata,
      *,
      checkpointable_name: str | None = None,
      missing_ok: bool = False,
  ) -> async_types.AsyncResponse[bool]:
    """Deletes a checkpoint, or a single checkpointable, asynchronously.

    This function is the asynchronous equivalent of :py:meth:`~.delete`.
    Please refer to the documentation of that method for detailed
    descriptions.

    This method executes mostly in the background, blocking the main thread for
    as little time as possible. If the entire checkpoint is being deleted, the
    step is removed from :py:attr:`.checkpoints` immediately. If the deletion
    fails, call :py:meth:`.reload` to rediscover any remaining files. Later
    saves and deletions, as well as :py:meth:`.wait` and :py:meth:`.close`,
    wait for this deletion to finish.

    Example:
      Delete a checkpoint asynchronously::

        ckptr = training.Checkpointer(directory)
        ckptr.save(step=0, state=tree)

        async_response = ckptr.delete_async(step=0)

        # Perform other work here...

        deleted = async_response.result()

    Args:
      step: The step number or :py:class:`.CheckpointMetadata` to delete.
      checkpointable_name: See `delete`.
      missing_ok: See `delete`.

    Returns:
      An `AsyncResponse`, which can be awaited via `result()`, which returns the
      same value as `delete`.
    """
    if isinstance(step, (int, CheckpointMetadata)):
      step = _resolve_integer_step(step)
    deletion_validation.validate_step(step)
    deletion_validation.validate_arguments(checkpointable_name, missing_ok)
    self._wait_for_deletion()
    with self._context:
      self._manager.wait_until_finished()
      path = self.directory / self._step_name_format.build_name(step)
      if not path.exists() and not missing_ok:
        raise errors.StepNotFoundError(f'No checkpoint found at step {step}.')

      def delete_step():
        # Reuse v0's configured step deleter and shared physical implementation.
        self._manager._checkpoint_deleter.delete(step)  # pylint: disable=protected-access

      response = deletion_execution.start(
          path,
          checkpointable_name=checkpointable_name,
          missing_ok=missing_ok,
          managed=True,
          whole_delete=delete_step if checkpointable_name is None else None,
          whole_relocation_name=self._step_name_format.build_name(step),
      )
      if checkpointable_name is None:
        self._manager._checkpoints.delete_if(lambda info: info.step == step)  # pylint: disable=protected-access
      self._pending_delete = response
      return response

  def reload(self):
    """Reloads internal properties from the root directory.

    Updates the list of available checkpoints by rescanning the storage
    location. Use this method to sync the checkpointer with the file system
    if checkpoints have been added or removed externally.
    """
    self._wait_for_deletion()
    self._manager.reload()

  def is_saving_in_progress(self) -> bool:
    """Returns whether a checkpoint save operation is currently in progress.

    Checks if there are any background persistence operations
    currently active.

    Returns:
      `True` if a save operation is in progress, `False` otherwise.
    """
    return self._manager.is_saving_in_progress()

  def wait(self):
    """Waits for any outstanding async operations to complete.

    This method blocks until background saves and deletions have finished.
    Use it before proceeding with dependent actions.
    """
    self._wait_for_deletion()
    self._manager.wait_until_finished()

  def close(self):
    """Waits for pending async operations to complete and releases resources.

    This method blocks until background saves and deletions have finished.
    It also performs necessary cleanup, such as closing file handles.
    """
    try:
      self._wait_for_deletion()
    finally:
      self._manager.close()

  def __contextmanager__(
      self,
  ) -> Iterable[Checkpointer]:
    try:
      yield self
    finally:
      self.close()

  @deprecated('Use `save` instead.')
  def save_pytree(self, *args, **kwargs):
    return self.save(*args, **kwargs)

  @deprecated('Use `save_async` instead.')
  def save_pytree_async(self, *args, **kwargs):
    return self.save_async(*args, **kwargs)

  @deprecated('Use `load` instead.')
  def load_pytree(self, *args, **kwargs):
    return self.load(*args, **kwargs)

  @deprecated('Use `load_async` instead.')
  def load_pytree_async(self, *args, **kwargs):
    return self.load_async(*args, **kwargs)

  @deprecated('Use `metadata` instead.')
  def pytree_metadata(self, *args, **kwargs):
    return self.metadata(*args, **kwargs)
