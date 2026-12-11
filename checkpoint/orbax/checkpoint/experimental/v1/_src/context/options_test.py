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

"""Tests for checkpoint file options."""

import dataclasses
import inspect
import threading
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
import jax.numpy as jnp
from orbax.checkpoint import options as v0_options_lib
from orbax.checkpoint.v0._src.checkpointers import async_checkpointer
from orbax.checkpoint.v0._src.path import async_path
from orbax.checkpoint.v0._src.serialization import limits
from orbax.checkpoint.v0._src.serialization import memory_regulator as memory_regulator_lib
from orbax.checkpoint.experimental.v1._src.context import context as context_lib
from orbax.checkpoint.experimental.v1._src.context import options as ocp_options
from orbax.checkpoint.experimental.v1._src.partial import saving as partial_saving
from orbax.checkpoint.experimental.v1._src.saving import execution
from orbax.checkpoint.experimental.v1._src.saving import saving
from orbax.checkpoint.experimental.v1._src.serialization import registration
from orbax.checkpoint.experimental.v1._src.serialization import types as serialization_types
from orbax.checkpoint.experimental.v1._src.training import checkpointer as training_checkpointer
from orbax.checkpoint.experimental.v1._src.training import save_decision_policies



class _MockMemoryProfiler(memory_regulator_lib.MemoryProfiler):

  def __init__(self, total_memory_gib: float = 250.0):
    super().__init__()
    self._total_memory_gib = total_memory_gib
    self._lock = threading.Lock()
    self._events: list[str] = []
    self._start_thread_ids: list[int] = []
    self._end_thread_ids: list[int] = []
    self._is_active = False
    self.start_error: Exception | None = None
    self.end_error: Exception | None = None

  def profiler_start(self) -> None:
    if self.start_error is not None:
      raise self.start_error
    with self._lock:
      self._events.append('start')
      self._start_thread_ids.append(threading.get_ident())
      self._is_active = True

  def profiler_end(self) -> None:
    with self._lock:
      self._events.append('end')
      self._end_thread_ids.append(threading.get_ident())
      self._is_active = False
    if self.end_error is not None:
      raise self.end_error

  def record_peak_gib(self, peak_gib: float) -> None:
    with self._lock:
      if self._is_active:
        self._peak_usage_bytes = int(peak_gib * 1024**3)

  @property
  def events(self) -> list[str]:
    """The 'start' and 'end' calls, in order."""
    with self._lock:
      return list(self._events)

  @property
  def start_count(self) -> int:
    with self._lock:
      return len(self._start_thread_ids)

  @property
  def end_count(self) -> int:
    with self._lock:
      return len(self._end_thread_ids)

  @property
  def start_thread_ids(self) -> list[int]:
    with self._lock:
      return list(self._start_thread_ids)

  @property
  def end_thread_ids(self) -> list[int]:
    with self._lock:
      return list(self._end_thread_ids)

  @property
  def is_active(self) -> bool:
    with self._lock:
      return self._is_active

  @property
  def peak_usage_bytes(self) -> int:
    with self._lock:
      return self._peak_usage_bytes

  @property
  def total_memory_gib(self) -> float:
    return self._total_memory_gib


class _AsyncProfilerObservationCallback(
    serialization_types.SerializationStatusCallback
):

  def __init__(
      self,
      profiler: _MockMemoryProfiler,
      *,
      peak_gib_on_transfer: float | None = None,
      transfer_reached: threading.Event | None = None,
      release_background: threading.Event | None = None,
      blocking_error: Exception | None = None,
      background_error: Exception | None = None,
  ):
    self._profiler = profiler
    self._peak_gib_on_transfer = peak_gib_on_transfer
    self._transfer_reached = transfer_reached
    self._release_background = release_background
    self._blocking_error = blocking_error
    self._background_error = background_error
    self._lock = threading.Lock()
    self.transfer_active_states: list[bool] = []
    self.write_active_states: list[bool] = []

  def key_priority(
      self,
      keypath: serialization_types.tree_types.PyTreeKeyPath,
  ) -> serialization_types.TransferPriority:
    del keypath
    if self._blocking_error is not None:
      raise self._blocking_error
    return serialization_types.TransferPriority.ASYNCHRONOUS_DEPRIORITIZED

  def on_transfer_start(
      self, keypath: serialization_types.tree_types.PyTreeKeyPath
  ) -> None:
    del keypath

  def on_transfer_end(
      self, keypath: serialization_types.tree_types.PyTreeKeyPath
  ) -> None:
    del keypath
    with self._lock:
      self.transfer_active_states.append(self._profiler.is_active)
    if self._peak_gib_on_transfer is not None:
      self._profiler.record_peak_gib(self._peak_gib_on_transfer)
    if self._transfer_reached is not None:
      self._transfer_reached.set()
    if self._release_background is not None:
      self._release_background.wait(timeout=10.0)
    if self._background_error is not None:
      raise self._background_error

  def on_write_start(
      self, keypath: serialization_types.tree_types.PyTreeKeyPath
  ) -> None:
    del keypath

  def on_write_end(
      self, keypath: serialization_types.tree_types.PyTreeKeyPath
  ) -> None:
    del keypath
    with self._lock:
      self.write_active_states.append(self._profiler.is_active)


def _trace(events: list[tuple[str, str, str]], op: str):
  """Patches `async_path.<op>` to record (op, path, thread name)."""
  orig = getattr(async_path, op)

  async def traced(path, *args, **kwargs):
    events.append((op, str(path), threading.current_thread().name))
    return await orig(path, *args, **kwargs)

  return mock.patch.object(async_path, op, side_effect=traced)


class FileOptionsTest(parameterized.TestCase):

  def test_v0_conversion_with_none_options(self):
    opts = ocp_options.FileOptions()
    v0_opts = opts.v0()
    self.assertIsInstance(v0_opts, v0_options_lib.FileOptions)
    self.assertIsNone(v0_opts.path_permission_mode)
    self.assertTrue(v0_opts.skip_sync_file_validations)

  def test_v0_conversion_with_all_options(self):

    opts = ocp_options.FileOptions(
        path_permission_mode=0o777,
        # Non-default value, so the test checks it is carried over.
        skip_sync_file_validations=False,
    )
    v0_opts = opts.v0()
    self.assertIsInstance(v0_opts, v0_options_lib.FileOptions)
    self.assertEqual(v0_opts.path_permission_mode, 0o777)
    self.assertFalse(v0_opts.skip_sync_file_validations)

  @parameterized.parameters((False,), (True,))
  def test_save_async_overwrite_removal_thread(
      self, skip_sync_file_validations
  ):
    """Removal runs off MainThread only when deferral is enabled."""
    directory = epath.Path(self.create_tempdir().full_path) / 'ckpt'
    pytree = {'a': jnp.ones((2,))}
    saving.save(str(directory), pytree)
    self.assertTrue(directory.exists())

    events: list[tuple[str, str, str]] = []
    ctx = context_lib.Context()
    ctx.file_options.skip_sync_file_validations = skip_sync_file_validations
    with (
        ctx,
        _trace(events, 'exists'),
        _trace(events, 'rmtree'),
        _trace(events, 'mkdir'),
    ):
      response = saving.save_async(
          str(directory),
          {'a': jnp.ones((2,)) * 2},
          overwrite=True,
      )
      response.result()

    dir_events = [(op, th) for op, arg, th in events if arg == str(directory)]
    main_thread_ops = [op for op, th in dir_events if th == 'MainThread']
    if skip_sync_file_validations:
      self.assertEmpty(main_thread_ops)
    else:
      self.assertIn('rmtree', main_thread_ops)
    ops_order = [
        op for op, arg, _ in events if op == 'mkdir' or arg == str(directory)
    ]
    self.assertLess(ops_order.index('rmtree'), ops_order.index('mkdir'))


class AtomicityOptionsTest(parameterized.TestCase):

  def test_v0_conversion_maps_correctly(self):
    opts = ocp_options.AtomicityOptions(
        mode=ocp_options.AtomicityMode.COMMIT_FILE
    )

    v0_opts = opts.v0()

    self.assertIsInstance(v0_opts, v0_options_lib.AtomicityOptions)
    self.assertEqual(v0_opts.mode, v0_options_lib.AtomicityMode.COMMIT_FILE)


class MemoryOptionsTest(parameterized.TestCase):

  def test_memory_options_propagation(self):
    def is_prioritized_key_fn(path):
      del path
      return True

    ctx = context_lib.Context()
    ctx.memory.write_concurrent_bytes = 1024
    ctx.memory.read_concurrent_bytes = 2048
    ctx.memory.transfer_concurrent_bytes = 512
    ctx.memory.is_prioritized_key_fn = is_prioritized_key_fn  # pyrefly: ignore[bad-assignment]
    ctx.memory.copy_device_arrays_for_async_transfer = True
    with ctx:
      with mock.patch(
          'orbax.checkpoint.v0._src.handlers.base_pytree_checkpoint_handler.BasePyTreeCheckpointHandler',
          autospec=True,
      ) as mock_handler_class:
        # Mock async_save to return a future as expected by PyTreeHandler.save
        mock_handler_instance = mock_handler_class.return_value
        mock_handler_instance.async_save.return_value = (
            mock.MagicMock()
        )  # Awaitable

        pytree = {'a': jnp.ones((1,))}

        # save will eventually call BasePyTreeCheckpointHandler
        try:
          saving.save('/tmp/test', pytree)
        except Exception:  # pylint: disable=broad-except
          # We might get some errors because we mocked too much,
          # but we check if mock_handler_class was called.
          pass

        mock_handler_class.assert_called()
        # Find the call that has our expected arguments
        found = False
        for call in mock_handler_class.call_args_list:
          kwargs = call.kwargs
          if (
              kwargs.get('save_concurrent_bytes') == 1024
              and kwargs.get('restore_concurrent_bytes') == 2048
              and kwargs.get('save_device_host_concurrent_bytes') == 512
              and kwargs.get('is_prioritized_key_fn') == is_prioritized_key_fn  # pylint: disable=comparison-with-callable
              and kwargs.get('copy_device_arrays_for_async_transfer')
          ):
            found = True
            break
        self.assertTrue(
            found,
            f'Expected call not found in {mock_handler_class.call_args_list}',
        )

  def test_memory_regulator_and_expected_surge_bytes_with_save(self):
    profiler = _MockMemoryProfiler(total_memory_gib=250.0)
    profiler._peak_usage_bytes = int(100 * 1024**3)
    regulator_options = ocp_options.MemoryOptions.RegulatorOptions(
        max_memory_limit_gib=80.0, ki=0.0, kd=0.0, profiler=profiler
    )

    ctx = context_lib.Context()
    ctx.memory.regulator_options = regulator_options
    # Verify regulator takes precedence over static transfer_concurrent_bytes.
    ctx.memory.transfer_concurrent_bytes = 512

    directory = epath.Path(self.create_tempdir().full_path)
    pytree = {'a': jnp.ones((2,))}

    with mock.patch.object(
        limits, 'get_byte_limiter', wraps=limits.get_byte_limiter
    ) as spy_limiter:
      with ctx:
        saving.save_checkpointables(
            directory / 'step0', {'model': pytree, 'opt': pytree}
        )
      spy_limiter.assert_any_call(50 * 1024**3)
      self.assertNotIn(mock.call(512), spy_limiter.call_args_list)

    # One regulate() call per checkpoint save even with two PyTrees, with
    # `profiler_start()` on the calling thread and `profiler_end()` on the
    # background finalization thread.
    # error = 200 - 100 = 100 -> adjustment = 0.4 * 100 = 40 -> 10 + 40 = 50 GiB
    calling_thread_id = threading.get_ident()
    self.assertEqual(profiler.start_thread_ids, [calling_thread_id])
    self.assertLen(profiler.end_thread_ids, 1)
    self.assertNotIn(calling_thread_id, profiler.end_thread_ids)
    self.assertEqual(
        regulator_options.regulator.current_limit_bytes, 50 * 1024**3
    )

    # Simulate steady state at target (200 GiB) and an expected surge of 15 GiB.
    profiler._peak_usage_bytes = int(200 * 1024**3)
    surge_ctx = context_lib.Context(ctx)
    surge_ctx.memory.expected_surge_bytes = 15 * 1024**3
    self.assertIsNotNone(surge_ctx.memory.regulator_options)
    assert surge_ctx.memory.regulator_options is not None
    self.assertIsNot(surge_ctx.memory.regulator_options, regulator_options)
    self.assertIs(
        surge_ctx.memory.regulator_options.regulator,
        regulator_options.regulator,
    )

    with mock.patch.object(
        limits, 'get_byte_limiter', wraps=limits.get_byte_limiter
    ) as spy_limiter:
      with surge_ctx:
        saving.save_checkpointables(directory / 'step1', {'model': pytree})
      spy_limiter.assert_any_call(35 * 1024**3)

    self.assertEqual(profiler.start_count, 2)
    self.assertEqual(profiler.end_count, 2)
    self.assertEqual(
        regulator_options.regulator.current_limit_bytes, 35 * 1024**3
    )

    # Next save without expected_surge_bytes restores the 50 GiB limit.
    with mock.patch.object(
        limits, 'get_byte_limiter', wraps=limits.get_byte_limiter
    ) as spy_limiter:
      with ctx:
        saving.save_checkpointables(directory / 'step2', {'model': pytree})
      spy_limiter.assert_any_call(50 * 1024**3)

    self.assertEqual(profiler.start_count, 3)
    self.assertEqual(profiler.end_count, 3)
    self.assertEqual(
        regulator_options.regulator.current_limit_bytes, 50 * 1024**3
    )

    # If the regulator is removed, saving falls back to
    # transfer_concurrent_bytes (512).
    unregulated_ctx = context_lib.Context(ctx)
    unregulated_ctx.memory.regulator_options = None
    with mock.patch.object(
        limits, 'get_byte_limiter', wraps=limits.get_byte_limiter
    ) as spy_limiter:
      with unregulated_ctx:
        saving.save_checkpointables(directory / 'step3', {'model': pytree})
      spy_limiter.assert_any_call(512)

    self.assertEqual(profiler.start_count, 3)
    self.assertEqual(profiler.end_count, 3)

  def test_memory_regulator_with_training_checkpointer(self):
    profiler = _MockMemoryProfiler(total_memory_gib=250.0)
    profiler._peak_usage_bytes = int(100 * 1024**3)
    regulator_options = ocp_options.MemoryOptions.RegulatorOptions(
        max_memory_limit_gib=80.0, ki=0.0, kd=0.0, profiler=profiler
    )

    ctx = context_lib.Context()
    ctx.memory.regulator_options = regulator_options

    directory = epath.Path(self.create_tempdir().full_path)
    pytree = {'a': jnp.ones((2,))}

    ckptr = training_checkpointer.Checkpointer(
        directory,
        save_decision_policy=save_decision_policies.FixedIntervalPolicy(2),
        context=ctx,
    )
    self.addCleanup(ckptr.close)

    # Step 0: saved -> regulated once (`profiler_end()` on background thread).
    with mock.patch.object(
        limits, 'get_byte_limiter', wraps=limits.get_byte_limiter
    ) as spy_limiter:
      self.assertTrue(ckptr.save_checkpointables(0, {'model': pytree}))
      spy_limiter.assert_any_call(50 * 1024**3)
    calling_thread_id = threading.get_ident()
    self.assertEqual(profiler.start_thread_ids, [calling_thread_id])
    self.assertLen(profiler.end_thread_ids, 1)
    self.assertNotIn(calling_thread_id, profiler.end_thread_ids)
    self.assertEqual(
        regulator_options.regulator.current_limit_bytes, 50 * 1024**3
    )

    # Step 1: skipped by policy -> regulator must not step.
    self.assertFalse(ckptr.save_checkpointables(1, {'model': pytree}))
    self.assertEqual(profiler.start_count, 1)
    self.assertEqual(profiler.end_count, 1)
    self.assertEqual(
        regulator_options.regulator.current_limit_bytes, 50 * 1024**3
    )

    # Step 2: surge step via child Context.
    profiler._peak_usage_bytes = int(200 * 1024**3)
    surge_ctx = context_lib.Context(ctx)
    surge_ctx.memory.expected_surge_bytes = 15 * 1024**3
    with mock.patch.object(
        limits, 'get_byte_limiter', wraps=limits.get_byte_limiter
    ) as spy_limiter:
      with surge_ctx:
        self.assertTrue(ckptr.save_checkpointables(2, {'model': pytree}))
      spy_limiter.assert_any_call(35 * 1024**3)
    self.assertEqual(profiler.start_count, 2)
    self.assertEqual(profiler.end_count, 2)
    self.assertEqual(
        regulator_options.regulator.current_limit_bytes, 35 * 1024**3
    )

    # Step 4: normal save -> recovers from surge.
    with mock.patch.object(
        limits, 'get_byte_limiter', wraps=limits.get_byte_limiter
    ) as spy_limiter:
      self.assertTrue(ckptr.save_checkpointables(4, {'model': pytree}))
      spy_limiter.assert_any_call(50 * 1024**3)
    self.assertEqual(profiler.start_count, 3)
    self.assertEqual(profiler.end_count, 3)
    self.assertEqual(
        regulator_options.regulator.current_limit_bytes, 50 * 1024**3
    )

  def test_regulator_options_are_immutable(self):
    regulator_options = ocp_options.MemoryOptions.RegulatorOptions(
        max_memory_limit_gib=80.0, profiler=_MockMemoryProfiler()
    )
    ctx = context_lib.Context()
    ctx.memory.regulator_options = regulator_options
    child_regulator_options = context_lib.Context(ctx).memory.regulator_options
    assert child_regulator_options is not None

    with self.assertRaises(dataclasses.FrozenInstanceError):
      regulator_options.kp = 0.6  # pyrefly: ignore[read-only]
    with self.assertRaises(dataclasses.FrozenInstanceError):
      child_regulator_options.kp = 0.6  # pyrefly: ignore[read-only]
    self.assertEqual(regulator_options.regulator.kp, 0.4)

  def test_replacing_regulator_options_starts_new_regulator(self):
    regulator_options = ocp_options.MemoryOptions.RegulatorOptions(
        max_memory_limit_gib=80.0, profiler=_MockMemoryProfiler()
    )
    regulator_options.regulator.current_limit_bytes = 30 * 1024**3
    ctx = context_lib.Context()
    ctx.memory.regulator_options = regulator_options

    child_ctx = context_lib.Context(ctx)
    new_regulator_options = dataclasses.replace(regulator_options, kp=0.6)
    child_ctx.memory.regulator_options = new_regulator_options

    # The child gets a fresh regulator; the parent's is unchanged.
    self.assertIsNot(
        new_regulator_options.regulator, regulator_options.regulator
    )
    self.assertEqual(new_regulator_options.regulator.kp, 0.6)
    self.assertEqual(
        new_regulator_options.regulator.current_limit_bytes, 10 * 1024**3
    )
    self.assertIs(ctx.memory.regulator_options, regulator_options)
    self.assertEqual(regulator_options.regulator.kp, 0.4)
    self.assertEqual(
        regulator_options.regulator.current_limit_bytes, 30 * 1024**3
    )

  def test_regulator_options_require_profiler(self):
    kwargs: dict[str, Any] = {'max_memory_limit_gib': 80.0}
    with self.assertRaises(TypeError):
      ocp_options.MemoryOptions.RegulatorOptions(**kwargs)

    kwargs['profiler'] = None
    with self.assertRaisesRegex(ValueError, 'requires a `profiler`'):
      ocp_options.MemoryOptions.RegulatorOptions(**kwargs)

  def test_regulator_options_with_partial_save(self):
    profiler = _MockMemoryProfiler()
    profiler._peak_usage_bytes = int(100 * 1024**3)
    ctx = context_lib.Context()
    ctx.memory.regulator_options = ocp_options.MemoryOptions.RegulatorOptions(
        max_memory_limit_gib=80.0, ki=0.0, kd=0.0, profiler=profiler
    )
    path = epath.Path(self.create_tempdir().full_path) / 'ckpt'

    with mock.patch.object(
        limits, 'get_byte_limiter', wraps=limits.get_byte_limiter
    ) as spy_limiter:
      with ctx:
        partial_saving.save(path, {'a': jnp.ones((2,))})
        # error = 200 - 100 = 100 -> 10 + 0.4 * 100 = 50 GiB
        spy_limiter.assert_any_call(50 * 1024**3)
        partial_saving.save(path, {'b': jnp.ones((2,))})
        # 50 + 40 = 90 GiB, clamped to the 80 GiB maximum.
        spy_limiter.assert_any_call(80 * 1024**3)

    # One regulate() call per partial save.
    self.assertEqual(profiler.start_count, 2)
    self.assertEqual(profiler.end_count, 2)

  def test_memory_options_callback_propagation(self):
    class DummyCallback(serialization_types.SerializationStatusCallback):

      def key_priority(
          self,
          keypath: serialization_types.tree_types.PyTreeKeyPath,
      ) -> serialization_types.TransferPriority:
        del keypath
        return serialization_types.TransferPriority.ASYNCHRONOUS_DEPRIORITIZED

      def on_transfer_start(
          self, keypath: serialization_types.tree_types.PyTreeKeyPath
      ) -> None:
        pass

      def on_transfer_end(
          self, keypath: serialization_types.tree_types.PyTreeKeyPath
      ) -> None:
        pass

      def on_write_start(
          self, keypath: serialization_types.tree_types.PyTreeKeyPath
      ) -> None:
        pass

      def on_write_end(
          self, keypath: serialization_types.tree_types.PyTreeKeyPath
      ) -> None:
        pass

    callback = DummyCallback()
    ctx = context_lib.Context()
    ctx.memory.serialization_status_callback = callback

    # Assert get_array_handler propagates it.
    handler = registration.get_array_handler(ctx)
    self.assertEqual(handler._callback, callback)

  def _make_regulated_ctx(
      self,
      profiler: _MockMemoryProfiler,
      *,
      callback: _AsyncProfilerObservationCallback | None = None,
      ki: float = 0.0,
      kd: float = 0.0,
  ) -> tuple[context_lib.Context, ocp_options.MemoryOptions.RegulatorOptions]:
    regulator_options = ocp_options.MemoryOptions.RegulatorOptions(
        max_memory_limit_gib=80.0, ki=ki, kd=kd, profiler=profiler
    )
    ctx = context_lib.Context()
    ctx.memory.regulator_options = regulator_options
    if callback is not None:
      ctx.memory.serialization_status_callback = callback
    return ctx, regulator_options

  def _make_checkpointer(
      self,
      directory: epath.Path,
      ctx: context_lib.Context,
      *,
      ignore_close_error: bool = False,
  ) -> training_checkpointer.Checkpointer:
    ckptr = training_checkpointer.Checkpointer(
        directory,
        save_decision_policy=save_decision_policies.FixedIntervalPolicy(1),  # pyrefly: ignore[bad-argument-type]
        context=ctx,
    )
    if ignore_close_error:
      def _close():
        try:
          ckptr.close()
        except RuntimeError:
          pass
      self.addCleanup(_close)
    else:
      self.addCleanup(ckptr.close)
    return ckptr

  @parameterized.named_parameters(
      ('save_async', 'save_async'),
      ('training_checkpointer', 'checkpointer'),
      ('partial_save_async', 'partial_save_async'),
  )
  def test_memory_regulator_profiles_async_d2h_transfers(self, save_mode: str):
    profiler = _MockMemoryProfiler(total_memory_gib=250.0)
    profiler._peak_usage_bytes = int(100 * 1024**3)
    transfer_reached = threading.Event()
    release_background = threading.Event()
    self.addCleanup(release_background.set)
    callback = _AsyncProfilerObservationCallback(
        profiler,
        peak_gib_on_transfer=230.0,
        transfer_reached=transfer_reached,
        release_background=release_background,
    )
    ctx, regulator_options = self._make_regulated_ctx(profiler)
    step0_ctx = context_lib.Context(ctx)
    step0_ctx.memory.serialization_status_callback = callback
    directory = epath.Path(self.create_tempdir().full_path)
    pytree: Any = {'a': jnp.ones((2,))}
    ckptr = (
        self._make_checkpointer(directory, ctx)
        if save_mode == 'checkpointer'
        else None
    )

    with step0_ctx:
      if save_mode == 'save_async':
        response = saving.save_async(directory / 'step0', pytree)
      elif save_mode == 'partial_save_async':
        response = partial_saving.save_async(directory / 'ckpt', pytree)
      else:
        assert ckptr is not None
        response = ckptr.save_async(0, pytree)
        assert response is not None

    try:
      self.assertTrue(transfer_reached.wait(timeout=10.0))
      # Profiler must stay active while async D2H and writes are in flight.
      self.assertEqual(profiler.events, ['start'])
      self.assertTrue(profiler.is_active)
    finally:
      release_background.set()

    response.result()
    calling_thread_id = threading.get_ident()
    self.assertEqual(profiler.events, ['start', 'end'])
    self.assertFalse(profiler.is_active)
    self.assertEqual(profiler.start_thread_ids, [calling_thread_id])
    self.assertNotIn(calling_thread_id, profiler.end_thread_ids)
    self.assertNotEmpty(callback.transfer_active_states)
    self.assertTrue(all(callback.transfer_active_states))
    if save_mode != 'partial_save_async':
      self.assertNotEmpty(callback.write_active_states)
      self.assertTrue(all(callback.write_active_states))
      self.assertEqual(profiler.peak_usage_gib, 230.0)
      self.assertEqual(
          regulator_options.regulator.current_limit_bytes, 50 * 1024**3
      )
      # Next save regulates against the 230 GiB background peak:
      # error = 200 - 230 = -30 -> 50 + 0.4 * -30 = 38 GiB.
      if save_mode == 'save_async':
        with ctx:
          saving.save(directory / 'step1', pytree)
      else:
        assert ckptr is not None
        self.assertTrue(ckptr.save(1, pytree))
      self.assertEqual(
          regulator_options.regulator.current_limit_bytes, 38 * 1024**3
      )

  @parameterized.named_parameters(
      ('save_async_blocking', 'save_async', 'blocking', 'blocking failure'),
      (
          'save_async_background',
          'save_async',
          'background',
          'background failure',
      ),
      (
          'save_async_deferred_dir',
          'save_async',
          'deferred_dir',
          'already exists',
      ),
      ('checkpointer_blocking', 'checkpointer', 'blocking', 'blocking failure'),
      (
          'checkpointer_background',
          'checkpointer',
          'background',
          'background failure',
      ),
  )
  def test_memory_regulator_ends_profiling_on_error(
      self, save_mode: str, failure_stage: str, expected_error: str
  ):
    profiler = _MockMemoryProfiler(total_memory_gib=250.0)
    # A failing `profiler_end()` must never replace the save error.
    profiler.end_error = RuntimeError('profiler failure')
    directory = epath.Path(self.create_tempdir().full_path)
    pytree: Any = {'a': jnp.ones((2,))}
    ctx, _ = self._make_regulated_ctx(profiler)
    if failure_stage == 'blocking':
      ctx.asynchronous.create_directories_asynchronously = False
    elif failure_stage == 'deferred_dir':
      saving.save(directory / 'step0', pytree)
      ctx.asynchronous.create_directories_asynchronously = True
      ctx.file.skip_sync_file_validations = True

    ckptr = None
    if save_mode == 'checkpointer':
      ckptr = self._make_checkpointer(
          directory, ctx, ignore_close_error=(failure_stage == 'background')
      )
    step_ctx = context_lib.Context(ctx)
    if failure_stage == 'blocking':
      step_ctx.memory.serialization_status_callback = (
          _AsyncProfilerObservationCallback(
              profiler, blocking_error=RuntimeError('blocking failure')
          )
      )
    elif failure_stage == 'background':
      step_ctx.memory.serialization_status_callback = (
          _AsyncProfilerObservationCallback(
              profiler, background_error=RuntimeError('background failure')
          )
      )

    exc_type = ValueError if failure_stage == 'deferred_dir' else RuntimeError
    if failure_stage == 'blocking':
      with step_ctx, self.assertRaisesRegex(exc_type, expected_error):
        if save_mode == 'save_async':
          saving.save_async(directory / 'step0', pytree)
        else:
          assert ckptr is not None
          ckptr.save_async(0, pytree)
      self.assertEqual(profiler.end_thread_ids, [threading.get_ident()])
    else:
      with step_ctx:
        if save_mode == 'save_async':
          response = saving.save_async(
              directory / 'step0', pytree, overwrite=False
          )
        else:
          assert ckptr is not None
          response = ckptr.save_async(0, pytree)
          assert response is not None
      with self.assertRaisesRegex(exc_type, expected_error):
        response.result()
    self.assertEqual(profiler.events, ['start', 'end'])
    self.assertFalse(profiler.is_active)

  def test_memory_regulator_ends_profiling_on_save_async_handoff_error(self):
    profiler = _MockMemoryProfiler(total_memory_gib=250.0)
    profiler.end_error = RuntimeError('profiler failure')
    ctx, _ = self._make_regulated_ctx(profiler)
    ctx.asynchronous.create_directories_asynchronously = False
    directory = epath.Path(self.create_tempdir().full_path)
    pytree: Any = {'a': jnp.ones((2,))}
    background_awaitables = []

    def _fail_handoff(background_awaitable, *unused_args, **unused_kwargs):
      background_awaitables.append(background_awaitable)
      raise RuntimeError('handoff failure')

    with (
        mock.patch.object(
            execution._SaveResponse,
            'create',
            autospec=True,
            side_effect=_fail_handoff,
        ),
        ctx,
        self.assertRaisesRegex(RuntimeError, 'handoff failure'),
    ):
      saving.save_async(directory / 'step0', pytree)

    self.assertEqual(profiler.events, ['start', 'end'])
    self.assertFalse(profiler.is_active)
    self.assertLen(background_awaitables, 1)
    self.assertEqual(
        inspect.getcoroutinestate(background_awaitables[0]),
        inspect.CORO_CLOSED,
    )

  @parameterized.named_parameters(
      ('save_async', 'save_async'), ('training_checkpointer', 'checkpointer')
  )
  def test_memory_regulator_profiler_end_error_does_not_fail_save(
      self, save_mode: str
  ):
    profiler = _MockMemoryProfiler(total_memory_gib=250.0)
    profiler.end_error = RuntimeError('profiler failure')
    ctx, _ = self._make_regulated_ctx(profiler)
    directory = epath.Path(self.create_tempdir().full_path)
    pytree: Any = {'a': jnp.ones((2,))}

    with self.assertLogs(level='WARNING') as log_context:
      if save_mode == 'save_async':
        with ctx:
          response = saving.save_async(directory / 'step0', pytree)
        response.result()
        self.assertTrue((directory / 'step0').exists())
      else:
        ckptr = self._make_checkpointer(directory, ctx)
        response = ckptr.save_async(0, pytree)
        assert response is not None
        self.assertTrue(response.result())
        ckptr.wait()
        self.assertIsNotNone(ckptr.latest)
    self.assertEqual(profiler.end_count, 1)
    self.assertRegex(
        '\n'.join(log_context.output),
        'Failed in on_(finalize|finish_callback)',
    )

  @parameterized.named_parameters(
      ('save_async', 'save_async'), ('training_checkpointer', 'checkpointer')
  )
  def test_memory_regulator_profiler_start_error_fails_save(
      self, save_mode: str
  ):
    profiler = _MockMemoryProfiler(total_memory_gib=250.0)
    profiler.start_error = RuntimeError('profiler start failure')
    ctx, _ = self._make_regulated_ctx(profiler)
    directory = epath.Path(self.create_tempdir().full_path)
    pytree: Any = {'a': jnp.ones((2,))}
    ckptr = (
        self._make_checkpointer(directory, ctx)
        if save_mode == 'checkpointer'
        else None
    )

    with self.assertRaisesRegex(RuntimeError, 'profiler start failure'):
      if save_mode == 'save_async':
        with ctx:
          saving.save_async(directory / 'step0', pytree)
      else:
        assert ckptr is not None
        ckptr.save_async(0, pytree)
    self.assertEqual(profiler.events, [])

    # The next save is profiled as usual once `profiler_start()` recovers.
    profiler.start_error = None
    if save_mode == 'save_async':
      with ctx:
        saving.save(directory / 'step1', pytree)
    else:
      assert ckptr is not None
      self.assertTrue(ckptr.save(1, pytree))
    self.assertEqual(profiler.events, ['start', 'end'])

  def test_memory_regulator_does_not_regulate_save_overlapping_save_async(self):
    profiler = _MockMemoryProfiler(total_memory_gib=250.0)
    profiler._peak_usage_bytes = int(100 * 1024**3)
    transfer_reached = threading.Event()
    release_background = threading.Event()
    self.addCleanup(release_background.set)
    overlapping_ctx, regulator_options = self._make_regulated_ctx(profiler)
    in_flight_ctx = context_lib.Context(overlapping_ctx)
    in_flight_ctx.memory.serialization_status_callback = (
        _AsyncProfilerObservationCallback(
            profiler,
            transfer_reached=transfer_reached,
            release_background=release_background,
        )
    )
    directory = epath.Path(self.create_tempdir().full_path)
    pytree: Any = {'a': jnp.ones((2,))}

    with in_flight_ctx:
      in_flight_response = saving.save_async(directory / 'step0', pytree)
    try:
      self.assertTrue(transfer_reached.wait(timeout=10.0))
      with self.assertLogs(level='WARNING') as log_context:
        with overlapping_ctx:
          saving.save(directory / 'step1', pytree)
      self.assertEqual(profiler.events, ['start'])
      self.assertEqual(
          regulator_options.regulator.current_limit_bytes, 50 * 1024**3
      )
    finally:
      release_background.set()

    in_flight_response.result()
    self.assertEqual(profiler.events, ['start', 'end'])
    self.assertTrue((directory / 'step1').exists())
    self.assertIn('still being profiled', '\n'.join(log_context.output))

    # Saves are regulated again once step 0 has finished.
    with overlapping_ctx:
      saving.save(directory / 'step2', pytree)
    self.assertEqual(profiler.events, ['start', 'end', 'start', 'end'])
    self.assertEqual(
        regulator_options.regulator.current_limit_bytes, 80 * 1024**3
    )

  def test_memory_regulator_ends_profiling_on_checkpointer_cancel(self):
    profiler = _MockMemoryProfiler(total_memory_gib=250.0)
    base_ctx, _ = self._make_regulated_ctx(profiler)
    directory = epath.Path(self.create_tempdir().full_path)
    ckptr = self._make_checkpointer(directory, base_ctx)
    transfer_reached = threading.Event()
    release_background = threading.Event()
    self.addCleanup(release_background.set)
    step_ctx = context_lib.Context(base_ctx)
    step_ctx.memory.serialization_status_callback = (
        _AsyncProfilerObservationCallback(
            profiler,
            transfer_reached=transfer_reached,
            release_background=release_background,
        )
    )
    with step_ctx:
      response = ckptr.save_async(0, {'a': jnp.ones((2,))})
    assert response is not None

    orig_cancel = async_checkpointer.AsyncCheckpointer.cancel
    def _cancel_and_release(self_ckptr):
      orig_cancel(self_ckptr)
      release_background.set()

    try:
      self.assertTrue(transfer_reached.wait(timeout=10.0))
      self.assertEqual(profiler.events, ['start'])
      with mock.patch.object(
          async_checkpointer.AsyncCheckpointer,
          'cancel',
          autospec=True,
          side_effect=_cancel_and_release,
      ):
        ckptr.cancel()
    finally:
      release_background.set()

    response.result()
    ckptr.wait()
    self.assertEqual(profiler.events, ['start', 'end'])
    self.assertFalse(profiler.is_active)

  def test_memory_regulator_checkpointer_waits_for_in_flight_save(self):
    profiler = _MockMemoryProfiler(total_memory_gib=250.0)
    base_ctx, _ = self._make_regulated_ctx(profiler)
    directory = epath.Path(self.create_tempdir().full_path)
    ckptr = self._make_checkpointer(directory, base_ctx)
    transfer_reached = threading.Event()
    release_background = threading.Event()
    self.addCleanup(release_background.set)
    step0_ctx = context_lib.Context(base_ctx)
    step0_ctx.memory.serialization_status_callback = (
        _AsyncProfilerObservationCallback(
            profiler,
            transfer_reached=transfer_reached,
            release_background=release_background,
        )
    )
    pytree: Any = {'a': jnp.ones((2,))}
    with step0_ctx:
      step0_response = ckptr.save_async(0, pytree)
    assert step0_response is not None
    self.assertTrue(transfer_reached.wait(timeout=10.0))
    self.assertEqual(profiler.events, ['start'])

    releaser = threading.Timer(0.5, release_background.set)
    releaser.start()
    self.addCleanup(releaser.join)
    step1_response = ckptr.save_async(1, pytree)
    assert step1_response is not None

    self.assertTrue(step0_response.result())
    self.assertTrue(step1_response.result())
    self.assertEqual(profiler.events, ['start', 'end', 'start', 'end'])


if __name__ == '__main__':
  absltest.main()
