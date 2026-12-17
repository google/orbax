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

import contextlib
import copy
import math
import threading
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from orbax.checkpoint.v0._src.serialization import memory_regulator


class MockMemoryProfiler(memory_regulator.MemoryProfiler):

  def __init__(self):
    super().__init__()
    self.started = False
    self.ended = False
    self.start_count = 0
    self.end_count = 0
    self.start_error: Exception | None = None
    self.blocking_time = 0.0
    self.expected_surge = 0.0
    self.total_memory = 0.0

  def profiler_start(self):
    if self.start_error is not None:
      raise self.start_error
    self.started = True
    self.start_count += 1

  def profiler_end(self):
    self.ended = True
    self.end_count += 1

  def get_prev_blocking_time_sec(self):
    return self.blocking_time

  def get_expected_surge_gib(self):
    return self.expected_surge

  @property
  def total_memory_gib(self):
    return self.total_memory


class MemoryRegulatorTest(parameterized.TestCase):

  def test_global_registries_with_callbacks(self):
    profiler = MockMemoryProfiler()
    profiler._peak_usage_bytes = int(25.5 * 1024**3)
    profiler.blocking_time = 12.0
    profiler.expected_surge = 10.0

    memory_regulator.register_memory_profiler(profiler)
    self.addCleanup(memory_regulator.register_memory_profiler, None)

    memory_regulator.profiler_start()
    self.assertTrue(profiler.started)
    memory_regulator.profiler_end()
    self.assertEqual(memory_regulator.profiler_peak_usage_gib(), 25.5)
    self.assertEqual(memory_regulator.get_prev_blocking_time_sec(), 12.0)
    self.assertEqual(memory_regulator.get_expected_surge_gib(), 10.0)

  def test_explicit_profiler_overrides_global(self):
    global_profiler = MockMemoryProfiler()
    global_profiler.expected_surge = 1.0
    memory_regulator.register_memory_profiler(global_profiler)
    self.addCleanup(memory_regulator.register_memory_profiler, None)

    explicit_profiler = MockMemoryProfiler()
    explicit_profiler.expected_surge = 7.0
    explicit_profiler._peak_usage_bytes = int(3 * 1024**3)

    memory_regulator.profiler_start(explicit_profiler)
    self.assertTrue(explicit_profiler.started)
    self.assertFalse(global_profiler.started)
    self.assertEqual(
        memory_regulator.get_expected_surge_gib(explicit_profiler), 7.0
    )
    self.assertEqual(
        memory_regulator.profiler_peak_usage_gib(explicit_profiler), 3.0
    )
    self.assertEqual(memory_regulator.get_expected_surge_gib(), 1.0)

  def test_regulator_uses_its_own_profiler(self):
    profiler = MockMemoryProfiler()
    profiler._peak_usage_bytes = int(100 * 1024**3)
    profiler.total_memory = 250.0
    profiler.expected_surge = 5.0
    controller = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0, profiler=profiler
    )
    with mock.patch.object(
        controller, "get_next_memory_limit", autospec=True, return_value=20.0
    ) as mock_next:
      controller.update_limit_bytes(10 * 1024**3)
    mock_next.assert_called_once_with(
        current_limit_gib=10.0,
        peak_memory_usage_gib=100.0,
        blocking_time_sec=0.0,
        expected_surge_gib=5.0,
        total_memory_gib=250.0,
    )

  def test_update_limit_bytes_carries_state_across_calls(self):
    profiler = MockMemoryProfiler()
    profiler._peak_usage_bytes = int(100 * 1024**3)
    profiler.total_memory = 250.0
    regulator = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0, profiler=profiler
    )
    self.assertEqual(regulator.current_limit_bytes, 10 * 1024**3)

    for expected in [60 * 1024**3, 80 * 1024**3]:
      self.assertEqual(regulator.update_limit_bytes(), expected)
      self.assertEqual(regulator.current_limit_bytes, expected)

  def test_update_limit_bytes_with_registered_profiler(self):
    # Checkpoint handlers pass their own copy of the limit and rely on the
    # registered profiler.
    profiler = MockMemoryProfiler()
    profiler._peak_usage_bytes = int(100 * 1024**3)
    profiler.total_memory = 250.0
    memory_regulator.register_memory_profiler(profiler)
    self.addCleanup(memory_regulator.register_memory_profiler, None)
    regulator = memory_regulator.MemoryRegulator(max_memory_limit_gib=80.0)

    self.assertEqual(regulator.update_limit_bytes(10 * 1024**3), 60 * 1024**3)
    self.assertEqual(regulator.update_limit_bytes(60 * 1024**3), 80 * 1024**3)

  def test_update_limit_bytes_keeps_limit_on_invalid_reading(self):
    profiler = MockMemoryProfiler()
    profiler._peak_usage_bytes = int(100 * 1024**3)
    profiler.total_memory = math.nan
    regulator = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0, profiler=profiler
    )

    self.assertEqual(regulator.update_limit_bytes(), 10 * 1024**3)
    self.assertEqual(
        regulator.update_limit_bytes(33 * 1024**3 + 1), 33 * 1024**3 + 1
    )
    self.assertEqual(regulator.current_limit_bytes, 33 * 1024**3 + 1)

  def test_regulate_steps_once_and_profiles_block(self):
    profiler = MockMemoryProfiler()
    profiler._peak_usage_bytes = int(100 * 1024**3)
    profiler.total_memory = 250.0
    regulator = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0, profiler=profiler
    )

    with mock.patch.object(
        regulator, "update_limit_bytes", wraps=regulator.update_limit_bytes
    ) as update_limit_bytes:
      with regulator.regulate() as limit_bytes:
        self.assertTrue(profiler.started)
        self.assertFalse(profiler.ended)
      update_limit_bytes.assert_called_once_with()
    self.assertTrue(profiler.ended)
    self.assertEqual(limit_bytes, 60 * 1024**3)
    self.assertEqual(regulator.current_limit_bytes, 60 * 1024**3)

  def test_regulate_uses_peak_from_previous_block(self):
    profiler = MockMemoryProfiler()
    profiler._peak_usage_bytes = int(100 * 1024**3)
    profiler.total_memory = 250.0
    regulator = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0, profiler=profiler
    )

    with regulator.regulate() as first_limit_bytes:
      profiler._peak_usage_bytes = int(250 * 1024**3)
    with regulator.regulate() as second_limit_bytes:
      pass

    self.assertEqual(first_limit_bytes, 60 * 1024**3)
    # Target = 200. error = 200 - 250 = -50. p_term = -20.
    # i_term = 0.05 * 50 = 2.5. d_term = 0.1 * (-50 - 100) = -15.
    # new_limit = 60 - 20 + 2.5 - 15 = 27.5.
    self.assertEqual(second_limit_bytes, int(27.5 * 1024**3))

  def test_regulate_ends_profiling_on_error(self):
    profiler = MockMemoryProfiler()
    profiler.total_memory = 250.0
    regulator = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0, profiler=profiler
    )

    with self.assertRaisesRegex(RuntimeError, "save failed"):
      with regulator.regulate():
        raise RuntimeError("save failed")
    self.assertTrue(profiler.ended)

  def test_regulate_does_not_end_profiling_when_start_fails(self):
    profiler = MockMemoryProfiler()
    profiler.total_memory = 250.0
    profiler.start_error = RuntimeError("start failed")
    regulator = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0, profiler=profiler
    )

    with self.assertRaisesRegex(RuntimeError, "start failed"):
      with regulator.regulate():
        pass
    self.assertFalse(profiler.ended)

    # The next call is profiled as usual.
    profiler.start_error = None
    with regulator.regulate():
      self.assertEqual(profiler.start_count, 1)
    self.assertEqual(profiler.end_count, 1)

  def test_regulate_skips_overlapping_call(self):
    profiler = MockMemoryProfiler()
    profiler._peak_usage_bytes = int(100 * 1024**3)
    profiler.total_memory = 250.0
    regulator = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0, profiler=profiler
    )

    with regulator.regulate() as limit_bytes:
      with self.assertLogs(level="WARNING") as logs:
        with regulator.regulate() as overlapping_limit_bytes:
          pass
      # The overlapping call left the profiler measuring the first block.
      self.assertEqual(profiler.start_count, 1)
      self.assertEqual(profiler.end_count, 0)

    self.assertEqual(profiler.end_count, 1)
    self.assertEqual(limit_bytes, 60 * 1024**3)
    # The overlapping call did not step the controller.
    self.assertEqual(overlapping_limit_bytes, 60 * 1024**3)
    self.assertEqual(regulator.current_limit_bytes, 60 * 1024**3)
    self.assertLen(logs.output, 1)
    self.assertIn("still being profiled", logs.output[0])

    # Calls are regulated again once the first block has exited.
    with regulator.regulate() as next_limit_bytes:
      pass
    self.assertEqual(profiler.start_count, 2)
    self.assertEqual(profiler.end_count, 2)
    self.assertEqual(next_limit_bytes, 80 * 1024**3)

  def test_regulate_can_exit_on_another_thread(self):
    profiler = MockMemoryProfiler()
    profiler.total_memory = 250.0
    regulator = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0, profiler=profiler
    )
    stack = contextlib.ExitStack()
    stack.enter_context(regulator.regulate())

    thread = threading.Thread(target=stack.close)
    thread.start()
    thread.join()

    self.assertEqual(profiler.end_count, 1)
    # The next call is not mistaken for an overlapping one.
    with regulator.regulate():
      self.assertEqual(profiler.start_count, 2)
    self.assertEqual(profiler.end_count, 2)

  def test_regulate_requires_profiler(self):
    regulator = memory_regulator.MemoryRegulator(max_memory_limit_gib=80.0)

    with self.assertRaisesRegex(ValueError, "requires a profiler"):
      with regulator.regulate():
        pass
    self.assertEqual(regulator.current_limit_bytes, 10 * 1024**3)

  def test_regulate_rejects_registered_profiler(self):
    profiler = MockMemoryProfiler()
    profiler.total_memory = 250.0
    memory_regulator.register_memory_profiler(profiler)
    self.addCleanup(memory_regulator.register_memory_profiler, None)
    regulator = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0, profiler=profiler
    )

    with self.assertRaisesRegex(ValueError, "register_memory_profiler"):
      with regulator.regulate():
        pass
    self.assertFalse(profiler.started)
    self.assertEqual(regulator.current_limit_bytes, 10 * 1024**3)

  def test_regulate_expected_surge_bytes_overrides_profiler_surge(self):
    profiler = MockMemoryProfiler()
    profiler._peak_usage_bytes = int(200 * 1024**3)
    profiler.total_memory = 250.0
    profiler.expected_surge = 5.0
    regulator = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0, profiler=profiler
    )
    regulator.current_limit_bytes = 30 * 1024**3

    # Peak is at the 200 GiB target, so only the surge moves the limit. The
    # profiler's 5 GiB surge would give 25 GiB.
    with regulator.regulate(expected_surge_bytes=12 * 1024**3) as surge_limit:
      self.assertEqual(surge_limit, 18 * 1024**3)
      self.assertEqual(regulator.current_limit_bytes, 18 * 1024**3)

    # An explicit zero also overrides the profiler and restores the limit.
    with regulator.regulate(expected_surge_bytes=0) as recovered_limit:
      self.assertEqual(recovered_limit, 30 * 1024**3)
      self.assertEqual(regulator.current_limit_bytes, 30 * 1024**3)

    # Without an explicit value, the profiler's surge is used.
    with regulator.regulate() as profiler_surge_limit:
      self.assertEqual(profiler_surge_limit, 25 * 1024**3)

  def test_deepcopy_creates_independent_instance(self):
    profiler = MockMemoryProfiler()
    regulator = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0, profiler=profiler
    )
    regulator.integral = 12.5
    regulator.current_limit_bytes = 30 * 1024**3

    cloned = copy.deepcopy(regulator)
    self.assertIsNot(cloned, regulator)
    self.assertEqual(cloned.integral, 12.5)
    self.assertEqual(cloned.current_limit_bytes, 30 * 1024**3)

    cloned.integral = 0.0
    cloned.current_limit_bytes = 10 * 1024**3
    self.assertEqual(regulator.integral, 12.5)
    self.assertEqual(regulator.current_limit_bytes, 30 * 1024**3)

  def test_minimal_profiler_defaults(self):
    class MinimalProfiler(memory_regulator.MemoryProfiler):

      def profiler_start(self) -> None:
        pass

      def profiler_end(self) -> None:
        pass

      @property
      def total_memory_gib(self) -> float:
        return 100.0

    profiler = MinimalProfiler()
    self.assertEqual(profiler.get_prev_blocking_time_sec(), 0.0)
    self.assertEqual(profiler.get_expected_surge_gib(), 0.0)
    self.assertEqual(profiler.total_memory_gib, 100.0)

  @parameterized.named_parameters(
      dict(testcase_name="nan_peak", peak=math.nan, total=250.0, surge=0.0),
      dict(testcase_name="inf_peak", peak=math.inf, total=250.0, surge=0.0),
      dict(testcase_name="negative_peak", peak=-1.0, total=250.0, surge=0.0),
      dict(testcase_name="nan_total", peak=100.0, total=math.nan, surge=0.0),
      dict(testcase_name="inf_total", peak=100.0, total=math.inf, surge=0.0),
      dict(testcase_name="negative_total", peak=100.0, total=-1.0, surge=0.0),
      dict(testcase_name="nan_surge", peak=100.0, total=250.0, surge=math.nan),
      dict(testcase_name="negative_surge", peak=100.0, total=250.0, surge=-5.0),
  )
  def test_invalid_readings_keep_limit_and_state(self, peak, total, surge):
    controller = memory_regulator.MemoryRegulator(max_memory_limit_gib=80.0)
    controller.integral = 10.0
    controller.prev_error = 5.0
    controller._prev_expected_surge_gib = 2.0

    with self.assertLogs(level="WARNING") as logs:
      next_limit = controller.get_next_memory_limit(
          current_limit_gib=30.0,
          peak_memory_usage_gib=peak,
          blocking_time_sec=0.0,
          expected_surge_gib=surge,
          total_memory_gib=total,
      )

    self.assertEqual(next_limit, 30.0)
    self.assertEqual(controller.integral, 10.0)
    self.assertEqual(controller.prev_error, 5.0)
    self.assertEqual(controller._prev_expected_surge_gib, 2.0)
    self.assertLen(logs.output, 1)
    self.assertIn("Ignoring invalid memory readings", logs.output[0])

  def test_infinite_surge_lowers_limit_to_min(self):
    controller = memory_regulator.MemoryRegulator(max_memory_limit_gib=80.0)

    next_limit = controller.get_next_memory_limit(
        current_limit_gib=30.0,
        peak_memory_usage_gib=200.0,
        blocking_time_sec=0.0,
        expected_surge_gib=math.inf,
        total_memory_gib=250.0,
    )

    self.assertEqual(next_limit, 10.0)

  def test_zero_total_memory_is_valid(self):
    controller = memory_regulator.MemoryRegulator(max_memory_limit_gib=80.0)

    # Target = 0. error = -5. max_error_gib = -5.
    # base_adjustment = 0.4 * -5 + 0.1 * -5 = -2.5.
    # adjustment = min(-5, -2.5) = -5. new_limit = 30 - 5 = 25.
    next_limit = controller.get_next_memory_limit(
        current_limit_gib=30.0,
        peak_memory_usage_gib=5.0,
        blocking_time_sec=0.0,
        total_memory_gib=0.0,
    )

    self.assertEqual(next_limit, 25.0)

  def test_controller_initialization(self):
    controller = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0,
        min_memory_limit_gib=2.0,
    )
    self.assertEqual(controller.max_memory_limit_gib, 80.0)
    self.assertEqual(controller.target_ratio, 0.8)
    self.assertEqual(controller.min_memory_limit_gib, 2.0)
    self.assertEqual(controller.integral, 0.0)

  @parameterized.named_parameters(
      dict(
          testcase_name="increase",
          current_limit_gib=30.0,
          peak_memory_usage_gib=190.0,
          # Target = 200.0. error = 10.0.
          # adjustment = 0.5 * 10.0 = 5.0.
          # new_limit = 30.0 + 5.0 = 35.0.
          expected_next_limit=35.0,
      ),
      dict(
          testcase_name="decrease",
          current_limit_gib=40.0,
          peak_memory_usage_gib=210.0,
          # Target = 200.0. error = -10.0.
          # adjustment = 0.5 * -10.0 = -5.0.
          # new_limit = 40.0 - 5.0 = 35.0.
          expected_next_limit=35.0,
      ),
      dict(
          testcase_name="danger_zone_decrease",
          current_limit_gib=50.0,
          peak_memory_usage_gib=260.0,
          # Target = 200.0. error = -60.0.
          # adjustment = 0.5 * -60.0 = -30.0.
          # max_error_gib = 250.0 - 260.0 = -10.0.
          # min(max_error_gib, base_adjustment) = min(-10.0, -30.0) = -30.0.
          # new_limit = 50.0 - 30.0 = 20.0.
          expected_next_limit=20.0,
      ),
  )
  def test_controller_pid(
      self, current_limit_gib, peak_memory_usage_gib, expected_next_limit
  ):
    controller = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0,
        target_ratio=0.8,
        kp=0.5,
        ki=0,
        kd=0,
    )
    next_limit = controller.get_next_memory_limit(
        current_limit_gib=current_limit_gib,
        peak_memory_usage_gib=peak_memory_usage_gib,
        blocking_time_sec=0.0,
        total_memory_gib=250.0,
    )
    self.assertAlmostEqual(next_limit, expected_next_limit)

  def test_controller_feedforward_increase(self):
    controller = memory_regulator.MemoryRegulator(max_memory_limit_gib=80.0)
    controller.integral = 10.0  # Set some fake history
    controller.prev_error = 5.0

    # current limit 30, expected surge 12 -> immediate drop to 18 to make room
    new_limit = controller.get_next_memory_limit(
        current_limit_gib=30.0,
        peak_memory_usage_gib=64.0,
        blocking_time_sec=0.0,
        expected_surge_gib=12.0,
        total_memory_gib=250.0,
    )

    # History should be PRESERVED (frozen) during surge.
    self.assertEqual(controller.integral, 10.0)
    self.assertEqual(controller.prev_error, 5.0)
    self.assertLess(new_limit, 30.0)

  def test_initialization_validation(self):
    with self.assertRaisesRegex(
        ValueError, "max_memory_limit_gib must be positive"
    ):
      memory_regulator.MemoryRegulator(max_memory_limit_gib=-1.0)
    with self.assertRaisesRegex(
        ValueError, "min_memory_limit_gib must be positive"
    ):
      memory_regulator.MemoryRegulator(
          max_memory_limit_gib=80.0, min_memory_limit_gib=0
      )
    with self.assertRaisesRegex(
        ValueError, "min_memory_limit_gib must be less than target memory"
    ):
      memory_regulator.MemoryRegulator(
          max_memory_limit_gib=10.0, target_ratio=0.5, min_memory_limit_gib=6.0
      )

  def test_danger_zone_with_positive_derivative(self):
    # Target = 200.0. Max = 250.0.
    controller = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0,
        min_memory_limit_gib=10.0,
        target_ratio=0.8,
        kp=0.5,
        ki=0,
        kd=10.0,
    )
    # Step 1: Huge OOM.
    # Peak = 280. error = 200-280 = -80.
    _ = controller.get_next_memory_limit(
        current_limit_gib=40.0,
        peak_memory_usage_gib=280.0,
        blocking_time_sec=0.0,
        total_memory_gib=250.0,
    )

    # Step 2: Still over hard limit (250), but Peak is recovering.
    # New peak = 260. error = 200-260 = -60.
    # prev_error was -80.
    # d_term = 10 * (-60 - (-80)) = 10 * 20 = 200.
    # p_term = 0.5 * -60 = -30.
    # base_adjustment = 200 - 30 = 170.
    # adjustment is capped at max_error_gib (-10.0).
    next_limit = controller.get_next_memory_limit(
        current_limit_gib=20.0,
        peak_memory_usage_gib=260.0,
        blocking_time_sec=0.0,
        total_memory_gib=250.0,
    )
    # 20.0 - 10.0 = 10.0
    self.assertAlmostEqual(next_limit, 10.0)

  def test_integral_windup_clamping(self):
    # ki=1.0 to see integral effect clearly.
    controller = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0,
        target_ratio=0.8,
        kp=0,
        ki=1.0,
        kd=0,
    )
    # Target = 200. error = 200 - 146 = 54.
    # windup limit is 50.0.
    _ = controller.get_next_memory_limit(
        current_limit_gib=30.0,
        peak_memory_usage_gib=146.0,
        blocking_time_sec=0.0,
        total_memory_gib=250.0,
    )
    self.assertEqual(controller.integral, 50.0)

    # Opposite direction.
    _ = controller.get_next_memory_limit(
        current_limit_gib=30.0,
        peak_memory_usage_gib=336.0,
        blocking_time_sec=0.0,
        total_memory_gib=250.0,
    )  # error = 200 - 336 = -136
    self.assertEqual(controller.integral, -50.0)

  def test_surge_history_preservation(self):
    controller = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0, kd=1.0
    )
    # Target = 200. Peak = 226. error = -26.
    _ = controller.get_next_memory_limit(
        current_limit_gib=30.0,
        peak_memory_usage_gib=226.0,
        blocking_time_sec=0.0,
        total_memory_gib=250.0,
    )
    self.assertAlmostEqual(controller.prev_error, -26.0)

    # Surge happens.
    _ = controller.get_next_memory_limit(
        current_limit_gib=30.0,
        peak_memory_usage_gib=240.0,
        blocking_time_sec=0.0,
        expected_surge_gib=10.0,
        total_memory_gib=250.0,
    )
    # prev_error should be FROZEN (not updated) during surge.
    self.assertAlmostEqual(controller.prev_error, -26.0)

  def test_surge_resumption_level(self):
    controller = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0, kp=0.5
    )
    # Target = 200.0.
    # Baseline: Current limit 30.0. Peak 200.0 (error=0).
    # next_limit = 30.0 + 0.5*0 = 30.0.
    limit = controller.get_next_memory_limit(
        current_limit_gib=30.0,
        peak_memory_usage_gib=200.0,
        blocking_time_sec=0.0,
        total_memory_gib=250.0,
    )
    self.assertEqual(limit, 30.0)

    # Surge starts: expected_surge = 10.0.
    # adjustment should be 0.0 (bypassed).
    # surge_delta = 10.0 - 0.0 = 10.0.
    # next_limit = 30.0 + 0.0 - 10.0 = 20.0.
    limit = controller.get_next_memory_limit(
        current_limit_gib=30.0,
        peak_memory_usage_gib=200.0,
        blocking_time_sec=0.0,
        expected_surge_gib=10.0,
        total_memory_gib=250.0,
    )
    self.assertEqual(limit, 20.0)

    # Surge continues: expected_surge = 10.0.
    # adjustment = 0.0. surge_delta = 10.0 - 10.0 = 0.0.
    # next_limit = 20.0 + 0.0 - 0.0 = 20.0.
    limit = controller.get_next_memory_limit(
        current_limit_gib=20.0,
        peak_memory_usage_gib=200.0,
        blocking_time_sec=0.0,
        expected_surge_gib=10.0,
        total_memory_gib=250.0,
    )
    self.assertEqual(limit, 20.0)

    # Surge ends: expected_surge = 0.0.
    # adjustment = 0.5 * (200.0 - 200.0) = 0.0.
    # surge_delta = 0.0 - 10.0 = -10.0.
    # next_limit = 20.0 + 0.0 - (-10.0) = 30.0.
    limit = controller.get_next_memory_limit(
        current_limit_gib=20.0,
        peak_memory_usage_gib=200.0,
        blocking_time_sec=0.0,
        expected_surge_gib=0.0,
        total_memory_gib=250.0,
    )
    self.assertEqual(limit, 30.0)

  def test_consecutive_surges(self):
    controller = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0, kp=0.5
    )

    limit = controller.get_next_memory_limit(
        current_limit_gib=30.0,
        peak_memory_usage_gib=200.0,
        blocking_time_sec=0.0,
        expected_surge_gib=10.0,
        total_memory_gib=250.0,
    )
    self.assertEqual(limit, 20.0)  # 30 - 10 = 20.

    limit = controller.get_next_memory_limit(
        current_limit_gib=20.0,
        peak_memory_usage_gib=200.0,
        blocking_time_sec=0.0,
        expected_surge_gib=15.0,
        total_memory_gib=250.0,
    )
    self.assertEqual(limit, 15.0)  # 30 - 15 = 15.

    limit = controller.get_next_memory_limit(
        current_limit_gib=15.0,
        peak_memory_usage_gib=200.0,
        blocking_time_sec=0.0,
        expected_surge_gib=15.0,
        total_memory_gib=250.0,
    )
    self.assertEqual(limit, 15.0)  # 30 - 15 = 15.

    limit = controller.get_next_memory_limit(
        current_limit_gib=15.0,
        peak_memory_usage_gib=200.0,
        blocking_time_sec=0.0,
        expected_surge_gib=0.0,
        total_memory_gib=250.0,
    )
    self.assertEqual(limit, 30.0)

  def test_adjustment_during_surge(self):
    controller = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0,
        kp=0.5,
        ki=0,
        kd=0,
    )
    # Target = 200.0.
    # Current limit 30.0. Surge 10.0.
    # Peak Memory Usage = 210.0. error = 200.0 - 210 = -10.
    # PID adjustment = 0.5 * -10 = -5.
    # Surge delta = 10 - 0 = 10.
    limit = controller.get_next_memory_limit(
        current_limit_gib=30.0,
        peak_memory_usage_gib=210.0,
        blocking_time_sec=0.0,
        expected_surge_gib=10.0,
        total_memory_gib=250.0,
    )
    # next_limit = 30 + (-5) - 10 = 15.
    self.assertEqual(limit, 15.0)

  def test_surge_recovery_clamping_spike(self):
    controller = memory_regulator.MemoryRegulator(
        max_memory_limit_gib=80.0,
        min_memory_limit_gib=10.0,
        target_ratio=0.8,
        kp=0.4,
        ki=0.0,
        kd=0.0,  # Set kd=0 to isolate the P-term effect
    )
    # Step 18: Normal operation.
    # Total = 600.0. Target = 480.0. Peak = 560.0. error = -80.
    # p_term = 0.4 * -80 = -32.0.
    # adjustment = -32.0. _prev_expected_surge_gib = 0.0.
    # target_no_surge = 10 + 0 + -32 = -22.
    # new_limit = max(10, -22-0) = 10.
    limit18 = controller.get_next_memory_limit(
        current_limit_gib=10.0,
        peak_memory_usage_gib=560.0,
        blocking_time_sec=0.0,
        total_memory_gib=600.0,
    )
    self.assertEqual(limit18, 10.0)

    # Step 20: Surge happens (80 GiB).
    # expected_surge = 80.0.
    # Peak = 560.0. error = -80.0.
    # p_term = 0.4 * -80.0 = -32.0. adjustment = min(0, -32.0) = -32.0.
    # _prev_expected_surge_gib = 0.0
    # target_no_surge = 10 + 0 + -32 = -22.
    # new_limit = max(10, -22-80) = 10.
    limit20 = controller.get_next_memory_limit(
        current_limit_gib=10.0,
        peak_memory_usage_gib=560.0,
        blocking_time_sec=0.0,
        expected_surge_gib=80.0,
        total_memory_gib=600.0,
    )
    self.assertEqual(limit20, 10.0)

    # Step 22: Surge ends.
    # expected_surge = 0.0.
    # Peak is still the surge peak (560.0).
    # error = -80.0. p_term = -32.0.
    # adjustment = -32.0. _prev_expected_surge_gib = 0.0, because limit was
    # clamped at 10 in step 20.
    # target_no_surge = 10 + 0 + -32 = -22.
    # new_limit = max(10, -22-0) = 10.
    limit22 = controller.get_next_memory_limit(
        current_limit_gib=10.0,
        peak_memory_usage_gib=560.0,
        blocking_time_sec=0.0,
        expected_surge_gib=0.0,
        total_memory_gib=600.0,
    )
    # The limit should stay at 10.0 instead of spiking.
    self.assertAlmostEqual(limit22, 10.0, places=1)


if __name__ == "__main__":
  absltest.main()
