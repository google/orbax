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

"""Manages memory limits for checkpoint operations via PID control and profiling."""

from __future__ import annotations

import abc
from collections.abc import Iterator
import contextlib
import dataclasses
import math
import threading

from absl import logging
import humanize

# CONSTANT
_BYTES_TO_GIB = 1024.0**3

# Guards `MemoryRegulator._is_regulating`, which is updated both by the threads
# that start saves and by the threads that finish them. Shared by all
# regulators, because a lock held by each one would make them uncopyable.
_regulate_lock = threading.Lock()


class MemoryProfiler(abc.ABC):
  """Abstract interface for measuring host memory usage during checkpoint saves.

  Subclasses provide peak host memory usage and total host memory capacity as
  feedback for dynamic memory regulation
  (:py:class:`~orbax.checkpoint.v1.options.MemoryOptions.RegulatorOptions`).

  Subclasses must implement:

  - :py:meth:`profiler_start`: Begin measuring host memory (resetting
    ``self._peak_usage_bytes`` for the new measurement window).
  - :py:meth:`profiler_end`: Stop measuring and finalize
    ``self._peak_usage_bytes``.
  - :py:attr:`total_memory_gib`: Return the total host/container memory limit
    in GiB.

  Subclasses may optionally override :py:meth:`get_expected_surge_gib` to report
  anticipated temporary memory spikes (in GiB) and
  :py:meth:`get_prev_blocking_time_sec`.

  When used with ``RegulatorOptions``, a save calls :py:meth:`profiler_start`
  during its blocking phase and :py:meth:`profiler_end` once the whole save has
  finished, usually from a background thread. Implementations must not rely on
  both being called from the same thread.

  :py:meth:`profiler_end` runs after the checkpoint is committed, so that it can
  neither delay nor fail the commit. The measurement therefore also covers
  finalizing the checkpoint, and an error raised by :py:meth:`profiler_end` is
  logged instead of raised. The measurement overlaps training throughout the
  background phase of an asynchronous save, so keep any sampling lightweight.
  """

  def __init__(self):
    self._peak_usage_bytes = 0

  @property
  def peak_usage_bytes(self) -> int:
    """Peak memory usage observed in bytes."""
    return self._peak_usage_bytes

  @abc.abstractmethod
  def profiler_start(self) -> None:
    """Starts the memory profiler for a save measurement window."""
    raise NotImplementedError

  @abc.abstractmethod
  def profiler_end(self) -> None:
    """Stops the memory profiler and finalizes ``peak_usage_bytes``."""
    raise NotImplementedError

  @property
  def peak_usage_gib(self) -> float:
    """Peak memory usage in GiB."""
    return self.peak_usage_bytes / _BYTES_TO_GIB

  def get_prev_blocking_time_sec(self) -> float:
    """Returns the previous iteration's blocking time in seconds."""
    return 0.0

  def get_expected_surge_gib(self) -> float:
    """Returns the expected memory surge for the next iteration in GiB."""
    return 0.0

  @property
  def total_memory_gib(self) -> float:
    """Total host or container memory capacity in GiB."""
    raise NotImplementedError


_profiler: MemoryProfiler | None = None


def register_memory_profiler(profiler: MemoryProfiler | None) -> None:
  global _profiler
  _profiler = profiler


def _resolve_profiler(
    profiler: MemoryProfiler | None = None,
) -> MemoryProfiler | None:
  return profiler if profiler is not None else _profiler


def profiler_start(profiler: MemoryProfiler | None = None) -> None:
  if p := _resolve_profiler(profiler):
    p.profiler_start()


def profiler_end(profiler: MemoryProfiler | None = None) -> None:
  if p := _resolve_profiler(profiler):
    p.profiler_end()


def profiler_peak_usage_gib(profiler: MemoryProfiler | None = None) -> float:
  if p := _resolve_profiler(profiler):
    return p.peak_usage_gib
  return 0.0


def get_prev_blocking_time_sec(profiler: MemoryProfiler | None = None) -> float:
  if p := _resolve_profiler(profiler):
    return p.get_prev_blocking_time_sec()
  return 0.0


def get_expected_surge_gib(profiler: MemoryProfiler | None = None) -> float:
  if p := _resolve_profiler(profiler):
    return p.get_expected_surge_gib()
  return 0.0


def get_total_memory_gib(profiler: MemoryProfiler | None = None) -> float:
  if p := _resolve_profiler(profiler):
    return p.total_memory_gib
  return 0.0


@dataclasses.dataclass
class MemoryRegulator:
  """Regulates maximum concurrent memory usage using a PID controller based on peak memory usage feedback.

  For setting up the coefficients, we have the following guidelines:

  .. list-table::
     :header-rows: 1

     * - Coefficient
       - Suggested Range
       - Justification
     * - ``kp``
       - 0.30 - 0.60
       - A moderate ``kp`` (~0.4) safely scales the limit (e.g., opening by
         4 GiB for a 10 GiB gap).
     * - ``ki``
       - <= 0.08
       - Must be kept low to mitigate integral windup.
     * - ``kd``
       - 0.10 - 0.30
       - Acts as a brake against the rate of growth. A higher ``kd`` (e.g.,
         0.2) can overpower ``kp`` during rapid memory spikes, capping the
         limit to ensure a soft landing at the target.

  Attributes:
    max_memory_limit_gib: The maximum host memory limit in GiB.
    target_ratio: The target ratio of host memory limit to use for peak memory.
    min_memory_limit_gib: The minimum memory limit in GiB allowed for
      regulation.
    kp: Proportional coefficient.
    ki: Integral coefficient.
    kd: Derivative coefficient.
    profiler: Optional memory profiler providing feedback to this regulator.
    integral: Integral term accumulated over time.
    prev_error: Error term from the previous step.
    integral_windup_limit: Upper and lower bounds for the integral term to
      prevent windup.
    current_limit_bytes: Current memory limit in bytes.
  """

  max_memory_limit_gib: float
  target_ratio: float = 0.80
  min_memory_limit_gib: float = 10.0
  kp: float = 0.4
  ki: float = 0.05
  kd: float = 0.1
  profiler: MemoryProfiler | None = None

  integral: float = dataclasses.field(init=False)
  prev_error: float = dataclasses.field(init=False)
  _prev_expected_surge_gib: float = dataclasses.field(init=False)
  integral_windup_limit: float = dataclasses.field(init=False)
  current_limit_bytes: int = dataclasses.field(init=False)
  # Whether the block of a `regulate()` call is running.
  _is_regulating: bool = dataclasses.field(
      init=False, repr=False, compare=False
  )

  def __post_init__(self):
    """Post-initialization validation and field setup."""
    self.integral = 0.0
    self.prev_error = 0.0
    self._prev_expected_surge_gib = 0.0
    self.integral_windup_limit = 50.0
    self.current_limit_bytes = int(self.min_memory_limit_gib * 1024**3)
    self._is_regulating = False

    if self.max_memory_limit_gib <= 0:
      raise ValueError(
          'max_memory_limit_gib must be positive, got'
          f' {self.max_memory_limit_gib}'
      )
    if self.min_memory_limit_gib <= 0:
      raise ValueError(
          'min_memory_limit_gib must be positive, got'
          f' {self.min_memory_limit_gib}'
      )
    if (
        self.min_memory_limit_gib
        >= self.max_memory_limit_gib * self.target_ratio
    ):
      raise ValueError(
          'min_memory_limit_gib must be less than target memory ('
          f'{self.max_memory_limit_gib * self.target_ratio} GiB)'
      )

  def get_next_memory_limit(
      self,
      *,
      current_limit_gib: float,
      peak_memory_usage_gib: float,
      blocking_time_sec: float,  # pylint: disable=unused-argument
      expected_surge_gib: float = 0.0,
      total_memory_gib: float,
  ) -> float:
    """Calculates the next memory limit using PID control and expected surge data.

    The PID controller adjusts the memory limit based on feedback from
    `peak_memory_usage_gib` to guide usage towards
    `effective_host_limit * target_ratio`.

    If `expected_surge_gib` is positive, it signals an anticipated temporary
    increase in memory consumption. The regulator preemptively reduces the
    memory limit by this amount to create headroom and prevent potential OOMs.
    During such a surge, PID integral and error history are not updated, and
    the PID controller is prevented from increasing the limit. When the
    surge passes, `expected_surge_gib` should be reset to 0, and the memory
    limit will be restored.

    If a reading is NaN, infinite or negative, the readings are ignored and
    `current_limit_gib` is returned without updating the controller state. An
    infinite `expected_surge_gib` is valid and lowers the limit to
    `min_memory_limit_gib`.

    Args:
      current_limit_gib: The current memory limit in GiB.
      peak_memory_usage_gib: The peak memory usage observed in GiB since the
        last adjustment.
      blocking_time_sec: The time in seconds that consumers were blocked waiting
        for memory in the last interval. Currently unused.
      expected_surge_gib: The anticipated memory surge in GiB. If 0, no surge is
        expected.
      total_memory_gib: The total system memory capacity in GiB.

    Returns:
      The calculated memory limit for the next interval in GiB.
    """
    # An infinite surge is valid and lowers the limit to the minimum. The
    # `>= 0` comparisons are False for NaN.
    if not (
        math.isfinite(peak_memory_usage_gib)
        and peak_memory_usage_gib >= 0
        and math.isfinite(total_memory_gib)
        and total_memory_gib >= 0
        and expected_surge_gib >= 0
    ):
      logging.warning(
          'MemoryRegulated: Ignoring invalid memory readings (peak=%f GiB,'
          ' total=%f GiB, expected_surge=%f GiB); keeping the limit at %f GiB.',
          peak_memory_usage_gib,
          total_memory_gib,
          expected_surge_gib,
          current_limit_gib,
      )
      return current_limit_gib

    effective_host_limit = total_memory_gib

    target_mem_gib = effective_host_limit * self.target_ratio

    error_gib = target_mem_gib - peak_memory_usage_gib
    max_error_gib = effective_host_limit - peak_memory_usage_gib

    # --- STANDARD PID MATH ---
    p_term = self.kp * error_gib

    i_term = self.ki * self.integral
    d_term = self.kd * (error_gib - self.prev_error)

    # Update history ONLY if not in an expected surge.
    # This preserves history for when the surge ends.
    if expected_surge_gib == 0:
      self.integral += error_gib
      self.integral = max(
          -self.integral_windup_limit,
          min(self.integral_windup_limit, self.integral),
      )
      self.prev_error = error_gib

    base_adjustment = p_term + i_term + d_term

    # --- CUSTOM LOGIC ---
    if max_error_gib < 0:
      # Prioritize memory space.
      # Force a reduction if we are over the hard limit, even if
      # the PID controller suggests an increase (e.g. due to recovery).
      # We take the more aggressive of either the PID drop or the raw overflow.
      adjustment = min(max_error_gib, base_adjustment)
    else:
      adjustment = base_adjustment

    # Apply and clamp to hardware limits
    # Bypass PID adjustment if in an active surge to honor the manual drop.
    if expected_surge_gib > 0:
      # If in a surge, we allow the PID to reduce the limit further (negative
      # adjustment) but not increase it. This prevents "double counting"
      # the surge headroom while still allowing throttling.
      adjustment = min(0.0, adjustment)

    # Calculate target without surge effect
    target_no_surge = (
        current_limit_gib + self._prev_expected_surge_gib + adjustment
    )
    clamped_no_surge = max(
        self.min_memory_limit_gib,
        min(self.max_memory_limit_gib, target_no_surge),
    )

    # Calculate target with the new surge
    target_with_surge = target_no_surge - expected_surge_gib
    clamped_with_surge = max(
        self.min_memory_limit_gib,
        min(self.max_memory_limit_gib, target_with_surge),
    )

    self._prev_expected_surge_gib = clamped_no_surge - clamped_with_surge

    return clamped_with_surge

  def update_limit_bytes(
      self,
      current_limit_bytes: int | None = None,
      *,
      expected_surge_bytes: int | float | None = None,
  ) -> int:
    """Calculates the next memory limit in bytes, using profiler inputs.

    Args:
      current_limit_bytes: The limit to adjust. Defaults to this regulator's
        `current_limit_bytes`.
      expected_surge_bytes: Anticipated memory surge in bytes for the next save.
        When provided, overrides the profiler's `get_expected_surge_gib()`.

    Returns:
      The next memory limit in bytes, which is also stored in
      `current_limit_bytes`.
    """
    if current_limit_bytes is None:
      current_limit_bytes = self.current_limit_bytes
    peak_usage_gib = profiler_peak_usage_gib(self.profiler)
    blocking_time_sec = get_prev_blocking_time_sec(self.profiler)
    if expected_surge_bytes is not None:
      expected_surge_gib = expected_surge_bytes / _BYTES_TO_GIB
    else:
      expected_surge_gib = get_expected_surge_gib(self.profiler)

    total_memory_gib = get_total_memory_gib(self.profiler)
    current_limit_gib = current_limit_bytes / (1024**3)
    next_limit_gib = self.get_next_memory_limit(
        current_limit_gib=current_limit_gib,
        peak_memory_usage_gib=peak_usage_gib,
        blocking_time_sec=blocking_time_sec,
        expected_surge_gib=expected_surge_gib,
        total_memory_gib=total_memory_gib,
    )
    next_limit_bytes = int(next_limit_gib * 1024**3)
    self.current_limit_bytes = next_limit_bytes
    logging.info(
        'MemoryRegulated: Updated device_host_concurrent_bytes to %s'
        ' (peak=%f GiB, total=%f GiB)',
        humanize.naturalsize(next_limit_bytes, binary=True),
        peak_usage_gib,
        total_memory_gib,
    )
    return next_limit_bytes

  @contextlib.contextmanager
  def regulate(
      self,
      *,
      expected_surge_bytes: int | float | None = None,
  ) -> Iterator[int]:
    """Calculates the limit for one save and profiles that save.

    Steps the controller once, then profiles the enclosed block with `profiler`
    to provide the readings for the next call::

      with regulator.regulate() as limit_bytes:
        ...  # Save with a concurrent memory limit of `limit_bytes`.

    The block may be exited from another thread than the one that entered it.
    Blocks must not overlap: a call made while the block of a previous call is
    still running logs a warning and yields the current limit, without stepping
    the controller or using `profiler`, which is still measuring that block.

    Args:
      expected_surge_bytes: Anticipated memory surge in bytes for this save.
        When provided, overrides the profiler's `get_expected_surge_gib()`.

    Yields:
      The limit for this save in bytes.

    Raises:
      ValueError: If `profiler` is not set, or if it is also registered with
        `register_memory_profiler`. The save engine opens its own profiling
        windows on the registered profiler, which would cut this one short.
    """
    profiler = self.profiler
    if profiler is None:
      raise ValueError('MemoryRegulator.regulate() requires a profiler.')
    if profiler is _profiler:
      raise ValueError(
          'The profiler of a MemoryRegulator must not also be registered with'
          ' register_memory_profiler() when using regulate().'
      )
    with _regulate_lock:
      is_overlapping = self._is_regulating
      self._is_regulating = True
    if is_overlapping:
      # The profiler is still measuring the previous block: stepping the
      # controller now would act on a measurement in progress, and ending this
      # block would stop the profiler under the previous one. Warn instead of
      # raising: whether saves overlap can depend on timing that differs between
      # the processes of a job.
      logging.warning(
          'MemoryRegulated: A save started while a previous save that shares'
          ' its regulator is still being profiled. Keeping'
          ' device_host_concurrent_bytes at %s and not profiling this save.'
          ' Wait for a save to finish before starting the next one.',
          humanize.naturalsize(self.current_limit_bytes, binary=True),
      )
      yield self.current_limit_bytes
      return
    try:
      if expected_surge_bytes is None:
        limit_bytes = self.update_limit_bytes()
      else:
        limit_bytes = self.update_limit_bytes(
            expected_surge_bytes=expected_surge_bytes
        )
      profiler.profiler_start()
      try:
        yield limit_bytes
      finally:
        profiler.profiler_end()
    finally:
      with _regulate_lock:
        self._is_regulating = False
