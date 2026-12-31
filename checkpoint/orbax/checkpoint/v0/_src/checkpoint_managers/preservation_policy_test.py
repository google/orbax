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

"""Tests for preservation policy."""

import dataclasses
import datetime
import decimal
from typing import Sequence
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
import numpy as np
from orbax.checkpoint.v0._src.checkpoint_managers import preservation_policy as preservation_policy_lib
from orbax.checkpoint.v0._src.metadata import checkpoint_info


class PreservationPolicyTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.preservation_context = preservation_policy_lib.PreservationContext()

  def get_checkpoints(self, steps: Sequence[int] = (0, 1, 2, 3, 4)):
    checkpoints = []
    time_increment = datetime.timedelta(seconds=1)
    start_time = datetime.datetime.now()
    for i, step in enumerate(steps):
      current_time = start_time + i * time_increment
      checkpoints.append(
          checkpoint_info.CheckpointInfo(
              step=step,
              time=current_time,
              metrics=None
          )
      )
    return checkpoints

  def get_preserved_checkpoints(
      self,
      checkpoints: Sequence[checkpoint_info.CheckpointInfo],
      policy: preservation_policy_lib.PreservationPolicy,
  ):
    should_preserve_flags = policy.should_preserve(
        checkpoints,
        context=preservation_policy_lib.PreservationContext(),
    )
    return [
        checkpoint.step
        for checkpoint, should_preserve_flag in zip(
            checkpoints, should_preserve_flags
        )
        if should_preserve_flag
    ]

  @parameterized.parameters(
      dict(
          n=None,
          expected_preserved_steps=[0, 1, 2, 3, 4],
      ),
      dict(
          n=3,
          expected_preserved_steps=[2, 3, 4],
      ),
      dict(
          n=15,
          expected_preserved_steps=[0, 1, 2, 3, 4],
      ),
  )
  def test_latest_n_policy(self, n, expected_preserved_steps):
    policy = preservation_policy_lib.LatestN(n=n)

    self.assertSequenceEqual(
        expected_preserved_steps,
        self.get_preserved_checkpoints(
            self.get_checkpoints(), policy),
    )

  @parameterized.parameters(
      dict(
          interval_secs=1,
          expected_preserved_steps=[0, 1, 2, 3, 4],
      ),
      dict(
          interval_secs=3,
          expected_preserved_steps=[0, 3],
      ),
      dict(
          interval_secs=6,
          expected_preserved_steps=[0],
      ),
  )
  def test_every_n_seconds_policy(
      self, interval_secs, expected_preserved_steps
  ):
    policy = preservation_policy_lib.EveryNSeconds(interval_secs=interval_secs)

    self.assertSequenceEqual(
        expected_preserved_steps,
        self.get_preserved_checkpoints(self.get_checkpoints(), policy),
    )

  @parameterized.parameters(
      dict(
          interval_steps=1,
          steps=[0, 1, 2, 3, 4],
          expected_preserved_steps=[0, 1, 2, 3, 4],
      ),
      dict(
          interval_steps=3,
          steps=[0, 1, 2, 4],
          expected_preserved_steps=[0],
      ),
      dict(
          exact_interval=False,
          interval_steps=3,
          steps=[0, 1, 2, 4],
          expected_preserved_steps=[0, 4],
      ),
      dict(
          interval_steps=6,
          steps=[0, 1, 2, 3, 4],
          expected_preserved_steps=[0],
      ),
      dict(
          exact_interval=False,
          interval_steps=3,
          steps=[0, 1, 2, 4, 5, 8, 9, 13, 14, 25],
          expected_preserved_steps=[0, 4, 8, 13, 25],
      ),
      dict(
          interval_steps=1,
          steps=[0, 1, 2, 3, 4],
          expected_preserved_steps=[2, 3, 4],
          max_to_keep=3,
      ),
      dict(
          exact_interval=False,
          interval_steps=3,
          steps=[0, 1, 2, 4, 5, 8, 9, 13, 14, 25],
          expected_preserved_steps=[8, 13, 25],
          max_to_keep=3,
      ),
  )
  def test_every_n_steps_policy(
      self,
      interval_steps,
      steps,
      expected_preserved_steps,
      exact_interval=True,
      max_to_keep=None,
  ):
    policy = preservation_policy_lib.EveryNSteps(
        interval_steps=interval_steps,
        exact_interval=exact_interval,
        max_to_keep=max_to_keep,
    )

    self.assertEqual(
        expected_preserved_steps,
        self.get_preserved_checkpoints(self.get_checkpoints(steps), policy),
    )

  @parameterized.parameters(
      dict(
          interval_steps=1,
          steps=[0, 1, 2, 3, 4],
          expected_preserved_steps=[0, 1, 2, 3, 4],
      ),
      dict(
          interval_steps=3,
          # 2 and 4 are both 1 step away from the same nominal target step (3).
          steps=[0, 1, 2, 4],
          # 4 is kept because it's the more recent and last checkpoint.
          expected_preserved_steps=[0, 4],
      ),
      dict(
          interval_steps=3,
          # 2 and 4 are both 1 step away from the same nominal target step (3).
          steps=[0, 1, 2, 4, 5, 8, 9, 13, 14, 25],
          # 4 is kept because it's the more recent one.
          expected_preserved_steps=[0, 4, 5, 9, 13, 14, 25],
      ),
      dict(
          interval_steps=1,
          steps=[0, 1, 2, 3, 4],
          expected_preserved_steps=[2, 3, 4],
          max_to_keep=3,
      ),
      dict(
          interval_steps=3,
          steps=[0, 1, 2, 4, 5, 8, 9, 13, 14, 25],
          expected_preserved_steps=[13, 14, 25],
          max_to_keep=3,
      ),
  )
  def test_every_n_steps_closest_policy(
      self,
      interval_steps,
      steps,
      expected_preserved_steps,
      max_to_keep=None,
  ):
    policy = preservation_policy_lib.EveryNStepsClosest(
        interval_steps=interval_steps,
        max_to_keep=max_to_keep,
    )

    self.assertEqual(
        expected_preserved_steps,
        self.get_preserved_checkpoints(self.get_checkpoints(steps), policy),
    )

  def test_every_zero_steps_closest_policy_raises_error(self):
    policy = preservation_policy_lib.EveryNStepsClosest(interval_steps=0)
    with self.assertRaises(ValueError):
      self.get_preserved_checkpoints(self.get_checkpoints(), policy)

  def test_every_zero_steps_policy_raises_error(self):
    policy = preservation_policy_lib.EveryNSteps(interval_steps=0)
    with self.assertRaises(ValueError):
      self.get_preserved_checkpoints(self.get_checkpoints(), policy)

  @parameterized.parameters(0, -1)
  def test_every_n_steps_policy_invalid_max_to_keep_raises_error(
      self, max_to_keep
  ):
    with self.assertRaises(ValueError):
      preservation_policy_lib.EveryNSteps(
          interval_steps=1, max_to_keep=max_to_keep
      )

  @parameterized.parameters(
      dict(
          steps=[0, 2, 3],
          expected_preserved_steps=[0, 2, 3],
      ),
      dict(
          steps=[0, 1, 2, 3, 4],
          expected_preserved_steps=[0, 1, 2, 3, 4],
      ),
      dict(
          steps=[14, 13],
          expected_preserved_steps=[],
      ),
  )
  def test_custom_steps_policy(self, steps, expected_preserved_steps):
    policy = preservation_policy_lib.CustomSteps(steps=steps)

    self.assertEqual(
        expected_preserved_steps,
        self.get_preserved_checkpoints(self.get_checkpoints(), policy),
    )

  @parameterized.parameters(
      dict(
          n=None,
          loss=[5, None, 3, None, 7],
          expected_preserved_steps=[0, 1, 2, 3, 4],
          keep_checkpoints_without_metrics=True,
      ),
      dict(
          n=1,
          loss=[7, None, 4, None, 5],
          expected_preserved_steps=[1, 2, 3],
          keep_checkpoints_without_metrics=True,
      ),
      dict(
          n=4,
          loss=[5, None, 4, None, 7],
          expected_preserved_steps=[0, 1, 2, 3, 4],
          keep_checkpoints_without_metrics=True,
      ),
      dict(
          n=4,
          loss=[5, None, 4, None, 7],
          expected_preserved_steps=[0, 2, 4],
          keep_checkpoints_without_metrics=False,
      ),
  )
  def test_best_n_policy(
      self, n, loss, expected_preserved_steps, keep_checkpoints_without_metrics
  ):
    policy = preservation_policy_lib.BestN(
        get_metric_fn=lambda metrics: metrics['loss'],
        reverse=True,
        n=n,
        keep_checkpoints_without_metrics=keep_checkpoints_without_metrics,
    )
    checkpoints = self.get_checkpoints()
    for i, checkpoint in enumerate(checkpoints):
      if loss[i]:
        checkpoint.metrics = {'loss': loss[i]}

    self.assertEqual(
        expected_preserved_steps,
        self.get_preserved_checkpoints(
            checkpoints, policy
        ),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='min_drops_nan',
          n=2,
          reverse=True,
          values=[0.5, 0.2, 0.8, float('nan')],
          expected_preserved_steps=[0, 1],
      ),
      dict(
          testcase_name='max_drops_nan',
          n=2,
          reverse=False,
          values=[0.7, 0.95, 0.8, float('nan')],
          expected_preserved_steps=[1, 2],
      ),
      dict(
          testcase_name='timsort_non_transitivity_n1',
          n=1,
          reverse=True,
          values=[0.5, 0.2, float('nan'), 10.0],
          expected_preserved_steps=[1],
      ),
      dict(
          testcase_name='timsort_non_transitivity_n2',
          n=2,
          reverse=True,
          values=[0.5, 0.2, float('nan'), 10.0],
          expected_preserved_steps=[0, 1],
      ),
      dict(
          testcase_name='numpy_and_jax_nan_scalars',
          n=2,
          reverse=True,
          values=[
              np.float32(0.5),
              np.float32('nan'),
              np.float64('nan'),
              jnp.array(jnp.nan),
              np.float64(0.2),
          ],
          expected_preserved_steps=[0, 4],
      ),
      dict(
          testcase_name='fewer_than_n_finite_keeps_finite_and_latest_nan',
          n=2,
          reverse=True,
          values=[0.5, float('nan'), float('nan')],
          expected_preserved_steps=[0, 2],
      ),
      dict(
          testcase_name='all_nan_keeps_latest_n',
          n=2,
          reverse=True,
          values=[float('nan'), float('nan'), float('nan')],
          expected_preserved_steps=[1, 2],
      ),
      dict(
          testcase_name='mixed_none_and_nan_keep_without_metrics_true',
          n=2,
          reverse=True,
          values=[0.5, None, float('nan'), 0.2],
          expected_preserved_steps=[0, 1, 3],
          keep_checkpoints_without_metrics=True,
      ),
      dict(
          testcase_name='mixed_none_and_nan_keep_without_metrics_false',
          n=2,
          reverse=True,
          values=[0.5, None, float('nan'), 0.2],
          expected_preserved_steps=[0, 3],
          keep_checkpoints_without_metrics=False,
      ),
  )
  def test_best_n_policy_nan_metrics(
      self,
      n,
      reverse,
      values,
      expected_preserved_steps,
      keep_checkpoints_without_metrics=True,
  ):
    policy = preservation_policy_lib.BestN(
        get_metric_fn=lambda metrics: metrics['m'],
        reverse=reverse,
        n=n,
        keep_checkpoints_without_metrics=keep_checkpoints_without_metrics,
    )
    checkpoints = self.get_checkpoints(range(len(values)))
    for i, val in enumerate(values):
      if val is not None:
        checkpoints[i].metrics = {'m': val}

    self.assertEqual(
        expected_preserved_steps,
        self.get_preserved_checkpoints(checkpoints, policy),
    )

  def test_best_n_policy_tuple_and_custom_comparable_metrics(self):
    # Tuple metrics containing NaN should be ranked strictly worst.
    tuple_policy = preservation_policy_lib.BestN(
        get_metric_fn=lambda metrics: (
            metrics['primary'],
            metrics['secondary'],
        ),
        reverse=True,
        n=2,
    )
    tuple_ckpts = self.get_checkpoints(range(4))
    tuple_metrics = [
        {'primary': 0.5, 'secondary': 1},
        {'primary': float('nan'), 'secondary': 0},
        {'primary': 0.2, 'secondary': 2},
        {'primary': 0.9, 'secondary': 3},
    ]
    for ckpt, m in zip(tuple_ckpts, tuple_metrics):
      ckpt.metrics = m
    self.assertEqual(
        [0, 2],
        self.get_preserved_checkpoints(tuple_ckpts, tuple_policy),
    )

    # List metrics containing NaN should also be ranked strictly worst.
    list_policy = preservation_policy_lib.BestN(
        get_metric_fn=lambda metrics: [
            metrics['primary'],
            metrics['secondary'],
        ],
        reverse=True,
        n=2,
    )
    self.assertEqual(
        [0, 2],
        self.get_preserved_checkpoints(tuple_ckpts, list_policy),
    )

    # Large Python ints (> float max) must not raise OverflowError.
    big_int_policy = preservation_policy_lib.BestN(
        get_metric_fn=lambda metrics: metrics['m'],
        reverse=False,
        n=2,
    )
    big_int_ckpts = self.get_checkpoints(range(3))
    for ckpt, val in zip(big_int_ckpts, [10**400, 10**402, 10**401]):
      ckpt.metrics = {'m': val}
    self.assertEqual(
        [1, 2],
        self.get_preserved_checkpoints(big_int_ckpts, big_int_policy),
    )

    # Signaling Decimal('sNaN') and shape-(1,) arrays containing NaN.
    decimal_policy = preservation_policy_lib.BestN(
        get_metric_fn=lambda metrics: metrics['m'],
        reverse=True,
        n=2,
    )
    decimal_ckpts = self.get_checkpoints(range(4))
    decimal_vals = [
        decimal.Decimal('0.5'),
        decimal.Decimal('sNaN'),
        decimal.Decimal('0.2'),
        decimal.Decimal('NaN'),
    ]
    for ckpt, val in zip(decimal_ckpts, decimal_vals):
      ckpt.metrics = {'m': val}
    self.assertEqual(
        [0, 2],
        self.get_preserved_checkpoints(decimal_ckpts, decimal_policy),
    )

    arr1d_policy = preservation_policy_lib.BestN(
        get_metric_fn=lambda metrics: metrics['m'],
        reverse=True,
        n=2,
    )
    arr1d_ckpts = self.get_checkpoints(range(3))
    arr1d_vals = [
        np.array([0.5]),
        np.array([np.nan]),
        np.array([0.2]),
    ]
    for ckpt, val in zip(arr1d_ckpts, arr1d_vals):
      ckpt.metrics = {'m': val}
    self.assertEqual(
        [0, 2],
        self.get_preserved_checkpoints(arr1d_ckpts, arr1d_policy),
    )

    # Custom comparable non-float objects must not raise TypeError.
    @dataclasses.dataclass(order=True)
    class _RankedScore:
      bucket: int
      value: float

    custom_policy = preservation_policy_lib.BestN(
        get_metric_fn=lambda metrics: _RankedScore(**metrics),
        reverse=False,
        n=2,
    )
    custom_ckpts = self.get_checkpoints(range(3))
    custom_metrics = [
        {'bucket': 1, 'value': 0.2},
        {'bucket': 3, 'value': 0.1},
        {'bucket': 2, 'value': 0.9},
    ]
    for ckpt, m in zip(custom_ckpts, custom_metrics):
      ckpt.metrics = m
    self.assertEqual(
        [1, 2],
        self.get_preserved_checkpoints(custom_ckpts, custom_policy),
    )

  def test_joint_preservation_policy(self):
    policy = preservation_policy_lib.AnyPreservationPolicy(
        policies=[
            preservation_policy_lib.LatestN(n=3),  # 9, 10, 11
            preservation_policy_lib.EveryNSeconds(
                interval_secs=3
            ),  # 0, 3, 6, 9
            preservation_policy_lib.CustomSteps(steps=[0, 3]),  # 0, 3
            preservation_policy_lib.BestN(
                get_metric_fn=lambda metrics: metrics['loss'],
                reverse=True,
                n=2,
            ),  # 1, 2, 3, 4, 5, 7, 9, 11
            preservation_policy_lib.EveryNSteps(interval_steps=6),  # 0, 6
        ]
    )
    loss = [5, None, 4, None, 3, None, 11, None, 8, None, 12, None]
    steps = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11]
    checkpoints = self.get_checkpoints(steps)
    for i, checkpoint in enumerate(checkpoints):
      if loss[i]:
        checkpoint.metrics = {'loss': loss[i]}

    self.assertEqual(
        [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11],
        self.get_preserved_checkpoints(
            checkpoints, policy
        ),
    )

  @parameterized.parameters(
      dict(
          duration=datetime.timedelta(hours=24),
          expected_preserved_steps=[2, 3],
      ),
      dict(
          duration=datetime.timedelta(hours=28),
          expected_preserved_steps=[1, 2, 3],
      ),
      dict(
          duration=datetime.timedelta(hours=5),
          expected_preserved_steps=[],
      ),
      dict(
          duration=datetime.timedelta(hours=100),
          expected_preserved_steps=[0, 1, 2, 3],
      ),
  )
  def test_latest_duration_policy(self, duration, expected_preserved_steps):
    fixed_now = datetime.datetime(2026, 5, 29, 12, 0, 0)
    checkpoints = [
        checkpoint_info.CheckpointInfo(
            step=0,
            time=fixed_now - datetime.timedelta(hours=30),
            metrics=None,
        ),
        checkpoint_info.CheckpointInfo(
            step=1,
            time=fixed_now - datetime.timedelta(hours=25),
            metrics=None,
        ),
        checkpoint_info.CheckpointInfo(
            step=2,
            time=fixed_now - datetime.timedelta(hours=23),
            metrics=None,
        ),
        checkpoint_info.CheckpointInfo(
            step=3,
            time=fixed_now - datetime.timedelta(hours=10),
            metrics=None,
        ),
    ]
    policy = preservation_policy_lib.LatestDuration(duration=duration)
    with mock.patch.object(
        preservation_policy_lib.datetime, 'datetime'
    ) as mock_datetime:
      mock_datetime.now.return_value = fixed_now
      mock_datetime.timedelta = datetime.timedelta
      self.assertEqual(
          expected_preserved_steps,
          self.get_preserved_checkpoints(checkpoints, policy),
      )

  def test_get_steps_to_remove(self):
    checkpoints = self.get_checkpoints([0, 1, 2, 3])
    steps = preservation_policy_lib.get_steps_to_remove(
        preservation_policy_lib.LatestN(1), checkpoints
    )
    self.assertEqual(steps, [0, 1, 2])


if __name__ == '__main__':
  absltest.main()
