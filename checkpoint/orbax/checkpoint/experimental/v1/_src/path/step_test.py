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

from collections.abc import Mapping

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
import numpy as np
from orbax.checkpoint import v1 as ocp
from orbax.checkpoint.experimental.v1._src.path import step as step_lib


class StepTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.directory = epath.Path(self.create_tempdir().full_path)

  @parameterized.named_parameters(
      dict(
          testcase_name='nonexistent_directory',
          subdir='missing',
          dirs=(),
          step_prefix=None,
      ),
      dict(
          testcase_name='empty_directory',
          subdir=None,
          dirs=(),
          step_prefix=None,
      ),
      dict(
          testcase_name='uncommitted_tmp_directory',
          subdir=None,
          dirs=('1.orbax-checkpoint-tmp-123',),
          step_prefix=None,
      ),
      dict(
          testcase_name='no_matching_format',
          subdir=None,
          dirs=('99',),
          step_prefix='ckpt',
      ),
  )
  def test_find_latest_returns_none(
      self,
      subdir: str | None,
      dirs: tuple[str, ...],
      step_prefix: str | None,
  ):
    for d in dirs:
      (self.directory / d).mkdir()
    target_dir = self.directory / subdir if subdir else self.directory
    step_name_format = (
        step_lib.standard_name_format(step_prefix=step_prefix)
        if step_prefix is not None
        else None
    )
    self.assertIsNone(
        step_lib.find_latest(target_dir, step_name_format=step_name_format)
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='step_zero_only',
          dirs=('0',),
          expected_step=0,
          expected_dir='0',
      ),
      dict(
          testcase_name='multiple_steps_unordered',
          dirs=('1', '10', '2', '5'),
          expected_step=10,
          expected_dir='10',
      ),
      dict(
          testcase_name='ignores_uncommitted_tmp',
          dirs=('1', '2.orbax-checkpoint-tmp-123'),
          expected_step=1,
          expected_dir='1',
      ),
      dict(
          testcase_name='custom_prefix_and_fixed_length',
          dirs=('ckpt_0003', 'ckpt_0012', '99'),
          step_prefix='ckpt',
          step_format_fixed_length=4,
          expected_step=12,
          expected_dir='ckpt_0012',
      ),
      dict(
          testcase_name='composite_format',
          dirs=('5', 'ckpt_9'),
          step_prefix='ckpt',
          composite=True,
          expected_step=9,
          expected_dir='ckpt_9',
      ),
  )
  def test_find_latest(
      self,
      dirs: tuple[str, ...],
      expected_step: int,
      expected_dir: str,
      step_prefix: str | None = None,
      step_format_fixed_length: int | None = None,
      composite: bool = False,
  ):
    for d in dirs:
      (self.directory / d).mkdir()

    step_name_format = None
    if composite:
      write_fmt = step_lib.standard_name_format(
          step_prefix=step_prefix,
          step_format_fixed_length=step_format_fixed_length,
      )
      step_name_format = step_lib.composite_name_format(
          write_name_format=write_fmt,
          read_name_formats=[write_fmt, step_lib.standard_name_format()],
      )
    elif step_prefix is not None or step_format_fixed_length is not None:
      step_name_format = step_lib.standard_name_format(
          step_prefix=step_prefix,
          step_format_fixed_length=step_format_fixed_length,
      )

    latest = step_lib.find_latest(
        self.directory, step_name_format=step_name_format
    )
    self.assertIsNotNone(latest)
    assert latest is not None
    self.assertEqual(latest.step, expected_step)
    self.assertEqual(latest.path, self.directory / expected_dir)

  def test_public_ocp_path_step_find_latest_with_load(self):
    with ocp.training.Checkpointer(self.directory) as ckptr:
      ckptr.save(0, {'w': np.array([1.0])})
      ckptr.save(2, {'w': np.array([3.0])})

    latest = ocp.path.step.find_latest(self.directory)
    self.assertIsNotNone(latest)
    assert latest is not None
    self.assertEqual(latest.step, 2)
    restored = ocp.load(latest.path)
    self.assertIsInstance(restored, Mapping)
    assert isinstance(restored, Mapping)
    np.testing.assert_array_equal(restored['w'], np.array([3.0]))


if __name__ == '__main__':
  absltest.main()
