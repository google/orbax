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

from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from etils import epath
import numpy as np
from orbax.checkpoint import options as options_lib
from orbax.checkpoint import test_utils
from orbax.checkpoint._src.checkpointers import pytree_checkpointer
import tensorstore as ts


def _tensorstore_has_file_io_retries() -> bool:
  """Returns whether TensorStore has the `file_io_retries` context resource."""
  try:
    ts.Context({'file_io_retries': {}})
  except ValueError:
    return False
  return True


class PyTreeCheckpointerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    test_utils.set_tensorstore_driver_for_test()
    self.directory = epath.Path(self.create_tempdir().full_path)

  @parameterized.named_parameters(
      dict(
          testcase_name='none',
          compression=options_lib.CompressionPreset.NONE,
          expected_codec=None,
      ),
      dict(
          testcase_name='zstd',
          compression=options_lib.CompressionPreset.ZSTD,
          expected_codec='zstd',
      ),
  )
  def test_save_and_restore_with_compression_preset(
      self,
      compression: options_lib.CompressionPreset,
      expected_codec: str | None,
  ):
    item = {'a': np.arange(16, dtype=np.float32)}
    path = self.directory / 'ckpt'
    with pytree_checkpointer.PyTreeCheckpointer(
        compression=compression,
    ) as ckptr:
      ckptr.save(path, item)
      restored = ckptr.restore(path)

    np.testing.assert_array_equal(restored['a'], item['a'])
    self.assertEqual(
        test_utils.is_compression_used(
            path,
            'a',
            use_zarr3=False,
            use_ocdbt=True,
            expected_codec=expected_codec,
        ),
        expected_codec is not None,
    )

  @parameterized.parameters(True, False)
  def test_save_and_restore_with_deprecated_use_compression(
      self,
      use_compression: bool,
  ):
    item = {'a': np.arange(16, dtype=np.float32)}
    path = self.directory / 'ckpt'
    with pytree_checkpointer.PyTreeCheckpointer(
        use_compression=use_compression,
    ) as ckptr:
      ckptr.save(path, item)
      restored = ckptr.restore(path)

    np.testing.assert_array_equal(restored['a'], item['a'])
    self.assertEqual(
        test_utils.is_compression_used(
            path,
            'a',
            use_zarr3=False,
            use_ocdbt=True,
            expected_codec='zstd' if use_compression else None,
        ),
        use_compression,
    )

  def test_rejects_both_use_compression_and_compression(self):
    with self.assertRaisesRegex(
        ValueError, 'Cannot specify both use_compression and compression'
    ):
      pytree_checkpointer.PyTreeCheckpointer(
          use_compression=False,
          compression=options_lib.CompressionPreset.ZSTD,
      )

  def test_save_and_restore_with_file_io_retries(self):
    if not _tensorstore_has_file_io_retries():
      self.skipTest('TensorStore does not support `file_io_retries`.')
    self.enter_context(flagsaver.flagsaver(orbax_file_io_max_retries=2))
    item = {'a': np.arange(16, dtype=np.float32)}
    path = self.directory / 'ckpt'
    contexts = []
    real_open = ts.open

    def recording_open(*args, context=None, **kwargs):
      contexts.append(context)
      return real_open(*args, context=context, **kwargs)

    with mock.patch.object(ts, 'open', side_effect=recording_open):
      with pytree_checkpointer.PyTreeCheckpointer() as ckptr:
        ckptr.save(path, item)
        restored = ckptr.restore(path)

    np.testing.assert_array_equal(restored['a'], item['a'])
    self.assertEqual(
        {2},
        {c['file_io_retries'].to_json()['max_retries'] for c in contexts},
    )


if __name__ == '__main__':
  absltest.main()
