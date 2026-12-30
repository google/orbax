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

"""Tests for the synthetic SafeTensors fixture writer."""

from absl.testing import absltest
from etils import epath
import numpy as np
from orbax.checkpoint._src.testing.benchmarks.safetensors import st_format
from orbax.checkpoint._src.testing.benchmarks.safetensors import synthetic
import safetensors.numpy as st_np


class SyntheticTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.root = epath.Path(self.create_tempdir().full_path)

  def test_layout_names_order_and_extras(self):
    paths = synthetic.write_checkpoint(
        self.root, 'tiny', f8_scales=True, edge_tensors=True
    )
    self.assertLen(paths, 2)
    first, _ = st_format.read_header(paths[0])
    last, _ = st_format.read_header(paths[-1])
    names = [n for n in last if n != '__metadata__']
    self.assertEqual(names, sorted(names))  # Name order, as HF writes.
    self.assertIn('model.embed_tokens.weight', first)
    self.assertIn('lm_head.weight', last)
    self.assertEqual(last['extra.empty']['shape'], [0, 64])
    self.assertEqual(last['extra.scalar']['shape'], [])
    self.assertEqual(
        last['model.layers.1.mlp.down_proj.weight_scale']['dtype'], 'F8_E8M0'
    )
    self.assertTrue((self.root / 'model.safetensors.index.json').exists())

  def test_files_are_valid_safetensors(self):
    paths = synthetic.write_checkpoint(
        self.root, 'tiny', num_files=2, dtype='F32'
    )
    # The reference reader parses the file and agrees with st_format.
    loaded = st_np.load_file(str(paths[0]))
    header, data_start = st_format.read_header(paths[0])
    for name, value in loaded.items():
      ours = st_format.read_tensor(paths[0], header[name], data_start)
      self.assertEqual(ours.dtype, np.float32)
      np.testing.assert_array_equal(ours.view(np.uint32), value.view(np.uint32))

  def test_bytes_depend_on_seed_only(self):
    a = synthetic.write_checkpoint(self.root / 'a', 'tiny', num_files=1)[0]
    b = synthetic.write_checkpoint(self.root / 'b', 'tiny', num_files=1)[0]
    c = synthetic.write_checkpoint(
        self.root / 'c', 'tiny', num_files=1, seed=1
    )[0]
    self.assertEqual(a.read_bytes(), b.read_bytes())
    self.assertNotEqual(a.read_bytes(), c.read_bytes())


if __name__ == '__main__':
  absltest.main()
