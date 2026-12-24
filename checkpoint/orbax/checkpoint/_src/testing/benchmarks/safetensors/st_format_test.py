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

"""Tests for the benchmark's SafeTensors format helpers."""

from absl.testing import absltest
from etils import epath
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from orbax.checkpoint._src.testing.benchmarks.safetensors import st_format
import safetensors.numpy as st_np


def _fill(spec: st_format.TensorSpec) -> bytes:
  return bytes(i % 251 for i in range(spec.nbytes))


class StFormatTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.root = epath.Path(self.create_tempdir().full_path)

  def test_write_then_read_round_trips(self):
    path = self.root / "m.safetensors"
    specs = [
        st_format.TensorSpec("a", "BF16", (3, 4)),
        st_format.TensorSpec("empty", "F32", (0, 4)),
        st_format.TensorSpec("scale", "F8_E8M0", (5,)),
    ]
    st_format.write_file(path, specs, _fill, metadata={"format": "pt"})
    header, data_start = st_format.read_header(path)
    self.assertEqual(header["__metadata__"], {"format": "pt"})
    self.assertEqual(data_start % 8, 0)
    for spec in specs:
      got = st_format.read_tensor(path, header[spec.name], data_start)
      self.assertEqual(got.shape, spec.shape)
      self.assertEqual(got.dtype, st_format.DTYPES[spec.dtype])
      self.assertEqual(got.tobytes(), _fill(spec))

  def test_reference_reader_reads_our_files(self):
    path = self.root / "m.safetensors"
    spec = st_format.TensorSpec("w", "F32", (2, 3))
    st_format.write_file(path, [spec], _fill)
    loaded = st_np.load_file(str(path))
    self.assertEqual(loaded["w"].tobytes(), _fill(spec))

  def test_we_read_reference_files(self):
    path = self.root / "ref.safetensors"
    w = np.arange(12, dtype=np.float32).reshape(3, 4)
    b = np.arange(5, dtype=np.int64)
    st_np.save_file({"w": w, "b": b}, str(path))
    header, data_start = st_format.read_header(path)
    np.testing.assert_array_equal(
        st_format.read_tensor(path, header["w"], data_start), w
    )
    np.testing.assert_array_equal(
        st_format.read_tensor(path, header["b"], data_start), b
    )

  def test_dtype_names_are_accepted_by_jnp(self):
    for name, dtype in st_format.DTYPES.items():
      with self.subTest(name):
        self.assertEqual(jnp.dtype(dtype.name), dtype)
    self.assertEqual(
        st_format.DTYPES["F8_E8M0"], np.dtype(ml_dtypes.float8_e8m0fnu)
    )

  def test_rejects_oversized_header_before_reading_payload(self):
    path = self.root / "m.safetensors"
    path.write_bytes((100_000_001).to_bytes(8, "little"))
    with self.assertRaisesRegex(ValueError, "Oversized"):
      st_format.read_header(path)

  def test_rejects_offsets_inconsistent_with_shape(self):
    path = self.root / "m.safetensors"
    path.write_bytes(bytes(8))
    info = {"data_offsets": [0, 8], "dtype": "F32", "shape": [1]}
    with self.assertRaisesRegex(ValueError, "Invalid offsets"):
      st_format.read_tensor(path, info, 0)

  def test_short_file_raises(self):
    path = self.root / "m.safetensors"
    spec = st_format.TensorSpec("w", "F32", (4,))
    st_format.write_file(path, [spec], _fill)
    header, data_start = st_format.read_header(path)
    path.write_bytes(path.read_bytes()[:-4])
    with self.assertRaises(EOFError):
      st_format.read_tensor(path, header["w"], data_start)

  def test_files_lists_directory_in_order(self):
    for name in ("b.safetensors", "a.safetensors", "c.json"):
      (self.root / name).write_bytes(b"")
    self.assertEqual(
        [p.name for p in st_format.files(self.root)],
        ["a.safetensors", "b.safetensors"],
    )
    single = self.root / "a.safetensors"
    self.assertEqual(list(st_format.files(single)), [single])


if __name__ == "__main__":
  absltest.main()
