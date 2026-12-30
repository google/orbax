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

import json
from unittest import mock
from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from etils import epath
import jax.numpy as jnp
from orbax.checkpoint._src.testing.benchmarks.safetensors import prepare
from orbax.checkpoint._src.testing.benchmarks.safetensors import st_format


class PrepareTest(absltest.TestCase):

  def test_main_with_synthetic_writes_fixture_and_sharding(self):
    root = epath.Path(self.create_tempdir().full_path)
    sharding_out = root / "tp2.json"
    with flagsaver.flagsaver():  # Restores every flag set inside.
      with flagsaver.flagsaver(
          repo=None,
          local_dir=None,
          gcs=None,
          synthetic="tiny",
          download_dir=str(root / "ckpt"),
          synthetic_f8_scales=True,
          **{
              "axis-size": 2,
              "strategy": "tp_inner",
              "sharding-out": str(sharding_out),
          },
      ):
        prepare.main([])
    self.assertLen(list((root / "ckpt").glob("*.safetensors")), 2)
    cfg = json.loads(sharding_out.read_text())
    scale = cfg["model.layers.0.mlp.down_proj.weight_scale"]
    self.assertEqual(scale["dtype"], "float8_e8m0fnu")

  def test_build_config_names_every_dtype_for_jnp(self):
    model_dir = epath.Path(self.create_tempdir().full_path)
    specs = [
        st_format.TensorSpec(f"t_{name}", name, (8, 4))
        for name in st_format.DTYPES
    ]
    st_format.write_file(
        model_dir / "model.safetensors", specs, lambda t: bytes(t.nbytes)
    )
    cfg = prepare.build_config(model_dir, axis_size=2, strategy="fsdp")
    for name, dtype in st_format.DTYPES.items():
      with self.subTest(name):
        self.assertEqual(jnp.dtype(cfg[f"t_{name}"]["dtype"]), dtype)

  @mock.patch.object(prepare, "_snapshot_download")
  @mock.patch("subprocess.run")
  def test_main_with_repo_and_gcs(self, mock_run, mock_download):
    flags.FLAGS.repo = "dummy-org/dummy-repo"
    flags.FLAGS.gcs = "gs://dummy-bucket/model"
    flags.FLAGS.local_dir = None

    temp_dir = self.create_tempdir()
    (epath.Path(temp_dir.full_path) / "file1.safetensors").write_text("dummy")
    (epath.Path(temp_dir.full_path) / "file2.safetensors").write_text("dummy")

    mock_download.return_value = epath.Path(temp_dir.full_path)

    prepare.main([])

    mock_download.assert_called_once_with("dummy-org/dummy-repo", mock.ANY)
    mock_run.assert_called_with(
        [
            "gcloud",
            "storage",
            "rsync",
            temp_dir.full_path,
            "gs://dummy-bucket/model",
            "-r",
        ],
        check=True,
    )



if __name__ == "__main__":
  # Bypass required flag check during test initialization
  flags.FLAGS.set_default("repo", "dummy-org/dummy-repo")
  absltest.main()
