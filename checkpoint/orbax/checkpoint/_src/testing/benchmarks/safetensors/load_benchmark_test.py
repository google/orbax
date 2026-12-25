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

"""Tests for the SafetensorLoadBenchmark generator class."""

import os
import tempfile

from absl.testing import absltest
from etils import epath
import numpy as np
from orbax.checkpoint import v1 as ocp
from orbax.checkpoint._src.testing.benchmarks.core import configs as benchmark_configs
from orbax.checkpoint._src.testing.benchmarks.safetensors import load_benchmark as slb
from orbax.checkpoint._src.testing.benchmarks.safetensors import synthetic
import safetensors.numpy as st_np


def _small_fixture(d: str) -> str:
  """Writes a tiny 2-tensor `model.safetensors` for the load smoke test."""
  st_np.save_file(
      {
          "w": np.zeros((32, 32), dtype=np.float32),
          "b": np.zeros((32,), dtype=np.float32),
      },
      os.path.join(d, "model.safetensors"),
  )
  return d


class OptionsTest(absltest.TestCase):

  def test_requires_checkpoint_path(self):
    opts = slb.SafetensorLoadBenchmarkOptions()
    self.assertFalse(opts.is_valid())

  def test_with_path_is_valid(self):
    opts = slb.SafetensorLoadBenchmarkOptions(checkpoint_path="/tmp/x")
    self.assertTrue(opts.is_valid())

  def test_context_pins_safetensors_layout(self):
    opts = slb.SafetensorLoadBenchmarkOptions(checkpoint_path="/tmp/x")
    ctx = opts.context
    self.assertEqual(
        ctx.checkpoint_layout,
        ocp.options.CheckpointLayout.SAFETENSORS,
    )

  def test_context_maps_safetensors_knobs(self):
    opts = slb.SafetensorLoadBenchmarkOptions(
        checkpoint_path="/tmp/x",
        safetensors_max_over_read_ratio=3.0,
        safetensors_read_chunk_mb=64,
    )
    ctx = opts.context
    self.assertEqual(ctx.safetensors_options.max_over_read_ratio, 3.0)
    self.assertEqual(ctx.safetensors_options.read_chunk_bytes, 64 * 1024**2)


class GenerationTest(absltest.TestCase):

  def test_generator_emits_one_benchmark_per_option_combo(self):
    opts = slb.SafetensorLoadBenchmarkOptions(checkpoint_path="/tmp/x")
    gen = slb.SafetensorLoadBenchmark(
        checkpoint_configs=[benchmark_configs.CheckpointConfig()],
        options=opts,
    )
    benchmarks = gen.generate(skip_incompatible_mesh_configs=False)
    self.assertGreaterEqual(len(benchmarks), 1)


class LoadFlowTest(absltest.TestCase):
  """Smoke test that the test_fn actually loads through SafetensorsLayout.

  Runs against a tiny local safetensors file on a single process.
  Multi-host behaviour is covered by the docker smoke harness, not here.
  """

  def test_loads_local_safetensors(self):
    with tempfile.TemporaryDirectory() as d:
      _small_fixture(d)
      opts = slb.SafetensorLoadBenchmarkOptions(checkpoint_path=d)
      gen = slb.SafetensorLoadBenchmark(
          checkpoint_configs=[benchmark_configs.CheckpointConfig()],
          options=opts,
      )
      generated = gen.generate(skip_incompatible_mesh_configs=False)
      bench = generated[0]
      result = bench.run(repeat_index=0)
      self.assertTrue(result.is_successful(), msg=str(result.error))
      # Time scalar surfaces under the standard 0_basics/ namespace.
      time_keys = [
          k
          for k in result.metrics.results
          if k.startswith("load::0_basics/time_s")
      ]
      self.assertNotEmpty(time_keys)
      self.assertIn("metadata::0_basics/time_s", result.metrics.results)
      # The loader self-reports per-host reads via jax.monitoring, so the load
      # card populates even though there are no TensorStore counters.
      self.assertIn(
          "load::6_io/file_bytes_read_per_host", result.metrics.results
      )
      self.assertIn(
          "load::6_io/file_reads_per_host_count", result.metrics.results
      )

  def test_digests_captured_to_path(self):
    with tempfile.TemporaryDirectory() as d:
      _small_fixture(d)
      digests_dir = os.path.join(d, "digests")
      opts = slb.SafetensorLoadBenchmarkOptions(
          checkpoint_path=d,
          capture_digests_path=digests_dir,
      )
      gen = slb.SafetensorLoadBenchmark(
          checkpoint_configs=[benchmark_configs.CheckpointConfig()],
          options=opts,
      )
      bench = gen.generate(skip_incompatible_mesh_configs=False)[0]
      result = bench.run(repeat_index=0)
      self.assertTrue(result.is_successful(), msg=str(result.error))
      # This host's per-leaf digests were written to host_<idx>.json.
      host_file = os.path.join(digests_dir, "host_00000.json")
      self.assertTrue(os.path.exists(host_file))

  def test_missing_reference_digests_fail_the_run(self):
    with tempfile.TemporaryDirectory() as d:
      _small_fixture(d)
      opts = slb.SafetensorLoadBenchmarkOptions(
          checkpoint_path=d,
          reference_digests_path=os.path.join(d, "no_such_dir"),
      )
      bench = slb.SafetensorLoadBenchmark(
          checkpoint_configs=[benchmark_configs.CheckpointConfig()],
          options=opts,
      ).generate(skip_incompatible_mesh_configs=False)[0]
      self.assertFalse(bench.run(repeat_index=0).is_successful())


class SourceCheckTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = epath.Path(self.create_tempdir().full_path)
    synthetic.write_checkpoint(self.dir, "tiny", num_files=2, edge_tensors=True)

  def _load(self):
    with ocp.Context(
        checkpoint_layout=ocp.options.CheckpointLayout.SAFETENSORS
    ):
      return dict(ocp.load(self.dir))

  def test_source_verified_load_records_cache_advice(self):
    opts = slb.SafetensorLoadBenchmarkOptions(
        checkpoint_path=str(self.dir),
        verify_against_source=True,
        metric_rss_peak_enabled=True,
        drop_page_cache=True,
    )
    bench = slb.SafetensorLoadBenchmark(
        checkpoint_configs=[benchmark_configs.CheckpointConfig()],
        options=opts,
    ).generate(skip_incompatible_mesh_configs=False)[0]
    result = bench.run(repeat_index=0)
    self.assertTrue(result.is_successful(), msg=str(result.error))
    self.assertIn(
        "load::7_memory/host_rss_peak_diff_mb", result.metrics.results
    )
    self.assertIn(
        "load::7_memory/host_ram_amplification", result.metrics.results
    )
    self.assertIn("load::7_memory/read_amplification", result.metrics.results)
    self.assertEqual(
        result.metrics.results["load::6_io/page_cache_files_advised"],
        (2, "count"),
    )

  def test_source_check_passes_on_a_correct_load(self):
    loaded = self._load()
    slb._verify_against_source(self.dir, loaded, loaded.keys())

  def test_source_check_catches_wrong_bytes(self):
    loaded = self._load()
    name = "model.layers.0.mlp.up_proj.weight"
    wrong = np.array(loaded[name])
    wrong.view(np.uint16)[3, 5] ^= 1  # Flip one bit.
    loaded[name] = wrong
    with self.assertRaisesRegex(AssertionError, "up_proj"):
      slb._verify_against_source(self.dir, loaded, loaded.keys())

  def test_source_check_catches_wrong_global_shape(self):
    loaded = self._load()
    name = "model.norm.weight"
    loaded[name] = loaded[name][:1]
    with self.assertRaisesRegex(AssertionError, "model.norm.weight"):
      slb._verify_against_source(self.dir, loaded, None)

  def test_source_check_catches_a_dropped_tensor(self):
    loaded = self._load()
    requested = set(loaded)
    del loaded["model.norm.weight"]
    with self.assertRaisesRegex(AssertionError, "missing.*model.norm.weight"):
      slb._verify_against_source(self.dir, loaded, requested)

  def test_source_check_catches_an_unexpected_tensor(self):
    loaded = self._load()
    requested = set(loaded) - {"lm_head.weight"}
    with self.assertRaisesRegex(AssertionError, "unexpected.*lm_head.weight"):
      slb._verify_against_source(self.dir, loaded, requested)

  def test_source_check_without_sharding_uses_the_files(self):
    # Without a sharding config the requested tree comes from the loader's
    # metadata; a tensor missing from both it and the load must still fail.
    loaded = self._load()
    loaded.pop("model.norm.weight")
    with self.assertRaisesRegex(AssertionError, "missing.*model.norm.weight"):
      slb._verify_against_source(self.dir, loaded, None)
    slb._verify_against_source(self.dir, self._load(), None)

  def test_drop_page_cache_counts_local_files(self):
    self.assertEqual(slb._drop_page_cache(self.dir), 2)


if __name__ == "__main__":
  absltest.main()
