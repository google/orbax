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

"""End-to-end tests of generated benchmark inputs."""

import json

from absl.testing import absltest
from etils import epath
from orbax.checkpoint._src.testing.benchmarks.core import checkpoint_generation
from orbax.checkpoint._src.testing.benchmarks.core import config_parsing
from orbax.checkpoint._src.testing.benchmarks.core import device_mesh
from orbax.checkpoint._src.testing.benchmarks.matrix import generate


class MatrixTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.root = epath.Path(self.create_tempdir().full_path) / 'matrix'

  def test_cpu_round_trip(self):
    generate.generate(self.root, cold=True)
    producer = str(self.root / 'ocdbt.yaml')
    configs, meshes = config_parsing.parse_config(producer)
    self.assertIsNotNone(meshes)
    checkpoint_generation.generate_and_save_checkpoint(
        configs[0], self.root / 'source', device_mesh.create_mesh(meshes[0])
    )
    for name, count in [
        ('ocdbt', 2),
        ('reshard_tp', 1),
        ('safetensors_fsdp', 1),
    ]:
      with self.subTest(name=name):
        suite = config_parsing.create_test_suite_from_config(
            str(self.root / f'{name}.yaml'), str(self.root / name)
        )
        results = suite.run()
        self.assertLen(results, count)
        for result in results:
          self.assertTrue(result.is_successful(), msg=str(result.error))
          self.assertIn('load::0_basics/time_s', result.metrics.results)
          self.assertIn(
              'load::7_memory/host_ram_amplification', result.metrics.results
          )
          metrics = result.metrics.results
          local_bytes = metrics['load::7_memory/local_shard_bytes'][0]
          self.assertGreater(local_bytes, 0)
          # Compare against physical storage, not requested or logical bytes.
          if name == 'safetensors_fsdp':
            measured = metrics['load::6_io/file_bytes_read_per_host'][0]
          else:
            measured = sum(
                metrics.get(
                    f'load::6_tensorstore/tensorstore_kvstore_{driver}_bytes_read_value_diff',
                    (0, ''),
                )[0]
                for driver in ('file', 'gfile')
            )
          self.assertGreater(measured, 0)
          self.assertAlmostEqual(
              metrics['load::7_memory/read_amplification'][0] * local_bytes,
              measured,
              delta=0.5,
          )

  def test_cross_topology_simdevice(self):
    generate.generate(
        self.root, source_side=2, target_side=4, sim_hosts=2, sweep=True
    )
    source = config_parsing.load_config(str(self.root / 'ocdbt.yaml'))
    self.assertEqual(source['simdevice']['topology'], [2, 2, 1])
    target = config_parsing.load_config(str(self.root / 'safetensors_tp.yaml'))
    self.assertEqual(target['simdevice']['topology'], [4, 4, 1])
    options = target['benchmarks'][0]['options']
    self.assertFalse(options['verify_against_source'])
    self.assertEqual(options['safetensors_read_chunk_mb'], [16, 128])
    tp = json.loads((self.root / 'safetensors_tp.json').read_text())
    self.assertEqual(tp['lm_head.weight']['sharding']['spec'], [None, 'tp'])
    hsdp = json.loads((self.root / 'reshard_hsdp.json').read_text())
    self.assertEqual(
        hsdp['kernel']['sharding'],
        {
            'mesh': {'axes': ['replica', 'fsdp'], 'shape': [4, 4]},
            'spec': ['fsdp', None],
        },
    )

  def test_staged_inputs_use_supplied_paths_and_tensor_spec(self):
    staged = self.root.parent / 'staged'
    generate.generate(staged)
    model = str(staged / 'tiny')
    checkpoint = str(staged / 'checkpoint')
    spec = self.create_tempfile(
        content='{"projection": {"shape": [16, 32], "dtype": "float32"}}'
    )
    generate.generate(
        self.root,
        st_path=model,
        orbax_path=checkpoint,
        orbax_spec=spec.full_path,
    )

    st = config_parsing.load_config(str(self.root / 'safetensors_fsdp.yaml'))
    options = st['benchmarks'][0]['options']
    self.assertEqual(options['checkpoint_path'], model)
    self.assertFalse(options['verify_against_source'])
    self.assertFalse((self.root / 'tiny').exists())
    tp = config_parsing.load_config(str(self.root / 'reshard_tp.yaml'))
    options = tp['benchmarks'][0]['options']
    self.assertEqual(options['checkpoint_path'], checkpoint)
    layout = json.loads(epath.Path(options['sharding_config_path']).read_text())
    self.assertEqual(layout['projection']['shape'], [16, 32])
    self.assertEqual(layout['projection']['sharding']['spec'], [None, 'tp'])

  def test_unpaired_inputs_and_remote_eviction_fail_before_writing(self):
    with self.assertRaisesRegex(ValueError, 'both orbax_path and orbax_spec'):
      generate.generate(self.root, orbax_path='checkpoint')
    with self.assertRaisesRegex(ValueError, 'both orbax_path and orbax_spec'):
      generate.generate(self.root, orbax_spec='spec.json')
    with self.assertRaisesRegex(ValueError, 'requires local files'):
      generate.generate(self.root, st_path='gs://example/synthetic', cold=True)
    self.assertFalse(self.root.exists())

  def test_invalid_host_count_rejected_before_writing(self):
    with self.assertRaisesRegex(ValueError, 'split evenly'):
      generate.generate(self.root, source_side=2, target_side=4, sim_hosts=3)
    self.assertFalse(self.root.exists())


if __name__ == '__main__':
  absltest.main()
