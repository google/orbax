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

"""Generates benchmark YAML and layout JSON, never launches hardware jobs."""

from __future__ import annotations

import json
from typing import Any

from absl import app
from absl import flags
from etils import epath
from orbax.checkpoint._src.testing.benchmarks.safetensors import st_format
from orbax.checkpoint._src.testing.benchmarks.safetensors import synthetic
import yaml

_ROOT = flags.DEFINE_string(
    'matrix_dir', '', 'New shared fixture/config directory.'
)
_SOURCE = flags.DEFINE_integer(
    'source_side', 1, 'Side of square producer mesh.', lower_bound=1
)
_TARGET = flags.DEFINE_integer(
    'target_side', 1, 'Side of square consumer mesh.', lower_bound=1
)
_HOSTS = flags.DEFINE_integer(
    'sim_hosts', 0, 'SimDevice processes; 0 for real hardware.', lower_bound=0
)
_ST = flags.DEFINE_string(
    'st_path', '', 'Existing SafeTensors directory instead of tiny.'
)
_ORBAX = flags.DEFINE_string(
    'orbax_path', '', 'Existing checkpoint instead of generated fixture.'
)
_SPEC = flags.DEFINE_string(
    'orbax_spec', '', 'Flat shape/dtype JSON for --orbax_path.'
)
_COLD = flags.DEFINE_bool(
    'cold', False, 'Request local page cache eviction before loads.'
)
_SWEEP = flags.DEFINE_bool(
    'sweep', False, 'Sweep read and storage knobs instead of smoke settings.'
)
_PREFIX = 'orbax.checkpoint._src.testing.benchmarks.'


def _suite(
    name: str,
    generator: str,
    options: dict[str, Any],
    side: int,
    hosts: int,
    mesh: dict[str, Any],
) -> dict[str, Any]:
  """Builds one suite with a matching logical mesh and optional simulation."""
  config: dict[str, Any] = {
      'suite_name': name,
      'num_repeats': 1,
      'benchmarks': [{
          'generator': _PREFIX + generator,
          'options': options | {'metric_rss_peak_enabled': True},
      }],
      'mesh_config': {
          'mesh_axes': mesh['axes'],
          'ici_parallelism': dict(
              zip(mesh['axes'], mesh['shape'], strict=True)
          ),
      },
  }
  if hosts:
    config['simdevice'] = {
        'device_type': 'v6e',
        'topology': [side, side, 1],
        'num_processes': hosts,
        'timeout_seconds': 120,
    }
  return config


def generate(
    root: epath.Path,
    *,
    source_side: int = 1,
    target_side: int = 1,
    sim_hosts: int = 0,
    st_path: str = '',
    orbax_path: str = '',
    orbax_spec: str = '',
    cold: bool = False,
    sweep: bool = False,
) -> None:
  """Writes a stable producer and independent consumer configurations.

  Args:
    root: New directory, shared by the jobs and both A/B arms.
    source_side: Side of square producer topology (one device per chip).
    target_side: Side of square consumer topology.
    sim_hosts: Simulated processes per job; zero disables simulation.
    st_path: Optional staged SafeTensors directory, read only.
    orbax_path: Optional staged Orbax directory, read only.
    orbax_spec: Flat JSON with a shape and dtype for each staged Orbax tensor.
    cold: Request local page cache advice for SafeTensors loads.
    sweep: Include larger chunk and over-read sweeps instead of smoke defaults.
  """
  if bool(orbax_path) != bool(orbax_spec):
    raise ValueError('Specify both orbax_path and orbax_spec or neither.')
  source, target = source_side**2, target_side**2
  if (
      min(source_side, target_side) < 1
      or sim_hosts < 0
      or (sim_hosts and (source % sim_hosts or target % sim_hosts))
  ):
    raise ValueError('Each topology must split evenly across simulated hosts.')
  if cold and '://' in (st_path or str(root)):
    raise ValueError('Page cache advice requires local files.')
  root.mkdir(parents=True, exist_ok=False)
  model = epath.Path(st_path) if st_path else root / 'tiny'
  if not st_path:
    synthetic.write_checkpoint(model, 'tiny')
  fixture: dict[str, Any] = {
      'kernel': {'dtype': 'float32', 'shape': [1024, 1024]}
  }
  producer = st_format.sharding(fixture['kernel']['shape'], source, 'fsdp')
  if source > 1 and not any(producer['spec']):
    raise ValueError('Source device count must divide the synthetic matrix.')
  save = _suite(
      'ocdbt',
      'v1.benchmark.Benchmark',
      {
          'use_ocdbt': [True, False],
          'async_enabled': False,
          'use_zarr3': [True, False] if sweep else True,
          'chunk_byte_size': [65536, 1048576] if sweep else 65536,
      },
      source_side,
      sim_hosts,
      producer['mesh'],
  )
  save['num_repeats'] = 4 if sweep else 1
  save['checkpoint_config'] = {
      'random_seed': 17,
      'spec': {'kernel': fixture['kernel'] | {'sharding': producer['spec']}},
  }
  (root / 'ocdbt.yaml').write_text(yaml.safe_dump(save))
  spec: dict[str, Any] = (
      json.loads(epath.Path(orbax_spec).read_text()) if orbax_spec else fixture
  )
  headers = st_format.build_config(model, target, 'fsdp')
  for layout in (
      ['fsdp', 'tp', 'hsdp']
      if target >= 4 and target % 2 == 0
      else ['fsdp', 'tp']
  ):
    strategy = 'tp_inner' if layout == 'tp' else layout
    for kind, tensors in [('reshard', spec), ('safetensors', headers)]:
      name = f'{kind}_{layout}'
      entries: dict[str, Any] = {
          key: (
              value | {
                  'sharding': st_format.sharding(
                      value['shape'], target, strategy
                  )
              }
          )
          for key, value in tensors.items()
      }
      if not any(any(v['sharding']['spec']) for v in entries.values()):
        raise ValueError(f'No shardable matrices in {name}.')
      mesh = next(iter(entries.values()))['sharding']['mesh']
      path = root / f'{name}.json'
      path.write_text(json.dumps(entries))
      options: dict[str, Any] = {'sharding_config_path': str(path)}
      if kind == 'safetensors':
        generator = 'safetensors.load_benchmark.SafetensorLoadBenchmark'
        options.update(
            checkpoint_path=str(model),
            drop_page_cache=cold,
            verify_against_source=not (sim_hosts or st_path),
        )
        if sweep:
          options.update(
              safetensors_read_chunk_mb=[16, 128],
              safetensors_max_over_read_ratio=[1.0, 3.0],
          )
      else:
        generator = 'orbax_load.load_benchmark.OrbaxLoadBenchmark'
        options['checkpoint_path'] = orbax_path or str(root / 'source')
      config = _suite(name, generator, options, target_side, sim_hosts, mesh)
      if sweep:
        config['num_repeats'] = 4
      (root / f'{name}.yaml').write_text(yaml.safe_dump(config))


def main(argv: list[str]) -> None:
  if len(argv) != 1 or not _ROOT.value:
    raise app.UsageError('Provide --matrix_dir and no positional arguments.')
  generate(
      epath.Path(_ROOT.value),
      source_side=_SOURCE.value,
      target_side=_TARGET.value,
      sim_hosts=_HOSTS.value,
      st_path=_ST.value,
      orbax_path=_ORBAX.value,
      orbax_spec=_SPEC.value,
      cold=_COLD.value,
      sweep=_SWEEP.value,
  )


if __name__ == '__main__':
  app.run(main)
