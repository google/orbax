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

import time
import tracemalloc
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from orbax.checkpoint._src.testing.benchmarks.core import metric as metric_lib
import tensorstore as ts


class MetricsTest(parameterized.TestCase):

  def test_time(self):
    metrics = metric_lib.Metrics()

    with mock.patch.object(time, 'perf_counter', side_effect=[1.0, 3.0, 3.0]):
      with metrics.measure('test_metric', ['time']):
        pass

    self.assertEqual(
        metrics.results, {'test_metric::0_basics/time_s': (2.0, 's')}
    )

  @mock.patch(
      'orbax.checkpoint._src.testing.benchmarks.core.metric.psutil.Process'
  )
  def test_process_rss(self, mock_process):
    mock_process.return_value.memory_info.side_effect = [
        mock.Mock(rss=1 * 1024 * 1024),
        mock.Mock(rss=3 * 1024 * 1024),
    ]
    metrics = metric_lib.Metrics()
    with metrics.measure('test_metric', ['rss']):
      pass
    self.assertEqual(
        metrics.results, {'test_metric::0_basics/host_rss_diff_mb': (2.0, 'MB')}
    )

  def test_rss_peak_sees_memory_freed_before_the_block_ends(self):
    metric = metric_lib.RssPeakMetric('test_metric')
    metric.start()
    transient = np.ones(256 * 1024 * 1024, dtype=np.uint8)
    metric._sample_once()  # Deterministic: no reliance on the sampler thread.
    del transient
    results = metric.stop()
    peak_mb, unit = results['7_memory/host_rss_peak_diff_mb']
    absolute_mb, _ = results['7_memory/host_rss_peak_mb']
    self.assertEqual(unit, 'MB')
    self.assertGreater(peak_mb, 200)
    self.assertGreaterEqual(absolute_mb, peak_mb)

  def test_rss_peak_registered(self):
    metrics = metric_lib.Metrics()
    with metrics.measure('op', ['rss_peak']):
      pass
    self.assertIn('op::7_memory/host_rss_peak_mb', metrics.results)

  @parameterized.parameters(
      (False, False, []),
      (True, False, ['tracemalloc']),
      (False, True, ['rss_peak']),
      (True, True, ['tracemalloc', 'rss_peak']),
  )
  def test_get_metrics_to_measure(self, tracemalloc_on, rss_peak, extra):
    options = mock.Mock(
        metric_tracemalloc_enabled=tracemalloc_on,
        metric_rss_peak_enabled=rss_peak,
    )
    self.assertEqual(
        metric_lib.get_metrics_to_measure(options),
        metric_lib.default_metrics() + extra,
    )

  def test_get_metrics_to_measure_without_fields(self):
    self.assertEqual(
        metric_lib.get_metrics_to_measure(object()),
        metric_lib.default_metrics(),
    )

  @mock.patch(
      'orbax.checkpoint._src.testing.benchmarks.core.metric.tracemalloc'
  )
  def test_tracemalloc(self, mock_tracemalloc):
    mock_tracemalloc.Snapshot = tracemalloc.Snapshot
    mock_tracemalloc.get_traced_memory.side_effect = [
        (0, 1 * 1024 * 1024),
        (0, 3 * 1024 * 1024),
    ]
    mock_snapshot = mock.Mock()
    mock_snapshot.__class__ = tracemalloc.Snapshot
    mock_snapshot.compare_to.return_value = []
    mock_tracemalloc.take_snapshot.return_value = mock_snapshot
    metric_lib.TracemallocMetric._active_count = 0

    metrics = metric_lib.Metrics()
    with metrics.measure('test_metric', ['tracemalloc']):
      self.assertEqual(metric_lib.TracemallocMetric._active_count, 1)
    self.assertEqual(
        metrics.results,
        {'test_metric::7_memory/tracemalloc_peak_diff_mb': (2.0, 'MB')},
    )
    self.assertEqual(metric_lib.TracemallocMetric._active_count, 0)
    mock_tracemalloc.start.assert_called_once()
    mock_tracemalloc.stop.assert_called_once()

  def test_generate_report(self):
    metrics = metric_lib.Metrics(name='TestMetrics')
    metrics.results = {'metric1': (1.23, 's'), 'metric2': (4.56, 's')}
    expected_report = """---[process_id=0] TestMetrics Metrics Report ---
metric1: 1.2300 s
metric2: 4.5600 s
----------------------"""

    with mock.patch.object(logging, 'info') as mock_log:
      metrics.report()

      mock_log.assert_any_call(expected_report)

  def test_tensorstore_metrics(self):
    metrics = metric_lib.Metrics()
    with metrics.measure('test_metric', ['tensorstore']):
      ts_spec = ts.Spec(
          {
              'driver': 'zarr',
              'kvstore': {
                  'driver': 'file',
                  'path': self.create_tempdir().full_path,
              },
          },
      )
      ts_store = ts.open(
          ts_spec,
          create=True,
          delete_existing=True,
          dtype=np.int32,
          shape=(10,),
      ).result()
      ts_store.write(np.asarray(range(10)).astype(np.int32)).result()

    self.assertIn(
        'test_metric::6_tensorstore/changed_metric_count', metrics.results
    )

  @mock.patch.object(metric_lib.TensorstoreMetric, '_collect_metrics')
  def test_tensorstore_whitelisted_metrics_emit_per_bucket_scalars(
      self, mock_collect
  ):
    # Simulate two collections — start (baseline) then stop. The kvstore
    # metric grew by 5 (from 10→15) so the diff should be 5; the cache
    # metric grew by 100 bytes. The internal/thread metric is OUTSIDE the
    # whitelist and gets filtered out.
    start = {
        '/tensorstore/kvstore/file/read': {'count': 10},
        '/tensorstore/cache/bytes': {'value': 100},
        '/tensorstore/internal/thread/foo': {'value': 1},
    }
    stop = {
        '/tensorstore/kvstore/file/read': {'count': 15},
        '/tensorstore/cache/bytes': {'value': 200},
        '/tensorstore/internal/thread/foo': {'value': 99},  # filtered out
    }
    mock_collect.side_effect = [start, stop]
    metrics = metric_lib.Metrics()
    with metrics.measure('op', ['tensorstore']):
      pass
    self.assertEqual(
        metrics.results[
            'op::6_tensorstore/tensorstore_kvstore_file_read_count_diff'
        ][0],
        5,
    )
    self.assertEqual(
        metrics.results['op::6_tensorstore/tensorstore_cache_bytes_value_diff'][
            0
        ],
        100,
    )
    # Internal metric outside the whitelist not exported.
    self.assertFalse(any('internal_thread_foo' in k for k in metrics.results))

  def test_all_metrics(self):
    metric_lib.TracemallocMetric._active_count = 0
    metrics = metric_lib.Metrics()
    all_metrics = list(metric_lib.METRIC_REGISTRY.keys())
    with metrics.measure('test_metric', all_metrics):
      ts_spec = ts.Spec(
          {
              'driver': 'zarr',
              'kvstore': {
                  'driver': 'file',
                  'path': self.create_tempdir().full_path,
              },
          },
      )
      ts_store = ts.open(
          ts_spec,
          create=True,
          delete_existing=True,
          dtype=np.int32,
          shape=(10,),
      ).result()
      ts_store.write(np.asarray(range(10)).astype(np.int32)).result()

    self.assertIn('test_metric::0_basics/time_s', metrics.results)
    self.assertIn('test_metric::0_basics/host_rss_diff_mb', metrics.results)
    self.assertIn(
        'test_metric::7_memory/tracemalloc_peak_diff_mb', metrics.results
    )
    self.assertIn(
        'test_metric::6_tensorstore/changed_metric_count', metrics.results
    )

  def test_default_metrics_returns_expected_metrics(self):
    self.assertEqual(
        metric_lib.default_metrics(),
        [
            'time',
            'rss',
            'jax_monitoring',
            'device_memory',
            'tensorstore',
        ],
    )


def _fake_device(peak_bytes):
  d = mock.Mock()
  if peak_bytes is None:
    d.memory_stats.return_value = None
  else:
    d.memory_stats.return_value = {
        'peak_bytes_in_use': peak_bytes,
        'bytes_in_use': peak_bytes // 2,
    }
  return d


class DeviceMemoryMetricTest(parameterized.TestCase):

  @mock.patch('jax.live_arrays')
  @mock.patch('jax.local_devices')
  def test_live_arrays_delta_captured(self, mock_devices, mock_live):
    mock_devices.return_value = [_fake_device(None)]
    mock_live.side_effect = [
        [mock.Mock()] * 3,
        [mock.Mock()] * 5,
    ]
    metrics = metric_lib.Metrics()
    with metrics.measure('op', ['device_memory']):
      pass
    self.assertIn('op::7_memory/jax_live_arrays_count_delta', metrics.results)
    val, _ = metrics.results['op::7_memory/jax_live_arrays_count_delta']
    self.assertEqual(val, 2)

  @mock.patch('jax.live_arrays', return_value=[])
  @mock.patch('jax.local_devices')
  def test_hbm_peak_diff_when_memory_stats_available(
      self, mock_devices, unused_mock_live
  ):
    gb = 1024**3
    d0 = mock.Mock()
    d0.memory_stats.side_effect = [
        {'peak_bytes_in_use': 4 * gb},
        {'peak_bytes_in_use': 5 * gb},
    ]
    d1 = mock.Mock()
    d1.memory_stats.side_effect = [
        {'peak_bytes_in_use': 4 * gb},
        {'peak_bytes_in_use': 6 * gb},
    ]
    mock_devices.return_value = [d0, d1]
    metrics = metric_lib.Metrics()
    with metrics.measure('op', ['device_memory']):
      pass
    self.assertIn('op::7_memory/device_hbm_peak_diff_gb', metrics.results)
    val, unit = metrics.results['op::7_memory/device_hbm_peak_diff_gb']
    self.assertAlmostEqual(val, 2.0)
    self.assertEqual(unit, 'GiB')

  @mock.patch('jax.live_arrays', return_value=[])
  @mock.patch('jax.local_devices')
  def test_cpu_no_memory_stats_skips_hbm_tag(
      self, mock_devices, unused_mock_live
  ):
    mock_devices.return_value = [_fake_device(None), _fake_device(None)]
    metrics = metric_lib.Metrics()
    with metrics.measure('op', ['device_memory']):
      pass
    self.assertNotIn('op::7_memory/device_hbm_peak_diff_gb', metrics.results)
    self.assertIn('op::7_memory/jax_live_arrays_count_delta', metrics.results)


class RssPeakAndWastedMemoryTest(absltest.TestCase):

  def test_rss_peak_deterministic_sampling_hook(self):
    mb = 1024 * 1024
    fake_proc = mock.Mock()
    readings = iter([
        mock.Mock(rss=100 * mb),  # start
        mock.Mock(rss=180 * mb),  # transient peak
        mock.Mock(rss=110 * mb),  # end
    ])
    fake_proc.memory_info.side_effect = lambda: next(readings)
    with mock.patch('psutil.Process', return_value=fake_proc):
      m = metric_lib.RssPeakMetric('op')
      m.SAMPLE_INTERVAL_S = 60.0  # disable background race; sample manually
      m.start()
      m._sample_once()
      out = m.stop()
    self.assertAlmostEqual(out['7_memory/host_rss_peak_mb'][0], 180.0)
    self.assertAlmostEqual(out['7_memory/host_rss_peak_diff_mb'][0], 80.0)

  def test_get_metrics_to_measure_opt_ins(self):
    opts = mock.Mock(
        metric_tracemalloc_enabled=True, metric_rss_peak_enabled=True
    )
    keys = metric_lib.get_metrics_to_measure(opts)
    self.assertIn('tracemalloc', keys)
    self.assertIn('rss_peak', keys)
    torch_keys = metric_lib.get_metrics_to_measure(opts, base=['time', 'rss'])
    self.assertEqual(torch_keys, ['time', 'rss', 'tracemalloc', 'rss_peak'])

  def test_record_wasted_memory_metrics_computes_amplifications(self):
    mib = 1024 * 1024
    metrics = metric_lib.Metrics()
    metrics.results['load::7_memory/host_rss_peak_diff_mb'] = (200.0, 'MB')
    metrics.results['load::7_memory/device_hbm_peak_host_diff_bytes'] = (
        150.0 * mib,
        'bytes',
    )
    metrics.results['load::7_memory/device_hbm_retained_host_diff_bytes'] = (
        120.0 * mib,
        'bytes',
    )
    metrics.results['load::6_io/file_bytes_read_per_host'] = (
        250.0 * mib,
        'bytes',
    )
    added = metric_lib.record_wasted_memory_metrics(
        metrics, 'load', local_shard_bytes=100 * mib
    )
    self.assertAlmostEqual(added['7_memory/host_ram_amplification'][0], 2.0)
    self.assertAlmostEqual(added['7_memory/host_ram_excess_mb'][0], 100.0)
    self.assertAlmostEqual(added['7_memory/device_hbm_amplification'][0], 1.5)
    self.assertAlmostEqual(
        added['7_memory/device_hbm_retained_excess_mb'][0], 20.0
    )
    self.assertAlmostEqual(added['7_memory/read_amplification'][0], 2.5)
    self.assertAlmostEqual(added['7_memory/over_read_mb'][0], 150.0)

  def test_read_amplification_uses_gfile_without_double_counting_or_fallback(
      self,
  ):
    mib = 1024 * 1024
    # Layered ocdbt + gfile: must use gfile only (no double counting) and
    # must ignore load_requested_gb.
    metrics = metric_lib.Metrics()
    metrics.results[
        'load::6_tensorstore/tensorstore_kvstore_gfile_bytes_read_value_diff'
    ] = (3.7 * mib, 'bytes')
    metrics.results[
        'load::6_tensorstore/tensorstore_kvstore_ocdbt_bytes_read_value_diff'
    ] = (3.5 * mib, 'bytes')
    metrics.results['load::5_inventory/load_requested_gb'] = (16.0 / 1024, 'GB')
    added = metric_lib.record_wasted_memory_metrics(
        metrics, 'load', local_shard_bytes=1 * mib
    )
    self.assertAlmostEqual(added['7_memory/read_amplification'][0], 3.7)
    self.assertAlmostEqual(added['7_memory/over_read_mb'][0], 2.7)

    # Without any bytes-read counter, load_requested_gb must NOT be substituted.
    no_counter = metric_lib.Metrics()
    no_counter.results['load::5_inventory/load_requested_gb'] = (1.0, 'GB')
    added_missing = metric_lib.record_wasted_memory_metrics(
        no_counter, 'load', local_shard_bytes=1 * mib
    )
    self.assertNotIn('7_memory/read_amplification', added_missing)
    self.assertNotIn('7_memory/over_read_mb', added_missing)

  @mock.patch('jax.live_arrays', return_value=[])
  @mock.patch('jax.local_devices')
  def test_hbm_peak_omitted_on_repeat_without_new_high_and_per_device_excess(
      self, mock_devices, unused_mock_live
  ):
    gb = 1024**3
    d0 = mock.Mock()
    d1 = mock.Mock()
    # Repeat 1: d0 spikes to 5 GiB (1 GiB shard -> 4 GiB excess), d1 to 1.5 GiB.
    # Repeat 2: high-water mark does not increase -> peak metrics omitted!
    d0.memory_stats.side_effect = [
        {'peak_bytes_in_use': 0, 'bytes_in_use': 0},
        {'peak_bytes_in_use': 5 * gb, 'bytes_in_use': 1 * gb},
        {'peak_bytes_in_use': 5 * gb, 'bytes_in_use': 0},
        {'peak_bytes_in_use': 5 * gb, 'bytes_in_use': 1 * gb},
    ]
    d1.memory_stats.side_effect = [
        {'peak_bytes_in_use': 0, 'bytes_in_use': 0},
        {'peak_bytes_in_use': int(1.5 * gb), 'bytes_in_use': 1 * gb},
        {'peak_bytes_in_use': int(1.5 * gb), 'bytes_in_use': 0},
        {'peak_bytes_in_use': int(1.5 * gb), 'bytes_in_use': 1 * gb},
    ]
    mock_devices.return_value = [d0, d1]

    m1 = metric_lib.Metrics()
    with m1.measure('load', ['device_memory']):
      pass
    added1 = metric_lib.record_wasted_memory_metrics(
        m1,
        'load',
        local_shard_bytes=2 * gb,
        per_device_shard_bytes={d0: 1 * gb, d1: 1 * gb},
    )
    self.assertAlmostEqual(added1['7_memory/device_hbm_amplification'][0], 3.25)
    self.assertAlmostEqual(
        added1['7_memory/device_hbm_max_device_excess_bytes'][0], 4.0 * gb
    )

    m2 = metric_lib.Metrics()
    with m2.measure('load', ['device_memory']):
      pass
    self.assertNotIn('load::7_memory/device_hbm_peak_diff_gb', m2.results)
    self.assertNotIn(
        'load::7_memory/device_hbm_peak_host_diff_bytes', m2.results
    )
    self.assertIn(
        'load::7_memory/device_hbm_retained_host_diff_bytes', m2.results
    )

  @mock.patch('jax.live_arrays', return_value=[])
  @mock.patch.object(metric_lib.backends, 'is_simdevice', return_value=True)
  def test_simdevice_omits_hbm_metrics(self, unused_sim, unused_live):
    m = metric_lib.Metrics()
    with m.measure('load', ['device_memory']):
      pass
    self.assertNotIn('load::7_memory/device_hbm_peak_diff_gb', m.results)
    self.assertNotIn(
        'load::7_memory/device_hbm_retained_host_diff_bytes', m.results
    )


if __name__ == '__main__':
  absltest.main()
