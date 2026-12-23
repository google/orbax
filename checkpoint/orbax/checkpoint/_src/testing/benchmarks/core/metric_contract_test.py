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

"""Unit tests for metric direction, host reduction, and improvement catalog."""

from absl.testing import absltest
from absl.testing import parameterized
from orbax.checkpoint._src.testing.benchmarks.core import metric_contract


class MetricDirectionTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (
          "time",
          "load::0_basics/time_s",
          metric_contract.MetricDirection.LOWER_IS_BETTER,
      ),
      (
          "rss_peak",
          "load::7_memory/host_rss_peak_diff_mb",
          metric_contract.MetricDirection.LOWER_IS_BETTER,
      ),
      (
          "ram_amp",
          "load::7_memory/host_ram_amplification",
          metric_contract.MetricDirection.LOWER_IS_BETTER,
      ),
      (
          "read_amp",
          "load::7_memory/read_amplification",
          metric_contract.MetricDirection.LOWER_IS_BETTER,
      ),
      (
          "small_file",
          "inventory::5_inventory/small_file_pct",
          metric_contract.MetricDirection.LOWER_IS_BETTER,
      ),
      (
          "throughput",
          "load::4_throughput/load_total_gbps",
          metric_contract.MetricDirection.HIGHER_IS_BETTER,
      ),
      (
          "compression",
          "inventory::5_inventory/compression_ratio",
          metric_contract.MetricDirection.HIGHER_IS_BETTER,
      ),
      (
          "cache_hit",
          "load::8_jax/cache_hit_rate",
          metric_contract.MetricDirection.HIGHER_IS_BETTER,
      ),
      ("unknown", "custom::foo/bar", metric_contract.MetricDirection.NEUTRAL),
  )
  def test_metric_direction(self, key, expected):
    self.assertEqual(metric_contract.metric_direction(key), expected)

  def test_is_regression_respects_direction(self):
    self.assertTrue(
        metric_contract.is_regression("load::0_basics/time_s", 10.0)
    )
    self.assertFalse(
        metric_contract.is_regression("load::0_basics/time_s", -10.0)
    )
    self.assertTrue(
        metric_contract.is_regression(
            "load::4_throughput/load_total_gbps", -10.0
        )
    )
    self.assertFalse(
        metric_contract.is_regression(
            "load::4_throughput/load_total_gbps", 10.0
        )
    )
    self.assertIsNone(metric_contract.is_regression("custom::unknown", 5.0))


class ImprovementCatalogTest(absltest.TestCase):

  def test_all_phase2_categories_registered(self):
    cats = set(metric_contract.list_improvement_categories())
    expected = {
        "safetensors_load",
        "ocdbt_save",
        "ocdbt_load",
        "non_ocdbt_save",
        "non_ocdbt_load",
        "cross_topology_reshard",
        "wasted_memory",
        "storage_space",
        "p2p_elastic_recovery",
    }
    self.assertTrue(expected.issubset(cats))

  def test_advise_returns_structured_dict(self):
    advice = metric_contract.advise_for_improvement("cross-topology-reshard")
    self.assertEqual(advice["category"], "cross_topology_reshard")
    self.assertIn("rss_peak", advice["required_collectors"])
    self.assertIn("reshard_tp.yaml", advice["recommended_configs"])
    self.assertTrue(
        any(
            m["metric"] == "7_memory/read_amplification"
            and m["direction"] == "lower_is_better"
            for m in advice["primary_metrics"]
        )
    )

  def test_unknown_category_raises_key_error(self):
    with self.assertRaises(KeyError):
      metric_contract.get_improvement_spec("nonexistent_category")


if __name__ == "__main__":
  absltest.main()
