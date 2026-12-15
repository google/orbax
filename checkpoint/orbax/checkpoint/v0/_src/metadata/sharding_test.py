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

from absl.testing import absltest
import jax
import numpy as np
from orbax.checkpoint.v0._src.metadata import sharding as sharding_metadata
from orbax.checkpoint.v0._src.sharding_utils import make_single_device_sharding


class TestShardingMetadata(absltest.TestCase):

  def test_convert_between_jax_named_sharding_and_sharding_metadata(self):
    # Convert from `jax.sharding.NamedSharding` to `NamedShardingMetadata`
    jax_sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(jax.devices(), ("x",)),
        jax.sharding.PartitionSpec(None),
    )
    expected_named_sharding_metadata = sharding_metadata.NamedShardingMetadata(
        shape=np.array([1]),
        axis_names=(["x"]),
        partition_spec=(None,),
        axis_types=(jax.sharding.AxisType.Auto,),
        device_mesh=sharding_metadata.DeviceMetadataMesh.from_jax_mesh(
            jax_sharding.mesh
        ),
    )
    converted_named_sharding_metadata = sharding_metadata.from_jax_sharding(
        jax_sharding
    )

    self.assertIsInstance(
        converted_named_sharding_metadata,
        sharding_metadata.NamedShardingMetadata,
    )
    self.assertEqual(
        converted_named_sharding_metadata, expected_named_sharding_metadata
    )

    # Convert from `NamedShardingMetadata` to `jax.sharding.NamedSharding`
    converted_jax_sharding = converted_named_sharding_metadata.to_jax_sharding()
    self.assertIsInstance(converted_jax_sharding, jax.sharding.NamedSharding)
    self.assertEqual(converted_jax_sharding, jax_sharding)

  def test_named_sharding_with_explicit_axis_type_roundtrip(self):
    # Create jax.sharding.NamedSharding with Explicit AxisType
    axis_types = (jax.sharding.AxisType.Explicit,)
    mesh = jax.sharding.Mesh(jax.devices(), ("x",), axis_types=axis_types)
    jax_sharding = jax.sharding.NamedSharding(
        mesh,
        jax.sharding.PartitionSpec(None),
    )

    # Convert to NamedShardingMetadata
    named_sharding_metadata = sharding_metadata.from_jax_sharding(jax_sharding)
    self.assertEqual(named_sharding_metadata.axis_types, axis_types)

    # Serialize to string
    serialized_string = named_sharding_metadata.to_serialized_string()
    self.assertIn('"axis_types": ["AxisType.Explicit"]', serialized_string)

    # Deserialize from string
    deserialized_metadata = sharding_metadata.from_serialized_string(
        serialized_string
    )
    self.assertIsInstance(
        deserialized_metadata, sharding_metadata.NamedShardingMetadata
    )
    self.assertEqual(deserialized_metadata, named_sharding_metadata)

    # Convert back to jax.sharding.NamedSharding
    converted_jax_sharding = deserialized_metadata.to_jax_sharding()
    self.assertIsInstance(
        converted_jax_sharding, jax.sharding.NamedSharding
    )
    self.assertEqual(converted_jax_sharding, jax_sharding)

  def test_device_metadata_mesh_from_jax_mesh_reuses_device_id_tree(self):
    devices = np.asarray(jax.devices())
    mesh = jax.sharding.Mesh(devices, ("x",))
    equivalent_mesh = jax.sharding.Mesh(devices.copy(), ("x",))

    self.assertIs(
        sharding_metadata.DeviceMetadataMesh.from_jax_mesh(mesh),
        sharding_metadata.DeviceMetadataMesh.from_jax_mesh(equivalent_mesh),
    )

  def test_named_sharding_serializes_cached_device_mesh_dict(self):
    device_mesh = sharding_metadata.DeviceMetadataMesh(
        mesh=[sharding_metadata.DeviceMetadata(id=0)]
    )
    named_sharding_metadata = sharding_metadata.NamedShardingMetadata(
        shape=np.array([1]),
        axis_names=(["x"]),
        partition_spec=(None,),
        device_mesh=device_mesh,
    )
    original_asdict = sharding_metadata.dataclasses.asdict

    with mock.patch.object(
        sharding_metadata.dataclasses, "asdict", wraps=original_asdict
    ) as asdict_mock:
      serialized_string = named_sharding_metadata.to_serialized_string()
      named_sharding_metadata.to_serialized_string()

    self.assertEqual(asdict_mock.call_count, 1)
    self.assertEqual(
        json.loads(serialized_string)["device_mesh"],
        {"mesh": [{"id": 0}]},
    )

  def test_convert_between_jax_single_device_sharding_and_sharding_metadata(
      self,
  ):
    # Convert from `jax.sharding.SingleDeviceSharding` to
    # `SingleDeviceShardingMetadata`
    jax_sharding = make_single_device_sharding(
        jax.local_devices(backend="cpu")[0]
    )
    expected_single_device_sharding_metadata = (
        sharding_metadata.SingleDeviceShardingMetadata(device_str="cpu:0")
    )
    converted_single_device_sharding_metadata = (
        sharding_metadata.from_jax_sharding(jax_sharding)
    )

    self.assertIsInstance(
        converted_single_device_sharding_metadata,
        sharding_metadata.SingleDeviceShardingMetadata,
    )
    self.assertEqual(
        converted_single_device_sharding_metadata,
        expected_single_device_sharding_metadata,
    )

    # Convert from `SingleDeviceShardingMetadata` to
    # `jax.sharding.SingleDeviceSharding`
    converted_jax_sharding = (
        converted_single_device_sharding_metadata.to_jax_sharding()
    )
    self.assertIsInstance(
        converted_jax_sharding, jax.sharding.SingleDeviceSharding
    )
    self.assertEqual(converted_jax_sharding, jax_sharding)

  def test_convert_between_named_sharding_string_to_named_sharding_metadata(
      self,
  ):
    # Convert from `NamedShardingMetadata` to `str`
    named_sharding_metadata = sharding_metadata.NamedShardingMetadata(
        shape=np.array([1]), axis_names=(["x"]), partition_spec=(None,)
    )
    expected_named_sharding_string = (
        '{"sharding_type": "NamedSharding", "shape": [1], "axis_names": ["x"],'
        ' "partition_spec": [null]}'
    )
    named_sharding_string = named_sharding_metadata.to_serialized_string()
    self.assertEqual(named_sharding_string, expected_named_sharding_string)

    # Convert from `str` to `NamedShardingMetadata`
    converted_named_sharding_metadata = (
        sharding_metadata.from_serialized_string(named_sharding_string)
    )
    self.assertIsInstance(
        converted_named_sharding_metadata,
        sharding_metadata.NamedShardingMetadata,
    )
    self.assertEqual(converted_named_sharding_metadata, named_sharding_metadata)

  def test_positional_sharding_string_to_metadata(
      self,
  ):
    positional_sharding_string = (
        '{"sharding_type": "PositionalSharding", "shape": [1, 2]}'
    )

    with self.assertRaisesRegex(
        ValueError, "PositionalSharding has been deprecated"
    ):
      sharding_metadata.from_serialized_string(positional_sharding_string)

  def test_single_device_sharding_string_to_metadata(
      self,
  ):
    # Convert from `SingleDeviceShardingMetadata` to `str`
    single_device_sharding_metadata = (
        sharding_metadata.SingleDeviceShardingMetadata(device_str="TFRT_CPU_0")
    )
    expected_single_device_sharding_string = (
        '{"sharding_type": "SingleDeviceSharding", "device_str": "TFRT_CPU_0"}'
    )
    single_device_sharding_string = (
        single_device_sharding_metadata.to_serialized_string()
    )
    self.assertEqual(
        single_device_sharding_string, expected_single_device_sharding_string
    )

    # Convert from `str` to `SingleDeviceShardingMetadata`
    converted_single_device_sharding_metadata = (
        sharding_metadata.from_serialized_string(single_device_sharding_string)
    )
    self.assertIsInstance(
        converted_single_device_sharding_metadata,
        sharding_metadata.SingleDeviceShardingMetadata,
    )
    self.assertEqual(
        converted_single_device_sharding_metadata,
        single_device_sharding_metadata,
    )


if __name__ == "__main__":
  absltest.main()
