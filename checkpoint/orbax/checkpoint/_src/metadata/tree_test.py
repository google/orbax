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

from typing import Any, NamedTuple

from absl.testing import absltest
from absl.testing import parameterized
import chex
from etils import epath
import jax
import numpy as np
import optax
from orbax.checkpoint._src.metadata import tree as tree_metadata_lib
from orbax.checkpoint._src.metadata import value as value_metadata_lib
from orbax.checkpoint._src.serialization import type_handler_registry
from orbax.checkpoint._src.testing import test_tree_utils
from orbax.checkpoint._src.tree import utils as tree_utils


InternalTreeMetadata = tree_metadata_lib.InternalTreeMetadata
TreeMetadata = tree_metadata_lib.TreeMetadata
_TreeMetadataImpl = tree_metadata_lib._TreeMetadataImpl


class MyEmptyNamedTuple(NamedTuple):
  pass


def _to_value_metadata_tree(
    tree: Any,
    pytree_metadata_options: (
        tree_metadata_lib.PyTreeMetadataOptions | None
    ) = None,
):
  pytree_metadata_options = pytree_metadata_options or (
      tree_metadata_lib.PYTREE_METADATA_OPTIONS
  )
  return jax.tree.map(
      lambda x: tree_metadata_lib.ValueMetadataEntry.build(
          type_handler_registry.get_param_typestr(
              x,
              type_handler_registry.GLOBAL_TYPE_HANDLER_REGISTRY,
              pytree_metadata_options,
          )
      ),
      tree,
      is_leaf=tree_utils.is_empty_or_leaf,
  )


class InternalTreeMetadataEntryTest(parameterized.TestCase):

  @parameterized.product(
      test_pytree=test_tree_utils.TEST_PYTREES,
      pytree_metadata_options=[
          tree_metadata_lib.PyTreeMetadataOptions(support_rich_types=False),
          tree_metadata_lib.PyTreeMetadataOptions(support_rich_types=True),
      ],
  )
  def test_as_nested_tree(
      self,
      test_pytree: test_tree_utils.TestPyTree,
      pytree_metadata_options: tree_metadata_lib.PyTreeMetadataOptions,
  ):
    tree = test_pytree.provide_tree()
    original_internal_tree_metadata = InternalTreeMetadata.build(
        _to_value_metadata_tree(tree, pytree_metadata_options),
        pytree_metadata_options=pytree_metadata_options,
    )
    json_object = original_internal_tree_metadata.to_json()
    restored_internal_tree_metadata = InternalTreeMetadata.from_json(
        json_object, pytree_metadata_options
    )

    if pytree_metadata_options.support_rich_types:
      expected_tree_metadata = (
          test_pytree.expected_nested_tree_metadata_with_rich_types
      )
    else:
      expected_tree_metadata = test_pytree.expected_nested_tree_metadata
    restored_tree_metadata = restored_internal_tree_metadata.as_nested_tree()
    chex.assert_trees_all_equal(restored_tree_metadata, expected_tree_metadata)

  @parameterized.product(
      test_pytree=test_tree_utils.TEST_PYTREES,
      pytree_metadata_options=[
          tree_metadata_lib.PyTreeMetadataOptions(support_rich_types=False),
      ],
  )
  def test_as_nested_tree_unordered_entries(
      self,
      test_pytree: test_tree_utils.TestPyTree,
      pytree_metadata_options: tree_metadata_lib.PyTreeMetadataOptions,
  ):
    tree = test_pytree.provide_tree()
    internal_tree_metadata = InternalTreeMetadata.build(
        _to_value_metadata_tree(tree, pytree_metadata_options),
        pytree_metadata_options=pytree_metadata_options,
    )
    # Reverse the order of entries.
    internal_tree_metadata.tree_metadata_entries = list(
        reversed(internal_tree_metadata.tree_metadata_entries)
    )
    restored_tree_metadata = internal_tree_metadata.as_nested_tree()
    expected_tree_metadata = test_pytree.expected_nested_tree_metadata
    chex.assert_trees_all_equal(restored_tree_metadata, expected_tree_metadata)

  @parameterized.product(
      test_pytree=test_tree_utils.TEST_PYTREES,
      pytree_metadata_options_switch=[
          (
              tree_metadata_lib.PyTreeMetadataOptions(support_rich_types=False),
              tree_metadata_lib.PyTreeMetadataOptions(support_rich_types=True),
          ),
          (
              tree_metadata_lib.PyTreeMetadataOptions(support_rich_types=True),
              tree_metadata_lib.PyTreeMetadataOptions(support_rich_types=False),
          ),
      ],
  )
  def test_switching_between_support_rich_types(
      self,
      test_pytree: test_tree_utils.TestPyTree,
      pytree_metadata_options_switch: tuple[
          tree_metadata_lib.PyTreeMetadataOptions,
          tree_metadata_lib.PyTreeMetadataOptions,
      ],
  ):
    write_pytree_metadata_options, read_pytree_metadata_options = (
        pytree_metadata_options_switch
    )
    if (
        write_pytree_metadata_options.support_rich_types
        == read_pytree_metadata_options.support_rich_types
    ):
      self.fail(
          'This test is only meant for scenarios when support_rich_types will'
          ' be different between write and read.'
      )
    else:
      expected_tree_metadata = test_pytree.expected_nested_tree_metadata
    tree = test_pytree.provide_tree()

    original_internal_tree_metadata = InternalTreeMetadata.build(
        _to_value_metadata_tree(tree, write_pytree_metadata_options),
        pytree_metadata_options=write_pytree_metadata_options,
    )
    json_object = original_internal_tree_metadata.to_json()
    restored_internal_tree_metadata = InternalTreeMetadata.from_json(
        json_object, read_pytree_metadata_options
    )

    restored_tree_metadata = restored_internal_tree_metadata.as_nested_tree()
    chex.assert_trees_all_equal(restored_tree_metadata, expected_tree_metadata)

  @parameterized.parameters(
      (test_tree_utils.MyDataClass(),),
      ([test_tree_utils.MyDataClass()],),
      ({'a': test_tree_utils.MyFlax()},),
  )
  def test_invalid_custom_metadata(self, custom_metadata):
    tree = {'scalar_param': 1}
    with self.assertRaisesRegex(TypeError, 'Failed to encode'):
      InternalTreeMetadata.build(
          _to_value_metadata_tree(tree), custom_metadata=custom_metadata
      )

  @parameterized.parameters(
      ({'a': 1, 'b': [{'c': 2}, 1]},),
      ([1, [{'c': 2}, 1]],),
  )
  def test_custom_metadata(self, custom_metadata):
    tree = {'scalar_param': 1}
    internal_tree_metadata = InternalTreeMetadata.build(
        _to_value_metadata_tree(tree), custom_metadata=custom_metadata
    )
    self.assertEqual(internal_tree_metadata.custom_metadata, custom_metadata)

  def test_build_to_json(self):
    value_metadata_tree = {
        'a': tree_metadata_lib.ValueMetadataEntry.build(
            'jax.Array', write_shape=(2, 4)
        ),
        'b': [tree_metadata_lib.ValueMetadataEntry.build('None')],
    }
    internal_tree_metadata = InternalTreeMetadata.build(
        value_metadata_tree,
        use_ocdbt=True,
        use_zarr3=False,
        pytree_metadata_options=tree_metadata_lib.PyTreeMetadataOptions(
            support_rich_types=False
        ),
    )
    json_object = internal_tree_metadata.to_json()
    self.assertEqual(
        json_object['tree_metadata'],
        {
            "('a',)": {
                'key_metadata': ({'key': 'a', 'key_type': 2},),
                'value_metadata': {
                    'value_type': 'jax.Array',
                    'skip_deserialize': False,
                    'write_shape': [2, 4],
                },
            },
            "('b', '0')": {
                'key_metadata': (
                    {'key': 'b', 'key_type': 2},
                    {'key': '0', 'key_type': 1},
                ),
                'value_metadata': {
                    'value_type': 'None',
                    'skip_deserialize': True,
                },
            },
        },
    )
    self.assertTrue(json_object['use_ocdbt'])
    self.assertFalse(json_object['use_zarr3'])
    self.assertNotIn('value_metadata_tree', json_object)

  def test_build_with_rich_types_keeps_value_metadata_tree(self):
    value_metadata_tree = {
        'a': tree_metadata_lib.ValueMetadataEntry.build('np.ndarray')
    }
    internal_tree_metadata = InternalTreeMetadata.build(
        value_metadata_tree,
        pytree_metadata_options=tree_metadata_lib.PyTreeMetadataOptions(
            support_rich_types=True
        ),
    )
    self.assertEqual(
        internal_tree_metadata.value_metadata_tree, value_metadata_tree
    )

  @parameterized.parameters(
      ({'a': 1},),
      ({'a': None},),
      ({'a': {}},),
  )
  def test_build_rejects_non_value_metadata_leaves(self, value_metadata_tree):
    with self.assertRaisesRegex(TypeError, 'ValueMetadataEntry'):
      InternalTreeMetadata.build(value_metadata_tree)

  def test_merge(self):
    tree1 = {'a': 1, 'b': {'c': 2}}
    custom1 = {'x': 10, 'y': {'z': 20}}
    meta1 = InternalTreeMetadata.build(
        _to_value_metadata_tree(tree1), custom_metadata=custom1
    )

    tree2 = {'b': {'d': 99}, 'e': 4}
    custom2 = {'y': {'w': 30}, 'u': 40}
    meta2 = InternalTreeMetadata.build(
        _to_value_metadata_tree(tree2), custom_metadata=custom2
    )

    merged_meta = meta1.merge(meta2, overwrite=False)

    # Check custom_metadata is merged.
    # The behavior of merge_trees is to merge dicts recursively, but to not
    # overwrite existing leaf values.
    expected_custom_metadata = {'x': 10, 'y': {'z': 20, 'w': 30}, 'u': 40}
    self.assertEqual(merged_meta.custom_metadata, expected_custom_metadata)

    # Check tree_metadata_entries are merged with overwrite=False.
    expected_merged_tree = {'a': 1, 'b': {'c': 2, 'd': 99}, 'e': 4}
    # Build expected metadata to compare against.
    expected_meta = InternalTreeMetadata.build(
        _to_value_metadata_tree(expected_merged_tree)
    )
    expected_nested_tree = expected_meta.as_nested_tree()

    merged_tree_metadata = merged_meta.as_nested_tree()
    chex.assert_trees_all_equal(merged_tree_metadata, expected_nested_tree)

  def test_merge_overwrite_true(self):
    tree1 = {'a': 1, 'b': np.int32(2)}
    custom1 = {'x': 10, 'y': 20}
    meta1 = InternalTreeMetadata.build(
        _to_value_metadata_tree(tree1), custom_metadata=custom1
    )

    tree2 = {'b': np.int64(3), 'c': 4}
    custom2 = {'y': 30, 'z': 40}
    meta2 = InternalTreeMetadata.build(
        _to_value_metadata_tree(tree2), custom_metadata=custom2
    )

    merged_meta = meta1.merge(meta2, overwrite=True)

    # Check custom_metadata is merged, with tree2 overwriting tree1.
    expected_custom_metadata = {'x': 10, 'y': 30, 'z': 40}
    self.assertEqual(merged_meta.custom_metadata, expected_custom_metadata)

    # Check tree_metadata_entries are merged, with tree2 overwriting tree1.
    # The value of 'b' from tree1 is replaced by tree2's.
    expected_merged_tree = {'a': 1, 'b': np.int64(3), 'c': 4}
    expected_meta = InternalTreeMetadata.build(
        _to_value_metadata_tree(expected_merged_tree)
    )
    expected_nested_tree = expected_meta.as_nested_tree()

    merged_tree_metadata = merged_meta.as_nested_tree()
    chex.assert_trees_all_equal(merged_tree_metadata, expected_nested_tree)

  def test_merge_overwrite_false_raises_error(self):
    tree1 = {'a': 1, 'b': np.int32(2)}
    meta1 = InternalTreeMetadata.build(_to_value_metadata_tree(tree1))
    tree2 = {'b': np.int64(3), 'c': 4}
    meta2 = InternalTreeMetadata.build(_to_value_metadata_tree(tree2))

    with self.assertRaisesRegex(ValueError, 'exists in both metadata trees'):
      meta1.merge(meta2, overwrite=False)

  @parameterized.product(overwrite=[True, False])
  def test_merge_with_rich_types(self, overwrite: bool):
    pytree_metadata_options = tree_metadata_lib.PyTreeMetadataOptions(
        support_rich_types=True
    )
    tree1 = {'a': 1, 'b': test_tree_utils.IntegerNamedTuple(x=1, y=2)}
    meta1 = InternalTreeMetadata.build(
        _to_value_metadata_tree(tree1, pytree_metadata_options),
        pytree_metadata_options=pytree_metadata_options,
    )
    tree2 = {'b': test_tree_utils.IntegerNamedTuple(x=3, y=4), 'c': 5}
    meta2 = InternalTreeMetadata.build(
        _to_value_metadata_tree(tree2, pytree_metadata_options),
        pytree_metadata_options=pytree_metadata_options,
    )

    if not overwrite:
      with self.assertRaises(ValueError):
        meta1.merge(meta2, overwrite=overwrite)
      return

    merged_meta = meta1.merge(meta2, overwrite=True)

    self.assertIsNotNone(merged_meta.value_metadata_tree)

    expected_merged_tree = {
        'a': 1,
        'b': test_tree_utils.IntegerNamedTuple(x=3, y=4),
        'c': 5,
    }
    expected_meta = InternalTreeMetadata.build(
        _to_value_metadata_tree(
            expected_merged_tree, pytree_metadata_options
        ),
        pytree_metadata_options=pytree_metadata_options,
    )
    # This is the important check for value_metadata_tree
    chex.assert_trees_all_equal(
        merged_meta.value_metadata_tree, expected_meta.value_metadata_tree
    )

    # This check is also good to have.
    merged_tree_metadata = merged_meta.as_nested_tree()
    expected_nested_tree = expected_meta.as_nested_tree()
    chex.assert_trees_all_equal(merged_tree_metadata, expected_nested_tree)


class NestedNamedTuple(NamedTuple):
  a: int
  b: int
  c: dict[str, int]


class TreeMetadataTest(parameterized.TestCase):

  def _check_tree_property(self, expected_tree: Any, metadata: TreeMetadata):
    if tree_utils.isinstance_of_namedtuple(expected_tree):
      self.assertTrue(tree_utils.isinstance_of_namedtuple(metadata.tree))
    elif isinstance(expected_tree, dict):
      self.assertDictEqual(metadata.tree, expected_tree)
    elif isinstance(expected_tree, list):
      self.assertListEqual(metadata.tree, expected_tree)
    elif isinstance(expected_tree, tuple):
      self.assertTupleEqual(metadata.tree, expected_tree)
    else:
      raise ValueError(f'Unsupported tree type: {type(expected_tree)}')

  @parameterized.parameters(({'a': 1, 'b': 2},), ([1, 2],), ((1, 2),))
  def test_properties(self, tree):
    custom_metadata = {'foo': 1}
    metadata = _TreeMetadataImpl(tree=tree, custom_metadata=custom_metadata)
    self.assertDictEqual(metadata.custom_metadata, custom_metadata)
    self._check_tree_property(tree, metadata)

  @parameterized.parameters(
      # An empty registered pytree (0 leaves, not a container) is supported
      # as it represents an empty custom object when support_rich_types=True.
      (test_tree_utils.MyFlax(),),
      # None is supported as it represents an empty custom object when
      # support_rich_types=False.
      (None,),
  )
  def test_valid_empty_tree_type(self, tree):
    metadata = _TreeMetadataImpl(tree=tree)
    self.assertEqual(metadata.tree, tree)

  @parameterized.parameters(
      (1,),
      (test_tree_utils.MyDataClass(),),
      (
          tree_metadata_lib.value_metadata.ScalarMetadata(
              name='', directory=epath.Path('dir'), dtype=int
          ),
      ),
      (
          tree_metadata_lib.value_metadata.StringMetadata(
              name='', directory=epath.Path('dir')
          ),
      ),
      (
          tree_metadata_lib.value_metadata.ArrayMetadata(
              name='',
              directory=epath.Path('dir'),
              shape=(5,),
              dtype=np.int64,
              sharding=None,
              storage=None,
          ),
      ),
      (
          tree_metadata_lib.value_metadata_entry.ValueMetadataEntry(
              value_type='MyDataClass', skip_deserialize=False
          ),
      ),
  )
  def test_bare_leaf_tree_type(self, tree):
    # A single top level leaf is a valid tree: it is the checkpointable produced
    # by `save_pytree(dir, jnp.arange(5))`. `.tree` holds the bare leaf, and the
    # metadata tree is that leaf at the empty keypath (), no special structure.
    metadata = _TreeMetadataImpl(tree=tree)
    self.assertEqual(metadata.tree, tree)
    flat_with_path = jax.tree_util.tree_flatten_with_path(metadata.tree)[0]
    self.assertEqual(flat_with_path, [((), tree)])

  @parameterized.parameters(
      ({},),
      ([],),
      ((),),
      (optax.EmptyState(),),
      (MyEmptyNamedTuple(),),
  )
  def test_empty_container_tree_type(self, tree):
    # Empty containers are valid pytrees structurally at the _TreeMetadataImpl
    # layer, but rejected by the BasePytreeHandler.
    metadata = _TreeMetadataImpl(tree=tree)
    self.assertEqual(metadata.tree, tree)
    flat_with_path = jax.tree_util.tree_flatten_with_path(metadata.tree)[0]
    self.assertEqual(flat_with_path, [])


  @parameterized.parameters(({'a': 1, 'b': 2},), ([1, 2],), ((1, 2),))
  def test_multiple_tree_map(self, tree):
    metadata = _TreeMetadataImpl(tree=tree)
    with self.assertRaises(ValueError):
      _ = jax.tree.map(lambda x, y: x + y, metadata, tree)

  def test_dict_accessors(self):
    tree = {'a': 1, 'b': {'c': 2}}
    metadata = _TreeMetadataImpl(tree=tree)
    self.assertLen(metadata, 2)
    self.assertIn('a', metadata)
    self.assertIn('b', metadata)
    self.assertNotIn('c', metadata)
    self.assertEqual(metadata['a'], 1)
    self.assertEqual(metadata['b'], {'c': 2})
    self.assertEqual(metadata['b']['c'], 2)
    self.assertEqual(metadata.get('a'), 1)
    self.assertEqual(metadata.get('b'), {'c': 2})
    self.assertEqual(metadata.get('b').get('c'), 2)
    self.assertIsNone(metadata.get('c'))
    with self.assertRaises(KeyError):
      _ = metadata['c']

  @parameterized.parameters(([1, 2, [3]],), ((1, 2, (3,)),))
  def test_sequence_accessors(self, tree):
    metadata = _TreeMetadataImpl(tree=tree)
    self.assertLen(metadata, 3)
    self.assertNotIn(0, metadata)
    self.assertIn(1, metadata)
    self.assertIn(2, metadata)
    self.assertNotIn(3, metadata)
    self.assertEqual(metadata[0], 1)
    self.assertEqual(metadata[1], 2)
    self.assertLen(metadata[2], 1)
    self.assertEqual(metadata[2][0], 3)
    self.assertEqual(metadata.get(0), 1)
    self.assertEqual(metadata.get(1), 2)
    self.assertEqual(metadata.get(2)[0], 3)
    self.assertIsNone(metadata.get(3))
    with self.assertRaises(IndexError):
      _ = metadata[3]

  @parameterized.parameters(
      ({'a': 1, 'b': 2, 'c': {'d': [{'x': 3, 'y': 4}]}},),
      ([1, 2, [3, 4]],),
      ((1, 2, (3, 4)),),
      (NestedNamedTuple(a=1, b=2, c={'d': [3, 4]}),),
      ({},),
      ([],),
      ({'a': []},),
      ({'a': None},),
      ({'a': {}},),
      ([{}, {}],),
      (tuple([]),),
      (test_tree_utils.EmptyNamedTuple(),),
  )
  def test_tree_map(self, tree):
    custom_metadata = {'foo': 1}
    metadata = _TreeMetadataImpl(tree=tree, custom_metadata=custom_metadata)
    metadata = jax.tree.map(lambda x: x + 1, metadata)
    self.assertDictEqual(metadata.custom_metadata, custom_metadata)
    self._check_tree_property(jax.tree.map(lambda x: x + 1, tree), metadata)

  @parameterized.parameters(
      ({'a': 1, 'b': 2, 'c': {'d': [{'x': 3, 'y': 4}]}},),
      ([1, 2, [3, 4]],),
      ((1, 2, (3, 4)),),
      (NestedNamedTuple(a=1, b=2, c={'d': [3, 4]}),),
  )
  def test_tree_flatten(self, tree):
    metadata = _TreeMetadataImpl(tree=tree)
    flat, treedef = jax.tree.flatten(metadata)
    self.assertSequenceEqual(flat, [1, 2, 3, 4])
    unflat = jax.tree.unflatten(treedef, flat)
    self.assertIsInstance(unflat, TreeMetadata)
    self._check_tree_property(tree, unflat)

  @parameterized.parameters(
      ({'a': 1, 'b': 2, 'c': {'d': [{'x': 3, 'y': 4}]}},),
      ([1, 2, [3, 4]],),
      ((1, 2, (3, 4)),),
      (NestedNamedTuple(a=1, b=2, c={'d': [3, 4]}),),
  )
  def test_with_path(self, tree):
    metadata = _TreeMetadataImpl(tree=tree)
    metadata = jax.tree_util.tree_map_with_path(lambda _, x: x + 1, metadata)
    self._check_tree_property(
        jax.tree_util.tree_map_with_path(lambda _, x: x + 1, tree), metadata
    )

    flat_with_keys, treedef = jax.tree_util.tree_flatten_with_path(metadata)
    keys, values = zip(*flat_with_keys)
    if isinstance(tree, dict) or tree_utils.isinstance_of_namedtuple(tree):
      expected_keys = ['a', 'b', 'c', 'c']
    else:
      expected_keys = ['0', '1', '2', '2']
    self.assertSequenceEqual(
        expected_keys, [tree_utils.tuple_path_from_keypath(k)[0] for k in keys]
    )
    self.assertSequenceEqual(values, [2, 3, 4, 5])

    flat, _ = jax.tree.flatten(metadata)
    unflat = jax.tree.unflatten(treedef, flat)
    self.assertIsInstance(unflat, TreeMetadata)
    self._check_tree_property(jax.tree.map(lambda x: x + 1, tree), unflat)

  @parameterized.parameters(
      ({},),
      ([],),
      ({'a': []},),
      ({'a': None},),
      ({'a': {}},),
      ([{}, {}],),
      (tuple([]),),
      (test_tree_utils.EmptyNamedTuple(),),
  )
  def test_flatten_empty_trees(self, tree):
    metadata = _TreeMetadataImpl(tree=tree)
    flat, treedef = jax.tree.flatten(metadata)
    self.assertEmpty(flat)
    unflat = jax.tree.unflatten(treedef, flat)
    self.assertIsInstance(unflat, TreeMetadata)
    self._check_tree_property(tree, unflat)

  @parameterized.parameters(
      ({},),
      ([],),
      ({'a': []},),
      ({'a': None},),
      ({'a': {}},),
      ([{}, {}],),
      (tuple([]),),
      (test_tree_utils.EmptyNamedTuple(),),
  )
  def test_with_path_empty_trees(self, tree):
    metadata = _TreeMetadataImpl(tree=tree)
    metadata = jax.tree_util.tree_map_with_path(lambda _, x: x + 1, metadata)
    self._check_tree_property(
        jax.tree_util.tree_map_with_path(lambda _, x: x + 1, tree), metadata
    )
    flat_with_keys, _ = jax.tree_util.tree_flatten_with_path(metadata)
    self.assertEmpty(flat_with_keys)


class ZarrMetadataDtypeTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('endian_float32', '<f4', 'float32'),
      ('endian_int64', '<i8', 'int64'),
      ('bool_byte', '|b1', 'bool'),
      ('bfloat16', 'bfloat16', 'bfloat16'),
      ('void16', '|V2', 'void16'),
      ('unknown_custom_fallback', 'custom_fp4', 'custom_fp4'),
      ('empty', '', ''),
  )
  def test_zarr2_normalizes_dtype_strings(self, raw_dtype, expected_dtype):
    meta = value_metadata_lib.ZarrMetadata.from_json({
        'zarr_format': 2,
        'shape': [4, 8],
        'chunks': [4, 8],
        'dtype': raw_dtype,
    })
    self.assertIsNotNone(meta)
    self.assertEqual(meta.dtype, expected_dtype)


if __name__ == '__main__':
  absltest.main()
