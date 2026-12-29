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

"""Test for tree structure utils module."""

import dataclasses
from typing import Any, NamedTuple
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import flax
import jax
import numpy as np
from orbax.checkpoint.v0 import test_utils
from orbax.checkpoint.v0._src.tree import parts_of
from orbax.checkpoint.v0._src.tree import structure_utils


Diff = structure_utils.Diff
PyTree = structure_utils.PyTree


class Record(NamedTuple):
  first: Any
  second: Any


@flax.struct.dataclass
class FlaxRecord:
  alpha: Any
  beta: Any


@flax.struct.dataclass
class FlaxWiderRecord:
  alpha: Any
  beta: Any
  gamma: Any


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class JaxRegisteredRecord:
  alpha: Any
  beta: Any


def _as_string_equality(a, b) -> bool:
  if a is None or b is None:
    return a == b
  return str(a) == str(b)


class TreeDifferenceTest(parameterized.TestCase):

  @parameterized.parameters(
      (
          {'a': 100, 'b': [200, {'c': 300}]},
          {'a': 1, 'b': [2, {'c': 3}]},
          {'a': 1, 'b': [2, {'c': 3}]},
      ),
      (
          {'a': 100, 'b': [200, {'c': 300}]},
          {'a': 1, 'b': [2, {'c': 3, 'd': 4}], 'e': 5},
          {'a': 1, 'b': [2, {'c': 3}]},
      ),
      (
          {'a': [100, 200], 'b': {'c': 300}},
          {'a': (1, 2), 'b': {'c': 3, 'd': 4}},
          {'a': [1, 2], 'b': {'c': 3}},
      ),
      (
          {},
          {'a': 1, 'b': 2},
          {},
      ),
      (
          {},
          {},
          {},
      ),
  )
  def test_tree_trim_valid(
      self, template: PyTree, structure: PyTree, expected: PyTree
  ):
    self.assertDictEqual(
        expected, structure_utils.tree_trim(template, structure)
    )

  def test_doc_example(self):
    first = {'x': [1, 2, 3], 'y': 'same', 'z': {'p': {}, 'q': 4, 'r': 6}}
    second = {'x': [1, 3], 'y': 'same', 'z': {'p': {}, 'q': 5, 's': 6}}
    actual = structure_utils.tree_difference(first, second)
    expected = {
        'x': Diff(lhs=(list, 3), rhs=(list, 2)),
        'z': {
            'r': Diff(lhs=6, rhs=None),
            's': Diff(lhs=None, rhs=6),
        },
    }
    self.assertEqual(actual, expected)

  def test_uses_leaves_equal_predicate(self):
    first = {'x': [1, 2, 3], 'y': 'same', 'z': {'p': {}, 'q': 4, 'r': 6}}
    second = {'x': [1, 2, 3], 'y': 'same', 'z': {'p': {}, 'q': 4, 's': 6}}
    leaf_equality_fn = lambda x, y: x == y

    actual = structure_utils.tree_difference(
        first, second, leaves_equal=leaf_equality_fn
    )
    expected = {'z': {'r': Diff(lhs=6, rhs=None), 's': Diff(lhs=None, rhs=6)}}
    self.assertEqual(actual, expected)

  @parameterized.parameters([
      ((),),
      ([],),
      ({},),
      ((1, 2, 3),),  # tuples of same elements.
      (
          (1, 2, 3),
          (2, 3, 4),
      ),  # tuples of same length using type equality.
      ([1, 2, 3],),
      (
          [1, 2, 3],
          [2, 3, 4],
      ),  # lists of same length using type equality.
      ({'one': 1, 'two': 2, 'three': 3},),
      (Record(first=1, second=2),),
  ])
  def test_match_returns_none(self, lhs, rhs=None):
    if rhs is None:
      rhs = lhs
    self.assertIsNone(structure_utils.tree_difference(lhs, rhs))

  @parameterized.parameters([
      ('abc', 'abc'),
      (123, 123),
      (123, '123'),
      ('123', 123),
  ])
  def test_match_returns_none_custom_equality_fn(self, lhs, rhs):
    self.assertIsNone(
        structure_utils.tree_difference(
            lhs, rhs, leaves_equal=_as_string_equality
        )
    )

  @parameterized.parameters([('abc', 'bcd'), (123, 234), (123, '123')])
  def test_match_returns_diff_custom_equality_fn(self, lhs, rhs):
    self.assertEqual(
        structure_utils.tree_difference(
            lhs, rhs, leaves_equal=lambda x, y: x == y
        ),
        Diff(lhs=lhs, rhs=rhs),
    )

  def test_named_tuples_are_compared_fieldwise(self):
    self.assertEqual(
        structure_utils.tree_difference(
            Record(first=3, second=4), Record(first=5, second='four')
        ),
        Record(first=None, second=Diff(lhs=4, rhs='four')),
    )

  def test_named_tuples_are_compared_fieldwise_custom_equality_fn(self):
    self.assertEqual(
        structure_utils.tree_difference(
            Record(first='3', second=4),
            Record(first=3, second='four'),
            leaves_equal=_as_string_equality,
        ),
        Record(first=None, second=Diff(lhs=4, rhs='four')),
    )

  @parameterized.product(
      sequence_type=[tuple, list], eq_fn=[None, lambda x, y: x == y]
  )
  def test_length_difference_is_reported_as_pair_of_type_and_length(
      self, sequence_type, eq_fn
  ):
    s = sequence_type
    self.assertEqual(
        structure_utils.tree_difference(
            s([1, 2, 3]), s(['one', 'two']), leaves_equal=eq_fn
        ),
        Diff(lhs=(s, 3), rhs=(s, 2)),
    )

  @parameterized.parameters(tuple, list)
  def test_element_difference_is_none_at_matching_indices(self, sequence_type):
    s = sequence_type
    self.assertEqual(
        structure_utils.tree_difference(s([1, 2, 3]), s([1, 'two', 2])),
        s([None, Diff(lhs=2, rhs='two'), None]),
    )

  @parameterized.parameters(tuple, list)
  def test_element_difference_is_none_at_matching_indices_custom_equality_fn(
      self, sequence_type
  ):
    s = sequence_type
    leaf_equality_fn = _as_string_equality

    self.assertEqual(
        structure_utils.tree_difference(
            s([1, 2, 3]), s([1, 'two', '3']), leaves_equal=leaf_equality_fn
        ),
        s([None, Diff(lhs=2, rhs='two'), None]),
    )

  def test_mapping_difference_only_contains_mismatched_elements(self):
    self.assertEqual(
        structure_utils.tree_difference(
            {'one': 1, 'two': 2, 'three': 3},
            {'one': 1, 'two': 'two', 'three': 3},
        ),
        {'two': Diff(lhs=2, rhs='two')},
    )

  def test_difference_with_custom_pytree_node(self):
    @flax.struct.dataclass
    class NewModel(flax.struct.PyTreeNode):
      x: Any
      y: Any

    self.assertEqual(
        structure_utils.tree_difference(
            NewModel(
                x=jax.ShapeDtypeStruct(shape=(16,), dtype=np.int64),
                y=Ellipsis,
            ),
            NewModel(
                x=jax.ShapeDtypeStruct(shape=(16,), dtype=np.int64),
                y=jax.ShapeDtypeStruct(shape=(16,), dtype=np.float64),
            ),
        ),
        NewModel(
            x=None,
            y=Diff(
                lhs=Ellipsis,
                rhs=jax.ShapeDtypeStruct(shape=(16,), dtype=np.float64),
            ),
        ),
    )

  def test_uses_is_leaf_to_recognize_leaves(self):

    def custom_is_leaf(x: PyTree) -> bool:
      return isinstance(x, int) or isinstance(x, list)

    first = {
        'x': 0,
        'y': [0],
        'z': {'p': 0, 'q': [0, 1]},
        'w': [0, [1, 2], [3], 4],
    }
    second = {
        'x': 1,
        'y': [1, 2],
        'z': {'p': 1, 'q': [2]},
        'w': [5, [6], [7], 8],
    }

    self.assertEqual(
        structure_utils.tree_difference(first, second),
        {
            'y': Diff(lhs=(list, 1), rhs=(list, 2)),
            'z': {
                'q': Diff(lhs=(list, 2), rhs=(list, 1)),
            },
            'w': [None, Diff(lhs=(list, 2), rhs=(list, 1)), None, None],
        },
    )

    self.assertIsNone(
        structure_utils.tree_difference(first, second, is_leaf=custom_is_leaf)
    )


class FormatTreeDiffTest(parameterized.TestCase):

  def test_formats_missing_values(self):
    diff = structure_utils.tree_difference({'a': 1, 'b': 2}, {'a': 1})

    formatted = structure_utils.format_tree_diff(
        diff, source_label='Item', target_label='Metadata'
    )

    self.assertEqual(
        formatted, 'b:\n    - Item: 2\n    - Metadata: MISSING'
    )

  def test_nested_diffs_use_labels(self):
    diff = structure_utils.tree_difference({'a': {'b': 1}}, {'a': {}})

    formatted = structure_utils.format_tree_diff(
        diff, source_label='Item', target_label='Metadata'
    )

    self.assertEqual(
        formatted, 'a.b:\n    - Item: 1\n    - Metadata: MISSING'
    )

  @parameterized.named_parameters(
      ('numpy', np.arange),
      ('jax', jax.numpy.arange),
  )
  def test_formats_array_values(self, make_array):
    array = make_array(3)
    diff = structure_utils.tree_difference({'a': array}, {})

    formatted = structure_utils.format_tree_diff(diff)

    assert formatted is not None
    self.assertIn('a:', formatted)
    self.assertIn(f'    - Source: {array}', formatted)
    self.assertIn('    - Target: MISSING', formatted)


class TreeTrimTest(parameterized.TestCase):

  @parameterized.parameters(
      (
          {'a': 100, 'b': [200, {'c': 300}]},
          {'a': 1, 'b': [2, {'c': 3}]},
          {'a': 1, 'b': [2, {'c': 3}]},
      ),
      (
          {'a': 100, 'b': [200, {'c': 300}]},
          {'a': 1, 'b': [2, {'c': 3, 'd': 4}], 'e': 5},
          {'a': 1, 'b': [2, {'c': 3}]},
      ),
      (
          {'a': [100, 200], 'b': {'c': 300}},
          {'a': (1, 2), 'b': {'c': 3, 'd': 4}},
          {'a': [1, 2], 'b': {'c': 3}},
      ),
      (
          {},
          {'a': 1, 'b': 2},
          {},
      ),
      (
          {},
          {},
          {},
      ),
  )
  def test_tree_trim_valid(
      self, template: PyTree, structure: PyTree, expected: PyTree
  ):
    self.assertDictEqual(
        expected, structure_utils.tree_trim(template, structure)
    )

  @parameterized.parameters(
      int,
      float,
      complex,
      str,
      bytes,
      bool,
      np.int32,
      np.float32,
  )
  def test_tree_trim_leaves(self, val_type: Any):
    val = val_type()
    self.assertEqual(val, structure_utils.tree_trim(val, val))

  def test_tree_trim_extra_path_in_structure(self):
    structure = {'a': 1, 'b': [2, {'c': 3}]}

    template = {'a': 100, 'b': [200, {'c': 300, 'd': 400}], 'e': 500}
    with self.assertRaisesRegex(
        ValueError, r"Missing 1 keys in structure path \(\), including: \['e'\]"
    ):
      structure_utils.tree_trim(template, structure)

    template = {'a': 100, 'b': [200, {'c': 300}], 'e': 500}
    with self.assertRaisesRegex(
        ValueError, r"Missing 1 keys in structure path \(\), including: \['e'\]"
    ):
      structure_utils.tree_trim(template, structure)

  def test_tree_trim_empty_template(self):
    structure = {}
    template = {'a': 1, 'b': 2}
    with self.assertRaisesRegex(
        ValueError,
        r"Missing 2 keys in structure path \(\), including: \['a', 'b'\]",
    ):
      structure_utils.tree_trim(template, structure)

  def test_tree_trim_mismatch_structure(self):
    structure = 10
    template = {'a': 20}
    with self.assertRaisesRegex(
        TypeError,
        r"Type mismatch at key path \(\): template has type <class 'dict'>, but"
        r" structure has type <class 'int'>.",
    ):
      structure_utils.tree_trim(template, structure)

  def test_tree_trim_mismatch_template(self):
    structure = {'a': 10}
    template = 20
    with self.assertRaisesRegex(
        TypeError,
        r"Type mismatch at key path \(\): template has type <class 'int'>, but"
        " structure has type <class 'dict'>.",
    ):
      structure_utils.tree_trim(template, structure)

  def test_tree_trim_v2_custom_node(self):
    @flax.struct.dataclass
    class SimpleData:
      x: int
      y: str

    structure = {'data': SimpleData(x=1, y='hello'), 'other': 10}
    template = {'data': SimpleData(x=100, y='world')}
    expected = {'data': SimpleData(x=1, y='hello')}

    result = structure_utils.tree_trim(template, structure)
    test_utils.assert_tree_equal(self, expected, result)

  def test_tree_trim_dataclass_dict_matching(self):
    # Template is Flax dataclass, structure is dict
    template = FlaxRecord(alpha=100, beta=200)
    structure = {'alpha': 1, 'beta': 2, 'extra': 3}
    expected = FlaxRecord(alpha=1, beta=2)

    result = structure_utils.tree_trim(template, structure)
    test_utils.assert_tree_equal(self, expected, result)

    # Template is dict, structure is Flax dataclass
    template_dict = {'alpha': 100, 'beta': 200}
    structure_dc = FlaxRecord(alpha=1, beta=2)
    expected_dict = {'alpha': 1, 'beta': 2}

    result_dict = structure_utils.tree_trim(template_dict, structure_dc)
    self.assertDictEqual(expected_dict, result_dict)

  def test_tree_trim_jax_registered_dataclass_dict_matching(self):
    # Template is Jax registered dataclass, structure is dict
    template = JaxRegisteredRecord(alpha=100, beta=200)
    structure = {'alpha': 1, 'beta': 2, 'extra': 3}
    expected = JaxRegisteredRecord(alpha=1, beta=2)

    result = structure_utils.tree_trim(template, structure)
    test_utils.assert_tree_equal(self, expected, result)

    # Template is dict, structure is Jax registered dataclass
    template_dict = {'alpha': 100, 'beta': 200}
    structure_dc = JaxRegisteredRecord(alpha=1, beta=2)
    expected_dict = {'alpha': 1, 'beta': 2}

    result_dict = structure_utils.tree_trim(template_dict, structure_dc)
    self.assertDictEqual(expected_dict, result_dict)

  def test_tree_trim_namedtuple_dict_matching(self):
    # Template is NamedTuple, structure is dict
    template = Record(first=100, second=200)
    structure = {'first': 1, 'second': 2, 'extra': 3}
    expected = Record(first=1, second=2)

    result = structure_utils.tree_trim(template, structure)
    test_utils.assert_tree_equal(self, expected, result)

    # Template is dict, structure is NamedTuple
    template_dict = {'first': 100, 'second': 200}
    structure_nt = Record(first=1, second=2)
    expected_dict = {'first': 1, 'second': 2}

    result_dict = structure_utils.tree_trim(template_dict, structure_nt)
    self.assertDictEqual(expected_dict, result_dict)

  def test_tree_trim_allow_sequence_mapping_alignment(self):
    # Template has dict structure (e.g. from to_state_dict of a tuple)
    template = {'a': {'0': 100, '1': 200}}
    # Structure has tuple structure
    structure = {'a': (1, 2)}
    expected = {'a': {'0': 1, '1': 2}}

    # Should succeed with the flag enabled
    result = structure_utils.tree_trim(
        template, structure, allow_sequence_mapping_alignment=True
    )
    self.assertEqual(expected, result)

    # Should also work with lists
    structure_list = {'a': [1, 2]}
    result_list = structure_utils.tree_trim(
        template, structure_list, allow_sequence_mapping_alignment=True
    )
    self.assertEqual(expected, result_list)

    # Should fail if flag is False (default)
    with self.assertRaises(TypeError):
      structure_utils.tree_trim(template, structure)

  def test_recursively_trims_structure_to_match_template(self):
    structure = {
        'a': 1,
        'b': [2, {'c': [3, 3.25, 3.5, 3.75], 'd': 4}],
        'e': (5, 6),
    }
    template = {
        # drop ('a',)
        'b': [4, {'d': 16}],  # drop ('b', 1, 'c')
        'e': (25, 36),
    }

    dropped_subtree_callback = mock.Mock()
    trimmed_structure = structure_utils.tree_trim(
        template, structure, trimmed_structure_callback=dropped_subtree_callback
    )

    jax.tree.map(
        lambda x, xx: self.assertEqual(x * x, xx), trimmed_structure, template
    )

    self.assertCountEqual(
        [mock.call(('a',), 1), mock.call(('b', 1, 'c'), [3, 3.25, 3.5, 3.75])],
        dropped_subtree_callback.call_args_list,
    )

  def test_does_not_copy_leaves(self):
    structure = {
        'a': np.asarray(1),
        'b': [
            np.asarray(2),
            {
                'c': [
                    np.asarray(3),
                    np.asarray(3.25),
                    np.asarray(3.5),
                    np.asarray(3.75),
                ],
                'd': np.asarray(4),
            },
        ],
        'e': (np.asarray(5), np.asarray(6)),
    }
    template = {
        # drop ('a',)
        'b': [4, {'d': 16}],  # drop ('b', 1, 'c')
        'e': (25, 36),
    }

    trimmed_structure = structure_utils.tree_trim(template, structure)
    self.assertIs(structure['b'][0], trimmed_structure['b'][0])
    self.assertIs(structure['b'][1]['d'], trimmed_structure['b'][1]['d'])  # pyrefly: ignore[bad-index]
    self.assertIs(structure['e'][0], trimmed_structure['e'][0])
    self.assertIs(structure['e'][1], trimmed_structure['e'][1])

  def test_preserves_mapping_type_specified_in_template(self):

    class MyDict(dict):
      pass

    structure = [dict(a=1, b=2, c=3)]
    template = [MyDict(a=1, b=4)]  # drop (0, 'c')

    dropped_subtree_callback = mock.Mock()
    trimmed_structure = structure_utils.tree_trim(
        template, structure, trimmed_structure_callback=dropped_subtree_callback
    )

    self.assertIsInstance(trimmed_structure[0], MyDict)

    self.assertCountEqual(
        [mock.call((0, 'c'), 3)],
        dropped_subtree_callback.call_args_list,
    )

  def test_preserves_named_tuple_type_specified_in_template(self):
    class MyNamedTuple(NamedTuple):
      a: int

    structure = {'a': 1, 'b': (2,), 'c': 3}
    template = {'b': MyNamedTuple(a=4), 'c': 9}  # drop ('a',)

    dropped_subtree_callback = mock.Mock()
    trimmed_structure = structure_utils.tree_trim(
        template, structure, trimmed_structure_callback=dropped_subtree_callback
    )

    self.assertIsInstance(trimmed_structure['b'], MyNamedTuple)

    self.assertCountEqual(
        [mock.call(('a',), 1)],
        dropped_subtree_callback.call_args_list,
    )

  def test_can_trim_dict_structure_with_named_tuple_template(self):
    # `tree_proto` encodes `NamedTuple` instances as dictionaries:
    # 
    #
    # Consequently, this case is important for safely loading state
    # (particularly optimiser state) that contains `NamedTuple` nodes when
    # `want_rich_internal_node_types=False` has been passed to
    # `checkpoint.load_index()` (which is encouraged).
    class MyNamedTuple(NamedTuple):
      x: int
      y: float

    structure = {'a': 1, 'b': {'x': 2, 'y': 5.0, 'q': 'dropme'}, 'c': 3}
    template = {
        'b': MyNamedTuple(x=4, y=3.0),
        'c': 9,
    }  # drop ('a',), ('b', 'q')

    dropped_subtree_callback = mock.Mock()
    trimmed_structure = structure_utils.tree_trim(
        template, structure, trimmed_structure_callback=dropped_subtree_callback
    )

    self.assertIsInstance(trimmed_structure['b'], MyNamedTuple)

    self.assertCountEqual(
        [mock.call(('a',), 1), mock.call(('b', 'q'), 'dropme')],
        dropped_subtree_callback.call_args_list,
    )

    with self.subTest('requires_all_named_tuple_fields'):
      del structure['b']['x']
      with self.assertRaisesRegex(
          ValueError,
          r"Missing 1 keys in structure path \('b',\), including: \['x'\]",
      ):
        structure_utils.tree_trim(template, structure)

  def test_can_trim_flax_struct_with_other_flax_struct(self):
    structure = FlaxWiderRecord(
        alpha=[1, 2],
        beta={'three': 3, 'four': 4},
        gamma=[5, 6],
    )
    template = FlaxRecord(
        alpha=[9, 9],
        beta={'three': 9},  # drop 'four'
        # Also drop 'gamma'
    )

    dropped_subtree_callback = mock.Mock()
    trimmed_structure = structure_utils.tree_trim(
        template, structure, trimmed_structure_callback=dropped_subtree_callback
    )

    self.assertIsInstance(trimmed_structure, FlaxRecord)
    self.assertSameStructure(
        FlaxRecord(
            alpha=[1, 2],
            beta={'three': 3},
        ),
        trimmed_structure,
    )

    self.assertCountEqual(
        [mock.call(('.gamma',), [5, 6]), mock.call(('.beta', 'four'), 4)],
        dropped_subtree_callback.call_args_list,
    )

  @parameterized.parameters([
      ({}, 1),
      (1, {}),
      ([], 1),
      (1, []),
      ([], {}),
      ({}, []),
  ])
  def test_raises_if_nodes_have_mismatched_types(self, template, structure):
    with self.assertRaisesRegex(
        TypeError,
        r"Type mismatch at key path \('a',\): template has type <.*>, but"
        r' structure has type <.*>',
    ):
      structure_utils.tree_trim({'a': template}, {'a': structure})

  def test_raises_if_structure_is_missing_keys(self):
    with self.assertRaisesRegex(
        ValueError,
        r"Missing 1 keys in structure path \('a',\), including: \['b'\]",
    ):
      structure_utils.tree_trim({'a': {'b': 1}}, {'a': {}})

  def test_non_strict_inserts_placeholders_if_structure_is_missing_keys(self):
    ph = parts_of.PLACEHOLDER

    self.assertSameStructure(
        {'a': {'b': (ph, ph)}},
        structure_utils.tree_trim(
            {'a': {'b': (1, 2)}}, {'a': {}}, strict=False
        ).unsafe_structure,
    )
    self.assertSameStructure(
        Record((ph, ph), [ph, ph]),
        structure_utils.tree_trim(
            Record((1, 2), [3, 4]), {}, strict=False
        ).unsafe_structure,
    )

  def test_raises_if_sequence_lengths_do_not_match(self):
    with self.assertRaisesRegex(
        ValueError,
        r"Length mismatch at key path \('a',\): template has length 2, but"
        r' structure has length 1',
    ):
      structure_utils.tree_trim({'a': [1, 2]}, {'a': [1]})

  def test_handles_none_leaves_in_template(self):
    dropped_subtree_callback = mock.Mock()
    trimmed = structure_utils.tree_trim(
        template={'a': None, 'b': None, 'c': None},
        structure={'a': None, 'b': {'x': 2, 'y': 3}, 'c': 12},
        strict=False,
        trimmed_structure_callback=dropped_subtree_callback,
    )
    self.assertSameStructure(
        {'a': None, 'b': None, 'c': None},
        trimmed.unsafe_structure,
    )
    self.assertSameStructure(
        {'a': None, 'b': None, 'c': None},
        trimmed.full_structure,
    )
    self.assertCountEqual(
        [
            mock.call(('b', 'x'), 2),
            mock.call(('b', 'y'), 3),
            mock.call(('c',), 12),
        ],
        dropped_subtree_callback.call_args_list,
    )

  def test_tree_trim_extra_path_in_template(self):
    structure = {'a': 1, 'b': [2, {'c': 3}]}

    template = {'a': 100, 'b': [200, {'c': 300, 'd': 400}]}
    with self.assertRaisesRegex(
        ValueError,
        r"Missing 1 keys in structure path \('b', 1\), including: \['d'\]",
    ):
      structure_utils.tree_trim(template, structure)

    template = {'a': 100, 'b': [200, {'c': 300}], 'e': 500}
    with self.assertRaisesRegex(
        ValueError, r"Missing 1 keys in structure path \(\), including: \['e'\]"
    ):
      structure_utils.tree_trim(template, structure)

  def test_tree_trim_empty_structure(self):
    structure = {}
    template = {'a': 1, 'b': 2}
    with self.assertRaisesRegex(
        ValueError,
        r"Missing 2 keys in structure path \(\), including: \['a', 'b'\]",
    ):
      structure_utils.tree_trim(template, structure)

  @parameterized.parameters(
      (10, {'a': 20}),
      ({'a': 10}, 20),
  )
  def test_type_mismatch(self, structure, template):
    with self.assertRaisesRegex(
        TypeError,
        r'Type mismatch at key path \(\): template has type',
    ):
      structure_utils.tree_trim(template, structure)


class MergeTreesTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (
          'simple',
          [{'a': 1, 'b': 2}, {'c': 3, 'd': 4}],
          {'a': 1, 'b': 2, 'c': 3, 'd': 4},
      ),
      (
          'nested',
          [{'a': {'x': 1}, 'b': [10, 20]}, {'a': {'y': 2}, 'c': 3}],
          {'a': {'x': 1, 'y': 2}, 'b': [10, 20], 'c': 3},
      ),
      (
          'list_of_dict',
          [{'a': [{'x': 1}]}, {'a': [{'y': 2}]}],
          {'a': [{'x': 1, 'y': 2}]},
      ),
      (
          'three_trees',
          [{'a': 1}, {'b': 2}, {'c': 3}],
          {'a': 1, 'b': 2, 'c': 3},
      ),
  )
  def test_valid(self, trees, expected):
    merged = structure_utils.merge_trees(*trees)
    test_utils.assert_tree_equal(self, expected, merged)

  def test_empty_list(self):
    self.assertEqual({}, structure_utils.merge_trees())

  def test_single_tree(self):
    tree = {'a': 1, 'b': {'c': 2}}
    test_utils.assert_tree_equal(self, tree, structure_utils.merge_trees(tree))

  @parameterized.named_parameters(
      (
          'simple',
          [{'a': 1, 'b': 2}, {'b': 3, 'c': 4}],
          {'a': 1, 'b': 3, 'c': 4},
      ),
      (
          'nested',
          [{'a': {'x': 1, 'z': 10}}, {'a': {'x': 2, 'y': 3}}],
          {'a': {'x': 2, 'z': 10, 'y': 3}},
      ),
      (
          'tuple',
          [{'a': (1, 2)}, {'a': (3, 4)}],
          {'a': (3, 4)},
      ),
      (
          'namedtuple',
          [{'a': Record(first=1, second=2)}, {'a': Record(first=3, second=4)}],
          {'a': Record(first=3, second=4)},
      ),
      (
          'flax_dataclass',
          [
              {'a': FlaxRecord(alpha=1, beta=2)},
              {'a': FlaxRecord(alpha=3, beta=4)},
          ],
          {'a': FlaxRecord(alpha=3, beta=4)},
      ),
      (
          'mixed_containers',
          [{'a': [1, (2, 3)]}, {'a': [4, (5, 6)]}],
          {'a': [4, (5, 6)]},
      ),
      (
          'dict_and_scalar',
          [{'a': {'c': 2}}, {'a': 1}],
          {'a': 1},
      ),
      (
          'scalar_and_dict',
          [{'a': 1}, {'a': {'c': 2}}],
          {'a': {'c': 2}},
      ),
      (
          'list_of_dict_of_list',
          [{'a': [{'x': [1]}]}, {'a': [{'x': [2]}]}],
          {'a': [{'x': [2]}]},
      ),
      (
          'three_trees_overwrite',
          [{'a': 1, 'b': 10}, {'b': 2, 'c': 20}, {'c': 3}],
          {'a': 1, 'b': 2, 'c': 3},
      ),
      (
          'dataclasses_with_none_values',
          [
              {'a': FlaxWiderRecord(alpha=1, beta=2, gamma=None)},
              {'a': FlaxWiderRecord(alpha=None, beta=20, gamma=30)},
          ],
          {'a': FlaxWiderRecord(alpha=1, beta=20, gamma=30)},
      ),
  )
  def test_overwrite(self, trees, expected):
    merged = structure_utils.merge_trees(*trees, overwrite=True)
    test_utils.assert_tree_equal(self, expected, merged)

  @parameterized.named_parameters(
      ('simple', [{'a': 1, 'b': 2}, {'b': 3, 'c': 4}]),
      ('nested', [{'a': {'x': 1}}, {'a': {'x': 2, 'y': 3}}]),
      ('tuple', [{'a': (1, 2)}, {'a': (3, 4)}]),
      (
          'namedtuple',
          [{'a': Record(first=1, second=2)}, {'a': Record(first=3, second=4)}],
      ),
      (
          'flax_dataclass',
          [
              {'a': FlaxRecord(alpha=1, beta=2)},
              {'a': FlaxRecord(alpha=3, beta=4)},
          ],
      ),
      ('mixed_containers', [{'a': [1, (2, 3)]}, {'a': [4, (5, 6)]}]),
      ('three_trees_error', [{'a': 1}, {'b': 2}, {'a': 3}]),
      ('none_conflict', [{'a': None}, {'a': 1}]),
  )
  def test_no_overwrite_raises_error(self, trees):
    with self.assertRaisesRegex(ValueError, 'Found common key paths'):
      structure_utils.merge_trees(*trees, overwrite=False)

  @parameterized.named_parameters(
      ('leaf_and_list', [1, [2]]),
      ('leaf_and_tuple', [1, (2,)]),
      ('leaf_and_dict', [1, {'x': 2}]),
      ('list_and_dict', [[1], {'x': 2}]),
      ('tuple_and_list', [(), []]),
      (
          'namedtuple_and_tuple',
          [Record(first=1, second=2), (3, 4)],
      ),
      (
          'namedtuple_and_dict',
          [Record(first=1, second=2), {3: 4}],
      ),
      (
          'flax_dataclass_and_leaf',
          [FlaxRecord(alpha=1, beta=2), 1],
      ),
      (
          'flax_dataclass_and_dict',
          [FlaxRecord(alpha=1, beta=2), {'x': 2}],
      ),
      (
          'flax_dataclass_and_namedtuple',
          [FlaxRecord(alpha=1, beta=2), Record(first=1, second=2)],
      ),
  )
  def test_type_mismatch_raises_error(self, trees):
    with self.assertRaisesRegex(ValueError, 'Types do not match'):
      structure_utils.merge_trees(*trees)

  @parameterized.named_parameters(
      ('simple', [[1, 2], 3], 3),
      ('nested', [{'x': [1, 2]}, {'x': 3}], {'x': 3}),
  )
  def test_custom_is_leaf(self, trees, expected):
    is_leaf = lambda t: isinstance(t, list)
    merged = structure_utils.merge_trees(
        *trees, is_leaf=is_leaf, overwrite=True
    )
    test_utils.assert_tree_equal(self, expected, merged)

  @parameterized.named_parameters(
      ('simple', [[1, 2], 3]),
      ('nested', [{'x': [1, 2]}, {'x': 3}]),
  )
  def test_custom_is_leaf_no_overwrite_raises_error(self, trees):
    is_leaf = lambda t: isinstance(t, list)
    with self.assertRaisesRegex(ValueError, 'Found common key paths'):
      structure_utils.merge_trees(*trees, is_leaf=is_leaf, overwrite=False)

  @parameterized.named_parameters(
      ('simple', [[1, 2], [3]]),
      ('nested', [{'x': [1, 2]}, {'x': [3]}]),
      (
          'list_of_dict_of_list',
          [{'a': [{'x': [1]}]}, {'a': [{'x': [2, 3]}]}],
      ),
  )
  def test_sequence_length_mismatch_raises_error(self, trees):
    with self.assertRaisesRegex(ValueError, 'Sequence lengths do not match'):
      structure_utils.merge_trees(*trees, overwrite=True)


if __name__ == '__main__':
  absltest.main()
