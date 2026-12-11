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

from absl.testing import absltest
from absl.testing import parameterized
import jax
from orbax.export import constants
from orbax.export import obm_configs
from orbax.export.modules import obm_module


@jax.jit
def simple_add(params, inputs):
  return params + inputs


@jax.jit
def simple_subtract(params, inputs):
  return params - inputs


@jax.jit
def _linear(params, inputs):
  return jnp.dot(inputs, params['w']) + params['b']


class ObmModuleTest(parameterized.TestCase):

  def assertHasAttr(self, obj, attr_name):  # pyrefly: ignore[bad-override]
    self.assertTrue(
        hasattr(obj, attr_name),
        msg=f'Object (of type {type(obj)}) does not have attribute {attr_name}',
    )

  def test_init_raises_error_when_input_poly_shape_symbol_vals_provided(self):
    # Test init raise error when `input_polymorphic_shape_symbol_values` is
    # provided but there is no `input_polymorphic_shape`
    with self.assertRaisesRegex(
        ValueError,
        r'`input_polymorphic_shape` is required when'
        r' `input_polymorphic_shape_symbol_values` is provided.',
    ):
      obm_module.ObmModule(
          params={
              'w': jnp.ones((2, 2), dtype=jnp.float32),
              'b': jnp.ones((2), dtype=jnp.float32),
          },
          apply_fn=_linear,
          # For polymorphic shape, input polymorphic shape could be (b, 2)
          # but set to None to test the error.
          input_polymorphic_shape=None,
          input_polymorphic_shape_symbol_values={'b': (1, 2)},
          jax2obm_kwargs=None,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='ok_model_pos_kwargs',
          input_polymorphic_shape={
              'simple_add': None,
              'simple_subtract': None,
          },
          input_polymorphic_shape_symbol_values=None,
          jax2obm_kwargs={constants.CHECKPOINT_PATH: 'checkpoint_path'},
          apply_fn_map={
              'simple_add': simple_add,
              'simple_subtract': simple_subtract,
          },
          expected_error=None,
      ),
      dict(
          testcase_name=(
              'ok_model_pos_kwargs_with_single_polymorphic_constraint'
          ),
          input_polymorphic_shape={
              'simple_add': None,
              'simple_subtract': None,
          },
          input_polymorphic_shape_symbol_values=None,
          jax2obm_kwargs={
              constants.CHECKPOINT_PATH: 'checkpoint_path',
              constants.POLYMORPHIC_CONSTRAINTS: ('mod(batch, 2) == 0',),
          },
          apply_fn_map={
              'simple_add': simple_add,
              'simple_subtract': simple_subtract,
          },
          expected_error=None,
      ),
      dict(
          testcase_name=(
              'ok_model_pos_kwargs_with_multiple_polymorphic_constraints'
          ),
          input_polymorphic_shape={
              'simple_add': None,
              'simple_subtract': None,
          },
          input_polymorphic_shape_symbol_values=None,
          jax2obm_kwargs={
              constants.CHECKPOINT_PATH: 'checkpoint_path',
              constants.POLYMORPHIC_CONSTRAINTS: {
                  'simple_add': ('mod(batch, 2) == 0',),
                  'simple_subtract': ('mod(batch, 2) == 0',),
              },
          },
          apply_fn_map={
              'simple_add': simple_add,
              'simple_subtract': simple_subtract,
          },
          expected_error=None,
      ),
      dict(
          testcase_name='error_input_poly_shape_not_matching_apply_fn_map',
          input_polymorphic_shape={
              'simple_add': (1, 2),
          },
          input_polymorphic_shape_symbol_values=None,
          jax2obm_kwargs={constants.CHECKPOINT_PATH: 'checkpoint_path'},
          apply_fn_map={
              'simple_add': simple_add,
              'simple_subtract': simple_subtract,
          },
          expected_error=(
              ValueError,
              (
                  r'The keys of `apply_fn` and `input_polymorphic_shape`'
                  r' should be the same'
              ),
          ),
      ),
      dict(
          testcase_name='error_input_poly_shape_is_not_mapping',
          input_polymorphic_shape=(1, 2),
          input_polymorphic_shape_symbol_values=None,
          jax2obm_kwargs={constants.CHECKPOINT_PATH: 'checkpoint_path'},
          apply_fn_map={
              'simple_add': simple_add,
              'simple_subtract': simple_subtract,
          },
          expected_error=(
              TypeError,
              r'`input_polymorphic_shape` must be a mapping, but got',
          ),
      ),
      dict(
          testcase_name='error_constraints_not_matching_apply_fn_map',
          input_polymorphic_shape={
              'simple_add': None,
              'simple_subtract': None,
          },
          input_polymorphic_shape_symbol_values=None,
          jax2obm_kwargs={
              constants.CHECKPOINT_PATH: 'checkpoint_path',
              constants.POLYMORPHIC_CONSTRAINTS: {
                  'not_simple_add': ('mod(batch, 2) == 0',),
                  'simple_subtract': ('mod(batch, 2) == 0',),
              },
          },
          apply_fn_map={
              'simple_add': simple_add,
              'simple_subtract': simple_subtract,
          },
          expected_error=(
              ValueError,
              (
                  r'The key simple_add is not found in polymorphic_constraints:'
                  r" \{'not_simple_add': \('mod\(batch, 2\) == 0',\),"
                  r" 'simple_subtract': \('mod\(batch, 2\) == 0',\)\}"
              ),
          ),
      ),
      dict(
          testcase_name='error_constraints_size_not_matching_apply_fn_map_size',
          input_polymorphic_shape={
              'simple_add': None,
              'simple_subtract': None,
          },
          input_polymorphic_shape_symbol_values=None,
          jax2obm_kwargs={
              constants.CHECKPOINT_PATH: 'checkpoint_path',
              constants.POLYMORPHIC_CONSTRAINTS: {
                  'not_simple_add': ('mod(batch, 2) == 0',),
                  'simple_add': ('mod(batch, 2) == 0',),
                  'simple_subtract': ('mod(batch, 2) == 0',),
              },
          },
          apply_fn_map={
              'simple_add': simple_add,
              'simple_subtract': simple_subtract,
          },
          expected_error=(
              ValueError,
              (
                  r'The size of polymorphic_constraints:3 should be equal to'
                  r' the size of the apply_fn_map:2.'
              ),
          ),
      ),
      dict(
          testcase_name=(
              'error_constraints_not_mapping_when_apply_fn_is_mapping'
          ),
          input_polymorphic_shape={
              'simple_add': None,
              'simple_subtract': None,
          },
          input_polymorphic_shape_symbol_values=None,
          jax2obm_kwargs={
              constants.CHECKPOINT_PATH: 'checkpoint_path',
              constants.POLYMORPHIC_CONSTRAINTS: 2,
          },
          apply_fn_map={
              'simple_add': simple_add,
              'simple_subtract': simple_subtract,
          },
          expected_error=(
              TypeError,
              (
                  r'If not a Mapping, polymorphic_constraints needs to be a'
                  r" Sequence\. Got type: <class 'int'> \."
              ),
          ),
      ),
      dict(
          testcase_name='error_input_poly_shape_symbol_vals_not_mapping',
          input_polymorphic_shape={
              'simple_add': ('b, 1', 'b, 1'),
              'simple_subtract': ('b, 1', 'b, 1'),
          },
          input_polymorphic_shape_symbol_values=(1, 2, 3),
          jax2obm_kwargs={constants.CHECKPOINT_PATH: 'checkpoint_path'},
          apply_fn_map={
              'simple_add': simple_add,
              'simple_subtract': simple_subtract,
          },
          expected_error=(
              TypeError,
              r'`input_polymorphic_shape_symbol_values` must be a mapping, but',
          ),
      ),
      dict(
          testcase_name='error_input_poly_shape_symbol_vals_map_key_mismatch',
          input_polymorphic_shape={
              'simple_add': ('b, 1', 'b, 1'),
              'simple_subtract': ('b, 1', 'b, 1'),
          },
          input_polymorphic_shape_symbol_values={
              'mismatch_simple_add': {
                  'b': (1, 2),
              },
              'mismatch_simple_subtract': {
                  'b': (1, 2),
              },
          },
          jax2obm_kwargs={constants.CHECKPOINT_PATH: 'checkpoint_path'},
          apply_fn_map={
              'simple_add': simple_add,
              'simple_subtract': simple_subtract,
          },
          expected_error=(
              ValueError,
              (
                  r'The keys of `apply_fn` and'
                  r' `input_polymorphic_shape_symbol_values` should be the same'
              ),
          ),
      ),
      dict(
          testcase_name='error_apply_fn_is_empty_map',
          input_polymorphic_shape={
              'simple_add': None,
              'simple_subtract': None,
          },
          input_polymorphic_shape_symbol_values=None,
          jax2obm_kwargs={
              constants.CHECKPOINT_PATH: 'checkpoint_path',
              constants.POLYMORPHIC_CONSTRAINTS: 2,
          },
          apply_fn_map={},
          expected_error=(
              ValueError,
              r'`apply_fn` should be a non-empty mapping',
          ),
      ),
      dict(
          testcase_name='error_input_poly_shape_key_not_matching_apply_fn_map',
          input_polymorphic_shape={
              'simple_subtract': None,
          },
          input_polymorphic_shape_symbol_values=None,
          jax2obm_kwargs={
              constants.CHECKPOINT_PATH: 'checkpoint_path',
              constants.POLYMORPHIC_CONSTRAINTS: 2,
          },
          apply_fn_map={
              'simple_add': simple_add,
          },
          expected_error=(
              ValueError,
              (
                  r'The keys of `apply_fn` and `input_polymorphic_shape`'
                  r' should be the same'
              ),
          ),
      ),
  )
  def test_obm_module_multiple_apply_fns(
      self,
      input_polymorphic_shape,
      input_polymorphic_shape_symbol_values,
      jax2obm_kwargs,
      apply_fn_map,
      expected_error,
  ):

    params_shape = (2, 5)
    params_dtype = jnp.dtype(jnp.float32)
    params = jnp.array(jnp.ones(params_shape, dtype=params_dtype))
    if expected_error is None:
      orbax_model_module = obm_module.ObmModule(
          params=params,
          apply_fn=apply_fn_map,
          input_polymorphic_shape=input_polymorphic_shape,
          input_polymorphic_shape_symbol_values=(
              input_polymorphic_shape_symbol_values
          ),
          jax2obm_kwargs=jax2obm_kwargs,
      )
      expected_weights_name = constants.DEFAULT_WEIGHTS_NAME
      self.assertEqual(
          orbax_model_module.orbax_export_module()[expected_weights_name],
          obm.ExternalValue(
              data=obm.manifest_pb2.UnstructuredData(
                  file_system_location=obm.manifest_pb2.FileSystemLocation(
                      string_path='checkpoint_path'
                  ),
                  mime_type=constants.ORBAX_CHECKPOINT_MIME_TYPE,
              ),
          ),
      )
    else:
      with self.assertRaisesRegex(expected_error[0], expected_error[1]):
        obm_module.ObmModule(
            params=params,
            apply_fn=apply_fn_map,
            input_polymorphic_shape=input_polymorphic_shape,
            input_polymorphic_shape_symbol_values=(
                input_polymorphic_shape_symbol_values
            ),
            jax2obm_kwargs=jax2obm_kwargs,
        )

  @parameterized.named_parameters(
      {'testcase_name': 'enable_bf16', 'enable_bf16_optimization': True},
      {'testcase_name': 'disable_bf16', 'enable_bf16_optimization': False},
  )
  def test_obm_module_bfloat16_conversion(self, enable_bf16_optimization):
    params_spec = {
        'w': jax.ShapeDtypeStruct((2, 2), jnp.float32),
        'b': jax.ShapeDtypeStruct((2,), jnp.float32),
    }
    input_spec = {constants.DEFAULT_METHOD_KEY: 'b, ...'}

    module = obm_module.ObmModule(
        params=params_spec,
        apply_fn=_linear,
        input_polymorphic_shape=input_spec,
        jax2obm_kwargs={
            constants.ENABLE_BF16_OPTIMIZATION: enable_bf16_optimization
        },
    )

    expected_dtype = jnp.bfloat16 if enable_bf16_optimization else jnp.float32
    with self.subTest('test_weights_w_dtype'):
      self.assertEqual(module.model_params['w'].dtype, expected_dtype)
    with self.subTest('test_weights_b_dtype'):
      self.assertEqual(module.model_params['b'].dtype, expected_dtype)

  def test_obm_module_gpu_xla_flags_integration_stable(self):
    param_shape = (2, 5)
    param_dtype = jnp.dtype(jnp.float32)
    param_spec = jax.ShapeDtypeStruct(shape=param_shape, dtype=param_dtype)
    model_function_name = 'simple_add'

    jax2obm_options = obm_configs.Jax2ObmOptions(
        checkpoint_path='checkpoint_path',
        native_serialization_platforms=('cuda',),
        xla_flags_per_platform={
            'cuda': ['--xla_gpu_enable_latency_hiding_scheduler=true']
        },
    )

    orbax_model_module = obm_module.ObmModule(
        params=param_spec,
        apply_fn={model_function_name: simple_add},
        jax2obm_options=jax2obm_options,
    )

    xla_compile_options_map = (
        orbax_model_module.method_xla_compile_options_per_platform(
            model_function_name
        )
    )
    self.assertIsNotNone(xla_compile_options_map)
    build_options_cuda = xla_compile_options_map.map['cuda']
    self.assertIn(
        'xla_gpu_enable_latency_hiding_scheduler',
        build_options_cuda.env_option_overrides,
    )


class GetSharedValueTest(parameterized.TestCase):

  def test_get_shared_value_single_object(self):
    options = obm_configs.Jax2ObmOptions(enable_bf16_optimization=True)
    self.assertTrue(
        obm_module._get_shared_value(options, None, 'enable_bf16_optimization')
    )

  def test_get_shared_value_mapping_same_values(self):
    options_map = {
        'a': obm_configs.Jax2ObmOptions(enable_bf16_optimization=True),
        'b': obm_configs.Jax2ObmOptions(enable_bf16_optimization=True),
    }
    self.assertTrue(
        obm_module._get_shared_value(
            options_map, ['a', 'b'], 'enable_bf16_optimization'
        )
    )

  def test_get_shared_value_mapping_different_values(self):
    options_map = {
        'a': obm_configs.Jax2ObmOptions(enable_bf16_optimization=True),
        'b': obm_configs.Jax2ObmOptions(enable_bf16_optimization=False),
    }
    with self.assertRaisesRegex(
        ValueError,
        r'Not all values for `enable_bf16_optimization` in the mapping are the'
        r' same.',
    ):
      obm_module._get_shared_value(
          options_map, ['a', 'b'], 'enable_bf16_optimization'
      )

  def test_get_shared_value_mapping_missing_key(self):
    options_map = {
        'a': obm_configs.Jax2ObmOptions(enable_bf16_optimization=True),
    }
    with self.assertRaisesRegex(
        ValueError, r'Key b is not found in mapping {\'a\':*'
    ):
      obm_module._get_shared_value(
          options_map, ['a', 'b'], 'enable_bf16_optimization'
      )

  def test_get_shared_value_empty_mapping(self):
    with self.assertRaisesRegex(ValueError, r'Input mapping is empty.'):
      obm_module._get_shared_value({}, ['a'], 'enable_bf16_optimization')

  def test_unrecognized_jax2obm_kwargs_logs_warning(self):
    with self.assertLogs(level='WARNING') as cm:
      obm_module.ObmModule(
          apply_fn=lambda params, inputs: inputs,
          params={},
          jax2obm_kwargs={'invalid_custom_key': 123},
      )
    self.assertTrue(
        any('Unrecognized keys in jax2obm_kwargs' in msg for msg in cm.output)
    )

  def test_unrecognized_jax2obm_kwargs_pspecs_whitelisted(self):
    mod = obm_module.ObmModule(
        apply_fn=lambda params, inputs: inputs,
        params={},
        jax2obm_kwargs={'pspecs': {}},
    )
    self.assertIsNotNone(mod)

  def test_polymorphic_constraints_string_raises_type_error(self):
    with self.assertRaisesRegex(
        TypeError, r'polymorphic_constraints needs to be a Sequence'
    ):
      obm_module.ObmModule(
          apply_fn=lambda params, inputs: inputs,
          params={},
          jax2obm_kwargs={'polymorphic_constraints': 'invalid_string'},
      )

  def test_normalize_polymorphic_constraints_helper(self):
    keys = ['f1', 'f2']
    self.assertEqual(
        obm_module._normalize_polymorphic_constraints(None, keys),
        {'f1': (), 'f2': ()},
    )
    self.assertEqual(
        obm_module._normalize_polymorphic_constraints(('a', 'b'), keys),
        {'f1': ('a', 'b'), 'f2': ('a', 'b')},
    )
    self.assertEqual(
        obm_module._normalize_polymorphic_constraints(
            {'f1': ('a',), 'f2': ('b',)}, keys
        ),
        {'f1': ('a',), 'f2': ('b',)},
    )
    with self.assertRaisesRegex(ValueError, r'size of polymorphic_constraints'):
      obm_module._normalize_polymorphic_constraints({'f1': ('a',)}, keys)
    with self.assertRaisesRegex(ValueError, r'key f2 is not found'):
      obm_module._normalize_polymorphic_constraints(
          {'f1': ('a',), 'f3': ('b',)}, keys
      )
    with self.assertRaisesRegex(TypeError, r'needs to be a Sequence'):
      obm_module._normalize_polymorphic_constraints('invalid_str', keys)


if __name__ == '__main__':
  absltest.main()
