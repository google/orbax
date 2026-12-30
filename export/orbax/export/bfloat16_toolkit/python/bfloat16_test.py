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

from collections.abc import Mapping, Sequence
import os
import pathlib
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from orbax.export.bfloat16_toolkit import converter_options_pb2
from orbax.export.bfloat16_toolkit import converter_options_v2_pb2
from orbax.export.bfloat16_toolkit.python import bfloat16
from orbax.export.bfloat16_toolkit.python import function_tree
from orbax.export.bfloat16_toolkit.python import saved_model_optimizer
import tensorflow as tf

from pybind11_abseil import status

# pylint: disable=g-direct-tensorflow-import
from tensorflow.core.protobuf import saved_model_pb2

# pylint: enable=g-direct-tensorflow-import

_OPTIONS_V2 = converter_options_v2_pb2.ConverterOptionsV2
_BF16 = converter_options_v2_pb2.BFloat16OptimizationOptions


def _read_graph_def(model_dir: str) -> tf.compat.v1.GraphDef:
  return (
      saved_model_pb2.SavedModel.FromString(
          pathlib.Path(model_dir, "saved_model.pb").read_bytes()
      )
      .meta_graphs[0]
      .graph_def
  )


def _checkpoint_dtypes(model_dir: str) -> Mapping[str, tf.DType]:
  return tf.train.load_checkpoint(
      os.path.join(model_dir, "variables", "variables")
  ).get_variable_to_dtype_map()


def _matmul_dtypes(graph_def: tf.compat.v1.GraphDef) -> Sequence[int]:
  dtypes = []
  for fn in graph_def.library.function:
    for node in fn.node_def:
      if node.op == "MatMul":
        dtypes.append(node.attr["T"].type)
  return dtypes


class BFloat16Test(parameterized.TestCase):

  def _save_model(self) -> str:
    module = tf.Module()
    module.w = tf.Variable(tf.constant(1.5, shape=[4, 2]), name="w")
    module.table = tf.lookup.StaticHashTable(
        tf.lookup.KeyValueTensorInitializer(["scale"], [2.0]),
        default_value=1.0,
    )
    module.asset = tf.saved_model.Asset(
        self.create_tempfile(content="ok").full_path
    )

    @tf.function(input_signature=[tf.TensorSpec([1, 4], tf.float32, name="x")])
    def serve(x):
      scale = module.table.lookup(tf.constant("scale"))
      return {"y": tf.matmul(x, module.w) * scale}

    model_dir = self.create_tempdir().full_path
    tf.saved_model.save(
        module,
        model_dir,
        signatures={"serving_default": serve.get_concrete_function()},
    )
    nested_dir = os.path.join(model_dir, "assets.extra", "sub")
    os.makedirs(nested_dir)
    pathlib.Path(nested_dir, "nested.txt").write_text("extra")
    return model_dir

  # Only add a simple test to check the binding can be called.
  def test_apply_bfloat16_optimization_raise_execption(self):
    bfloat16_func = function_tree.FunctionInfo("root")
    options = converter_options_pb2.ConverterOptions()
    with self.assertRaisesRegex(
        status.StatusNotOk,
        "Cannot apply the bfloat16 optimization to the BatchFunction when there"
        " is no BatchFunction in the model. Either add the BatchFunction or"
        " change the BFloat16Scope.",
    ):
      bfloat16.apply_bfloat16_optimization(
          bfloat16.BATCH, options, bfloat16_func
      )

  # Only add a simple test to check the binding can be called.
  def test_apply_bfloat16_optimization_v2(self):
    xla_function_info = bfloat16.get_function_info_from_graph_def(
        tf.compat.v1.GraphDef()
    )
    options = converter_options_v2_pb2.BFloat16OptimizationOptions()
    options.scope = converter_options_v2_pb2.BFloat16OptimizationOptions.TPU
    options.preserve_signature = True
    # The safety check fails in the test environment due to unsupported CPU
    # instructions.
    options.skip_safety_checks = True
    with self.assertRaisesRegex(
        status.StatusNotOk,
        "The preserve_signature flag is only supported for the ALL scope. All"
        " other scopes preserve the signature by default. Set"
        " preserve_signature to false, or change the scope of the bfloat16"
        " optimization.",
    ):
      bfloat16.apply_bfloat16_optimization_v2(options, xla_function_info, {})

  def test_get_function_info_from_graph_def(self):
    graph_def = tf.compat.v1.GraphDef()
    function_info = bfloat16.get_function_info_from_graph_def(graph_def)
    self.assertIsInstance(function_info, function_tree.FunctionInfo)

  def test_bindings_reject_invalid_function_info(self):
    with self.assertRaisesRegex(TypeError, "incompatible function arguments"):
      bfloat16.apply_bfloat16_optimization_v2(_BF16(), None)
    with self.assertRaisesRegex(TypeError, "incompatible function arguments"):
      bfloat16.update_graph_def_using_function_info(None)
    uninitialized = function_tree.FunctionInfo("root")
    with self.assertRaisesRegex(status.StatusNotOk, "initialized graph"):
      bfloat16.apply_bfloat16_optimization_v2(_BF16(), uninitialized)
    with self.assertRaisesRegex(status.StatusNotOk, "non-null graph"):
      bfloat16.update_graph_def_using_function_info(uninitialized)

  @parameterized.named_parameters(
      (
          "enabled_all_with_xla_and_disable_defaults",
          _OPTIONS_V2(
              bfloat16_optimization=_OPTIONS_V2.ENABLED,
              disable_default_optimizations=True,
              bfloat16_optimization_options=_BF16(scope=_BF16.ALL),
          ),
          True,
          True,
      ),
      (
          "default_all_no_xla",
          _OPTIONS_V2(bfloat16_optimization_options=_BF16(scope=_BF16.ALL)),
          False,
          True,
      ),
      ("default_with_xla", _OPTIONS_V2(), True, False),
      (
          "default_all_with_xla",
          _OPTIONS_V2(bfloat16_optimization_options=_BF16(scope=_BF16.ALL)),
          True,
          False,
      ),
      (
          "disabled",
          _OPTIONS_V2(bfloat16_optimization=_OPTIONS_V2.DISABLED),
          False,
          False,
      ),
      (
          "disable_defaults",
          _OPTIONS_V2(disable_default_optimizations=True),
          False,
          False,
      ),
  )
  def test_validate_bfloat16_options(
      self, options, has_xla_call_module, expect_enabled
  ):
    result = saved_model_optimizer.validate_bfloat16_options(
        options, has_xla_call_module=has_xla_call_module
    )
    if expect_enabled:
      self.assertIsInstance(result, _BF16)
      self.assertEqual(result.scope, _BF16.ALL)
    else:
      self.assertIsNone(result)

  @parameterized.named_parameters(
      (
          "convert_checkpoint_preserve_signature",
          True,
          True,
          _OPTIONS_V2.ENABLED,
          True,
      ),
      (
          "keep_float_checkpoint_convert_signature",
          False,
          False,
          _OPTIONS_V2.ENABLED,
          True,
      ),
      (
          "default_enabled_with_safety_checks",
          True,
          True,
          _OPTIONS_V2.DEFAULT,
          False,
      ),
  )
  def test_apply_bfloat16_optimization_all_scope_e2e(
      self,
      convert_checkpoint,
      preserve_signature,
      bf16_state,
      skip_safety_checks,
  ):
    input_dir = self._save_model()
    output_dir = self.create_tempdir().full_path
    real_opts = _OPTIONS_V2(
        bfloat16_optimization=bf16_state,
        bfloat16_optimization_options=_BF16(
            scope=_BF16.ALL,
            preserve_signature=preserve_signature,
            skip_safety_checks=skip_safety_checks,
            experimental=_BF16.Experimental(
                convert_checkpoint=convert_checkpoint
            ),
        ),
    )
    legacy_opts = types.SimpleNamespace(
        DESCRIPTOR=types.SimpleNamespace(
            full_name="tensorflow.ConverterOptionsV2"
        ),
        ListFields=real_opts.ListFields,
        SerializeToString=real_opts.SerializeToString,
    )
    saved_model_optimizer.apply_bfloat16_optimization(
        input_dir, output_dir, legacy_opts
    )

    self.assertNotEmpty(os.listdir(os.path.join(output_dir, "assets")))
    self.assertEqual(
        pathlib.Path(
            output_dir, "assets.extra", "sub", "nested.txt"
        ).read_text(),
        "extra",
    )
    self.assertEqual(
        _checkpoint_dtypes(output_dir)["w/.ATTRIBUTES/VARIABLE_VALUE"],
        tf.bfloat16 if convert_checkpoint else tf.float32,
    )
    self.assertEqual(
        _matmul_dtypes(_read_graph_def(output_dir)),
        [tf.bfloat16.as_datatype_enum],
    )
    loaded = tf.saved_model.load(output_dir)
    self.assertCountEqual(
        [var.dtype for var in loaded.variables], [tf.string, tf.bfloat16]
    )
    sig_dtype = tf.float32 if preserve_signature else tf.bfloat16
    out = loaded.signatures["serving_default"](
        x=tf.ones([1, 4], dtype=sig_dtype)
    )["y"]
    self.assertEqual(out.dtype, sig_dtype)
    self.assertEqual(out.numpy().tolist(), [[12.0, 12.0]])

  @parameterized.named_parameters(
      (
          "disabled_with_convert_checkpoint",
          _OPTIONS_V2(
              bfloat16_optimization=_OPTIONS_V2.DISABLED,
              bfloat16_optimization_options=_BF16(
                  experimental=_BF16.Experimental(convert_checkpoint=True)
              ),
          ),
      ),
      (
          "disable_default_optimizations",
          _OPTIONS_V2(disable_default_optimizations=True),
      ),
  )
  def test_apply_bfloat16_optimization_disabled_copies_unconverted(
      self, options
  ):
    input_dir = self._save_model()
    output_dir = self.create_tempdir().full_path
    stale = self.create_tempfile(os.path.join(output_dir, "stale")).full_path
    saved_model_optimizer.apply_bfloat16_optimization(
        pathlib.Path(input_dir), pathlib.Path(output_dir), options
    )
    self.assertFalse(tf.io.gfile.exists(stale))
    self.assertNotEmpty(os.listdir(os.path.join(output_dir, "assets")))
    self.assertEqual(
        pathlib.Path(
            output_dir, "assets.extra", "sub", "nested.txt"
        ).read_text(),
        "extra",
    )
    self.assertEqual(
        _matmul_dtypes(_read_graph_def(output_dir)),
        [tf.float32.as_datatype_enum],
    )
    self.assertEqual(
        _checkpoint_dtypes(output_dir)["w/.ATTRIBUTES/VARIABLE_VALUE"],
        tf.float32,
    )

  @parameterized.named_parameters(
      ("default_scope", _OPTIONS_V2()),
      (
          "all_scope",
          _OPTIONS_V2(bfloat16_optimization_options=_BF16(scope=_BF16.ALL)),
      ),
  )
  def test_apply_bfloat16_optimization_skips_xla_call_module_when_default(
      self, options
  ):
    input_dir = self._save_model()
    pb_path = pathlib.Path(input_dir, "saved_model.pb")
    saved_model = saved_model_pb2.SavedModel.FromString(pb_path.read_bytes())
    xla_node = (
        saved_model.meta_graphs[0].graph_def.library.function[0].node_def.add()
    )
    xla_node.name = "xla_call_module"
    xla_node.op = "XlaCallModule"
    pb_path.write_bytes(saved_model.SerializeToString())

    output_dir = self.create_tempdir().full_path
    saved_model_optimizer.apply_bfloat16_optimization(
        input_dir, output_dir, options
    )
    self.assertEqual(
        _matmul_dtypes(_read_graph_def(output_dir)),
        [tf.float32.as_datatype_enum],
    )

  def test_apply_bfloat16_optimization_checkpoint_enabled_without_variables(
      self,
  ):
    module = tf.Module()

    @tf.function(input_signature=[tf.TensorSpec([1, 2], tf.float32, name="x")])
    def serve(x):
      return {"y": x + 1.0}

    input_dir = self.create_tempdir().full_path
    tf.saved_model.save(
        module,
        input_dir,
        signatures={"serving_default": serve.get_concrete_function()},
    )
    output_dir = self.create_tempdir().full_path
    saved_model_optimizer.apply_bfloat16_optimization(
        input_dir,
        output_dir,
        _OPTIONS_V2(
            bfloat16_optimization=_OPTIONS_V2.ENABLED,
            bfloat16_optimization_options=_BF16(
                scope=_BF16.ALL,
                preserve_signature=True,
                experimental=_BF16.Experimental(convert_checkpoint=True),
            ),
        ),
    )
    loaded = tf.saved_model.load(output_dir)
    out = loaded.signatures["serving_default"](x=tf.ones([1, 2]))["y"]
    self.assertEqual(out.numpy().tolist(), [[2.0, 2.0]])

  @parameterized.named_parameters(
      ("non_all_scope", _OPTIONS_V2(), ValueError, "ALL scope"),
      (
          "enabled_overrides_disable_defaults",
          _OPTIONS_V2(
              bfloat16_optimization=_OPTIONS_V2.ENABLED,
              disable_default_optimizations=True,
          ),
          ValueError,
          "ALL scope",
      ),
      ("non_proto", "invalid", TypeError, "ConverterOptionsV2"),
      (
          "unsupported_batch_options",
          _OPTIONS_V2(batch_options=[{}]),
          ValueError,
          "batch_options",
      ),
      (
          "unsupported_internal_options",
          _OPTIONS_V2(
              internal_options=converter_options_v2_pb2.InternalOptions(
                  input_model_dir="/a"
              )
          ),
          ValueError,
          "internal_options",
      ),
      (
          "unsupported_xla_functions",
          _OPTIONS_V2(xla_functions=[{}]),
          ValueError,
          "xla_functions",
      ),
  )
  def test_apply_bfloat16_optimization_rejects_invalid_options(
      self, options, expected_exc, expected_regex
  ):
    input_dir = self.create_tempdir().full_path
    saved_model = saved_model_pb2.SavedModel()
    saved_model.meta_graphs.add()
    pathlib.Path(input_dir, "saved_model.pb").write_bytes(
        saved_model.SerializeToString()
    )
    output_dir = self.create_tempdir().full_path
    keep = self.create_tempfile(os.path.join(output_dir, "keep")).full_path
    with self.assertRaisesRegex(expected_exc, expected_regex):
      saved_model_optimizer.apply_bfloat16_optimization(
          input_dir, output_dir, options
      )
    self.assertTrue(tf.io.gfile.exists(keep))

  @parameterized.named_parameters(
      ("trailing_slash", lambda p, d, _: f"{d}/"),
      ("double_leading_slash", lambda p, d, _: f"/{d}"),
      ("dot_segment", lambda p, d, _: os.path.join(d, ".")),
      ("symlink", lambda p, d, link: link),
      ("file_uri", lambda p, d, _: f"file://{d}"),
      ("ancestor_out", lambda p, d, _: p),
      ("child_out", lambda p, d, _: os.path.join(d, "sub")),
  )
  def test_apply_bfloat16_optimization_rejects_overlapping_paths(
      self, make_out
  ):
    parent = self.create_tempdir().full_path
    input_dir = os.path.join(parent, "model")
    os.makedirs(input_dir)
    link_dir = os.path.join(parent, "link")
    os.symlink(input_dir, link_dir)
    keep = self.create_tempfile(os.path.join(input_dir, "keep")).full_path
    output_dir = make_out(parent, input_dir, link_dir)
    with self.assertRaisesRegex(FileExistsError, "cannot be the same"):
      saved_model_optimizer.apply_bfloat16_optimization(
          input_dir,
          output_dir,
          _OPTIONS_V2(bfloat16_optimization=_OPTIONS_V2.DISABLED),
      )
    self.assertTrue(tf.io.gfile.exists(keep))

  @parameterized.named_parameters(("empty", 0), ("multiple", 2))
  def test_apply_bfloat16_optimization_rejects_non_single_meta_graph(
      self, count
  ):
    input_dir = self.create_tempdir().full_path
    saved_model = saved_model_pb2.SavedModel()
    for _ in range(count):
      saved_model.meta_graphs.add()
    pathlib.Path(input_dir, "saved_model.pb").write_bytes(
        saved_model.SerializeToString()
    )
    output_dir = self.create_tempdir().full_path
    keep = self.create_tempfile(os.path.join(output_dir, "keep")).full_path
    with self.assertRaisesRegex(ValueError, "Expected exactly 1 MetaGraphDef"):
      saved_model_optimizer.apply_bfloat16_optimization(
          input_dir,
          output_dir,
          _OPTIONS_V2(bfloat16_optimization=_OPTIONS_V2.DISABLED),
      )
    self.assertTrue(tf.io.gfile.exists(keep))

  def test_apply_bfloat16_optimization_preserves_output_on_error(self):
    module = tf.Module()

    @tf.function(input_signature=[tf.TensorSpec([1, 2], tf.float32, name="x")])
    def serve(x):
      b = tf.cast(x, tf.bfloat16)
      return {"y": tf.cast(b + b, tf.float32)}

    input_dir = self.create_tempdir().full_path
    tf.saved_model.save(
        module,
        input_dir,
        signatures={"serving_default": serve.get_concrete_function()},
    )
    output_dir = self.create_tempdir().full_path
    keep = self.create_tempfile(os.path.join(output_dir, "keep")).full_path
    with self.assertRaises(status.StatusNotOk):
      saved_model_optimizer.apply_bfloat16_optimization(
          input_dir,
          output_dir,
          _OPTIONS_V2(
              bfloat16_optimization=_OPTIONS_V2.ENABLED,
              bfloat16_optimization_options=_BF16(
                  scope=_BF16.ALL, skip_safety_checks=False
              ),
          ),
      )
    self.assertTrue(tf.io.gfile.exists(keep))

  def test_apply_bfloat16_optimization_skips_rmtree_for_empty_output_dir(self):
    input_dir = self._save_model()
    output_dir = self.create_tempdir().full_path
    with mock.patch.object(tf.io.gfile, "rmtree") as mock_rmtree:
      saved_model_optimizer.apply_bfloat16_optimization(
          input_dir,
          output_dir,
          _OPTIONS_V2(bfloat16_optimization=_OPTIONS_V2.DISABLED),
      )
    mock_rmtree.assert_not_called()
    self.assertEqual(
        pathlib.Path(
            output_dir, "assets.extra", "sub", "nested.txt"
        ).read_text(),
        "extra",
    )

  def test_copy_dir_tf_copies_nested_directory(self):
    src_dir = self.create_tempdir().full_path
    os.makedirs(os.path.join(src_dir, "sub"))
    pathlib.Path(src_dir, "sub", "nested.txt").write_text("extra")
    dst_dir = os.path.join(self.create_tempdir().full_path, "dst")
    saved_model_optimizer._copy_dir_tf(src_dir, dst_dir)
    self.assertEqual(
        pathlib.Path(dst_dir, "sub", "nested.txt").read_text(), "extra"
    )


if __name__ == "__main__":
  absltest.main()
