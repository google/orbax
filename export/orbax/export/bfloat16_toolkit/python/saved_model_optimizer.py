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

"""Bfloat16-only SavedModel optimization wrapper for `bfloat16_toolkit`.

Unlike Inference Converter V2 (which performs general multi-pass model
conversion including TPU/GPU/XLA device placement, clustering, sharding, and
batching), this module only wraps `bfloat16_toolkit`'s `GraphDef` pass to apply
CPU `ALL`-scope bfloat16 graph and optional checkpoint optimization to a
single-`MetaGraphDef` TF2 SavedModel directory.

`ConverterOptionsV2` is accepted strictly for wire/config compatibility with
existing callers (e.g., `tf2xsm`); all non-bfloat16 converter fields and
non-`ALL` scopes are rejected.
"""

import os
import posixpath
from typing import Any

from orbax.export.bfloat16_toolkit import converter_options_v2_pb2
from orbax.export.bfloat16_toolkit.python import bfloat16
import tensorflow as tf

# pylint: disable=g-direct-tensorflow-import
from tensorflow.core.framework import variable_pb2
from tensorflow.core.protobuf import meta_graph_pb2
from tensorflow.core.protobuf import saved_model_pb2

# pylint: enable=g-direct-tensorflow-import

_INIT_OP_KEY = '__saved_model_init_op'
_MAIN_OP_KEY = 'saved_model_main_op'
_SUPPORTED_OPTION_FIELDS = frozenset({
    'bfloat16_optimization',
    'bfloat16_optimization_options',
    'disable_default_optimizations',
})


def _normalize_path(path: str) -> str:
  """Canonicalizes local, `file://`, and URI paths for overlap comparison."""
  if '://' in path:
    scheme, rest = path.split('://', 1)
    if scheme == 'file':
      _, sep, local_path = rest.partition('/')
      path = f'{sep}{local_path}'
    else:
      return f'{scheme}://{posixpath.normpath(rest)}'
  real = os.path.realpath(path)
  return '/' + real.lstrip('/') if real.startswith('//') else real


def _paths_overlap(path_a: str, path_b: str) -> bool:
  """Returns whether two paths are equal or one is an ancestor of the other."""
  a, b = _normalize_path(path_a), _normalize_path(path_b)
  sep = '/' if '://' in a or '://' in b else os.sep
  return (
      a == b
      or a.startswith(f'{b.rstrip(sep)}{sep}')
      or b.startswith(f'{a.rstrip(sep)}{sep}')
  )


def _has_xla_call_module(meta_graph: meta_graph_pb2.MetaGraphDef) -> bool:
  """Returns whether `meta_graph` contains any `XlaCallModule` op."""
  if any(node.op == 'XlaCallModule' for node in meta_graph.graph_def.node):
    return True
  for fn in meta_graph.graph_def.library.function:
    if any(node.op == 'XlaCallModule' for node in fn.node_def):
      return True
  return False


def _copy_dir_tf(src_dir: str, dst_dir: str) -> None:
  """Recursively copies `src_dir` to `dst_dir` via `tf.io.gfile`."""
  seps = f'/{os.sep}'
  src_prefix = src_dir.rstrip(seps)
  for dir_name, _, filenames in tf.io.gfile.walk(src_dir):
    rel_dir = dir_name.rstrip(seps).removeprefix(src_prefix).lstrip(seps)
    dst_subdir = tf.io.gfile.join(dst_dir, rel_dir) if rel_dir else dst_dir
    tf.io.gfile.makedirs(dst_subdir)
    for name in filenames:
      tf.io.gfile.copy(
          tf.io.gfile.join(dir_name, name),
          tf.io.gfile.join(dst_subdir, name),
          overwrite=True,
      )


_copy_dir = _copy_dir_tf


def _prepare_output_dir(out_dir: str) -> None:
  """Ensures `out_dir` exists and is empty without unlinking an empty dir."""
  if tf.io.gfile.isdir(out_dir):
    if tf.io.gfile.listdir(out_dir):
      tf.io.gfile.rmtree(out_dir)
      tf.io.gfile.makedirs(out_dir)
  else:
    tf.io.gfile.makedirs(out_dir)


def _prune_unused_functions(meta_graph: meta_graph_pb2.MetaGraphDef) -> None:
  """Removes unreachable functions from `meta_graph`."""
  lib = meta_graph.graph_def.library
  functions_by_name = {fn.signature.name: fn for fn in lib.function}
  reachable = set()
  pending = [meta_graph.graph_def.node]
  while pending:
    for node in pending.pop():
      names = [node.op]
      for attr in node.attr.values():
        if attr.HasField('func'):
          names.append(attr.func.name)
        elif attr.HasField('list'):
          names.extend(fn.name for fn in attr.list.func)
      for name in names:
        if name in functions_by_name and name not in reachable:
          reachable.add(name)
          pending.append(functions_by_name[name].node_def)
  kept_fns = [fn for fn in lib.function if fn.signature.name in reachable]
  del lib.function[:]
  lib.function.extend(kept_fns)


def validate_bfloat16_options(
    options: Any,
    *,
    has_xla_call_module: bool = False,
) -> converter_options_v2_pb2.BFloat16OptimizationOptions | None:
  """Validates bfloat16-only options and returns enabled config, or `None`.

  Rejects non-bfloat16 Inference Converter fields (such as batching or TPU/XLA
  placement) and non-`ALL` bfloat16 scopes when enabled.

  Args:
    options: An `orbax.ConverterOptionsV2` or wire-compatible
      `tensorflow.ConverterOptionsV2` proto (accepted for config compatibility).
    has_xla_call_module: Whether the SavedModel contains an `XlaCallModule` op
      (in which case `bfloat16_optimization=DEFAULT` resolves to disabled).

  Returns:
    The deserialized `orbax.BFloat16OptimizationOptions` if bfloat16
    optimization is enabled, or `None` if disabled.

  Raises:
    TypeError: If `options` is not a `ConverterOptionsV2` proto.
    ValueError: If `options` sets unsupported non-bfloat16 fields or a non-ALL
      scope when enabled.
  """
  full_name = getattr(getattr(options, 'DESCRIPTOR', None), 'full_name', None)
  if full_name not in (
      'orbax.ConverterOptionsV2',
      'tensorflow.ConverterOptionsV2',
  ):
    raise TypeError(
        f'Expected ConverterOptionsV2 proto, got {type(options).__name__}.'
    )
  for field, _ in options.ListFields():
    if field.name not in _SUPPORTED_OPTION_FIELDS:
      raise ValueError(
          f'bfloat16_toolkit does not support option {field.name!r}.'
      )
  opts = converter_options_v2_pb2.ConverterOptionsV2.FromString(
      options.SerializeToString()
  )
  bf16_enabled = opts.bfloat16_optimization == opts.ENABLED or (
      opts.bfloat16_optimization == opts.DEFAULT
      and not opts.disable_default_optimizations
      and not has_xla_call_module
  )
  if not bf16_enabled:
    return None
  bf16_opts = opts.bfloat16_optimization_options
  if bf16_opts.scope != bf16_opts.ALL:
    raise ValueError('bfloat16_toolkit only supports ALL scope.')
  return bf16_opts


def _optimize_meta_graph(
    meta_graph: meta_graph_pb2.MetaGraphDef,
    bf16_opts: converter_options_v2_pb2.BFloat16OptimizationOptions,
    internal_opts: converter_options_v2_pb2.InternalOptions,
) -> None:
  """Applies ALL-scope bfloat16 optimization and TF1-fallback cleanup."""
  root_info = bfloat16.get_function_info_from_graph_def(meta_graph.graph_def)
  signatures = bfloat16.apply_bfloat16_optimization_v2(
      bf16_opts,
      root_info,
      dict(meta_graph.signature_def),
      internal_opts,
  )
  meta_graph.signature_def.clear()
  for key, sig in signatures.items():
    meta_graph.signature_def[key].CopyFrom(sig)
  meta_graph.graph_def.CopyFrom(
      bfloat16.update_graph_def_using_function_info(root_info)
  )
  _prune_unused_functions(meta_graph)

  # Clearing object_graph_def forces TF1-fallback loading after `_optim`
  # renames; populate the TF1 variable collection and main_op so variables and
  # lookup tables still initialize on load.
  restore_op = meta_graph.saver_def.restore_op_name.split(':', 1)[0]
  nodes = meta_graph.graph_def.node
  if restore_op and any(node.name == restore_op for node in nodes):
    var_defs = [
        variable_pb2.VariableDef(
            variable_name=f'{node.name}:0',
            initializer_name=restore_op,
            trainable=True,
            is_resource=True,
        ).SerializeToString()
        for node in nodes
        if node.op == 'VarHandleOp'
    ]
    if var_defs:
      variables = meta_graph.collection_def['variables'].bytes_list.value
      del variables[:]
      variables.extend(var_defs)
  meta_graph.ClearField('object_graph_def')
  if _INIT_OP_KEY in meta_graph.signature_def:
    init_outputs = meta_graph.signature_def.pop(_INIT_OP_KEY).outputs
    if _INIT_OP_KEY in init_outputs:
      init_op = init_outputs[_INIT_OP_KEY].name
      if (
          init_op
          and not meta_graph.collection_def[_MAIN_OP_KEY].node_list.value
      ):
        meta_graph.collection_def[_MAIN_OP_KEY].node_list.value.append(init_op)


def apply_bfloat16_optimization(
    input_model_dir: str | os.PathLike[str],
    output_model_dir: str | os.PathLike[str],
    options: Any,
) -> None:
  """Applies CPU `ALL`-scope bfloat16 optimization to a TF2 SavedModel.

  This is a bfloat16-only SavedModel pass (graph and optional checkpoint
  rewriting), not a general Inference Converter V2 pipeline: it performs no
  device placement, XLA clustering, sharding, or batching, and overwrites
  `output_model_dir`.

  Args:
    input_model_dir: Path to the input SavedModel directory.
    output_model_dir: Destination directory, cleared before writing output (or
      before optimization when `convert_checkpoint` is enabled).
    options: An `orbax.ConverterOptionsV2` or wire-compatible
      `tensorflow.ConverterOptionsV2` proto (accepted for config compatibility;
      only bfloat16 fields are supported).

  Raises:
    FileExistsError: If `input_model_dir` and `output_model_dir` resolve to the
      same or overlapping paths.
    TypeError: If `options` is not a `ConverterOptionsV2` proto.
    ValueError: If `options` sets unsupported non-bfloat16 fields or a non-ALL
      scope, or if the SavedModel does not contain exactly one `MetaGraphDef`.
  """
  in_dir, out_dir = os.fspath(input_model_dir), os.fspath(output_model_dir)
  if _paths_overlap(in_dir, out_dir):
    raise FileExistsError(
        'The input and output paths cannot be the same or overlap.'
    )

  # Validate proto type and supported fields before touching disk.
  validate_bfloat16_options(options, has_xla_call_module=True)

  with tf.io.gfile.GFile(
      tf.io.gfile.join(in_dir, tf.saved_model.SAVED_MODEL_FILENAME_PB), 'rb'
  ) as f:
    saved_model = saved_model_pb2.SavedModel.FromString(f.read())
  if len(saved_model.meta_graphs) != 1:
    raise ValueError(
        f'Expected exactly 1 MetaGraphDef, got {len(saved_model.meta_graphs)}.'
    )

  bf16_opts = validate_bfloat16_options(
      options,
      has_xla_call_module=_has_xla_call_module(saved_model.meta_graphs[0]),
  )

  convert_ckpt = (
      bf16_opts is not None and bf16_opts.experimental.convert_checkpoint
  )
  if convert_ckpt:
    _prepare_output_dir(out_dir)
  if bf16_opts is not None:
    internal_opts = converter_options_v2_pb2.InternalOptions()
    if convert_ckpt:
      internal_opts.input_model_dir = in_dir
      internal_opts.output_model_dir = out_dir
    _optimize_meta_graph(saved_model.meta_graphs[0], bf16_opts, internal_opts)
  if not convert_ckpt:
    _prepare_output_dir(out_dir)

  for folder in ('assets', 'assets.extra', 'variables'):
    if folder == 'variables' and tf.io.gfile.exists(
        tf.io.gfile.join(out_dir, 'variables', 'variables.index')
    ):
      continue
    src = tf.io.gfile.join(in_dir, folder)
    if tf.io.gfile.exists(src):
      _copy_dir(src, tf.io.gfile.join(out_dir, folder))

  with tf.io.gfile.GFile(
      tf.io.gfile.join(out_dir, tf.saved_model.SAVED_MODEL_FILENAME_PB), 'wb'
  ) as f:
    f.write(saved_model.SerializeToString(deterministic=True))
