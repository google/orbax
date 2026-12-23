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

""":py:class:`.ScalarLeafHandler` that implements the :py:class:`~.v1.serialization.LeafHandler` Protocol.

The primary purpose of this handler is to provide serialization and
deserialization for scalar values.
"""

from collections.abc import Awaitable, Callable, Sequence
import typing
from typing import Any

from absl import logging
from jax import numpy as jnp
import numpy as np
from orbax.checkpoint.experimental.v1._src.context import context as context_lib
from orbax.checkpoint.experimental.v1._src.serialization import numpy_leaf_handler
from orbax.checkpoint.experimental.v1._src.serialization import types


Scalar = types.Scalar
AbstractScalar = types.AbstractScalar
ScalarSerializationParam = types.SerializationParam[Scalar]
ScalarDeserializationParam = types.DeserializationParam[AbstractScalar]
AbstractArray = types.AbstractArray
NumpySerializationParam = numpy_leaf_handler.NumpySerializationParam
NumpyDeserializationParam = numpy_leaf_handler.NumpyDeserializationParam


def _np_dtype_to_python_type(dtype: types.DType):
  """Converts dtype by checking its fundamental type."""
  if np.issubdtype(dtype, np.integer):
    return int
  elif np.issubdtype(dtype, np.floating):
    return float
  elif np.issubdtype(dtype, np.bool_):
    return bool
  else:
    raise TypeError(f"Unsupported dtype: {dtype}.")


class ScalarLeafHandler(types.LeafHandler[Scalar, AbstractScalar]):
  """:py:class:`.ScalarLeafHandler` that implements the :py:class:`~.v1.serialization.LeafHandler` Protocol."""

  def __init__(
      self,
      *,
      context: context_lib.Context | None = None,
  ):
    self._numpy_leaf_handler = numpy_leaf_handler.NumpyLeafHandler(
        context=context,
    )
    logging.vlog(1, "ScalarLeafHandler created.")

  async def serialize(
      self,
      params: Sequence[ScalarSerializationParam],
      serialization_context: types.SerializationContext,
  ) -> Awaitable[None]:
    """Serializes scalar values as a checkpointable to a storage location.

    Args:
      params: a sequence of ScalarSerializationParam per leaf.
      serialization_context: SerializationContext for the scalar leaf handler.

    Returns:
      Awaitable (returning None) which can be awaited to indicate save
      completion.
    """
    # TODO(cpgaffney): Type conversion introduces potentially unexpected
    # behavior for users, e.g. StorageOptions callback may condition on value
    # type, which we change under the hood.
    numpy_params = [
        NumpySerializationParam(keypath=p.keypath, value=np.asarray(p.value))
        for p in params
    ]
    return await self._numpy_leaf_handler.serialize(
        numpy_params, serialization_context
    )

  async def deserialize(
      self,
      params: Sequence[ScalarDeserializationParam],
      deserialization_context: types.DeserializationContext,
  ) -> Awaitable[Sequence[Scalar]]:
    """Returns sequence of Scalar values from a stored checkpointable location.

    Args:
      params: sequence of ScalarDeserializationParam per leaf.
      deserialization_context: ScalarDeserializationContext for the leaf
        handler.

    Returns:
      The deserialized sequence of scalar values as leaves.
    """
    load_awaitable = await self._numpy_leaf_handler.deserialize(
        [NumpyDeserializationParam(keypath=p.keypath) for p in params],
        deserialization_context,
    )

    async def unpack_as_scalars() -> Sequence[Scalar]:
      results = await load_awaitable
      for r in results:
        if r.ndim != 0:
          raise ValueError("Restored result is not a scalar.")
      scalars: list[Scalar] = [r.item() for r in results]
      for i, param in enumerate(params):
        # Cast to the intended `restore_type` if it is provided.
        if param.value is not None:
          abstract_t = (
              param.value
              if isinstance(param.value, type)
              else type(param.value)
          )
          abstract_t = typing.cast(Callable[[Any], Scalar], abstract_t)
          scalars[i] = abstract_t(scalars[i])
      return scalars

    return unpack_as_scalars()

  async def metadata(
      self,
      params: Sequence[types.DeserializationParam[None]],
      deserialization_context: types.DeserializationContext,
  ) -> Sequence[AbstractScalar]:
    """Returns a squence of AbstractScalar from a stored checkpointable location.

    Args:
      params: sequence of ScalarDeserializationParam per scalar value leaf.
      deserialization_context: DeserializationContext for the scalar leaf
        handler.

    Returns:
      Sequence of ScalarMetadata for each provided DeserializationParam.
    """
    metadatas = await self._numpy_leaf_handler.metadata(
        params, deserialization_context
    )

    def _to_abstract_scalar(meta: AbstractArray) -> AbstractScalar:
      if meta.dtype is None:
        # this shouldn't happen even though the dtype is Optional,
        # but each scalar should have a dtype.
        raise ValueError(
            "Internal error encountered when getting scalar metadata: dtype is"
            " None"
        )

      if isinstance(meta.dtype, (np.dtype | jnp.dtype)):
        t = _np_dtype_to_python_type(meta.dtype)
      else:
        t = meta.dtype

      return t(0)

    return [_to_abstract_scalar(meta) for meta in metadatas]
