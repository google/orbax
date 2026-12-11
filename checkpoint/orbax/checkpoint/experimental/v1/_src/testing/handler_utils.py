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

"""Toy :py:class:`~.v1.handlers.CheckpointableHandler` implementations for testing."""

from __future__ import annotations

from collections.abc import Awaitable, Sequence
import dataclasses
import json
from typing import Any, Generic, Protocol, TypeVar

import aiofiles
from etils import epath
import jax
from orbax.checkpoint import checkpoint_args as v0_args
from orbax.checkpoint import handlers as v0_handlers
from orbax.checkpoint.v0._src import asyncio_utils
from orbax.checkpoint.experimental.v1._src.context import context as context_lib
from orbax.checkpoint.experimental.v1._src.handlers import types as handler_types
from orbax.checkpoint.experimental.v1._src.path import types as path_types
from orbax.checkpoint.experimental.v1._src.serialization import array_leaf_handler
from orbax.checkpoint.experimental.v1._src.serialization import types
from orbax.checkpoint.experimental.v1._src.synchronization import multihost
from orbax.checkpoint.experimental.v1._src.testing import path_utils as path_test_utils


# pylint: disable=missing-class-docstring


T = TypeVar('T')
AbstractT = TypeVar('AbstractT')

CheckpointableHandler = handler_types.CheckpointableHandler
Path = path_types.Path


async def _run_awaitable(awaitable: Awaitable[Any]) -> Any:
  return await awaitable


class TestHandler(Protocol[T, AbstractT]):
  """This class facilitates testing of :py:class:`~.v1.handlers.CheckpointableHandler` independently.

  Use :py:func:`.create_test_handler`.
  """

  def save(self, directory: Path, checkpointable: T) -> None:
    ...

  def save_async(self, directory: Path, checkpointable: T) -> Awaitable[None]:
    ...

  def load(
      self, path: Path, abstract_checkpointable: AbstractT | None = None
  ) -> T:
    ...

  def load_async(
      self, path: Path, abstract_checkpointable: AbstractT | None = None
  ) -> Awaitable[T]:
    ...

  def metadata(self, path: Path) -> AbstractT:
    ...

  def is_handleable(self, checkpointable: Any) -> bool:
    ...

  def is_abstract_handleable(self, abstract_checkpointable: Any) -> bool | None:
    ...


class _TestHandler(Generic[T, AbstractT]):

  def __init__(
      self, handler_class: type[CheckpointableHandler[T, AbstractT]], **kwargs
  ):
    self._handler: CheckpointableHandler[T, AbstractT] = handler_class(**kwargs)

  def save(self, directory: Path, checkpointable: T) -> None:
    path = path_test_utils.PathAwaitingCreationWrapper(directory)
    awaitable = asyncio_utils.run_sync(self._handler.save(path, checkpointable))
    return asyncio_utils.run_sync(_run_awaitable(awaitable))

  def save_async(self, directory: Path, checkpointable: T) -> Awaitable[None]:
    path = path_test_utils.PathAwaitingCreationWrapper(directory)
    return asyncio_utils.run_sync(self._handler.save(path, checkpointable))

  def load(
      self, path: Path, abstract_checkpointable: AbstractT | None = None
  ) -> T:
    awaitable = self.load_async(path, abstract_checkpointable)
    return asyncio_utils.run_sync(_run_awaitable(awaitable))

  def load_async(
      self, path: Path, abstract_checkpointable: AbstractT | None = None
  ) -> Awaitable[T]:
    return asyncio_utils.run_sync(
        self._handler.load(path, abstract_checkpointable)
    )

  def metadata(self, path: Path) -> AbstractT:
    return asyncio_utils.run_sync(self._handler.metadata(path))

  def is_handleable(self, checkpointable: Any) -> bool:
    return self._handler.is_handleable(checkpointable)

  def is_abstract_handleable(self, abstract_checkpointable: Any) -> bool | None:
    return self._handler.is_abstract_handleable(abstract_checkpointable)


def create_test_handler(
    handler_class: type[CheckpointableHandler[T, AbstractT]],
    **kwargs,
) -> _TestHandler[T, AbstractT]:
  return _TestHandler[T, AbstractT](handler_class, **kwargs)


class DataclassHandler:

  async def background_save(
      self,
      directory: path_types.PathAwaitingCreation,
      checkpointable: Any,
      *,
      primary_host: int | None,
  ):
    if multihost.is_primary_host(primary_host):
      directory = await directory.await_creation()  # pyrefly: ignore[bad-assignment]
      async with aiofiles.open(directory / 'foo.txt', 'w') as f:
        contents = json.dumps(dataclasses.asdict(checkpointable))
        await f.write(contents)

  async def background_load(
      self,
      directory: path_types.Path,
      checkpointable_type: type[Any],
  ) -> Any:
    async with aiofiles.open(directory / 'foo.txt', 'r') as f:
      contents = json.loads(await f.read())
      return checkpointable_type(*contents.values())


class DataclassCheckpointHandler(v0_handlers.CheckpointHandler):
  """Implements v0 CheckpointHandler for dataclasses."""

  def save(self, directory: epath.Path, args: DataclassSaveArgs):
    if multihost.is_primary_host(0):
      contents = json.dumps(dataclasses.asdict(args.data))
      (directory / 'foo.txt').write_text(contents)

  def restore(self, directory: epath.Path, *args, **kwargs) -> Any:
    raise NotImplementedError()


@v0_args.register_with_handler(DataclassCheckpointHandler, for_save=True)
@dataclasses.dataclass(kw_only=False)
class DataclassSaveArgs(v0_args.CheckpointArgs):
  """Implements v0 CheckpointArgs for dataclasses."""

  data: Any


@v0_args.register_with_handler(DataclassCheckpointHandler, for_restore=True)
@dataclasses.dataclass(kw_only=False)
class DataclassRestoreArgs(v0_args.CheckpointArgs):
  """Implements v0 CheckpointArgs for dataclasses."""

  pass


@dataclasses.dataclass
class Point:
  """Implements :py:class:`~.v1.handlers.StatefulCheckpointable`."""

  x: int
  y: int

  def __eq__(self, other: Point) -> bool:  # pyrefly: ignore[bad-override]
    return isinstance(other, Point) and self.x == other.x and self.y == other.y

  async def save(
      self, directory: path_types.PathAwaitingCreation
  ) -> Awaitable[None]:
    return DataclassHandler().background_save(
        directory,
        self,
        primary_host=context_lib.get_context().multiprocessing_options.primary_host,
    )

  async def _background_load(self, directory: path_types.Path):
    async with aiofiles.open(directory / 'foo.txt', 'r') as f:
      contents = json.loads(await f.read())
      self.x = contents['x']
      self.y = contents['y']

  async def load(self, directory: path_types.Path) -> Awaitable[None]:
    return self._background_load(directory)


@dataclasses.dataclass
class Foo:
  x: int
  y: str

  def __eq__(self, other: Foo) -> bool:  # pyrefly: ignore[bad-override]
    return isinstance(other, Foo) and self.x == other.x and self.y == other.y


class AbstractFoo:
  pass


class FooHandler(handler_types.CheckpointableHandler[Foo, AbstractFoo]):

  async def save(
      self,
      directory: path_types.PathAwaitingCreation,
      checkpointable: Foo,
  ) -> Awaitable[None]:
    return DataclassHandler().background_save(
        directory,
        Foo(
            **dataclasses.asdict(checkpointable),
        ),
        primary_host=context_lib.get_context().multiprocessing_options.primary_host,
    )

  async def load(
      self,
      directory: path_types.Path,
      abstract_checkpointable: AbstractFoo | None = None,
  ) -> Awaitable[Foo]:
    return DataclassHandler().background_load(directory, Foo)

  async def metadata(self, directory: path_types.Path) -> AbstractFoo:
    return AbstractFoo()

  def is_handleable(self, checkpointable: Foo) -> bool:
    return isinstance(checkpointable, Foo)

  def is_abstract_handleable(
      self, abstract_checkpointable: AbstractFoo
  ) -> bool:
    return isinstance(abstract_checkpointable, AbstractFoo)


@dataclasses.dataclass
class Bar:
  a: int
  b: str

  def __eq__(self, other: Bar) -> bool:  # pyrefly: ignore[bad-override]
    return isinstance(other, Bar) and self.a == other.a and self.b == other.b


class AbstractBar:
  pass


class BarHandler(handler_types.CheckpointableHandler[Bar, AbstractBar]):

  async def save(
      self,
      directory: path_types.PathAwaitingCreation,
      checkpointable: Bar,
  ) -> Awaitable[None]:
    return DataclassHandler().background_save(
        directory,
        Bar(
            **dataclasses.asdict(checkpointable),
        ),
        primary_host=context_lib.get_context().multiprocessing_options.primary_host,
    )

  async def load(
      self,
      directory: path_types.Path,
      abstract_checkpointable: AbstractBar | None = None,
  ) -> Awaitable[Bar]:
    return DataclassHandler().background_load(directory, Bar)

  async def metadata(self, directory: path_types.Path) -> AbstractBar:
    return AbstractBar()

  def is_handleable(self, checkpointable: Bar) -> bool:
    return isinstance(checkpointable, Bar)

  def is_abstract_handleable(
      self, abstract_checkpointable: AbstractBar
  ) -> bool:
    return isinstance(abstract_checkpointable, AbstractBar)


@dataclasses.dataclass
class Baz:
  int_val: int
  str_val: str

  def __eq__(self, other: Baz) -> bool:  # pyrefly: ignore[bad-override]
    return (
        isinstance(other, Baz)
        and self.int_val == other.int_val
        and self.str_val == other.str_val
    )


class AbstractBaz:
  pass


class BazHandler(handler_types.CheckpointableHandler[Baz, AbstractBaz]):

  async def save(
      self,
      directory: path_types.PathAwaitingCreation,
      checkpointable: Baz,
  ) -> Awaitable[None]:
    return DataclassHandler().background_save(
        directory,
        Baz(
            **dataclasses.asdict(checkpointable),
        ),
        primary_host=context_lib.get_context().multiprocessing_options.primary_host,
    )

  async def load(
      self,
      directory: path_types.Path,
      abstract_checkpointable: AbstractBaz | None = None,
  ) -> Awaitable[Baz]:
    return DataclassHandler().background_load(directory, Baz)

  async def metadata(self, directory: path_types.Path) -> AbstractBaz:
    return AbstractBaz()

  def is_handleable(self, checkpointable: Baz) -> bool:
    return isinstance(checkpointable, Baz)

  def is_abstract_handleable(
      self, abstract_checkpointable: AbstractBaz
  ) -> bool:
    return isinstance(abstract_checkpointable, AbstractBaz)


BasicDict = dict[int | str | float, int | str | float]


class DictHandler(handler_types.CheckpointableHandler[BasicDict, None]):

  async def _background_save(self):
    pass

  async def _background_load(self, result: BasicDict) -> BasicDict:
    return result

  async def save(
      self,
      directory: path_types.PathAwaitingCreation,
      checkpointable: BasicDict,
  ) -> Awaitable[None]:
    if multihost.is_primary_host(
        context_lib.get_context().multiprocessing_options.primary_host
    ):
      directory = await directory.await_creation()  # pyrefly: ignore[bad-assignment]
      async with aiofiles.open(directory / 'data.txt', 'w') as f:
        await f.write(str(dict(checkpointable)))
    return self._background_save()

  async def load(
      self,
      directory: path_types.Path,
      abstract_checkpointable: None = None,
  ) -> Awaitable[BasicDict]:
    async with aiofiles.open(directory / 'data.txt', 'r') as f:
      r = await f.read()
      result = dict(**r)
    return self._background_load(result)

  async def metadata(self, directory: path_types.Path) -> None:
    return None

  def is_handleable(self, checkpointable: BasicDict) -> bool:
    return isinstance(checkpointable, dict)

  def is_abstract_handleable(self, abstract_checkpointable: None) -> bool:
    return abstract_checkpointable is None


@dataclasses.dataclass
class LazyArray:
  """A custom array type wrapping a jax.Array for testing."""
  array: jax.Array


class AbstractLazyArray(types.AbstractShardedArray):
  pass


class LazyArrayHandler(
    types.LeafHandler[LazyArray, types.AbstractShardedArray]
):
  """A custom LeafHandler that uses composition of ArrayLeafHandler."""

  def __init__(self, context=None):
    self._array_handler = array_leaf_handler.ArrayLeafHandler(context=context)

  async def serialize(
      self,
      params: Sequence[types.SerializationParam[LazyArray]],
      serialization_context: types.SerializationContext,
  ) -> Awaitable[None]:
    array_params = [
        types.SerializationParam(p.keypath, p.value.array) for p in params
    ]
    return await self._array_handler.serialize(
        array_params, serialization_context
    )

  async def deserialize(
      self,
      params: Sequence[types.DeserializationParam[types.AbstractShardedArray]],
      deserialization_context: types.DeserializationContext,
  ) -> Awaitable[Sequence[LazyArray]]:
    arrays_awaitable = await self._array_handler.deserialize(
        params, deserialization_context
    )

    async def _wrap_results() -> Sequence[LazyArray]:
      resolved_arrays = await arrays_awaitable
      return tuple(LazyArray(arr) for arr in resolved_arrays)

    return _wrap_results()
