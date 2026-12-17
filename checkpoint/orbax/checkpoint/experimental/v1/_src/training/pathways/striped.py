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

"""Striped sharded host-pinned snapshotting primitives for multi-slice JAX."""

import collections
from collections.abc import Callable, Iterable, Mapping, Set as AbstractSet
import dataclasses
import functools
import itertools
import logging
import math
import threading
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

# Per-chunk join memory cap (bytes) and member cap to bound overlap-tail work.
_MAX_JOIN_CHUNK_BYTES = 256 * 1024 * 1024
_MAX_JOIN_CHUNK_MEMBERS = 16
# Reject compiled stripe executables whose temp scratch exceeds this HBM limit.
_MAX_STRIPE_TEMP_BYTES = 256 * 1024 * 1024
# Floating buckets above this size use in-place dynamic_update_slice into an
# output-typed buffer to avoid multi-GiB uint staging temporaries.
_STRIPE_INPLACE_GROUP_BYTES = 32 * 1024 * 1024

_UINT_BY_ITEMSIZE = {1: jnp.uint8, 2: jnp.uint16, 4: jnp.uint32}
# check_vma=False because per-device slices are indexed dynamically along
# replica/in-slice axes without varying-manual-axis tracking.
_shard_map = functools.partial(jax.shard_map, check_vma=False)


class _StripeTempBudgetError(RuntimeError):
  """Compiled stripe executable exceeded the HBM temporary buffer budget."""


def _is_complex(dtype: Any) -> bool:
  return bool(jnp.issubdtype(np.dtype(dtype), jnp.complexfloating))


def _is_float(dtype: Any) -> bool:
  return bool(jnp.issubdtype(np.dtype(dtype), jnp.floating))


def _needs_uint(dtype: Any) -> bool:
  dt = np.dtype(dtype)
  return bool(
      jnp.issubdtype(dt, jnp.floating)
      or jnp.issubdtype(dt, jnp.complexfloating)
  )


def _uint64_dtype() -> Any:
  if not jax.config.jax_enable_x64:
    raise NotImplementedError(
        '64-bit stripe dtype requires jax_enable_x64=True.'
    )
  return jnp.uint64


def _uint_carrier_dtype(dtype: Any) -> Any:
  """Returns the equal-width unsigned integer carrier dtype for `dtype`."""
  dt = np.dtype(dtype)
  if jax.dtypes.itemsize_bits(dt) < 8:
    raise NotImplementedError(f'Unsupported sub-byte stripe dtype: {dt}')
  if jnp.issubdtype(dt, jnp.complexfloating):
    return jnp.uint32 if dt.itemsize == 8 else _uint64_dtype()
  if dt.itemsize == 8:
    return _uint64_dtype()
  if dt.itemsize in _UINT_BY_ITEMSIZE:
    return _UINT_BY_ITEMSIZE[dt.itemsize]
  raise NotImplementedError(f'Unsupported stripe leaf dtype: {dt}')


def _to_uint(arr: jax.Array) -> jax.Array:
  """Converts floating/complex `arr` to uint bits without canonicalization."""
  dt = np.dtype(arr.dtype)
  u_dt = _uint_carrier_dtype(dt)
  if jnp.issubdtype(dt, jnp.complexfloating):
    return jnp.stack(
        [
            jax.lax.bitcast_convert_type(jax.lax.real(arr), u_dt),
            jax.lax.bitcast_convert_type(jax.lax.imag(arr), u_dt),
        ],
        axis=-1,
    )
  return jax.lax.bitcast_convert_type(arr, u_dt)


def _from_uint(arr: jax.Array, orig_dtype: Any) -> jax.Array:
  """Restores floating/complex `orig_dtype` behind an optimization barrier."""
  dt = np.dtype(orig_dtype)
  if jnp.issubdtype(dt, jnp.complexfloating):
    comp_dt = np.float32 if dt.itemsize == 8 else np.float64
    re_u = jax.lax.optimization_barrier(arr[..., 0])
    im_u = jax.lax.optimization_barrier(arr[..., 1])
    return jax.lax.complex(
        jax.lax.bitcast_convert_type(re_u, comp_dt),
        jax.lax.bitcast_convert_type(im_u, comp_dt),
    )
  return jax.lax.bitcast_convert_type(jax.lax.optimization_barrier(arr), dt)


def _spec_axis_sort_key(axis: Any) -> tuple[int, tuple[str, ...]]:
  if axis is None:
    return (0, ())
  if isinstance(axis, str):
    return (1, (axis,))
  if isinstance(axis, Iterable):
    return (2, tuple(str(a) for a in axis))
  return (3, (str(axis),))


def _partition_spec_sort_key(
    spec: jax.sharding.PartitionSpec,
) -> tuple[tuple[int, tuple[str, ...]], ...]:
  return tuple(_spec_axis_sort_key(axis) for axis in spec)


def _ceil_div(value: int, divisor: int) -> int:
  return (value + divisor - 1) // divisor


def _replace_dim(
    shape: tuple[int, ...], axis: int, size: int
) -> tuple[int, ...]:
  return shape[:axis] + (size,) + shape[axis + 1 :]


class _Tiling(NamedTuple):
  slice_dim: int
  cross_piece_shape: tuple[int, ...]
  in_slice_axes: tuple[str, ...]
  in_slice_dim: int | None
  final_piece_shape: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class LeafPlan:
  """Striping layout metadata for a single strippable array leaf."""

  leaf_idx: int
  global_shape: tuple[int, ...]
  logical_local_shape: tuple[int, ...]
  orig_was_scalar: bool
  dtype: Any
  orig_spec: jax.sharding.PartitionSpec
  slice_dim: int
  cross_piece_shape: tuple[int, ...]
  in_slice_axes: tuple[str, ...]
  in_slice_dim: int | None
  final_piece_shape: tuple[int, ...]


def _member_join_signature(lp: LeafPlan) -> tuple[Any, ...]:
  """Returns the join-compilation compatibility signature for `lp`."""
  return (
      lp.orig_spec,
      lp.orig_was_scalar,
      lp.logical_local_shape,
      lp.slice_dim,
      lp.cross_piece_shape,
      lp.in_slice_axes,
      lp.in_slice_dim,
      lp.final_piece_shape,
  )


@dataclasses.dataclass(frozen=True)
class BucketSpec:
  """Group of strippable leaves sharing dtype and final piece shape."""

  dtype: Any
  piece_shape: tuple[int, ...]
  members: tuple[LeafPlan, ...]


@dataclasses.dataclass(frozen=True)
class StripePlan:
  """Complete striping plan for a multi-slice JAX PyTree state."""

  replica_axis: str
  other_axis_sizes: tuple[int, ...]
  num_slices: int
  keep: int
  stride: int
  buckets: tuple[BucketSpec, ...]
  strippable_indices: tuple[int, ...]
  sidecar_indices: tuple[int, ...]
  mesh_axis_names: tuple[str, ...]
  slice_device_ids: tuple[tuple[int, ...], ...]
  treedef: Any
  block_spec: jax.sharding.PartitionSpec
  cache_signature: Any


@dataclasses.dataclass
class StripedSnapshot:
  """Snapshot storage holding per-slice striped blocks and sidecar state."""

  step: int
  plan: StripePlan
  slice_blocks: tuple[tuple[jax.Array, ...], ...]
  sidecar_slices: list[Any] | None = None
  may_alias_sidecar: bool = False


def is_prng_key(x: Any) -> bool:
  """Returns True if `x` has a JAX PRNGKeyArray dtype."""
  return (
      hasattr(x, 'dtype')
      and hasattr(x, 'shape')
      and jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key)
  )


def safe_delete_array(arr: Any) -> None:
  """Deletes a single live `jax.Array`, suppressing runtime errors."""
  if isinstance(arr, jax.Array):
    try:
      if not arr.is_deleted():
        arr.delete()
    except (jax.errors.JaxRuntimeError, RuntimeError):
      pass


def normalize_axis_index(
    replica_axis_index: int, axis_names: tuple[str, ...]
) -> int:
  """Validates and normalizes `replica_axis_index` against `axis_names`."""
  num_axes = len(axis_names)
  norm = (
      replica_axis_index + num_axes
      if replica_axis_index < 0
      else replica_axis_index
  )
  if not 0 <= norm < num_axes:
    raise ValueError(
        f'replica_axis_index {replica_axis_index} out of bounds for mesh axes'
        f' {axis_names}.'
    )
  return norm


def _strippable_mesh(
    leaf: Any, replica_axis_index: int
) -> jax.sharding.Mesh | None:
  """Returns `leaf`'s `Mesh` if it is eligible for striping, else `None`."""
  if not isinstance(leaf, jax.Array) or is_prng_key(leaf) or leaf.size == 0:
    return None
  dt = np.dtype(leaf.dtype)
  if not (jnp.issubdtype(dt, jnp.number) or dt == jnp.bool_):
    return None
  if jax.dtypes.itemsize_bits(dt) < 8:
    return None
  sharding = getattr(leaf, 'sharding', None)
  if not isinstance(sharding, jax.sharding.NamedSharding):
    return None
  if (sharding.memory_kind or 'device') != 'device':
    return None
  mesh = sharding.mesh
  if not isinstance(mesh, jax.sharding.Mesh):
    return None
  # pathwaysutils.split_by_mesh_axis resets mesh.axis_types to Auto.
  if any(t != jax.sharding.AxisType.Auto for t in mesh.axis_types):
    return None
  norm_idx = normalize_axis_index(replica_axis_index, mesh.axis_names)
  if mesh.axis_names[norm_idx] in set(jax.tree.leaves(tuple(sharding.spec))):
    return None
  return mesh


def _padded_tile_elements(shape: tuple[int, ...]) -> int:
  if len(shape) == 1:
    return _ceil_div(shape[0], 128) * 128
  return (
      math.prod(shape[:-2])
      * (_ceil_div(shape[-2], 8) * 8)
      * (_ceil_div(shape[-1], 128) * 128)
  )


def _select_leaf_tiling(
    logical_local_shape: tuple[int, ...],
    num_slices: int,
    candidate_in_slice_axes: tuple[str, ...],
    d_in: int,
) -> _Tiling:
  """Selects `(slice_dim, in_slice_dim)` minimizing TPU tile padding waste."""
  best_score: tuple[int, int, int, int, int] | None = None
  best_choice: _Tiling | None = None

  for slice_dim, dim_len in enumerate(logical_local_shape):
    cross_shape = _replace_dim(
        logical_local_shape, slice_dim, _ceil_div(dim_len, num_slices)
    )
    if d_in == 1 or all(dim <= 1 for dim in cross_shape):
      score = (
          _padded_tile_elements(cross_shape),
          math.prod(cross_shape),
          0,
          slice_dim,
          -1,
      )
      if best_score is None or score < best_score:
        best_score = score
        best_choice = _Tiling(slice_dim, cross_shape, (), None, cross_shape)
      continue

    for in_slice_dim, cross_dim_len in enumerate(cross_shape):
      if cross_dim_len <= 1:
        continue
      final_shape = _replace_dim(
          cross_shape, in_slice_dim, _ceil_div(cross_dim_len, d_in)
      )
      score = (
          _padded_tile_elements(final_shape),
          math.prod(final_shape),
          0 if slice_dim != in_slice_dim else 1,
          slice_dim,
          in_slice_dim,
      )
      if best_score is None or score < best_score:
        best_score = score
        best_choice = _Tiling(
            slice_dim,
            cross_shape,
            candidate_in_slice_axes,
            in_slice_dim,
            final_shape,
        )

  assert best_choice is not None
  return best_choice


def get_slice_device_ids(
    mesh: jax.sharding.Mesh, replica_axis_index: int
) -> tuple[tuple[int, ...], ...]:
  """Returns ordered per-slice device ID tuples along `replica_axis_index`."""
  norm_idx = normalize_axis_index(replica_axis_index, mesh.axis_names)
  return tuple(
      tuple(int(d.id) for d in np.take(mesh.devices, [i], axis=norm_idx).flat)
      for i in range(mesh.devices.shape[norm_idx])
  )


def make_slice_submesh(
    mesh: jax.sharding.Mesh,
    replica_axis_index: int,
    slice_slot: int,
) -> jax.sharding.Mesh:
  """Constructs a single-slice submesh preserving `mesh` axis names/types."""
  norm_idx = normalize_axis_index(replica_axis_index, mesh.axis_names)
  return jax.sharding.Mesh(
      mesh.devices.take([slice_slot], axis=norm_idx),
      axis_names=mesh.axis_names,
      axis_types=mesh.axis_types,
  )


def _dtype_name(dtype: Any) -> str:
  return dtype.name if hasattr(dtype, 'name') else str(dtype)


def plan_striping(
    state: Any,
    *,
    replica_axis_index: int = 0,
    fault_tolerance: int,
) -> StripePlan | None:
  """Builds a striping plan for `state`, or `None` if striping is inapplicable."""
  if fault_tolerance < 0:
    raise ValueError(
        f'fault_tolerance must be non-negative, got {fault_tolerance}.'
    )

  leaves, treedef = jax.tree_util.tree_flatten(state)
  leaf_meshes = [_strippable_mesh(leaf, replica_axis_index) for leaf in leaves]
  bytes_by_mesh: dict[jax.sharding.Mesh, int] = {}
  for leaf, mesh in zip(leaves, leaf_meshes, strict=True):
    if mesh is not None:
      bytes_by_mesh[mesh] = bytes_by_mesh.get(mesh, 0) + int(leaf.nbytes)
  if not bytes_by_mesh:
    return None
  primary_mesh = max(bytes_by_mesh, key=bytes_by_mesh.__getitem__)

  mesh_axis_names = tuple(primary_mesh.axis_names)
  norm_replica_idx = normalize_axis_index(replica_axis_index, mesh_axis_names)
  replica_axis = mesh_axis_names[norm_replica_idx]
  num_slices = int(primary_mesh.shape[replica_axis])
  if num_slices <= 1:
    return None

  keep = min(num_slices, fault_tolerance + 1)
  stride = max(1, num_slices // keep)
  other_axes = tuple(
      ax for i, ax in enumerate(mesh_axis_names) if i != norm_replica_idx
  )
  other_axis_sizes = tuple(int(primary_mesh.shape[ax]) for ax in other_axes)
  other_axes_spec: Any = (
      other_axes[0] if len(other_axes) == 1 else (other_axes or None)
  )
  block_spec = jax.sharding.PartitionSpec(replica_axis, other_axes_spec)

  strippable_indices: list[int] = []
  sidecar_indices: list[int] = []
  grouped: dict[tuple[Any, tuple[int, ...]], list[LeafPlan]] = {}
  unstriped_per_device_bytes = 0
  striped_per_device_bytes = 0

  for idx, (leaf, mesh) in enumerate(zip(leaves, leaf_meshes, strict=True)):
    if mesh != primary_mesh:
      sidecar_indices.append(idx)
      continue
    strippable_indices.append(idx)
    sharding = leaf.sharding
    assert isinstance(sharding, jax.sharding.NamedSharding)
    orig_local_shape = tuple(int(d) for d in sharding.shard_shape(leaf.shape))
    orig_was_scalar = not orig_local_shape
    logical_local_shape = (1,) if orig_was_scalar else orig_local_shape
    used_axes = set(jax.tree.leaves(tuple(sharding.spec)))
    cand_in_slice_axes = tuple(
        ax
        for ax in other_axes
        if ax not in used_axes and primary_mesh.shape[ax] > 1
    )
    d_in = math.prod(primary_mesh.shape[ax] for ax in cand_in_slice_axes)
    tiling = _select_leaf_tiling(
        logical_local_shape, num_slices, cand_in_slice_axes, d_in
    )
    itemsize = np.dtype(leaf.dtype).itemsize
    unstriped_per_device_bytes += math.prod(orig_local_shape) * itemsize
    striped_per_device_bytes += (
        keep * math.prod(tiling.final_piece_shape) * itemsize
    )
    grouped.setdefault((leaf.dtype, tiling.final_piece_shape), []).append(
        LeafPlan(
            leaf_idx=idx,
            global_shape=tuple(int(d) for d in leaf.shape),
            logical_local_shape=logical_local_shape,
            orig_was_scalar=orig_was_scalar,
            dtype=leaf.dtype,
            orig_spec=sharding.spec,
            slice_dim=tiling.slice_dim,
            cross_piece_shape=tiling.cross_piece_shape,
            in_slice_axes=tiling.in_slice_axes,
            in_slice_dim=tiling.in_slice_dim,
            final_piece_shape=tiling.final_piece_shape,
        )
    )

  if striped_per_device_bytes >= unstriped_per_device_bytes:
    return None

  buckets = tuple(
      BucketSpec(
          dtype=dtype,
          piece_shape=piece_shape,
          members=tuple(
              sorted(
                  entries,
                  key=lambda lp: (
                      _partition_spec_sort_key(lp.orig_spec),
                      lp.orig_was_scalar,
                      lp.logical_local_shape,
                      lp.slice_dim,
                      lp.cross_piece_shape,
                      lp.in_slice_axes,
                      -1 if lp.in_slice_dim is None else lp.in_slice_dim,
                      lp.leaf_idx,
                  ),
              )
          ),
      )
      for (dtype, piece_shape), entries in grouped.items()
  )

  pos_by_leaf_idx = {
      leaf_idx: pos for pos, leaf_idx in enumerate(strippable_indices)
  }
  cache_signature = (
      replica_axis,
      norm_replica_idx,
      other_axes,
      other_axis_sizes,
      num_slices,
      keep,
      stride,
      tuple(
          (
              _dtype_name(b.dtype),
              b.piece_shape,
              tuple(
                  (pos_by_leaf_idx[m.leaf_idx], *_member_join_signature(m))
                  for m in b.members
              ),
          )
          for b in buckets
      ),
  )

  return StripePlan(
      replica_axis=replica_axis,
      other_axis_sizes=other_axis_sizes,
      num_slices=num_slices,
      keep=keep,
      stride=stride,
      buckets=buckets,
      strippable_indices=tuple(strippable_indices),
      sidecar_indices=tuple(sidecar_indices),
      mesh_axis_names=mesh_axis_names,
      slice_device_ids=get_slice_device_ids(primary_mesh, norm_replica_idx),
      treedef=treedef,
      block_spec=block_spec,
      cache_signature=cache_signature,
  )


def stitch_clamped_pieces(
    pieces: jax.Array,
    target_len: int,
    concat_axis: int,
) -> jax.Array:
  """Reconstructs an array of length `target_len` from clamped sliced pieces."""
  piece_len = int(pieces.shape[1 + concat_axis])
  needed = _ceil_div(target_len, piece_len)
  tail_len = target_len - (needed - 1) * piece_len

  def _merge_leading(arr: jax.Array, length: int) -> jax.Array:
    moved = jnp.moveaxis(arr, 0, concat_axis)
    shape = (
        moved.shape[:concat_axis] + (length,) + moved.shape[concat_axis + 2 :]
    )
    return moved.reshape(shape)

  if tail_len == piece_len:
    return _merge_leading(pieces[:needed], target_len)

  head = _merge_leading(pieces[: needed - 1], (needed - 1) * piece_len)
  tail = jax.lax.slice_in_dim(
      pieces[needed - 1], piece_len - tail_len, piece_len, axis=concat_axis
  )
  return jax.lax.concatenate([head, tail], dimension=concat_axis)


def _assign_sources(
    plan: StripePlan,
    slot_to_saved: list[int | None],
) -> tuple[np.ndarray | None, list[int]]:
  """Assigns each piece `0..R-1` to `(slot_idx, local_piece_idx)`."""
  candidates: list[list[tuple[int, int]]] = [[] for _ in range(plan.num_slices)]
  for slot_idx, saved_slice in enumerate(slot_to_saved):
    if saved_slice is None:
      continue
    for local_idx in range(plan.keep):
      piece_idx = (saved_slice + local_idx * plan.stride) % plan.num_slices
      candidates[piece_idx].append((slot_idx, local_idx))

  missing = [p for p, cands in enumerate(candidates) if not cands]
  if missing:
    return None, missing

  # Prefer the primary copy (local_idx == 0); _join_chunk_fn currently
  # all-gathers all `keep` copies over DCN before indexing, so skip balancing.
  sources = np.zeros((plan.num_slices, 2), dtype=np.int32)
  for piece_idx, cands in enumerate(candidates):
    chosen_slot, chosen_local = min(cands, key=lambda c: (c[1], c[0]))
    sources[piece_idx, 0] = chosen_slot
    sources[piece_idx, 1] = chosen_local
  return sources, []


def build_sources_table(
    plan: StripePlan,
    alive_source_slices: Iterable[int],
    target_slice_device_ids: Iterable[tuple[int, ...]],
) -> tuple[np.ndarray, list[int | None]]:
  """Builds `(sources, slot_to_saved)` for restoring a striped snapshot."""
  alive = list(alive_source_slices)
  alive_dev_to_saved_slice = {plan.slice_device_ids[s]: s for s in alive}
  slot_to_saved: list[int | None] = [
      alive_dev_to_saved_slice.get(dev_ids)
      for dev_ids in target_slice_device_ids
  ]
  sources, _ = _assign_sources(plan, slot_to_saved)
  if sources is not None:
    return sources, slot_to_saved

  donor_slots: list[int | None] = list(alive)
  donor_sources, missing = _assign_sources(plan, donor_slots)
  if donor_sources is None:
    raise RuntimeError(
        'Cannot reconstruct striped snapshot: missing pieces'
        f' {missing} from alive slices {alive}.'
    )
  return donor_sources, donor_slots


class ProgramCache:
  """Bounded thread-safe LRU cache for compiled executables."""

  def __init__(
      self,
      max_entries: int = 8,
      max_entries_by_namespace: Mapping[str, int] | None = None,
  ) -> None:
    """Initializes the cache with global and per-namespace entry limits."""
    self._max_entries = max_entries
    self._max_entries_by_namespace = dict(max_entries_by_namespace or {})
    self._lock = threading.Lock()
    self._evict_epoch = 0
    self._entries: dict[
        str, collections.OrderedDict[Any, tuple[Any, frozenset[int]]]
    ] = {}
    self._rejected: dict[str, collections.OrderedDict[Any, frozenset[int]]] = {}

  def _put_lru(
      self,
      table: dict[str, collections.OrderedDict[Any, Any]],
      namespace: str,
      key: Any,
      entry: Any,
  ) -> None:
    """Inserts `entry` into `table[namespace]` and evicts LRU entries."""
    limit = self._max_entries_by_namespace.get(namespace, self._max_entries)
    if limit <= 0:
      return
    ns_cache = table.setdefault(namespace, collections.OrderedDict())
    ns_cache[key] = entry
    ns_cache.move_to_end(key)
    while len(ns_cache) > limit:
      ns_cache.popitem(last=False)

  def is_rejected(self, namespace: str, key: Any) -> bool:
    """Returns whether `(namespace, key)` was previously marked rejected."""
    with self._lock:
      rej = self._rejected.get(namespace)
      if rej is not None and key in rej:
        rej.move_to_end(key)
        return True
      return False

  def mark_rejected(
      self, namespace: str, key: Any, *, device_ids: Iterable[int]
  ) -> None:
    """Records `(namespace, key)` as deterministically rejected."""
    devs = frozenset(int(d) for d in device_ids)
    with self._lock:
      self._put_lru(self._rejected, namespace, key, devs)

  def get_or_compile(
      self,
      namespace: str,
      key: Any,
      compile_fn: Callable[[], Any],
      *,
      device_ids: Iterable[int],
  ) -> Any:
    """Returns cached value for `(namespace, key)` or compiles and caches it."""
    with self._lock:
      ns_cache = self._entries.get(namespace)
      if ns_cache is not None and key in ns_cache:
        value, _ = ns_cache[key]
        ns_cache.move_to_end(key)
        return value
      epoch = self._evict_epoch

    value = compile_fn()
    devs = frozenset(int(d) for d in device_ids)
    with self._lock:
      if self._evict_epoch == epoch:
        self._put_lru(self._entries, namespace, key, (value, devs))
    return value

  def evict_devices(self, dead_device_ids: AbstractSet[int]) -> None:
    """Removes cached executables touching any device in `dead_device_ids`."""
    if not dead_device_ids:
      return
    dead_set = frozenset(int(d) for d in dead_device_ids)
    with self._lock:
      self._evict_epoch += 1
      for table in (self._entries, self._rejected):
        for ns_cache in table.values():
          keys_to_drop = [
              key
              for key, item in ns_cache.items()
              if not (item[1] if isinstance(item, tuple) else item).isdisjoint(
                  dead_set
              )
          ]
          for key in keys_to_drop:
            del ns_cache[key]


def _bucket_global_shape(
    plan: StripePlan,
    bucket: BucketSpec,
    num_slices: int | None = None,
) -> tuple[int, ...]:
  slices = plan.num_slices if num_slices is None else num_slices
  d_slice = math.prod(plan.other_axis_sizes)
  return (slices, d_slice, len(bucket.members), plan.keep, *bucket.piece_shape)


def _exceeds_temp_budget(compiled: Any) -> int | None:
  """Returns temp HBM bytes if `compiled` exceeds budget, else `None`."""
  try:
    stats = compiled.memory_analysis()
  except NotImplementedError:
    return None
  except (jax.errors.JaxRuntimeError, RuntimeError, AttributeError) as err:
    logging.warning(
        'Could not inspect stripe executable memory_analysis(); skipping HBM'
        ' temp guardrail: %s',
        err,
    )
    return None
  temp_bytes = getattr(stats, 'temp_size_in_bytes', None)
  if temp_bytes is not None and int(temp_bytes) > _MAX_STRIPE_TEMP_BYTES:
    return int(temp_bytes)
  return None


def try_compile_stripe_program(
    cache: ProgramCache,
    plan: StripePlan,
    mesh: jax.sharding.Mesh,
) -> Any | None:
  """Compiles or retrieves the HBM striping executable, or `None` on failure."""
  key = (plan.cache_signature, plan.slice_device_ids)
  if cache.is_rejected('stripe', key):
    return None

  def _compile() -> Any:
    leaf_plan_by_idx: dict[int, LeafPlan] = {}
    for bucket in plan.buckets:
      for lp in bucket.members:
        leaf_plan_by_idx[lp.leaf_idx] = lp
    pos_by_leaf_idx = {
        leaf_idx: pos for pos, leaf_idx in enumerate(plan.strippable_indices)
    }
    in_specs = tuple(
        leaf_plan_by_idx[i].orig_spec for i in plan.strippable_indices
    )
    out_specs = (plan.block_spec,) * len(plan.buckets)
    inplace_buckets = {
        bi
        for bi, bucket in enumerate(plan.buckets)
        if _is_float(bucket.dtype)
        and (
            len(bucket.members)
            * plan.keep
            * math.prod(bucket.piece_shape)
            * np.dtype(bucket.dtype).itemsize
            > _STRIPE_INPLACE_GROUP_BYTES
        )
    }

    def _prepare_local_leaf(
        lp: LeafPlan, local_leaves: tuple[jax.Array, ...]
    ) -> tuple[jax.Array, jax.Array]:
      arr = local_leaves[pos_by_leaf_idx[lp.leaf_idx]]
      if lp.orig_was_scalar:
        arr = arr.reshape((1,))
      sub_idx = jnp.int32(0)
      if lp.in_slice_dim is not None:
        for ax in lp.in_slice_axes:
          sub_idx = sub_idx * mesh.shape[ax] + jax.lax.axis_index(ax)
      return arr, sub_idx

    def _slice_piece(
        arr: jax.Array,
        lp: LeafPlan,
        slice_idx: jax.Array,
        sub_idx: jax.Array,
        m: int,
    ) -> jax.Array:
      cross_len = lp.cross_piece_shape[lp.slice_dim]
      piece_id = (slice_idx + m * plan.stride) % plan.num_slices
      piece = jax.lax.dynamic_slice_in_dim(
          arr, piece_id * cross_len, cross_len, axis=lp.slice_dim
      )
      if lp.in_slice_dim is not None:
        sub_len = lp.final_piece_shape[lp.in_slice_dim]
        piece = jax.lax.dynamic_slice_in_dim(
            piece, sub_idx * sub_len, sub_len, axis=lp.in_slice_dim
        )
      return piece

    def _stripe_shard_fn(*local_leaves: jax.Array) -> tuple[jax.Array, ...]:
      slice_idx = jax.lax.axis_index(plan.replica_axis)
      zero_i32 = jnp.int32(0)
      bucket_outputs: list[jax.Array] = []
      for bi, bucket in enumerate(plan.buckets):
        if bi in inplace_buckets:
          # Barriered dynamic indices force in-place dynamic_update_slice into
          # the output-typed buffer rather than a multi-GiB uint staging temp.
          out_buf = jnp.zeros(
              (1, 1, len(bucket.members), plan.keep, *bucket.piece_shape),
              dtype=bucket.dtype,
          )
          zeros_tail = [zero_i32] * len(bucket.piece_shape)
          for m_i, lp in enumerate(bucket.members):
            arr, sub_idx = _prepare_local_leaf(lp, local_leaves)
            m_idx = jax.lax.optimization_barrier(jnp.int32(m_i))
            for m in range(plan.keep):
              pc = _slice_piece(arr, lp, slice_idx, sub_idx, m).reshape(
                  (1, 1, 1, 1, *bucket.piece_shape)
              )
              k_idx = jax.lax.optimization_barrier(jnp.int32(m))
              out_buf = jax.lax.dynamic_update_slice(
                  out_buf, pc, [zero_i32, zero_i32, m_idx, k_idx, *zeros_tail]
              )
          bucket_outputs.append(out_buf)
          continue

        use_uint_full = _is_complex(bucket.dtype)
        use_uint_piece = _is_float(bucket.dtype)
        member_arrays: list[jax.Array] = []
        for lp in bucket.members:
          arr, sub_idx = _prepare_local_leaf(lp, local_leaves)
          if use_uint_full:
            arr = _to_uint(arr)
          pieces = []
          for m in range(plan.keep):
            piece = _slice_piece(arr, lp, slice_idx, sub_idx, m)
            pieces.append(_to_uint(piece) if use_uint_piece else piece)
          member_arrays.append(jnp.stack(pieces, axis=0))
        stacked = jnp.stack(member_arrays, axis=0)
        extra_tail = (2,) if use_uint_full else ()
        reshaped = stacked.reshape((
            1,
            1,
            len(bucket.members),
            plan.keep,
            *bucket.piece_shape,
            *extra_tail,
        ))
        bucket_outputs.append(
            _from_uint(reshaped, bucket.dtype)
            if (use_uint_full or use_uint_piece)
            else reshaped
        )
      return tuple(bucket_outputs)

    in_shardings = tuple(
        jax.sharding.NamedSharding(
            mesh, leaf_plan_by_idx[i].orig_spec, memory_kind='device'
        )
        for i in plan.strippable_indices
    )
    out_sharding = jax.sharding.NamedSharding(
        mesh, plan.block_spec, memory_kind='device'
    )
    mapped = _shard_map(
        _stripe_shard_fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs
    )
    jit_fn = jax.jit(
        mapped,
        in_shardings=in_shardings,
        out_shardings=(out_sharding,) * len(plan.buckets),
    )
    abstract_inputs = [
        jax.ShapeDtypeStruct(
            leaf_plan_by_idx[leaf_idx].global_shape,
            leaf_plan_by_idx[leaf_idx].dtype,
            sharding=sharding,
        )
        for leaf_idx, sharding in zip(
            plan.strippable_indices, in_shardings, strict=True
        )
    ]
    compiled = jit_fn.lower(*abstract_inputs).compile()
    temp_bytes = _exceeds_temp_budget(compiled)
    if temp_bytes is not None:
      raise _StripeTempBudgetError(
          f'Stripe HBM temp memory {temp_bytes} bytes exceeds limit'
          f' {_MAX_STRIPE_TEMP_BYTES} bytes.'
      )
    return compiled

  try:
    return cache.get_or_compile(
        'stripe',
        key,
        _compile,
        device_ids=itertools.chain.from_iterable(plan.slice_device_ids),
    )
  except (
      _StripeTempBudgetError,
      NotImplementedError,
      TypeError,
      ValueError,
  ) as err:
    cache.mark_rejected(
        'stripe',
        key,
        device_ids=itertools.chain.from_iterable(plan.slice_device_ids),
    )
    logging.warning(
        'Falling back from striped snapshotting to full-replica snapshot: %s',
        err,
    )
    return None
  except (jax.errors.JaxRuntimeError, RuntimeError) as err:
    logging.warning(
        'Transient stripe compile failure; falling back to full-replica'
        ' snapshot for this step: %s',
        err,
    )
    return None


def compile_or_get_copy_to_donated_pinned(
    cache: ProgramCache,
    plan: StripePlan,
    mesh: jax.sharding.Mesh,
) -> Any:
  """Compiles or retrieves HBM-to-donated-pinned-host copy executable."""
  key = (plan.cache_signature, plan.slice_device_ids)

  def _compile() -> Any:
    hbm_s = jax.sharding.NamedSharding(
        mesh, plan.block_spec, memory_kind='device'
    )
    pinned_s = jax.sharding.NamedSharding(
        mesh, plan.block_spec, memory_kind='pinned_host'
    )
    in_hbm = (hbm_s,) * len(plan.buckets)
    in_pinned = (pinned_s,) * len(plan.buckets)

    @functools.partial(
        jax.jit,
        in_shardings=(in_hbm, in_pinned),
        out_shardings=in_pinned,
        donate_argnums=(1,),
        keep_unused=True,
    )
    def _copy_fn(
        hbm_blocks: tuple[jax.Array, ...],
        spare_pinned_blocks: tuple[jax.Array, ...],
    ) -> tuple[jax.Array, ...]:
      del spare_pinned_blocks
      return hbm_blocks

    abstract_hbm = tuple(
        jax.ShapeDtypeStruct(
            _bucket_global_shape(plan, bucket), bucket.dtype, sharding=hbm_s
        )
        for bucket in plan.buckets
    )
    abstract_pinned = tuple(
        jax.ShapeDtypeStruct(
            _bucket_global_shape(plan, bucket), bucket.dtype, sharding=pinned_s
        )
        for bucket in plan.buckets
    )
    return _copy_fn.lower(abstract_hbm, abstract_pinned).compile()

  return cache.get_or_compile(
      'copy_donated',
      key,
      _compile,
      device_ids=itertools.chain.from_iterable(plan.slice_device_ids),
  )


def compile_or_get_zero_fill_program(
    cache: ProgramCache,
    plan: StripePlan,
    submesh: jax.sharding.Mesh,
) -> Any:
  """Compiles or retrieves device zero-fill executable for spare submeshes."""
  device_ids = tuple(int(d.id) for d in submesh.devices.flat)
  key = (plan.cache_signature, device_ids)

  def _compile() -> Any:
    out_sharding = jax.sharding.NamedSharding(
        submesh, plan.block_spec, memory_kind='device'
    )

    def _zero_shard_fn() -> tuple[jax.Array, ...]:
      return tuple(
          jnp.zeros(
              (1, 1, len(bucket.members), plan.keep, *bucket.piece_shape),
              dtype=bucket.dtype,
          )
          for bucket in plan.buckets
      )

    mapped = _shard_map(
        _zero_shard_fn,
        mesh=submesh,
        in_specs=(),
        out_specs=(plan.block_spec,) * len(plan.buckets),
    )
    return (
        jax.jit(mapped, out_shardings=(out_sharding,) * len(plan.buckets))
        .lower()
        .compile()
    )

  return cache.get_or_compile('zero_fill', key, _compile, device_ids=device_ids)


def _compile_or_get_join_chunk_program(
    cache: ProgramCache,
    plan: StripePlan,
    join_mesh: jax.sharding.Mesh,
    bucket: BucketSpec,
    rep_lp: LeafPlan,
    chunk_len: int,
) -> Any:
  """Compiles or retrieves a vectorized join executable for uniform runs."""
  device_ids = tuple(int(d.id) for d in join_mesh.devices.flat)
  key = (
      device_ids,
      tuple(join_mesh.axis_names),
      tuple(int(d) for d in join_mesh.devices.shape),
      plan.replica_axis,
      plan.other_axis_sizes,
      plan.num_slices,
      plan.keep,
      plan.block_spec,
      _dtype_name(bucket.dtype),
      bucket.piece_shape,
      len(bucket.members),
      chunk_len,
      _member_join_signature(rep_lp),
  )

  def _compile() -> Any:
    num_join_slices = int(join_mesh.shape[plan.replica_axis])
    block_sharding = jax.sharding.NamedSharding(
        join_mesh, plan.block_spec, memory_kind='device'
    )
    scalar_spec = jax.sharding.PartitionSpec()
    scalar_sharding = jax.sharding.NamedSharding(
        join_mesh, scalar_spec, memory_kind='device'
    )
    out_sharding = jax.sharding.NamedSharding(
        join_mesh, rep_lp.orig_spec, memory_kind='device'
    )
    use_uint = _needs_uint(bucket.dtype)
    extra_tail = (2,) if _is_complex(bucket.dtype) else ()

    def _join_chunk_fn(
        local_block: jax.Array,
        local_sources: jax.Array,
        local_start: jax.Array,
    ) -> tuple[jax.Array, ...]:
      local_chunk = jax.lax.dynamic_slice_in_dim(
          local_block[0, 0], local_start, chunk_len, axis=0
      )
      if use_uint:
        local_chunk = _to_uint(local_chunk)
      gathered = jax.lax.all_gather(
          jnp.swapaxes(local_chunk, 0, 1),
          axis_name=plan.replica_axis,
          axis=0,
      )
      ordered = gathered[local_sources[:, 0], local_sources[:, 1]]
      if rep_lp.in_slice_dim is not None:
        gathered_in = ordered
        for ax in reversed(rep_lp.in_slice_axes):
          gathered_in = jax.lax.all_gather(gathered_in, axis_name=ax, axis=0)
        d_in = math.prod(
            int(join_mesh.shape[ax]) for ax in rep_lp.in_slice_axes
        )
        gathered_in = gathered_in.reshape((
            d_in,
            plan.num_slices,
            chunk_len,
            *rep_lp.final_piece_shape,
            *extra_tail,
        ))
        cross_pieces = stitch_clamped_pieces(
            gathered_in,
            target_len=rep_lp.cross_piece_shape[rep_lp.in_slice_dim],
            concat_axis=2 + rep_lp.in_slice_dim,
        )
      else:
        cross_pieces = ordered
      reconstructed = stitch_clamped_pieces(
          cross_pieces,
          target_len=rep_lp.logical_local_shape[rep_lp.slice_dim],
          concat_axis=1 + rep_lp.slice_dim,
      )
      if use_uint:
        reconstructed = _from_uint(reconstructed, bucket.dtype)
      if rep_lp.orig_was_scalar:
        return tuple(reconstructed[i].reshape(()) for i in range(chunk_len))
      return tuple(reconstructed[i] for i in range(chunk_len))

    mapped = _shard_map(
        _join_chunk_fn,
        mesh=join_mesh,
        in_specs=(plan.block_spec, scalar_spec, scalar_spec),
        out_specs=(rep_lp.orig_spec,) * chunk_len,
    )
    jit_fn = jax.jit(
        mapped,
        in_shardings=(block_sharding, scalar_sharding, scalar_sharding),
        out_shardings=(out_sharding,) * chunk_len,
    )
    abstract_block = jax.ShapeDtypeStruct(
        _bucket_global_shape(plan, bucket, num_slices=num_join_slices),
        bucket.dtype,
        sharding=block_sharding,
    )
    abstract_sources = jax.ShapeDtypeStruct(
        (plan.num_slices, 2), np.int32, sharding=scalar_sharding
    )
    abstract_start = jax.ShapeDtypeStruct(
        (), np.int32, sharding=scalar_sharding
    )
    return jit_fn.lower(
        abstract_block, abstract_sources, abstract_start
    ).compile()

  return cache.get_or_compile('join', key, _compile, device_ids=device_ids)


def _iter_bucket_join_runs(
    plan: StripePlan,
    bucket: BucketSpec,
    join_mesh: jax.sharding.Mesh,
) -> list[tuple[int, int, int]]:
  """Returns `(run_start, run_end, effective_chunk_m)` runs for `bucket`."""
  num_join_slices = int(join_mesh.shape[plan.replica_axis])
  piece_bytes = math.prod(bucket.piece_shape) * np.dtype(bucket.dtype).itemsize
  runs: list[tuple[int, int, int]] = []
  run_start = 0
  for _, group in itertools.groupby(bucket.members, key=_member_join_signature):
    group_members = list(group)
    run_end = run_start + len(group_members)
    rep_lp = group_members[0]
    d_in = math.prod(int(join_mesh.shape[ax]) for ax in rep_lp.in_slice_axes)
    # Account for both cross-slice all_gather (num_join_slices * keep) and
    # in-slice all_gather (num_slices * d_in).
    peak_factor = max(num_join_slices * plan.keep, plan.num_slices * d_in)
    per_member_bytes = max(1, peak_factor * piece_bytes)
    chunk_m = min(
        max(1, _MAX_JOIN_CHUNK_BYTES // per_member_bytes),
        _MAX_JOIN_CHUNK_MEMBERS,
    )
    runs.append((run_start, run_end, min(chunk_m, run_end - run_start)))
    run_start = run_end
  return runs


def run_join_program(
    cache: ProgramCache,
    plan: StripePlan,
    join_mesh: jax.sharding.Mesh,
    device_blocks: Iterable[jax.Array],
    sources: np.ndarray,
) -> list[jax.Array]:
  """Reconstructs strippable leaves on `join_mesh`, deleting `device_blocks`."""
  blocks = list(device_blocks)
  scalar_sharding = jax.sharding.NamedSharding(
      join_mesh, jax.sharding.PartitionSpec(), memory_kind='device'
  )
  sources_dev: jax.Array | None = None
  restored_by_idx: dict[int, jax.Array] = {}

  def _invoke(compiled: Any, bucket_block: jax.Array, start_pos: int):
    start_dev = jax.device_put(np.int32(start_pos), scalar_sharding)
    try:
      return tuple(compiled(bucket_block, sources_dev, start_dev))
    finally:
      safe_delete_array(start_dev)

  def _store_outputs(
      members: tuple[LeafPlan, ...], outputs: tuple[jax.Array, ...]
  ) -> None:
    if len(members) != len(outputs):
      for arr in outputs:
        safe_delete_array(arr)
      raise ValueError(
          f'Join output length mismatch: {len(outputs)} != {len(members)}.'
      )
    for lp, out_arr in zip(members, outputs, strict=True):
      restored_by_idx[lp.leaf_idx] = out_arr

  try:
    sources_dev = jax.device_put(sources, scalar_sharding)
    for bucket, bucket_block in zip(plan.buckets, blocks, strict=True):
      try:
        for run_start, run_end, effective_chunk_m in _iter_bucket_join_runs(
            plan, bucket, join_mesh
        ):
          compiled = _compile_or_get_join_chunk_program(
              cache,
              plan,
              join_mesh,
              bucket,
              bucket.members[run_start],
              effective_chunk_m,
          )
          pos = run_start
          while pos + effective_chunk_m <= run_end:
            outputs = _invoke(compiled, bucket_block, pos)
            _store_outputs(
                bucket.members[pos : pos + effective_chunk_m], outputs
            )
            pos += effective_chunk_m

          if pos < run_end:
            tail_start = run_end - effective_chunk_m
            keep_offset = pos - tail_start
            outputs = _invoke(compiled, bucket_block, tail_start)
            for dup_arr in outputs[:keep_offset]:
              safe_delete_array(dup_arr)
            _store_outputs(bucket.members[pos:run_end], outputs[keep_offset:])
      finally:
        safe_delete_array(bucket_block)
  except Exception:
    for arr in restored_by_idx.values():
      safe_delete_array(arr)
    raise
  finally:
    for blk in blocks:
      safe_delete_array(blk)
    safe_delete_array(sources_dev)

  return [restored_by_idx[idx] for idx in plan.strippable_indices]
