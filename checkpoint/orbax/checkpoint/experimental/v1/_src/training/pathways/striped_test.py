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

"""Critical-path CPU unit tests for striped host-pinned snapshotting."""

import os
import re
from unittest import mock

from absl.testing import absltest
import jax
from jax.extend import backend as jax_backend
import jax.numpy as jnp
import numpy as np
from orbax.checkpoint.experimental.v1._src.training.pathways import striped

_REQUIRED_CPU_DEVICES = 8
_PREV_NUM_CPU_DEVICES: int | None = None
_PREV_XLA_FLAGS: str | None = None
_HAD_XLA_FLAGS: bool = False


def setUpModule():
  global _PREV_NUM_CPU_DEVICES, _PREV_XLA_FLAGS, _HAD_XLA_FLAGS
  if jax.default_backend() != 'cpu':
    return
  if jax.device_count() >= _REQUIRED_CPU_DEVICES:
    return
  prev = int(getattr(jax.config, 'jax_num_cpu_devices'))
  if '--xla_force_host_platform_device_count' in os.environ.get(
      'XLA_FLAGS', ''
  ):
    _HAD_XLA_FLAGS = True
    _PREV_XLA_FLAGS = os.environ.get('XLA_FLAGS')
    cleaned = re.sub(
        r'--xla_force_host_platform_device_count=\S+',
        '',
        _PREV_XLA_FLAGS or '',
    ).strip()
    if cleaned:
      os.environ['XLA_FLAGS'] = cleaned
    else:
      os.environ.pop('XLA_FLAGS', None)
  jax_backend.clear_backends()
  jax.config.update('jax_num_cpu_devices', _REQUIRED_CPU_DEVICES)
  _PREV_NUM_CPU_DEVICES = prev


def tearDownModule():
  global _PREV_NUM_CPU_DEVICES, _PREV_XLA_FLAGS, _HAD_XLA_FLAGS
  if _PREV_NUM_CPU_DEVICES is not None:
    jax_backend.clear_backends()
    jax.config.update('jax_num_cpu_devices', _PREV_NUM_CPU_DEVICES)
    _PREV_NUM_CPU_DEVICES = None
  if _HAD_XLA_FLAGS:
    if _PREV_XLA_FLAGS is None:
      os.environ.pop('XLA_FLAGS', None)
    else:
      os.environ['XLA_FLAGS'] = _PREV_XLA_FLAGS
    _PREV_XLA_FLAGS = None
    _HAD_XLA_FLAGS = False


def _make_mesh(
    num_slices: int,
    in_slice_size: int,
    *,
    axis_names: tuple[str, ...] = ('replica', 'ddp'),
    axis_types: tuple[jax.sharding.AxisType, ...] | None = None,
) -> jax.sharding.Mesh:
  total = num_slices * in_slice_size
  devices = np.asarray(jax.devices()[:total]).reshape(
      (num_slices, in_slice_size)
  )
  kwargs = {'axis_types': axis_types} if axis_types is not None else {}
  return jax.sharding.Mesh(devices, axis_names, **kwargs)


def _roundtrip(
    state,
    mesh: jax.sharding.Mesh,
    *,
    cache: striped.ProgramCache | None = None,
    fault_tolerance: int = 1,
):
  plan = striped.plan_striping(state, fault_tolerance=fault_tolerance)
  assert plan is not None
  leaves, _ = jax.tree_util.tree_flatten(state)
  strippable = [leaves[i] for i in plan.strippable_indices]
  active_cache = cache if cache is not None else striped.ProgramCache()
  prog = striped.try_compile_stripe_program(active_cache, plan, mesh)
  assert prog is not None
  blocks = tuple(prog(*strippable))
  sources, _ = striped.build_sources_table(
      plan, range(plan.num_slices), plan.slice_device_ids
  )
  restored = striped.run_join_program(active_cache, plan, mesh, blocks, sources)
  return plan, strippable, restored, prog, sources


class StripedTest(absltest.TestCase):

  def test_plan_striping_mixed_leaves_eligibility_and_none_cases(self):
    mesh_4 = _make_mesh(4, 2)
    rep = jax.sharding.NamedSharding(mesh_4, jax.sharding.PartitionSpec())
    pinned = jax.sharding.NamedSharding(
        mesh_4, jax.sharding.PartitionSpec(), memory_kind='pinned_host'
    )
    rep_sharded = jax.sharding.NamedSharding(
        mesh_4, jax.sharding.PartitionSpec('replica', None)
    )
    state = [
        jax.device_put(jnp.ones((32, 128), dtype=jnp.bfloat16), rep),
        jax.device_put(jnp.array(3.0, dtype=jnp.float32), rep),
        7,
        'meta',
        jax.device_put(jax.random.key(0), rep),
        jax.device_put(jnp.ones((4, 4), dtype=jnp.float32), pinned),
        jax.device_put(jnp.zeros((0, 4), dtype=jnp.float32), rep),
        jax.device_put(jnp.ones((4, 4), dtype=jnp.float32), rep_sharded),
        jax.device_put(jnp.ones((8, 8), dtype=jnp.int4), rep),
    ]
    plan = striped.plan_striping(state, replica_axis_index=0, fault_tolerance=1)
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertEqual(plan.strippable_indices, (0, 1))
    self.assertEqual(plan.sidecar_indices, (2, 3, 4, 5, 6, 7, 8))

    leaves_by_idx: dict[int, striped.LeafPlan] = {}
    for bucket in plan.buckets:
      for member in bucket.members:
        leaves_by_idx[member.leaf_idx] = member
    self.assertEqual(leaves_by_idx[0].in_slice_axes, ('ddp',))
    self.assertTrue(leaves_by_idx[1].orig_was_scalar)
    self.assertEqual(leaves_by_idx[1].logical_local_shape, (1,))

    # Multi-mesh picks the mesh with the largest total strippable bytes.
    mesh_alt = _make_mesh(4, 2, axis_names=('dp', 'tp'))
    tiny_first = jax.device_put(jnp.ones((4,), dtype=jnp.float32), rep)
    big_second = jax.device_put(
        jnp.ones((64, 64), dtype=jnp.float32),
        jax.sharding.NamedSharding(mesh_alt, jax.sharding.PartitionSpec()),
    )
    multi_plan = striped.plan_striping(
        [tiny_first, big_second], fault_tolerance=1
    )
    assert multi_plan is not None
    self.assertEqual(multi_plan.strippable_indices, (1,))
    self.assertEqual(multi_plan.sidecar_indices, (0,))

    # Non-Auto axis_types (e.g. Explicit) are skipped because
    # pathwaysutils.split_by_mesh_axis resets axis_types to Auto.
    explicit_mesh = _make_mesh(
        4,
        1,
        axis_types=(
            jax.sharding.AxisType.Explicit,
            jax.sharding.AxisType.Auto,
        ),
    )
    self.assertIsNone(
        striped.plan_striping(
            {
                'w': jax.device_put(
                    jnp.ones((8, 4), dtype=jnp.float32),
                    jax.sharding.NamedSharding(
                        explicit_mesh, jax.sharding.PartitionSpec()
                    ),
                )
            },
            fault_tolerance=1,
        )
    )

    # num_slices <= 1, no strippable leaf, zero savings, and negative ft.
    rep_1 = jax.sharding.NamedSharding(
        _make_mesh(1, 2), jax.sharding.PartitionSpec()
    )
    self.assertIsNone(
        striped.plan_striping(
            {'w': jax.device_put(jnp.ones((4, 4)), rep_1)}, fault_tolerance=0
        )
    )
    self.assertIsNone(
        striped.plan_striping({'py': 1, 'empty': state[6]}, fault_tolerance=1)
    )
    rep_4x1 = jax.sharding.NamedSharding(
        _make_mesh(4, 1), jax.sharding.PartitionSpec()
    )
    self.assertIsNone(
        striped.plan_striping(
            {'w': jax.device_put(jnp.ones((8, 4), dtype=jnp.float32), rep_4x1)},
            fault_tolerance=3,
        )
    )
    with self.assertRaisesRegex(
        ValueError, 'fault_tolerance must be non-negative'
    ):
      striped.plan_striping(state, fault_tolerance=-1)

  def test_piece_placement_and_build_sources_table(self):
    mesh = _make_mesh(4, 1)
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    state = {'w': jax.device_put(jnp.ones((8, 4), dtype=jnp.float32), sharding)}
    plan = striped.plan_striping(state, fault_tolerance=1)
    assert plan is not None

    src_full, slots_full = striped.build_sources_table(
        plan, [0, 1, 2, 3], plan.slice_device_ids
    )
    self.assertEqual(slots_full, [0, 1, 2, 3])
    self.assertEqual(src_full.shape, (4, 2))

    # Shrink 4 -> 3 with slice 1 lost.
    src_deg, slots_deg = striped.build_sources_table(
        plan, [0, 2, 3], [plan.slice_device_ids[s] for s in (0, 2, 3)]
    )
    self.assertEqual(slots_deg, [0, 2, 3])
    self.assertEqual(
        int(src_deg[1, 0]), 2
    )  # Piece 1 served by spare on slice 3.

    # Scale-up 4 target slots with slice 1 replaced by unknown device IDs.
    _, slots_up = striped.build_sources_table(
        plan,
        [0, 2, 3],
        [
            plan.slice_device_ids[0],
            (999,),
            plan.slice_device_ids[2],
            plan.slice_device_ids[3],
        ],
    )
    self.assertEqual(slots_up, [0, None, 2, 3])

    # Donor-union fallback when target subset (0, 2) lacks pieces 1 and 3.
    _, slots_donor = striped.build_sources_table(
        plan, [0, 2, 3], [plan.slice_device_ids[0], plan.slice_device_ids[2]]
    )
    self.assertEqual(slots_donor, [0, 2, 3])

    # Missing required piece raises RuntimeError.
    with self.assertRaises(RuntimeError):
      striped.build_sources_table(plan, [0, 2], plan.slice_device_ids[:2])

  def test_stitch_clamped_pieces(self):
    # Odd shape 5 across 3 slices => cross_piece_len = 2, tail overlaps by 1.
    orig = jnp.arange(10, dtype=jnp.float32).reshape((5, 2))
    pieces = jnp.stack([orig[0:2], orig[2:4], orig[3:5]], axis=0)
    stitched = striped.stitch_clamped_pieces(
        pieces, target_len=5, concat_axis=0
    )
    np.testing.assert_array_equal(np.asarray(stitched), np.asarray(orig))

  def test_join_chunk_budget_accounts_for_in_slice_gather(self):
    mesh = _make_mesh(2, 4)
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    # 8 identical replicated leaves with d_in=4, R=2, keep=1.
    state = {
        f'w{i}': jax.device_put(np.zeros((8, 4), dtype=np.float32), rep)
        for i in range(8)
    }
    plan = striped.plan_striping(state, fault_tolerance=0)
    assert plan is not None
    bucket = plan.buckets[0]
    piece_bytes = (
        int(np.prod(bucket.piece_shape)) * np.dtype(np.float32).itemsize
    )
    # Cap budget at 1x full in-slice gather (R * d_in = 8 pieces).
    # Without d_in, chunk_m would be 8 / (2 * 1) = 4 instead of 1.
    with mock.patch.object(striped, '_MAX_JOIN_CHUNK_BYTES', 8 * piece_bytes):
      runs = striped._iter_bucket_join_runs(plan, bucket, mesh)
    self.assertEqual(runs, [(0, 8, 1)])

  def test_program_cache_lru_and_eviction(self):
    cache = striped.ProgramCache(
        max_entries=2, max_entries_by_namespace={'join': 2}
    )
    calls = []

    def _compile(val: str):
      calls.append(val)
      return val

    self.assertEqual(
        cache.get_or_compile(
            'stripe', 'a', lambda: _compile('va'), device_ids=(0, 1)
        ),
        'va',
    )
    self.assertEqual(
        cache.get_or_compile(
            'stripe', 'a', lambda: _compile('va2'), device_ids=(0, 1)
        ),
        'va',
    )
    cache.get_or_compile(
        'stripe', 'b', lambda: _compile('vb'), device_ids=(2, 3)
    )
    cache.get_or_compile(
        'stripe', 'a', lambda: _compile('unused'), device_ids=(0, 1)
    )
    # Adding 'c' evicts 'b' (LRU), keeping 'a'.
    cache.get_or_compile(
        'stripe', 'c', lambda: _compile('vc'), device_ids=(4, 5)
    )
    self.assertEqual(calls, ['va', 'vb', 'vc'])
    self.assertLen(cache._entries['stripe'], 2)

    cache.mark_rejected('stripe', 'bad', device_ids=(4, 5))
    self.assertTrue(cache.is_rejected('stripe', 'bad'))
    cache.evict_devices({4})
    self.assertLen(cache._entries['stripe'], 1)
    self.assertFalse(cache.is_rejected('stripe', 'bad'))

  def test_end_to_end_stripe_and_chunked_join_reuse(self):
    mesh = _make_mesh(3, 2)
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    sharded = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(None, 'ddp')
    )
    state: dict[str, jax.Array] = {
        f'w{i}': jax.device_put(
            np.arange(16, dtype=np.float32).reshape((4, 4)) + i, rep
        )
        for i in range(18)
    }
    state['tail_sharded'] = jax.device_put(
        np.arange(30, dtype=np.float32).reshape((5, 6)), sharded
    )
    state['scalar'] = jax.device_put(jnp.array(7.5, dtype=jnp.float32), rep)

    order_a = striped.plan_striping(
        [state['w0'], state['scalar']], fault_tolerance=1
    )
    order_b = striped.plan_striping(
        [state['scalar'], state['w0']], fault_tolerance=1
    )
    assert order_a is not None and order_b is not None
    self.assertNotEqual(order_a.cache_signature, order_b.cache_signature)

    cache = striped.ProgramCache(
        max_entries=8, max_entries_by_namespace={'join': 64}
    )
    plan, strippable, restored, stripe_prog, sources = _roundtrip(
        state, mesh, cache=cache
    )
    self.assertLen(cache._entries['join'], 3)
    for orig, rec in zip(strippable, restored, strict=True):
      np.testing.assert_array_equal(np.asarray(rec), np.asarray(orig))

    # Repeat invocation hits cached join programs without compiling.
    blocks2 = tuple(stripe_prog(*strippable))
    with mock.patch.object(
        jax, 'jit', side_effect=AssertionError('unexpected join recompile')
    ):
      restored2 = striped.run_join_program(cache, plan, mesh, blocks2, sources)
    for orig, rec in zip(strippable, restored2, strict=True):
      np.testing.assert_array_equal(np.asarray(rec), np.asarray(orig))

  def test_bit_exact_roundtrip_and_guardrail_rejection(self):
    mesh = _make_mesh(4, 1)
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    f32_bits = np.array(
        [0x80000000, 0x00000001, 0x7FC01234, 0xFFC0BEEF], dtype=np.uint32
    )
    # CPU XLA quiets bfloat16 NaN payloads, so verify -0.0, subnormal, max
    # finite, and canonical qNaN for bfloat16 (NaN payloads are tested in f32).
    bf16_raw = np.array([0x8000, 0x0001, 0x7F7F, 0x7FC0], dtype=np.uint16)
    bool_np = np.array([True, False, True, False])
    c64_np = np.array(
        [
            complex(-0.0, 1.0),
            complex(2.0, -0.0),
            complex(3.0, 4.0),
            complex(-5.0, -6.0),
        ],
        dtype=np.complex64,
    )
    state = {
        'f32': jax.device_put(f32_bits.view(np.float32), rep),
        'bf16': jax.device_put(bf16_raw.view(jnp.bfloat16), rep),
        'bool': jax.device_put(bool_np, rep),
        'c64': jax.device_put(c64_np, rep),
    }
    f64_bits = np.empty(0, dtype=np.uint64)
    c128_np = np.empty(0, dtype=np.complex128)
    if jax.config.jax_enable_x64:
      f64_bits = np.array(
          [
              0x8000000000000000,
              0x0000000000000001,
              0x7FF8000012345678,
              0xFFF80000DEADBEEF,
          ],
          dtype=np.uint64,
      )
      c128_np = np.array(
          [
              complex(-0.0, 1.0),
              complex(2.0, -0.0),
              complex(3.0, 4.0),
              complex(-5.0, -6.0),
          ],
          dtype=np.complex128,
      )
      state['f64'] = jax.device_put(f64_bits.view(np.float64), rep)
      state['c128'] = jax.device_put(c128_np, rep)
    else:
      with self.assertRaises(NotImplementedError):
        striped._uint_carrier_dtype(np.float64)
      with self.assertRaises(NotImplementedError):
        striped._uint_carrier_dtype(np.complex128)

    for inplace_bytes in (striped._STRIPE_INPLACE_GROUP_BYTES, 0):
      with mock.patch.object(
          striped, '_STRIPE_INPLACE_GROUP_BYTES', inplace_bytes
      ):
        plan, _, restored, _, _ = _roundtrip(state, mesh)
      by_name = dict(zip(sorted(state), restored, strict=True))
      np.testing.assert_array_equal(
          np.asarray(by_name['f32']).view(np.uint32), f32_bits
      )
      np.testing.assert_array_equal(
          np.asarray(by_name['bf16']).view(np.uint16), bf16_raw
      )
      np.testing.assert_array_equal(np.asarray(by_name['bool']), bool_np)
      np.testing.assert_array_equal(
          np.asarray(by_name['c64']).view(np.uint32), c64_np.view(np.uint32)
      )
      if jax.config.jax_enable_x64:
        np.testing.assert_array_equal(
            np.asarray(by_name['f64']).view(np.uint64), f64_bits
        )
        np.testing.assert_array_equal(
            np.asarray(by_name['c128']).view(np.uint64), c128_np.view(np.uint64)
        )

    # Exceeding HBM temp budget falls back and caches deterministic rejection.
    cache_budget = striped.ProgramCache()
    with mock.patch.object(
        striped, '_exceeds_temp_budget', autospec=True, return_value=512 << 20
    ):
      self.assertIsNone(
          striped.try_compile_stripe_program(cache_budget, plan, mesh)
      )
    self.assertEmpty(cache_budget._entries.get('stripe', ()))
    with mock.patch.object(
        cache_budget,
        'get_or_compile',
        side_effect=AssertionError('unexpected recompile after rejection'),
    ):
      self.assertIsNone(
          striped.try_compile_stripe_program(cache_budget, plan, mesh)
      )

    # Transient RuntimeError falls back once without poisoning _rejected.
    cache_transient = striped.ProgramCache()
    with mock.patch.object(
        cache_transient,
        'get_or_compile',
        side_effect=RuntimeError('transient rpc error'),
    ):
      self.assertIsNone(
          striped.try_compile_stripe_program(cache_transient, plan, mesh)
      )
    self.assertEmpty(cache_transient._rejected.get('stripe', ()))
    self.assertIsNotNone(
        striped.try_compile_stripe_program(cache_transient, plan, mesh)
    )


if __name__ == '__main__':
  absltest.main()
