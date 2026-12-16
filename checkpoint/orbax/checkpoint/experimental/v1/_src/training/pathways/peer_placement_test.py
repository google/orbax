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

"""Tests peer-redundant placement plans, exhaustively up to 8 slices and k=3."""

import itertools

from absl.testing import absltest
from absl.testing import parameterized
from orbax.checkpoint.experimental.v1._src.training.pathways import peer_placement

PlacementPlan = peer_placement.PlacementPlan


def _small_plans() -> tuple[dict[str, object], ...]:
  """Returns test parameters for every plan with up to 8 slices and 3 copies."""
  plans = []
  for num_slices in range(1, 9):
    for num_copies in range(min(3, num_slices - 1) + 1):
      plans.append(
          dict(
              testcase_name=f'r{num_slices}_k{num_copies}',
              num_slices=num_slices,
              num_copies=num_copies,
          )
      )
  return tuple(plans)


_SMALL_PLANS = _small_plans()


class DefaultOffsetsTest(parameterized.TestCase):

  def test_zero_copies(self):
    self.assertEqual(peer_placement.default_offsets(1, 0), ())
    self.assertEqual(peer_placement.default_offsets(8, 0), ())

  @parameterized.parameters(4, 6, 8, 16, 32)
  def test_k1_avoids_mirror_twins_on_even_rings(self, num_slices):
    # Even R >= 4 must not pick R // 2 (which pairs slice i solely with i+R/2).
    offsets = peer_placement.default_offsets(num_slices, 1)
    self.assertLen(offsets, 1)
    self.assertNotEqual(offsets[0] * 2, num_slices)
    self.assertEqual(offsets, (num_slices // 2 - 1,))

  @parameterized.parameters((3, (1,)), (5, (2,)), (7, (3,)))
  def test_k1_odd_rings_use_half(self, num_slices, expected):
    self.assertEqual(peer_placement.default_offsets(num_slices, 1), expected)

  @parameterized.parameters(8, 16, 32, 64)
  def test_k2_distinct_differences_and_wide_separation(self, num_slices):
    offsets = peer_placement.default_offsets(num_slices, 2)
    self.assertLen(offsets, 2)
    full = (0,) + offsets
    diffs = {
        (first - second) % num_slices
        for first, second in itertools.permutations(full, 2)
    }
    # R >= k*(k+1)+1 = 7 allows all 6 nonzero pairwise differences distinct.
    self.assertLen(diffs, 6, msg=f'R={num_slices}, offsets={offsets}')
    if num_slices >= 16:
      # Must not cluster adjacent offsets like (1, 2).
      self.assertGreaterEqual(offsets[0], 3)
      self.assertGreaterEqual(offsets[1] - offsets[0], 3)

  @parameterized.parameters(16, 32, 64)
  def test_k3_distinct_differences_on_large_rings(self, num_slices):
    offsets = peer_placement.default_offsets(num_slices, 3)
    self.assertLen(offsets, 3)
    full = (0,) + offsets
    diffs = {
        (first - second) % num_slices
        for first, second in itertools.permutations(full, 2)
    }
    self.assertLen(diffs, 12, msg=f'R={num_slices}, offsets={offsets}')

  @parameterized.named_parameters(
      dict(
          testcase_name='too_many_copies',
          num_slices=2,
          num_copies=2,
          expected_regex='num_copies must be in',
      ),
      dict(
          testcase_name='negative_copies',
          num_slices=2,
          num_copies=-1,
          expected_regex='num_copies must be in',
      ),
      dict(
          testcase_name='no_slices',
          num_slices=0,
          num_copies=0,
          expected_regex='num_slices must be positive',
      ),
      dict(
          testcase_name='bool_slices',
          num_slices=True,
          num_copies=0,
          expected_regex='num_slices must be an int',
      ),
      dict(
          testcase_name='bool_copies',
          num_slices=4,
          num_copies=True,
          expected_regex='num_copies must be an int',
      ),
  )
  def test_invalid_raises(self, num_slices, num_copies, expected_regex):
    with self.assertRaisesRegex(ValueError, expected_regex):
      peer_placement.default_offsets(num_slices, num_copies)


class PlacementPlanTest(parameterized.TestCase):

  def test_holders_wrap_around(self):
    plan = PlacementPlan(num_slices=4, offsets=(1, 2))

    self.assertEqual(plan.holders(3), (3, 0, 1))
    self.assertEqual(plan.peers(3), (0, 1))

  def test_pieces_held_by_is_inverse_of_holders(self):
    plan = PlacementPlan(num_slices=5, offsets=(1, 3))

    self.assertEqual(plan.pieces_held_by(0), (0, 4, 2))

  def test_custom_offsets(self):
    plan = PlacementPlan(num_slices=6, offsets=(3,))

    self.assertEqual(plan.holders(4), (4, 1))

  @parameterized.named_parameters(
      dict(
          testcase_name='duplicate',
          offsets=(1, 1),
          expected_regex='offsets must be distinct',
      ),
      dict(
          testcase_name='zero',
          offsets=(0,),
          expected_regex='offsets must be in',
      ),
      dict(
          testcase_name='too_large',
          offsets=(4,),
          expected_regex='offsets must be in',
      ),
  )
  def test_invalid_offsets_raise(self, offsets, expected_regex):
    with self.assertRaisesRegex(ValueError, expected_regex):
      PlacementPlan(num_slices=4, offsets=offsets)

  def test_out_of_range_slice_raises(self):
    plan = PlacementPlan.create(num_slices=4, num_copies=1)

    with self.assertRaisesRegex(ValueError, 'out of range'):
      plan.holders(4)
    with self.assertRaisesRegex(ValueError, 'out of range'):
      plan.covers([5])

  def test_one_failure_is_covered_with_one_copy(self):
    plan = PlacementPlan.create(num_slices=4, num_copies=1)

    self.assertTrue(plan.covers([2]))
    self.assertEqual(plan.uncovered_pieces([2]), ())

  def test_no_copies_covers_nothing_lost(self):
    plan = PlacementPlan.create(num_slices=3, num_copies=0)

    self.assertTrue(plan.covers([]))
    self.assertEqual(plan.uncovered_pieces([1]), (1,))

  def test_choose_sources_prefers_target_owner_and_balances_remote_donors(self):
    plan = PlacementPlan.create(num_slices=8, num_copies=2)

    # Lose slices 0 and 1; remaining slices must cover all 8 pieces.
    live = {2, 3, 4, 5, 6, 7}
    preferred = {slice_id: {slice_id} for slice_id in live}
    sources = plan.choose_sources(live=live, preferred=preferred)

    self.assertIsNotNone(sources)
    # Surviving owners keep their own pieces locally.
    for slice_id in live:
      self.assertEqual(sources[slice_id], slice_id)
    # Lost pieces 0 and 1 come from two distinct donors (no 2x hotspot).
    self.assertNotEqual(sources[0], sources[1])

  def test_choose_sources_returns_none_on_coverage_hole(self):
    plan = PlacementPlan(num_slices=4, offsets=(1,))

    self.assertIsNone(plan.choose_sources(live=[0, 3]))

  @parameterized.named_parameters(*_SMALL_PLANS)
  def test_holders_are_distinct_and_balanced(self, num_slices, num_copies):
    plan = PlacementPlan.create(num_slices, num_copies)

    received = [0] * num_slices
    for piece in range(num_slices):
      holders = plan.holders(piece)
      self.assertLen(set(holders), num_copies + 1)
      for peer in plan.peers(piece):
        received[peer] += 1
    self.assertEqual(received, [num_copies] * num_slices)

  @parameterized.named_parameters(*_SMALL_PLANS)
  def test_any_k_failures_are_covered(self, num_slices, num_copies):
    plan = PlacementPlan.create(num_slices, num_copies)

    for failed in itertools.combinations(range(num_slices), num_copies):
      self.assertTrue(plan.covers(failed), msg=f'failed={failed}')
      self.assertIsNotNone(
          plan.choose_sources(set(range(num_slices)) - set(failed))
      )
    self.assertEqual(plan.max_tolerated_failures(), num_copies)

  @parameterized.named_parameters(*_SMALL_PLANS)
  def test_some_k_plus_one_failures_are_not_covered(
      self, num_slices, num_copies
  ):
    plan = PlacementPlan.create(num_slices, num_copies)

    self.assertFalse(plan.covers(plan.holders(0)))
    self.assertEqual(plan.uncovered_pieces(plan.holders(0))[:1], (0,))

  @parameterized.named_parameters(*_SMALL_PLANS)
  def test_coverage_matches_brute_force(self, num_slices, num_copies):
    plan = PlacementPlan.create(num_slices, num_copies)

    for num_failed in range(num_slices + 1):
      for failed in itertools.combinations(range(num_slices), num_failed):
        expected = all(
            any(
                (piece + offset) % num_slices not in failed
                for offset in (0,) + plan.offsets
            )
            for piece in range(num_slices)
        )
        self.assertEqual(plan.covers(failed), expected, msg=f'{failed}')


class AssignReplicatedTest(parameterized.TestCase):

  def test_assigns_k_plus_one_distinct_slices(self):
    assignment = peer_placement.assign_replicated(
        [10, 10, 10, 10], num_slices=4, num_copies=1
    )

    self.assertSequenceEqual(assignment, ((0, 1), (2, 3), (0, 1), (2, 3)))

  def test_balances_bytes(self):
    sizes = [100, 60, 50, 40, 10, 10]

    assignment = peer_placement.assign_replicated(
        sizes, num_slices=3, num_copies=1
    )

    loads = [0, 0, 0]
    for size, holders in zip(sizes, assignment, strict=True):
      self.assertLen(set(holders), 2)
      for holder in holders:
        loads[holder] += size
    self.assertLessEqual(max(loads) - min(loads), max(sizes))

  def test_max_replicated_bytes_reports_busiest_slice_for_giant_scanned_leaf(
      self,
  ):
    # One giant scanned layer (1000) + tiny leaves across 8 slices with k=1:
    # average is (2 * 1002) / 8 = 251, but the 2 slices holding the scanned
    # layer each hold 1000 bytes.
    sizes = [1000, 1, 1]
    self.assertEqual(
        peer_placement.max_replicated_bytes_per_slice(
            sizes, num_slices=8, num_copies=1
        ),
        1000,
    )
    self.assertEqual(
        peer_placement.max_replicated_bytes_per_slice(
            [], num_slices=8, num_copies=1
        ),
        0,
    )

  def test_all_slices_when_k_is_r_minus_one(self):
    assignment = peer_placement.assign_replicated(
        [1, 2], num_slices=3, num_copies=2
    )

    self.assertSequenceEqual(assignment, ((0, 1, 2), (0, 1, 2)))

  def test_empty(self):
    self.assertEmpty(peer_placement.assign_replicated([], 4, 1))

  def test_negative_size_raises(self):
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      peer_placement.assign_replicated([-1], 2, 1)

  @parameterized.named_parameters(*_SMALL_PLANS)
  def test_any_k_failures_leave_a_holder(self, num_slices, num_copies):
    sizes = [7, 3, 3, 1, 9]

    assignment = peer_placement.assign_replicated(sizes, num_slices, num_copies)

    for failed in itertools.combinations(range(num_slices), num_copies):
      for holders in assignment:
        self.assertNotEmpty(set(holders) - set(failed), msg=f'{failed}')


if __name__ == '__main__':
  absltest.main()
