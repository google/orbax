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

"""Plans where `Snapshotter` keeps peer-redundant copies of slice-sharded state.

A training state distributed over `R` slices along a replica axis is split into
`R` pieces: piece `s` is the part slice `s` owns. To survive up to `k`
simultaneous slice failures (whether stored in `pinned_host` RAM or device HBM),
each piece is kept on its owning slice plus `k` distinct peer slices chosen by
distinct-difference ring offsets::

  holders(s) = (s, (s + o_1) % R, ..., (s + o_k) % R),  0 < o_1 < ... < o_k < R

A piece and its `k` peer copies sit on `k + 1` distinct slices, so any `k`
slice failures leave at least one surviving copy of every piece, and every slice
sends to `k` slices and receives from `k` slices. Using widely-spaced offsets
with distinct pairwise differences modulo `R` avoids mirror-twin and adjacent
failure-domain egress hotspots.

Leaves that are replicated across slices (identical on every slice) are counted
once and placed onto `k + 1` slices using largest-first load balancing so the
busiest slice stays minimal.

All functions are pure Python and do not depend on JAX.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
import dataclasses
import heapq


def _validate_int_arg(name: str, value: int) -> None:
  if isinstance(value, bool) or not isinstance(value, int):
    raise ValueError(f"{name} must be an int, got {value!r}.")


def _cyclic_distance(first: int, second: int, modulus: int) -> int:
  diff = (first - second) % modulus
  return min(diff, modulus - diff)


def default_offsets(num_slices: int, num_copies: int) -> tuple[int, ...]:
  """Returns widely-spaced, distinct-difference peer offsets in `[1, R - 1]`.

  For `k = 1`, avoids mirror-twin pairing (`R // 2` on even `R >= 4`) by using
  `(R // 2 - 1,)` so losing one slice does not double egress on a single twin.
  For `k >= 2`, selects offsets that maximize distinct nonzero pairwise
  differences modulo `num_slices` (achieving all `k * (k + 1)` distinct
  differences whenever `R >= k * (k + 1) + 1`) and then maximize minimum cyclic
  separation across the ring.

  Args:
    num_slices: Number of slices `R` that hold pieces of the state.
    num_copies: Number of peer copies `k` of each piece.

  Raises:
    ValueError: If `num_slices` is not positive or `num_copies` is outside
      `[0, num_slices - 1]`.
  """
  _validate_int_arg("num_slices", num_slices)
  _validate_int_arg("num_copies", num_copies)
  if num_slices < 1:
    raise ValueError(f"num_slices must be positive, got {num_slices}.")
  if not 0 <= num_copies < num_slices:
    raise ValueError(
        f"num_copies must be in [0, num_slices - 1] = [0, {num_slices - 1}],"
        f" got {num_copies}."
    )
  if num_copies == 0:
    return ()
  if num_copies == 1:
    if num_slices <= 2:
      return (1,)
    if num_slices % 2 == 1:
      return (num_slices // 2,)
    return (num_slices // 2 - 1,)
  if num_copies == num_slices - 1:
    return tuple(range(1, num_slices))

  chosen: list[int] = [0]
  used_diffs: set[int] = set()
  for step in range(1, num_copies + 1):
    anchor = round(step * num_slices / (num_copies + 1))
    best_candidate = -1
    best_score: tuple[int, int, int, int] | None = None
    chosen_set = set(chosen)
    for candidate in range(1, num_slices):
      if candidate in chosen_set:
        continue
      added_diffs: set[int] = set()
      for existing in chosen:
        added_diffs.add((candidate - existing) % num_slices)
        added_diffs.add((existing - candidate) % num_slices)
      new_unique = len(added_diffs - used_diffs)
      min_gap = min(
          _cyclic_distance(candidate, existing, num_slices)
          for existing in chosen
      )
      score = (new_unique, min_gap, -abs(candidate - anchor), -candidate)
      if best_score is None or score > best_score:
        best_score = score
        best_candidate = candidate
    for existing in chosen:
      used_diffs.add((best_candidate - existing) % num_slices)
      used_diffs.add((existing - best_candidate) % num_slices)
    chosen.append(best_candidate)
  return tuple(sorted(chosen[1:]))


@dataclasses.dataclass(frozen=True)
class PlacementPlan:
  """Where each slice's piece and its peer copies live.

  Slices are numbered `0, ..., num_slices - 1` in the order of the sections of
  the replica mesh axis. Piece `s` is owned by slice `s`.

  Attributes:
    num_slices: Number of slices `R`.
    offsets: Distinct peer offsets in `[1, R - 1]`. Piece `s` is copied to
      slices `(s + o) % R` for each offset `o`.
  """

  num_slices: int
  offsets: tuple[int, ...]

  def __post_init__(self):
    _validate_int_arg("num_slices", self.num_slices)
    if self.num_slices < 1:
      raise ValueError(f"num_slices must be positive, got {self.num_slices}.")
    if len(set(self.offsets)) != len(self.offsets):
      raise ValueError(f"offsets must be distinct, got {self.offsets}.")
    for offset in self.offsets:
      _validate_int_arg("offset", offset)
      if not 0 < offset < self.num_slices:
        raise ValueError(
            f"offsets must be in [1, {self.num_slices - 1}], got"
            f" {self.offsets}."
        )

  @classmethod
  def create(cls, num_slices: int, num_copies: int) -> PlacementPlan:
    """Returns a plan with `num_copies` peer copies at default offsets."""
    return cls(num_slices, default_offsets(num_slices, num_copies))

  @property
  def num_copies(self) -> int:
    """Number of peer copies `k` of each piece."""
    return len(self.offsets)

  def holders(self, piece: int) -> tuple[int, ...]:
    """Returns the slices that hold `piece`, owner first."""
    self._check_slice(piece)
    return (piece,) + tuple(
        (piece + offset) % self.num_slices for offset in self.offsets
    )

  def peers(self, piece: int) -> tuple[int, ...]:
    """Returns the slices that receive a peer copy of `piece`."""
    return self.holders(piece)[1:]

  def pieces_held_by(self, slice_id: int) -> tuple[int, ...]:
    """Returns the pieces that `slice_id` holds, its own piece first."""
    self._check_slice(slice_id)
    return (slice_id,) + tuple(
        (slice_id - offset) % self.num_slices for offset in self.offsets
    )

  def uncovered_pieces(self, failed: Iterable[int]) -> tuple[int, ...]:
    """Returns the pieces with no copy left after `failed` slices are lost."""
    failed = self._check_slices(failed)
    return tuple(
        piece
        for piece in range(self.num_slices)
        if all(holder in failed for holder in self.holders(piece))
    )

  def covers(self, failed: Iterable[int]) -> bool:
    """Returns whether every piece has a copy after `failed` slices are lost."""
    return not self.uncovered_pieces(failed)

  def max_tolerated_failures(self) -> int:
    """Returns the largest `f` such that any `f` slice failures are covered."""
    return self.num_copies

  def choose_sources(
      self,
      live: Collection[int],
      preferred: Mapping[int, Collection[int]] | None = None,
  ) -> Mapping[int, int] | None:
    """Picks a live holder to restore each piece from, balancing donor egress.

    Pieces with the fewest live holders are assigned first. For each piece, a
    holder in `preferred[piece]` is chosen first (avoiding cross-slice DCN
    traffic); otherwise the live holder with the fewest remote sends assigned so
    far is picked, breaking ties by owner-first offset order.

    Args:
      live: Slices that are still reachable.
      preferred: Optional map from piece to slices that will own that piece
        after the restore. When None, no slice is preferred as local and every
        piece balances remote donor load.

    Returns:
      A map from piece to source slice, or None if some piece has no live
      holder.
    """
    live = self._check_slices(live)
    preferred = preferred or {}
    candidates_by_piece: dict[int, list[int]] = {}
    for piece in range(self.num_slices):
      candidates = [
          holder for holder in self.holders(piece) if holder in live
      ]
      if not candidates:
        return None
      candidates_by_piece[piece] = candidates

    # Assign most-constrained pieces first so donor egress balances cleanly.
    order = sorted(
        range(self.num_slices),
        key=lambda piece: (len(candidates_by_piece[piece]), piece),
    )
    remote_sends = [0] * self.num_slices
    sources: dict[int, int] = {}
    for piece in order:
      candidates = candidates_by_piece[piece]
      wanted = preferred.get(piece, ())
      local = next((holder for holder in candidates if holder in wanted), None)
      if local is not None:
        sources[piece] = local
        continue
      _, chosen_slice = min(
          enumerate(candidates),
          key=lambda pair: (remote_sends[pair[1]], pair[0]),
      )
      sources[piece] = chosen_slice
      remote_sends[chosen_slice] += 1
    return {piece: sources[piece] for piece in range(self.num_slices)}

  def _check_slice(self, slice_id: int) -> None:
    _validate_int_arg("slice_id", slice_id)
    if not 0 <= slice_id < self.num_slices:
      raise ValueError(
          f"Slice {slice_id} is out of range [0, {self.num_slices - 1}]."
      )

  def _check_slices(self, slices: Iterable[int]) -> frozenset[int]:
    slices = frozenset(slices)
    for slice_id in slices:
      self._check_slice(slice_id)
    return slices


def assign_replicated(
    sizes: Sequence[int], num_slices: int, num_copies: int
) -> Sequence[tuple[int, ...]]:
  """Assigns each slice-replicated leaf to `num_copies + 1` slices.

  Leaves are placed largest first on the `num_copies + 1` slices that hold the
  fewest bytes so far, keeping the busiest slice's footprint minimal.

  Args:
    sizes: Bytes of each replicated leaf.
    num_slices: Number of slices `R`.
    num_copies: Number of extra copies `k` of each leaf.

  Returns:
    For each leaf, the sorted tuple of `k + 1` distinct slices that hold it.

  Raises:
    ValueError: If `num_copies` is not in `[0, num_slices - 1]` or a size is
      negative.
  """
  default_offsets(num_slices, num_copies)
  if any(size < 0 for size in sizes):
    raise ValueError(f"sizes must be non-negative, got {sizes}.")
  loads = [(0, slice_id) for slice_id in range(num_slices)]
  heapq.heapify(loads)
  assignment: list[tuple[int, ...]] = [()] * len(sizes)
  for leaf_index, size in sorted(
      enumerate(sizes), key=lambda pair: (-pair[1], pair[0])
  ):
    chosen = [heapq.heappop(loads) for _ in range(num_copies + 1)]
    assignment[leaf_index] = tuple(sorted(slice_id for _, slice_id in chosen))
    for load, slice_id in chosen:
      heapq.heappush(loads, (load + size, slice_id))
  return tuple(assignment)


def max_replicated_bytes_per_slice(
    sizes: Sequence[int], num_slices: int, num_copies: int
) -> int:
  """Returns the busiest slice's replicated bytes under `assign_replicated`.

  Unlike the uniform average `(k + 1) * sum(sizes) / R`, this reflects real
  whole-leaf skew (such as a few giant scanned layers).

  Args:
    sizes: Bytes of each replicated leaf.
    num_slices: Number of slices `R`.
    num_copies: Number of extra copies `k` of each leaf.

  Raises:
    ValueError: If `num_copies` is not in `[0, num_slices - 1]` or a size is
      negative.
  """
  assignment = assign_replicated(sizes, num_slices, num_copies)
  if not assignment:
    return 0
  loads = [0] * num_slices
  for size, holders in zip(sizes, assignment, strict=True):
    for holder in holders:
      loads[holder] += size
  return max(loads)
