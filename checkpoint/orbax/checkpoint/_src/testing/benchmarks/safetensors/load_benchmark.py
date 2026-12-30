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

"""Load-only benchmark for HuggingFace-format safetensors checkpoints.

Purpose-built A/B comparison target: run against `main` to capture a
baseline, then run against a branch that changes the safetensors load
path to see the per-stage / per-host / throughput diff. Loads real
HuggingFace-format checkpoints pre-staged to `gs://` (or local) with
`safetensor/prepare.py`; it does not download from the Hub at run time.

Correctness is independent of the perf baseline. Two checks, both opt-in:

* Digests: `capture_digests_path` hashes the loaded tree per host on one
  revision; `reference_digests_path` verifies a later load against them.
* `verify_against_source`: re-reads every tensor with a plain reader that is
  independent of the loader (`st_format`) and compares each addressable shard
  byte for byte. It needs no earlier capture, so it also covers dtypes or
  files the baseline revision cannot load.

The load is timed as `load::`; `ocp.metadata` is timed separately as
`metadata::`, so header reads (and any reuse of them by the load) show up.
`drop_page_cache` advises the OS to drop local checkpoint files from its page
cache before each repeat. Eviction is advisory, not guaranteed.
"""

from __future__ import annotations

from collections.abc import Iterable
import contextlib
import dataclasses
import os
import pprint
from typing import Any

from absl import logging
from etils import epath
import jax
import numpy as np
from orbax.checkpoint import v1 as ocp
from orbax.checkpoint._src.testing.benchmarks.core import backends
from orbax.checkpoint._src.testing.benchmarks.core import checkpoint_generation
from orbax.checkpoint._src.testing.benchmarks.core import core as benchmarks_core
from orbax.checkpoint._src.testing.benchmarks.core import inventory as inventory_lib
from orbax.checkpoint._src.testing.benchmarks.core import metric as metric_lib
from orbax.checkpoint._src.testing.benchmarks.core import pytree_utils
from orbax.checkpoint._src.testing.benchmarks.safetensors import st_format



@dataclasses.dataclass(frozen=True)
class SafetensorLoadBenchmarkOptions(benchmarks_core.BenchmarkOptions):
  """Configuration for loading a HuggingFace-format safetensors checkpoint.

  Self-contained: builds its own `ocp.Context()` with the SAFETENSORS layout
  pinned from the load-side tuning knobs, so a single run can sweep e.g.
  `use_load_and_broadcast`, `restore_concurrent_gb`, or
  `safetensors_max_over_read_ratio` for A/B comparison. Each knob may be a
  single value or a list to expand into a parameter sweep.

  Attributes:
    checkpoint_path: Path (local or `gs://`) to a directory containing one or
      more `*.safetensors` files, pre-staged with `prepare.py` (the benchmark
      does not download from the Hub at run time). Format matches what
      HuggingFace ships — single-file (`model.safetensors`) or sharded
      (`model-NNNNN-of-MMMMM.safetensors`). The optional
      `model.safetensors.index.json` is allowed but not required.
    sharding_config_path: Optional JSON file describing the target sharding per
      tensor. If absent, every loaded tensor is fully replicated across local
      devices (useful for inner-loop smoke).
    capture_digests_path: Directory to write per-host SHA-256 digests of the
      loaded tree to (one `host_<idx>.json` per process); mutually exclusive
      with `reference_digests_path`.
    reference_digests_path: Directory of previously-captured per-host digests to
      verify the loaded tree against; each host checks its own file, and a
      mismatch or a missing or empty file fails the run; mutually exclusive with
      `capture_digests_path`.
    verify_against_source: Whether to check every addressable shard of the
      loaded tree against the bytes an independent reader (`st_format`) reads
      from the files, and that the loaded tensor names are exactly the sharding
      config's (or, without one, every tensor in the files). Reads the whole
      checkpoint again after the timed load. Disabled on SimDevice because
      compiled operations can fabricate data.
    drop_page_cache: Whether to advise the OS to drop the checkpoint's local
      files from its page cache (`posix_fadvise(DONTNEED)`) before each repeat,
      failing if the request is unsupported. FUSE may ignore the advice.
    use_load_and_broadcast: Whether to load on one replica and broadcast to the
      others instead of every replica reading from storage.
    restore_concurrent_gb: Cap on concurrent read bytes (in GiB); `None` leaves
      the Orbax default.
    safetensors_max_over_read_ratio: Override for
      `SafetensorsOptions.max_over_read_ratio`. Bounds per-host cluster egress
      on strided shardings (inner-dim TP, HSDP). Sweep as `[2.0, 3.0, 4.0]` on a
      TP variant to measure the read-count vs over-read tradeoff. `None`
      (default) uses the loader's default (currently 2.0). In-flight read bytes
      are bounded by `restore_concurrent_gb` (shared with the rest of restore).
    safetensors_read_chunk_mb: Override for
      `SafetensorsOptions.read_chunk_bytes`, in MiB. Coalesced blocks are split
      at this size into concurrent ranged reads; sweep as `[64, 128, 512]` to
      measure the request-count vs read-parallelism tradeoff on a given storage
      backend. `None` (default) uses the loader's default (currently 128 MiB).
    metric_rss_peak_enabled: Sample host RSS while loading.
    metric_tracemalloc_enabled: Whether to capture the tracemalloc metric
      (opt-in because its per-allocation snapshots are expensive).
  """

  checkpoint_path: str | None = None
  sharding_config_path: str | None = None
  capture_digests_path: str | None = None
  reference_digests_path: str | None = None
  verify_against_source: bool = False
  drop_page_cache: bool = False
  use_load_and_broadcast: bool | list[bool] = False
  restore_concurrent_gb: int | None | list[int | None] = None
  safetensors_max_over_read_ratio: float | None | list[float | None] = None
  safetensors_read_chunk_mb: int | None | list[int | None] = None
  enable_xprof: bool = False

  def is_valid(self) -> bool:
    if self.capture_digests_path and self.reference_digests_path:
      raise ValueError("Capture and reference digests are mutually exclusive.")
    if self.checkpoint_path is None:
      return False
    return super().is_valid()

  @property
  def context(self) -> ocp.Context:
    ctx = ocp.Context(
        checkpoint_layout=ocp.options.CheckpointLayout.SAFETENSORS,
        safetensors_options=ocp.options.SafetensorsOptions(
            max_over_read_ratio=self.safetensors_max_over_read_ratio,  # pyrefly: ignore[bad-argument-type]
            read_chunk_bytes=(
                self.safetensors_read_chunk_mb * 1024**2  # pyrefly: ignore[bad-argument-type]
                if self.safetensors_read_chunk_mb is not None
                else None
            ),
        ),
    )
    # TODO(b/519204863): Fix type hint for args like list[T] | T
    ctx.array.loading.use_load_and_broadcast = self.use_load_and_broadcast  # pyrefly: ignore[bad-assignment]
    ctx.memory.read_concurrent_bytes = (
        self.restore_concurrent_gb * 1024**3  # pyrefly: ignore[bad-assignment]
        if self.restore_concurrent_gb is not None
        else None
    )
    return ctx


def _replicated_abstract_state(metadata: Any) -> Any:
  """Builds an abstract state with every leaf replicated across local devices.

  Used when no `sharding_config_path` is supplied — convenient for inner-loop
  smoke against tiny fixtures where no real sharding decision needs to be made.
  Leaf shapes and dtypes come from the safetensors header via `ocp.metadata()`.

  Args:
    metadata: The checkpoint metadata pytree (shapes + dtypes per leaf).

  Returns:
    An abstract state pytree with every leaf replicated across local devices.
  """
  mesh = jax.sharding.Mesh(jax.devices(), ("data",))
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  return jax.tree.map(
      lambda x: jax.ShapeDtypeStruct(
          shape=x.shape, dtype=x.dtype, sharding=replicated
      ),
      metadata,
  )


def _drop_page_cache(checkpoint_path: epath.Path) -> int:
  """Advises the OS to drop a checkpoint's local files from its page cache.

  `POSIX_FADV_DONTNEED` drops only clean pages, and FUSE mounts may ignore it,
  so this returns how many files were advised, not how many bytes left memory.

  Args:
    checkpoint_path: A `.safetensors` file or a directory of them.

  Returns:
    The number of files advised. This does not prove a cold cache.
  """
  if not hasattr(os, "posix_fadvise"):
    raise ValueError("Page cache advice requires posix_fadvise.")
  advised = 0
  for path in st_format.files(checkpoint_path):
    if "://" in str(path):
      raise ValueError("Page cache advice requires local files.")
    with open(os.fspath(path), "rb") as f:
      os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    advised += 1
  if not advised:
    raise ValueError("No SafeTensors files to evict.")
  logging.info(
      "Advised the OS to drop %d file(s) of %s from the page cache.",
      advised,
      checkpoint_path,
  )
  return advised


def _verify_against_source(
    checkpoint_path: epath.Path,
    restored: dict[str, Any],
    requested: Iterable[str] | None,
) -> None:
  """Checks the loaded tree against an independent read of the files.

  Args:
    checkpoint_path: The checkpoint that was loaded.
    restored: The loaded flat dict of tensor name to array.
    requested: The tensor names the load was asked for (the sharding config's),
      or None to expect every tensor `st_format` finds in the files. Without a
      sharding config the load's abstract tree comes from the loader's own
      metadata, so it cannot tell whether the loader dropped a tensor.

  Raises:
    AssertionError: If the loaded names differ from the expected ones, a
      requested tensor is not in the files, or a shard's dtype, shape or bytes
      differ from the file's.
  """
  sources = set()
  for path in st_format.files(checkpoint_path):
    header, data_start = st_format.read_header(path)
    # Reuse one payload handle per file, including on remote filesystems.
    with path.open("rb") as stream:
      for name, info in header.items():
        if name == "__metadata__":
          continue
        if name in sources:
          raise AssertionError(f"Duplicate source tensor: {name}")
        sources.add(name)
        if name in restored:
          _check_shards(
              name,
              restored[name],
              st_format.read_from_stream(stream, info, data_start),
          )
  want_names = sources if requested is None else set(requested)
  got_names = set(restored)
  if want_names != got_names:
    raise AssertionError(
        "Loaded tensors differ from the expected ones; missing:"
        f" {sorted(want_names - got_names)[:20]}, unexpected:"
        f" {sorted(got_names - want_names)[:20]}."
    )
  not_in_files = sorted(want_names - sources)
  if not_in_files:
    raise AssertionError(
        f"Loaded tensors are not in the checkpoint: {not_in_files[:20]}."
    )
  if not want_names:
    raise AssertionError("No tensors to verify.")
  logging.info("verify_against_source: %d tensors match.", len(restored))


def _check_shards(name: str, leaf: Any, expected: np.ndarray) -> None:
  """Checks global shape and the exact bytes of every addressable shard."""
  if leaf.shape != expected.shape:
    raise AssertionError(f"{name}: got {leaf.shape}, want {expected.shape}")
  shards = getattr(leaf, "addressable_shards", None)
  pieces = (
      ((s.index, np.asarray(s.data)) for s in shards)
      if shards is not None
      else [((), np.asarray(leaf))]
  )
  for index, actual in pieces:
    want = expected[index]
    if (
        actual.dtype != want.dtype
        or actual.shape != want.shape
        or actual.tobytes() != want.tobytes()
    ):
      raise AssertionError(
          f"{name}[{index}]: expected byte-exact {want.dtype}{want.shape},"
          f" got {actual.dtype}{actual.shape}."
      )


@benchmarks_core.benchmark_options(SafetensorLoadBenchmarkOptions)
class SafetensorLoadBenchmark(benchmarks_core.BenchmarksGenerator):
  """Loads a safetensors checkpoint from disk with the sharding-driven path.

  Built for A/B comparison: capture a baseline against one build of orbax,
  re-run against another, compare. Optional per-host digests carry correctness
  so verification works without a reference copy in memory.
  """

  def test_fn(
      self, context: benchmarks_core.TestContext
  ) -> benchmarks_core.TestResult:
    metrics = metric_lib.Metrics()
    assert (
        context.pytree is None
    ), "SafetensorLoadBenchmark does not generate a pytree; it loads one."
    options = context.options
    assert isinstance(options, SafetensorLoadBenchmarkOptions)
    logging.info("Benchmark options: %s", pprint.pformat(options))

    # The loader self-reports its per-host reads via `jax.monitoring`, so they
    # arrive with the default `jax_monitoring` collector.
    if (
        options.verify_against_source
        or options.capture_digests_path
        or options.reference_digests_path
    ) and backends.is_simdevice():
      raise ValueError("Cannot verify tensor values on SimDevice.")
    metrics_to_measure = metric_lib.get_metrics_to_measure(options)
    assert options.checkpoint_path is not None
    checkpoint_path = epath.Path(options.checkpoint_path)
    load_trace = context.trace_path("load")

    if options.drop_page_cache:
      advised = _drop_page_cache(checkpoint_path)
      metrics.results["load::6_io/page_cache_files_advised"] = (
          advised,
          "count",
      )
    with ocp.Context(context=options.context):
      with metrics.measure("metadata", ["time"]):
        metadata = ocp.metadata(checkpoint_path)
      if options.sharding_config_path:
        abstract_pytree = (
            checkpoint_generation.get_abstract_state_from_sharding_config(
                epath.Path(options.sharding_config_path),
                metadata.metadata,
                devices=jax.devices(),
                mesh=context.mesh,
            )
        )
      else:
        abstract_pytree = _replicated_abstract_state(metadata.metadata)

      xprof_session = contextlib.nullcontext()

      if load_trace is not None:
        jax.profiler.start_trace(str(load_trace))
      with xprof_session as url:
        if url:
          logging.info("XProf Session URL: %s", url)
          print(f"\n[XPROF] Session URL: {url}\n")
        with metrics.measure("load", metrics_to_measure):
          restored_pytree = ocp.load(
              checkpoint_path, abstract_state=abstract_pytree
          )
          jax.block_until_ready(restored_pytree)
      if load_trace is not None:
        jax.profiler.stop_trace()

    try:
      metric_lib.record_wasted_memory_metrics(
          metrics,
          "load",
          local_shard_bytes=pytree_utils.local_addressable_shard_bytes(
              restored_pytree
          ),
      )
      if options.capture_digests_path:
        pytree_utils.write_host_digests(
            options.capture_digests_path, restored_pytree
        )
      elif options.reference_digests_path:
        pytree_utils.check_host_digests(
            options.reference_digests_path, restored_pytree
        )
      if options.verify_against_source:
        _verify_against_source(
            checkpoint_path,
            restored_pytree,
            abstract_pytree if options.sharding_config_path else None,
        )
    finally:
      pytree_utils.clear_pytree(restored_pytree)
    # Inventory the checkpoint we loaded (not the empty per-run dir the
    # framework would otherwise scan) so the card's on-disk size — and the
    # per-host bytes-read sharding check against it — are real. Primary only:
    # the result is suite-level and a parallel walk would race.
    checkpoint_inventory = None
    if jax.process_index() == 0:
      checkpoint_inventory = inventory_lib.scan_checkpoint(checkpoint_path)
    return benchmarks_core.TestResult(
        metrics=metrics, inventory=checkpoint_inventory
    )
