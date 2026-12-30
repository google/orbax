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

"""Multihost utilities for benchmarks."""

import json
import sys
import threading
from typing import Any

from absl import logging
from orbax.checkpoint._src.multihost import multihost

# Broadcast KV prefixes created by rank 0 awaiting deletion on the next
# barrier or at suite end (avoids a second barrier on every broadcast call).
_pending_broadcast_prefixes: list[str] = []


def _torch_dist() -> Any | None:
  """Returns `torch.distributed` only if already imported and initialized."""
  dist = sys.modules.get("torch.distributed")
  if dist is not None and dist.is_initialized():
    return dist
  return None


def get_process_index() -> int:
  """Returns process index from torch if initialized, else from multihost."""
  dist = _torch_dist()
  if dist is not None:
    return dist.get_rank()
  return multihost.process_index()


def sync_global_processes(
    name: str,
) -> None:
  """Syncs global processes using torch if initialized, else multihost."""
  dist = _torch_dist()
  if dist is not None:
    logging.vlog(
        1,
        "[process=%s][thread=%s] sync_global_processes with torch barrier: %s",
        dist.get_rank(),
        threading.current_thread().name,
        name,
    )
    dist.barrier()
    return
  multihost.sync_global_processes(name)


def gather_on_primary(name: str, value: Any) -> list[Any] | None:
  """Collects every process's JSON-serializable `value` on process 0.

  Collective: every process must call it with the same `name`, which must be
  unique in the job. Each process stores its value in the jax.distributed
  key-value store and waits at barrier `name`; then process 0 alone reads all
  values with one directory read. No process blocks on a key, since many such
  calls at once (one per process) can overload the coordination service.

  Args:
    name: Names the exchange and its barrier.
    value: This process's JSON-serializable value.

  Returns:
    On process 0, every process's value in process order; elsewhere, None.
  """
  if multihost.process_count() == 1:
    return [value]
  client = multihost.get_jax_distributed_client()
  prefix = f"benchmark_gather/{name}"
  client.key_value_set(f"{prefix}/{get_process_index()}", json.dumps(value))
  sync_global_processes(name)
  if get_process_index() != 0:
    return None
  values = {
      int(key.rsplit("/", 1)[1]): json.loads(v)
      for key, v in client.key_value_dir_get(prefix)
  }
  client.key_value_delete(prefix)
  return [values[i] for i in sorted(values)]


def cleanup_broadcasts() -> None:
  """Deletes any deferred KV-store broadcast keys on process 0.

  Call after a global barrier (e.g. `test_suite:run_end`) when all ranks have
  finished reading prior broadcast payloads.
  """
  if not _pending_broadcast_prefixes:
    return
  if multihost.process_count() == 1 or get_process_index() != 0:
    _pending_broadcast_prefixes.clear()
    return
  client = multihost.get_jax_distributed_client()
  while _pending_broadcast_prefixes:
    prefix = _pending_broadcast_prefixes.pop(0)
    try:
      client.key_value_delete(prefix)
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.warning("Could not delete broadcast key %s: %s", prefix, e)


def broadcast_from_primary(name: str, value: Any) -> Any:
  """Broadcasts a JSON-serializable `value` from process 0 to every process.

  Uses torch.distributed when already initialized, otherwise uses the
  jax.distributed key-value store with a single barrier per call (NOT a device
  collective, so it works on CPU, GPU, TPU, and SimDevice without XLA
  compilation or SimDevice buffer fabrication). Prior broadcast keys are
  deleted lazily on the next call (once all ranks have moved past the prior
  barrier) or via `cleanup_broadcasts()` after `test_suite:run_end`.

  Collective: every process must call with the same unique `name`.

  Args:
    name: Unique broadcast tag matching across all processes.
    value: JSON-serializable payload supplied by process 0.

  Returns:
    The value broadcast from process 0.

  Raises:
    RuntimeError: If process 0 did not publish the expected key.
  """
  dist = _torch_dist()
  if dist is not None:
    obj = [value if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(obj, src=0)
    return obj[0]

  if multihost.process_count() == 1:
    return value

  client = multihost.get_jax_distributed_client()
  prefix = f"benchmark_broadcast/{name}"
  key = f"{prefix}/0"
  is_primary = get_process_index() == 0
  if is_primary:
    client.key_value_set(key, json.dumps(value))
  sync_global_processes(f"{name}:set")
  if is_primary:
    # Reaching this barrier guarantees all ranks finished reading earlier keys.
    cleanup_broadcasts()
    _pending_broadcast_prefixes.append(prefix)
    return value
  entries = dict(client.key_value_dir_get(prefix))
  if key not in entries:
    raise RuntimeError(
        f"broadcast_from_primary({name!r}) missing key {key!r} from rank 0."
    )
  return json.loads(entries[key])
