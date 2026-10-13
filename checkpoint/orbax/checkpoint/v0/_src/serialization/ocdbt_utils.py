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

"""OCDBT utilities for Orbax checkpointing."""

import asyncio
import itertools
import re
import threading
import time
from typing import Any, Optional, Union

from absl import logging
from etils import epath
from jax import monitoring as jax_monitoring
from orbax.checkpoint.v0._src.multihost import multihost
from orbax.checkpoint.v0._src.serialization import ocdbt_process_spec
from orbax.checkpoint.v0._src.serialization import tensorstore_utils as ts_utils
import tensorstore as ts


# Optional separator `(?:^|/)` so a bare top-level leaf (empty param name '')
# parses correctly: its keys are prefix-less (`.zarray`, `0`, …) rather
# than `name/.zarray`, `name/0`. Both strip to the empty param name ''.
_SHARDING_SUFFIX_RE = r'(?:^|/)\d+(\.\d+)*$'
_ZARR_META_SUFFIX_RE = re.compile(r'(?:^|/)(?:\.zarray|zarr\.json)$')
_ZARR2_CHUNK_SUFFIX_RE = re.compile(_SHARDING_SUFFIX_RE)
_CHUNK_SUFFIX_RE = re.compile(r'\d+(?:\.\d+)*')
_ZARR3_CHUNK_SUFFIX_RE = re.compile(r'(?:^|/)c(?:/\d+)*$')
_ZARR2_REL_CHUNK_RE = re.compile(r'\d+(?:[./]\d+)*')
_ZARR3_REL_CHUNK_RE = re.compile(r'c(?:/\d+)*')


async def _validate_params(
    ts_kv_store: ts.KvStore,
    use_zarr3: bool,
) -> None:
  """Validates the params present in tensorstore KvStore.

  Supports zarr2.

  NOTE: Support for zarr3 will be added later.

  Args:
    ts_kv_store: Open kvstore to validate, with transaction if applicable.
    use_zarr3: If True, use zarr3 driver, otherwise, use zarr driver.
  """
  # TODO: b/362328389 - Add support for zarr3.
  if use_zarr3:
    logging.info(
        'Param validation support for Zarr3 will be added later (b/362328389).'
    )
    return

  raw_ts_params = await ts_kv_store.list()
  if not raw_ts_params:
    # TODO: b/361090820 - Raise error once we confirm that Bennu writing empty
    # states is a bug.
    # e.g. //learning/deepmind/jax/roc/formats/roc_orbax:roc_orbax_test
    logging.info(
        'Skipping param validation: No params found in TensorStore'
        ' KvStore: %s.',
        ts_kv_store,
    )
    return

  process_index = multihost.process_index()
  current_thread_name = threading.current_thread().name
  is_vlog_on = logging.vlog_is_on(1)
  chunk_fullmatch = _CHUNK_SUFFIX_RE.fullmatch
  # [a/.zarray, a/0, b.zarray, b/0.0, b/0.1, c/0, d/.zarray] -> {a, b, d}
  with_zarray = set()
  # [a/.zarray, a/0, b.zarray, b/0.0, b/0.1, c/0, d/.zarray] -> {a, b, c}
  without_zarray = set()
  for raw_param in raw_ts_params:
    ts_param = raw_param.decode('utf-8')
    if is_vlog_on:
      logging.vlog(
          1,
          '[process=%s][thread=%s] Validating raw param: %s',
          process_index,
          current_thread_name,
          ts_param,
      )
    # Classify params as either having a .zarray suffix or not.
    # For a bare leaf (`.zarray`), `head` is `''`. For a container
    # (`a/.zarray`), `head` is `'a'`.
    head, _, tail = ts_param.rpartition('/')
    if tail == '.zarray':
      with_zarray.add(head)
      if is_vlog_on:
        logging.vlog(
            1,
            '[process=%s][thread=%s] Collecting param with .zarray: %s',
            process_index,
            current_thread_name,
            head,
        )
    else:
      # Extract parameter name from data chunks. For a bare leaf chunk (`0`),
      # `head` is `''` and `tail` matches `_CHUNK_SUFFIX_RE`. For a container
      # chunk (`a/0`), `head` is `'a'`.
      name = head if chunk_fullmatch(tail) else ts_param
      without_zarray.add(name)
      if is_vlog_on:
        logging.vlog(
            1,
            '[process=%s][thread=%s] Collecting param without .zarray: %s',
            process_index,
            current_thread_name,
            name,
        )

  unique = with_zarray | without_zarray
  if is_vlog_on:
    logging.vlog(
        1,
        '[process=%s][thread=%s] Validating params in TensorStore KvStore.',
        process_index,
        current_thread_name,
    )
  missing_params = unique - without_zarray
  if missing_params:
    formatted_missing_params = ' \n'.join(sorted(missing_params))
    raise ValueError(
        f'Save failed: {len(missing_params)}/{len(unique)} params are missing'
        f' in checkpoint:\n{formatted_missing_params}.\nTensorstore KvStore:'
        f' {ts_kv_store}.'
    )
  missing_zarrays = unique - with_zarray
  if missing_zarrays:
    formatted_missing_zarrays = ' \n'.join(sorted(missing_zarrays))
    raise ValueError(
        f'Save failed: {len(missing_zarrays)}/{len(unique)} params are missing'
        f' .zarray in checkpoint:\n{formatted_missing_zarrays}.\nTensorstore'
        f' KvStore: {ts_kv_store}.'
    )


async def merge_ocdbt_per_process_files(
    directory: epath.Path,
    ts_context: ts.Context,
    use_zarr3: bool,
    enable_validation: bool = True,
    *,
    store_ocdbt_metadata_and_values_separately: bool = False,
    temporary_metadata_context: (
        ts_utils.OcdbtTemporaryMetadataContext | None
    ) = None,
):
  """Merges OCDBT files written to per-process subdirectories.

  With Tensorstore's OCDBT format, arrays are initially written to per-process
  subdirectories, depending on which host is doing the writing. This function
  can be called to merge the per-process files into a global key-value store.

  The persistent per-process subdirectories under `directory` are not and
  should not be deleted - the global kvstore continues to reference value files
  in them (whereas `temporary_metadata_context.path`, if used, may be deleted
  once merging completes).

  NOTE: If no suitable subdirs with OCDBT checkpoints are found, this function
  does not raise any error and no merged checkpoint is created.

  Args:
    directory: checkpoint location.
    ts_context: Tensorstore context.
    use_zarr3: If True, use zarr3 driver, otherwise, use zarr driver for params
      validation.
    enable_validation: If True, validate params after merging. May have a
      performance impact.
    store_ocdbt_metadata_and_values_separately: Whether to store OCDBT metadata
      and values separately.
    temporary_metadata_context: If `None` (default), merges per-process OCDBT
      metadata already committed to persistent subdirectories under `directory`
      (written without `OcdbtTemporaryMetadataContext` or committed via
      `commit_temporary_ocdbt_metadata` with `process_spec=None`). If provided,
      merges directly from a consolidated temporary directory; the context
      passed here must have `process_spec=None`, and the per-process writes
      must have set `OcdbtTemporaryMetadataContext.process_spec` (do not set
      `process_spec` during writes unless using this direct-merge route).
  """
  if (
      temporary_metadata_context is not None
      and temporary_metadata_context.process_spec is not None
  ):
    raise ValueError(
        'OCDBT merge mode does not support per-process temporary metadata'
        ' context; pass an OcdbtTemporaryMetadataContext without process_spec'
        ' to merge_ocdbt_per_process_files.'
    )
  start_time = time.time()
  process_dirs_root = (
      temporary_metadata_context.path
      if temporary_metadata_context is not None
      else directory
  )
  process_specs = [
      ocdbt_process_spec.OcdbtProcessSpec.parse(process_dir.name)
      for process_dir in sorted(
          process_dirs_root.glob(f'{ocdbt_process_spec.PROCESS_PREFIX}*')
      )
  ]
  if not process_specs:  # No per-process OCDBT checkpoint found!
    logging.warning(
        '[process=%s][thread=%s] Skipping merge of OCDBT checkpoints: No'
        ' per-process OCDBT checkpoint subdirs found in %s, ',
        multihost.process_index(),
        threading.current_thread().name,
        process_dirs_root,
    )
    return

  merge_write_options = ts_utils.OcdbtKvStoreWriteOptions(
      mode=ts_utils.OcdbtWriteMode.MERGE,
      store_ocdbt_metadata_and_values_separately=(
          store_ocdbt_metadata_and_values_separately
      ),
  )

  def _open_merge_kvstore(
      process_spec: ocdbt_process_spec.OcdbtProcessSpec | None = None,
  ):
    kvstore_tspec = ts_utils.build_kvstore_tspec(
        directory.as_posix(),
        use_ocdbt=True,
        ocdbt_process_spec=process_spec,
        ocdbt_write_options=merge_write_options,
        ocdbt_temporary_metadata_context=temporary_metadata_context,
    )
    logging.vlog(
        1,
        'merge_kvstore_tspec (process=%s): %s',
        process_spec,
        kvstore_tspec,
    )
    return ts_utils.open_kv_store(kvstore_tspec, ts_context)

  *children, parent = await asyncio.gather(
      *(_open_merge_kvstore(spec) for spec in process_specs),
      _open_merge_kvstore(),
  )
  txn = ts.Transaction(atomic=True)
  await asyncio.gather(*(
      child.experimental_copy_range_to(parent.with_transaction(txn))
      for child in children
  ))

  # Validate merged params.
  if enable_validation:
    await _validate_params(parent.with_transaction(txn), use_zarr3=use_zarr3)
  await txn.commit_async()

  duration_secs = time.time() - start_time
  logging.info(
      'Merged %d TensorStore OCDBT files under directory %s in %.2fs.',
      len(children),
      directory,
      duration_secs,
  )
  jax_monitoring.record_event_duration_secs(
      '/jax/orbax/write/merge_ocdbt_per_process_files_secs',
      duration_secs,
  )


async def commit_temporary_ocdbt_metadata(
    persistent_path: epath.Path,
    temporary_metadata_context: ts_utils.OcdbtTemporaryMetadataContext,
    ts_context: ts.Context,
    *,
    store_ocdbt_metadata_and_values_separately: bool = False,
) -> None:
  """Commits temporary OCDBT metadata to the persistent metadata directory.

  Only supported when `temporary_metadata_context.process_spec` is `None` (the
  commit-via-persistent-storage route). When `process_spec` was set during
  writes for direct merging, use `merge_ocdbt_per_process_files` instead.

  Args:
    persistent_path: Target persistent directory (e.g., per-process directory).
    temporary_metadata_context: Context with `process_spec=None` pointing to the
      temporary metadata directory used during writes.
    ts_context: Tensorstore context.
    store_ocdbt_metadata_and_values_separately: Whether to store OCDBT metadata
      and values separately.
  """
  target_kvstore_tspec = ts_utils.build_kvstore_tspec(
      persistent_path.as_posix(),
      use_ocdbt=True,
      ocdbt_write_options=ts_utils.OcdbtKvStoreWriteOptions(
          mode=ts_utils.OcdbtWriteMode.COMMIT_TEMPORARY,
          store_ocdbt_metadata_and_values_separately=(
              store_ocdbt_metadata_and_values_separately
          ),
      ),
      ocdbt_temporary_metadata_context=temporary_metadata_context,
  )
  source_kvstore_tspec = ts_utils.build_kvstore_tspec(
      persistent_path.as_posix(),
      use_ocdbt=True,
      ocdbt_temporary_metadata_context=temporary_metadata_context,
  )
  target_kvstore, source_kvstore = await asyncio.gather(
      ts_utils.open_kv_store(target_kvstore_tspec, ts_context),
      ts_utils.open_kv_store(source_kvstore_tspec, ts_context),
  )

  txn = ts.Transaction(atomic=True)
  await source_kvstore.experimental_copy_range_to(
      target_kvstore.with_transaction(txn)
  )
  await txn.commit_async()


def get_process_index_for_subdir(
    use_ocdbt: bool,
    override_ocdbt_process_id: Optional[str] = None,
) -> Optional[Union[int, str]]:
  """If OCDBT + merge feature is in use, returns a process index."""
  if use_ocdbt:
    return override_ocdbt_process_id or multihost.process_index()
  else:
    return None


def _decode(raw: bytes | None) -> str:
  """Decodes an OCDBT key fragment, tolerating missing or non-UTF-8 bytes."""
  # `ts.ocdbt.dump` returns keys as bytes; decode for str prefix/regex matching.
  return (raw or b'').decode('utf-8', errors='replace')


def _entry_byte_size(entry: dict[str, Any]) -> int:
  """Returns the byte length of an OCDBT leaf B-tree entry."""
  if (inline := entry.get('inline_value')) is not None:
    # Data is stored inline in the B-tree node, return its length.
    return len(inline)
  # Indirect values are formatted as `<file_id>:<offset>:<length>`.
  length = str(entry.get('indirect_value', '')).rsplit(':', 1)[-1]
  return int(length) if length.isdigit() else 0


async def _collect_ocdbt_node_entries(
    base_kv: ts.KvStore,
    location: str,
    context: ts.Context,
    prefix: str = '',
) -> list[tuple[str, dict[str, Any]]]:
  """Recursively collects `(full_key, entry)` from an OCDBT B-tree node."""
  node = await ts.ocdbt.dump(base_kv, node=location, context=context)
  entries = node.get('entries') or []
  if not node.get('height', 0):
    return [(prefix + _decode(entry.get('key')), entry) for entry in entries]
  child_lists = await asyncio.gather(*(
      _collect_ocdbt_node_entries(
          base_kv,
          entry['location'],
          context,
          prefix + _decode(entry.get('subtree_common_prefix')),
      )
      for entry in entries
      if 'location' in entry
  ))
  return list(itertools.chain.from_iterable(child_lists))


def _resolve_ocdbt_tensor_name(
    key: str,
    meta_names: set[str],
    rel_chunk_re: re.Pattern[str],
    fallback_chunk_re: re.Pattern[str],
) -> str | None:
  """Maps an OCDBT B-tree key to its owning tensor name, or None."""
  if _ZARR_META_SUFFIX_RE.search(key):
    return _ZARR_META_SUFFIX_RE.sub('', key)
  sep_idx = len(key)
  while (sep_idx := key.rfind('/', 0, sep_idx)) != -1:
    candidate = key[:sep_idx]
    if candidate in meta_names and rel_chunk_re.fullmatch(key[sep_idx + 1 :]):
      return candidate
  if '' in meta_names and rel_chunk_re.fullmatch(key):
    return ''
  if fallback_chunk_re.search(key):
    return fallback_chunk_re.sub('', key)
  return None


async def get_tensor_raw_bytes(directory: epath.Path) -> dict[str, int]:
  """Sums on-disk bytes per tensor from the OCDBT B-tree.

  Parses the OCDBT `manifest.ocdbt` and walks its B-tree index to read the
  on-disk raw (possibly compressed) size of every key. Chunk and `.zarray` /
  `zarr.json` key sizes are summed per tensor; metadata contents are not parsed
  here (see `StorageMetadata.zarr_metadata`).

  Args:
    directory: Directory containing an OCDBT `manifest.ocdbt`.

  Returns:
    Mapping from tensor name (`"."`-separated) to raw stored bytes; empty if
    the B-tree cannot be read.
  """
  ctx = ts_utils.get_ts_context(use_ocdbt=True)
  base_tspec = ts_utils.build_kvstore_tspec(
      directory.as_posix(), use_ocdbt=False
  )
  try:
    base_kv = await ts_utils.open_kv_store(base_tspec, ctx)
    manifest = await ts.ocdbt.dump(base_kv, context=ctx)
    versions = manifest.get('versions') or [{}]
    if not (root_loc := (versions[-1].get('root') or {}).get('location')):
      return {}
    entries = await _collect_ocdbt_node_entries(base_kv, root_loc, ctx)
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.warning('Failed to read OCDBT metadata at %s: %s', directory, e)
    return {}

  # Determine if it's using zarr2 or zarr3.
  is_zarr3 = any(key.rsplit('/', 1)[-1] == 'zarr.json' for key, _ in entries)
  chunk_re = _ZARR3_CHUNK_SUFFIX_RE if is_zarr3 else _ZARR2_CHUNK_SUFFIX_RE
  rel_chunk_re = _ZARR3_REL_CHUNK_RE if is_zarr3 else _ZARR2_REL_CHUNK_RE
  meta_names = {
      _ZARR_META_SUFFIX_RE.sub('', key)
      for key, _ in entries
      if _ZARR_META_SUFFIX_RE.search(key)
  }
  result: dict[str, int] = {}

  # Iterate over all entries in the OCDBT B-tree to determine ondisk size.
  for key, entry in entries:
    name = _resolve_ocdbt_tensor_name(key, meta_names, rel_chunk_re, chunk_re)
    if name is not None:
      result[name] = result.get(name, 0) + _entry_byte_size(entry)
  return result
