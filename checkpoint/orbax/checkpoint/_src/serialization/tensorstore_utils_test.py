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

import functools
import math
import os
import tempfile
from typing import Any
import unittest

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from etils import epath
import numpy as np
from orbax.checkpoint._src.arrays import subchunking
from orbax.checkpoint._src.arrays import types
from orbax.checkpoint._src.metadata import value as value_metadata
from orbax.checkpoint._src.serialization import tensorstore_utils as ts_utils
from orbax.checkpoint._src.serialization import types as serialization_types
import tensorstore as ts


GIB = 1024**3


class AddOcdbtWriteOptionsTest(parameterized.TestCase):

  def test_ocdbt_target_data_file_size_none(self):
    kvstore_tspec = {}
    ts_utils._add_ocdbt_write_options(kvstore_tspec, target_data_file_size=None)
    self.assertIn('target_data_file_size', kvstore_tspec)
    self.assertEqual(
        kvstore_tspec['target_data_file_size'],
        ts_utils._DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE,
    )

  def test_ocdbt_target_data_file_size_none_is_default(self):
    kvstore_tspec = {}
    ts_utils._add_ocdbt_write_options(kvstore_tspec)
    self.assertIn('target_data_file_size', kvstore_tspec)
    self.assertEqual(
        kvstore_tspec['target_data_file_size'],
        ts_utils._DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE,
    )

  def test_ocdbt_target_data_file_size_rejects_negative_value(self):
    with self.assertRaises(ValueError):
      ts_utils._add_ocdbt_write_options({}, target_data_file_size=-13)

  @parameterized.product(target_data_file_size=[0, 1024**3])
  def test_ocdbt_target_data_file_size_sets_value(
      self,
      target_data_file_size: int,
  ):
    kvstore_tspec = {}
    ts_utils._add_ocdbt_write_options(
        kvstore_tspec, target_data_file_size=target_data_file_size
    )
    self.assertEqual(
        kvstore_tspec['target_data_file_size'], target_data_file_size
    )


class GetBackendOcdbtTargetDataFileSizeTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='none_spec',
          kvstore_spec=None,
          expected_size=ts_utils._DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE,
      ),
      dict(
          testcase_name='base_is_gcs_str',
          kvstore_spec={'base': 'gs://bucket/path'},
          expected_size=ts_utils._GCS_OCDBT_TARGET_DATA_FILE_SIZE,
      ),
      dict(
          testcase_name='base_is_local_str',
          kvstore_spec={'base': '/tmp/path'},
          expected_size=ts_utils._DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE,
      ),
      dict(
          testcase_name='base_is_gcs_driver_dict',
          kvstore_spec={'base': {'driver': 'gcs', 'bucket': 'bucket'}},
          expected_size=ts_utils._GCS_OCDBT_TARGET_DATA_FILE_SIZE,
      ),
      dict(
          testcase_name='base_is_gcs_grpc_driver_dict',
          kvstore_spec={'base': {'driver': 'gcs_grpc', 'bucket': 'bucket'}},
          expected_size=ts_utils._GCS_OCDBT_TARGET_DATA_FILE_SIZE,
      ),
      dict(
          testcase_name='base_is_dict_with_gcs_path',
          kvstore_spec={'base': {'driver': 'file', 'path': 'gs://bucket/path'}},
          expected_size=ts_utils._GCS_OCDBT_TARGET_DATA_FILE_SIZE,
      ),
      dict(
          testcase_name='base_is_dict_with_local_path',
          kvstore_spec={'base': {'driver': 'file', 'path': '/tmp/path'}},
          expected_size=ts_utils._DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE,
      ),
      dict(
          testcase_name='spec_without_base',
          kvstore_spec={},
          expected_size=ts_utils._DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE,
      ),
  )
  def test_get_backend_ocdbt_target_data_file_size(
      self,
      kvstore_spec: ts_utils.JsonSpec | None,
      expected_size: int,
  ):
    self.assertEqual(
        ts_utils._get_backend_ocdbt_target_data_file_size(kvstore_spec),
        expected_size,
    )


class BuildZarrShardAndChunkMetadataTest(parameterized.TestCase):

  @parameterized.product(use_zarr3=(True, False))
  def test_build_zarr_shard_and_chunk_metadata_without_compression(
      self,
      use_zarr3: bool,
  ):
    shape = (10, 6, 32)
    chunk_shape = (5, 6, 8)
    metadata, algo, level = ts_utils._build_zarr_shard_and_chunk_metadata(
        global_shape=shape,
        shard_shape=chunk_shape,
        compression_spec=ts_utils.NoCompression(),
        use_zarr3=use_zarr3,
        chunk_shape=chunk_shape,
    )
    self.assertEqual(algo, 'none')
    self.assertIsNone(level)
    self.assertEqual(metadata['shape'], shape)
    if not use_zarr3:
      self.assertEqual(metadata['chunks'], chunk_shape)
      self.assertIsNone(metadata['compressor'])
    else:
      self.assertEqual(
          metadata['chunk_grid']['configuration']['chunk_shape'], chunk_shape
      )
      codecs = metadata['codecs'][0]['configuration']['codecs']
      codec_names = [c['name'] for c in codecs]
      self.assertNotIn('zstd', codec_names)

  @parameterized.product(
      use_zarr3=(True, False),
      compression_spec=(
          None,
          ts_utils.ZstdCompression(),
          ts_utils.ZstdCompression(level=-1),
          ts_utils.ZstdCompression(level=0),
          ts_utils.ZstdCompression(level=5),
      ),
  )
  def test_build_zarr_shard_and_chunk_metadata_with_compression(
      self,
      use_zarr3: bool,
      compression_spec: ts_utils.ZstdCompression | None,
  ):
    shape = (10, 6, 32)
    chunk_shape = (5, 6, 8)
    kwargs = {}
    if compression_spec is not None:
      kwargs['compression_spec'] = compression_spec
    metadata, algo, level = ts_utils._build_zarr_shard_and_chunk_metadata(
        global_shape=shape,
        shard_shape=chunk_shape,
        use_zarr3=use_zarr3,
        chunk_shape=chunk_shape,
        **kwargs,
    )
    expected_level = (
        (3 if use_zarr3 else 1)
        if (compression_spec is None or compression_spec.level is None)
        else compression_spec.level
    )
    self.assertEqual(algo, 'zstd')
    self.assertEqual(level, expected_level)
    self.assertEqual(metadata['shape'], shape)
    if not use_zarr3:
      self.assertEqual(metadata['chunks'], chunk_shape)
      self.assertEqual(
          metadata['compressor'], {'id': 'zstd', 'level': expected_level}
      )
    else:
      self.assertEqual(
          metadata['chunk_grid']['configuration']['chunk_shape'], chunk_shape
      )
      codecs = metadata['codecs'][0]['configuration']['codecs']
      zstd_codec = next(c for c in codecs if c['name'] == 'zstd')
      self.assertEqual(zstd_codec['configuration']['level'], expected_level)

  @parameterized.product(
      (
          dict(
              shuffle=ts_utils.BloscShuffle.AUTO,
              expected_zarr2_shuffle=-1,
              expected_zarr3_shuffle=None,
          ),
          dict(
              shuffle=ts_utils.BloscShuffle.NOSHUFFLE,
              expected_zarr2_shuffle=0,
              expected_zarr3_shuffle='noshuffle',
          ),
          dict(
              shuffle=ts_utils.BloscShuffle.SHUFFLE,
              expected_zarr2_shuffle=1,
              expected_zarr3_shuffle='shuffle',
          ),
          dict(
              shuffle=ts_utils.BloscShuffle.BITSHUFFLE,
              expected_zarr2_shuffle=2,
              expected_zarr3_shuffle='bitshuffle',
          ),
      ),
      use_zarr3=(True, False),
  )
  def test_build_zarr_shard_and_chunk_metadata_with_blosc_compression(
      self,
      shuffle: ts_utils.BloscShuffle,
      expected_zarr2_shuffle: int,
      expected_zarr3_shuffle: str | None,
      use_zarr3: bool,
  ):
    shape = (10, 6, 32)
    chunk_shape = (5, 6, 8)
    spec = ts_utils.BloscCompression(
        cname='lz4', clevel=1, shuffle=shuffle, blocksize=0
    )
    metadata, algo, level = ts_utils._build_zarr_shard_and_chunk_metadata(
        global_shape=shape,
        shard_shape=chunk_shape,
        compression_spec=spec,
        use_zarr3=use_zarr3,
        chunk_shape=chunk_shape,
    )
    self.assertEqual(algo, 'blosc_lz4')
    self.assertEqual(level, 1)
    self.assertEqual(metadata['shape'], shape)
    if not use_zarr3:
      self.assertEqual(metadata['chunks'], chunk_shape)
      self.assertEqual(
          metadata['compressor'],
          {
              'id': 'blosc',
              'cname': 'lz4',
              'clevel': 1,
              'shuffle': expected_zarr2_shuffle,
              'blocksize': 0,
          },
      )
    else:
      self.assertEqual(
          metadata['chunk_grid']['configuration']['chunk_shape'], chunk_shape
      )
      codecs = metadata['codecs'][0]['configuration']['codecs']
      expected_config: dict[str, int | str] = {
          'cname': 'lz4',
          'clevel': 1,
          'blocksize': 0,
      }
      if expected_zarr3_shuffle is not None:
        expected_config['shuffle'] = expected_zarr3_shuffle
      self.assertIn(
          {'name': 'blosc', 'configuration': expected_config}, codecs
      )

  def test_blosc_compression_validation(self):
    self.assertEqual(ts_utils.BloscShuffle.BITSHUFFLE.value, 'bitshuffle')
    self.assertEqual(ts_utils.BLOSC_MAX_BUFFERSIZE, 2_147_483_631)
    self.assertEqual(ts_utils.BLOSC_MAX_BLOCKSIZE, 715_827_542)
    self.assertEqual(ts_utils.BloscCompression(clevel=0).clevel, 0)
    self.assertEqual(ts_utils.BloscCompression(clevel=9).clevel, 9)
    self.assertEqual(
        ts_utils.BloscCompression(
            blocksize=ts_utils.BLOSC_MAX_BLOCKSIZE
        ).blocksize,
        ts_utils.BLOSC_MAX_BLOCKSIZE,
    )
    with self.assertRaisesRegex(ValueError, 'Blosc cname must be one of'):
      ts_utils.BloscCompression(cname='LZ4')
    with self.assertRaisesRegex(ValueError, 'Blosc clevel must be in'):
      ts_utils.BloscCompression(clevel=10)
    with self.assertRaisesRegex(ValueError, 'Blosc clevel must be in'):
      ts_utils.BloscCompression(clevel=-1)
    with self.assertRaisesRegex(ValueError, 'Blosc blocksize must be in'):
      ts_utils.BloscCompression(blocksize=-1)
    with self.assertRaisesRegex(ValueError, 'Blosc blocksize must be in'):
      ts_utils.BloscCompression(blocksize=ts_utils.BLOSC_MAX_BLOCKSIZE + 1)

  def test_max_chunk_byte_size_property(self):
    self.assertIsNone(ts_utils.NoCompression().max_chunk_byte_size)
    self.assertIsNone(ts_utils.ZstdCompression().max_chunk_byte_size)
    self.assertEqual(
        ts_utils.BloscCompression().max_chunk_byte_size,
        ts_utils.BLOSC_MAX_BUFFERSIZE,
    )


class BuildArrayTSpecForWriteTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.shape = (10, 6, 32)
    self.write_shape = (5, 6, 8)
    self.dtype = np.dtype(np.int32)
    self.directory = self.create_tempdir().full_path
    self.param_name = 'params/a'

    self.array_write_spec_constructor = functools.partial(
        ts_utils.ArrayWriteSpec,
        global_shape=self.shape,
        write_shape=self.write_shape,
        dtype=self.dtype,
    )

  @parameterized.product(
      use_zarr3=(True, False),
      use_ocdbt=(True, False),
  )
  def test_metadata(self, use_zarr3: bool, use_ocdbt: bool):
    if use_ocdbt:
      tspec = self.array_write_spec_constructor(
          directory=self.directory,
          relative_array_filename=self.param_name,
          use_zarr3=use_zarr3,
          use_ocdbt=True,
          process_id=0,
      )
    else:
      tspec = self.array_write_spec_constructor(
          directory=self.directory,
          relative_array_filename=self.param_name,
          use_zarr3=use_zarr3,
          use_ocdbt=False,
      )
    self.assertEqual(tspec.metadata.shape, self.shape)
    self.assertEqual(tspec.metadata.write_shape, self.write_shape)
    self.assertEqual(tspec.metadata.chunk_shape, self.write_shape)
    self.assertEqual(tspec.metadata.dtype, self.dtype)
    self.assertEqual(tspec.metadata.use_ocdbt, use_ocdbt)
    self.assertEqual(tspec.metadata.use_zarr3, use_zarr3)
    self.assertEqual(tspec.json['driver'], 'zarr3' if use_zarr3 else 'zarr')

  @parameterized.product(
      use_zarr3=(True, False),
      compression_spec=(
          ts_utils.NoCompression(),
          ts_utils.ZstdCompression(),
          ts_utils.ZstdCompression(level=5),
      ),
  )
  def test_compression_spec(
      self,
      use_zarr3: bool,
      compression_spec: ts_utils.CompressionSpec,
  ):
    tspec = self.array_write_spec_constructor(
        directory=self.directory,
        relative_array_filename=self.param_name,
        use_zarr3=use_zarr3,
        use_ocdbt=False,
        compression_spec=compression_spec,
    )
    if isinstance(compression_spec, ts_utils.NoCompression):
      self.assertEqual(tspec.metadata.compression_algorithm, 'none')
      self.assertIsNone(tspec.metadata.compression_level)
    else:
      assert isinstance(compression_spec, ts_utils.ZstdCompression)
      expected_level = (
          (3 if use_zarr3 else 1)
          if compression_spec.level is None
          else compression_spec.level
      )
      self.assertEqual(tspec.metadata.compression_algorithm, 'zstd')
      self.assertEqual(tspec.metadata.compression_level, expected_level)

  @parameterized.product(
      use_zarr3=(True, False),
      shuffle=tuple(ts_utils.BloscShuffle),
      dtype_str=('int32', 'int4'),
  )
  def test_blosc_write_and_read_roundtrip(
      self,
      use_zarr3: bool,
      shuffle: ts_utils.BloscShuffle,
      dtype_str: str,
  ):
    dtype = np.dtype(dtype_str)
    spec = ts_utils.BloscCompression(
        cname='lz4',
        clevel=1,
        shuffle=shuffle,
    )
    write_spec = ts_utils.ArrayWriteSpec(
        directory=self.directory,
        relative_array_filename=self.param_name,
        global_shape=self.shape,
        write_shape=self.write_shape,
        dtype=dtype,
        use_zarr3=use_zarr3,
        use_ocdbt=False,
        compression_spec=spec,
    )
    self.assertEqual(write_spec.metadata.compression_algorithm, 'blosc_lz4')
    self.assertEqual(write_spec.metadata.compression_level, 1)

    raw_vals = (np.arange(math.prod(self.shape)) % 7) - 3
    arr = raw_vals.astype(dtype).reshape(self.shape)
    t_write = ts.open(write_spec.json, create=True, open=True).result()
    t_write.write(arr).result()

    read_spec = ts_utils.ArrayReadSpec(
        directory=self.directory,
        relative_array_filename=self.param_name,
        use_zarr3=use_zarr3,
        use_ocdbt=False,
    )
    t_read = ts.open(read_spec.json, open=True).result()
    np.testing.assert_array_equal(t_read.read().result(), arr)

  @parameterized.product(
      (
          dict(
              # 2 GiB (2^31 B) int4 shard exceeds BLOSC_MAX_BUFFERSIZE by 17 B.
              write_shape=(32, 4096, 16384),
              chunk_byte_size=None,
              ocdbt_target_data_file_size=None,
              expected_chunk_shape=(16, 4096, 16384),
          ),
          dict(
              # 4 GiB int4 shard with 4 GiB OCDBT target file size (e.g. CNS).
              write_shape=(64, 4096, 16384),
              chunk_byte_size=None,
              ocdbt_target_data_file_size=4 * GIB,
              expected_chunk_shape=(16, 4096, 16384),
          ),
          dict(
              # 1 GiB int4 shard fits within BLOSC_MAX_BUFFERSIZE untouched.
              write_shape=(16, 4096, 16384),
              chunk_byte_size=None,
              ocdbt_target_data_file_size=None,
              expected_chunk_shape=(16, 4096, 16384),
          ),
          dict(
              # Explicit smaller chunk_byte_size (256 MiB) is preserved.
              write_shape=(32, 4096, 16384),
              chunk_byte_size=256 * 1024**2,
              ocdbt_target_data_file_size=None,
              expected_chunk_shape=(4, 4096, 16384),
          ),
          dict(
              # Explicit oversized chunk_byte_size (3 GiB) is clamped safely.
              write_shape=(32, 4096, 16384),
              chunk_byte_size=3 * GIB,
              ocdbt_target_data_file_size=4 * GIB,
              expected_chunk_shape=(16, 4096, 16384),
          ),
      ),
      use_zarr3=(True, False),
      use_ocdbt=(True, False),
  )
  def test_blosc_clamps_chunk_byte_size_to_max_buffersize(
      self,
      write_shape: types.Shape,
      chunk_byte_size: int | None,
      ocdbt_target_data_file_size: int | None,
      expected_chunk_shape: types.Shape,
      use_zarr3: bool,
      use_ocdbt: bool,
  ):
    dtype = np.dtype('int4')
    spec = ts_utils.ArrayWriteSpec(
        directory=self.directory,
        relative_array_filename=self.param_name,
        global_shape=(256, 4096, 16384),
        write_shape=write_shape,
        dtype=dtype,
        chunk_byte_size=chunk_byte_size,
        compression_spec=ts_utils.BloscCompression(
            cname='lz4',
            clevel=1,
            shuffle=ts_utils.BloscShuffle.BITSHUFFLE,
        ),
        use_zarr3=use_zarr3,
        use_ocdbt=use_ocdbt,
        ocdbt_target_data_file_size=ocdbt_target_data_file_size,
        process_id=0 if use_ocdbt else None,
    )
    self.assertEqual(spec.metadata.chunk_shape, expected_chunk_shape)
    self.assertLessEqual(
        math.prod(spec.metadata.chunk_shape) * dtype.itemsize,
        ts_utils.BLOSC_MAX_BUFFERSIZE,
    )

  @parameterized.parameters(
      dict(
          nbytes=ts_utils.BLOSC_MAX_BUFFERSIZE,
          expected_chunk_shape=(ts_utils.BLOSC_MAX_BUFFERSIZE,),
      ),
      dict(
          nbytes=ts_utils.BLOSC_MAX_BUFFERSIZE + 1,
          expected_chunk_shape=((ts_utils.BLOSC_MAX_BUFFERSIZE + 1) // 2,),
      ),
  )
  def test_blosc_exact_max_buffersize_boundary(
      self,
      nbytes: int,
      expected_chunk_shape: types.Shape,
  ):
    spec = ts_utils.ArrayWriteSpec(
        directory=self.directory,
        relative_array_filename=self.param_name,
        global_shape=(nbytes,),
        write_shape=(nbytes,),
        dtype=np.dtype(np.uint8),
        compression_spec=ts_utils.BloscCompression(),
        use_zarr3=False,
        use_ocdbt=False,
    )
    self.assertEqual(spec.metadata.chunk_shape, expected_chunk_shape)

  @parameterized.product(
      use_zarr3=(True, False),
      use_compression=(True, False),
  )
  def test_deprecated_use_compression(
      self,
      use_zarr3: bool,
      use_compression: bool,
  ):
    tspec = self.array_write_spec_constructor(
        directory=self.directory,
        relative_array_filename=self.param_name,
        use_zarr3=use_zarr3,
        use_ocdbt=False,
        use_compression=use_compression,
    )
    if use_compression:
      self.assertEqual(tspec.metadata.compression_algorithm, 'zstd')
      self.assertEqual(
          tspec.metadata.compression_level, 3 if use_zarr3 else 1
      )
    else:
      self.assertEqual(tspec.metadata.compression_algorithm, 'none')
      self.assertIsNone(tspec.metadata.compression_level)

  @parameterized.product(
      use_zarr3=(True, False),
      use_compression=(True, False),
  )
  def test_rejects_both_use_compression_and_compression_spec(
      self,
      use_zarr3: bool,
      use_compression: bool,
  ):
    with self.assertRaisesRegex(
        ValueError,
        'Cannot specify both use_compression and compression_spec',
    ):
      self.array_write_spec_constructor(
          directory=self.directory,
          relative_array_filename=self.param_name,
          use_zarr3=use_zarr3,
          use_ocdbt=False,
          use_compression=use_compression,
          compression_spec=ts_utils.ZstdCompression(level=1),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='default',
          compression_spec=None,
          expected_algorithm='zstd',
          expected_level=1,
      ),
      dict(
          testcase_name='no_compression',
          compression_spec=ts_utils.NoCompression(),
          expected_algorithm='none',
          expected_level=None,
      ),
      dict(
          testcase_name='zstd_with_level',
          compression_spec=ts_utils.ZstdCompression(level=5),
          expected_algorithm='zstd',
          expected_level=5,
      ),
      dict(
          testcase_name='blosc',
          compression_spec=ts_utils.BloscCompression(cname='lz4', clevel=3),
          expected_algorithm='blosc_lz4',
          expected_level=3,
      ),
  )
  def test_build_array_write_spec_compression_spec(
      self,
      compression_spec: ts_utils.CompressionSpec | None,
      expected_algorithm: str,
      expected_level: int | None,
  ):
    info = serialization_types.ParamInfo(
        name=self.param_name,
        parent_dir=epath.Path(self.directory),
        compression_spec=compression_spec,
    )
    spec = ts_utils.build_array_write_spec(
        info,
        global_shape=self.shape,
        local_shape=self.write_shape,
        dtype=self.dtype,
        use_ocdbt=False,
    )
    self.assertEqual(spec.metadata.compression_algorithm, expected_algorithm)
    self.assertEqual(spec.metadata.compression_level, expected_level)

  @parameterized.product(use_ocdbt=(True, False))
  def test_default_zarr_driver_version(self, use_ocdbt: bool):
    tspec = self.array_write_spec_constructor(
        directory=self.directory,
        relative_array_filename=self.param_name,
        use_ocdbt=use_ocdbt,
    )
    self.assertEqual(tspec.metadata.use_ocdbt, use_ocdbt)
    self.assertFalse(tspec.metadata.use_zarr3)
    self.assertEqual(tspec.json['driver'], 'zarr')

  def test_absolute_path_required_for_ocdbt(self):
    with self.assertRaisesRegex(
        ValueError, 'Checkpoint path should be absolute'
    ):
      self.array_write_spec_constructor(
          directory='relative/path',
          relative_array_filename=self.param_name,
          use_ocdbt=True,
          process_id=0,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='local_fs_path',
          directory='/tmp/local_path',
          expected_driver=ts_utils.DEFAULT_DRIVER,
      ),
  )
  def test_file_kvstore(
      self,
      directory: str,
      expected_driver: str,
  ):
    tspec = self.array_write_spec_constructor(
        directory=directory,
        relative_array_filename=self.param_name,
        use_zarr3=False,
        use_ocdbt=False,
    )
    self.assertFalse(tspec.metadata.use_ocdbt)
    json_tspec = tspec.json
    self.assertEqual(json_tspec['kvstore']['driver'], expected_driver)
    self.assertEqual(
        json_tspec['kvstore']['path'], os.path.join(directory, self.param_name)
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='regular_path',
          directory='gs://gcs_bucket/object_path',
      ),
      dict(
          testcase_name='path_with_single_slash',
          directory='gs:/gcs_bucket/object_path',
      ),
  )
  def test_file_kvstore_with_gcs_path(
      self,
      directory: str,
  ):
    tspec = self.array_write_spec_constructor(
        directory=directory,
        relative_array_filename=self.param_name,
        use_zarr3=False,
        use_ocdbt=False,
    )
    self.assertFalse(tspec.metadata.use_ocdbt)
    self.assertEqual(
        tspec.json['kvstore'],
        {
            'driver': 'gcs',
            'bucket': 'gcs_bucket',
            'path': f'object_path/{self.param_name}',
        },
    )

  @parameterized.product(gcs_backend=['gcs', 'gcs_grpc'])
  def test_file_kvstore_with_gcs_path_and_custom_backend(
      self, gcs_backend: str
  ):
    with unittest.mock.patch.dict(
        os.environ, {'TENSORSTORE_GCS_BACKEND': gcs_backend}
    ):
      tspec = self.array_write_spec_constructor(
          directory='gs://gcs_bucket/object_path',
          relative_array_filename=self.param_name,
          use_zarr3=False,
          use_ocdbt=False,
      )
      self.assertEqual(
          tspec.json['kvstore'],
          {
              'driver': gcs_backend,
              'bucket': 'gcs_bucket',
              'path': f'object_path/{self.param_name}',
          },
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='local_fs_path',
          directory='/tmp/local_path',
          expected_base_driver=ts_utils.DEFAULT_DRIVER,
      ),
  )
  def test_ocdbt_kvstore(
      self,
      directory: str,
      expected_base_driver: str,
  ):
    tspec = self.array_write_spec_constructor(
        directory=directory,
        relative_array_filename=self.param_name,
        use_zarr3=False,
        use_ocdbt=True,
        process_id=13,
    )
    self.assertTrue(tspec.metadata.use_ocdbt)
    json_tspec = tspec.json
    self.assertEqual(json_tspec['kvstore']['driver'], 'ocdbt')
    base_spec = json_tspec['kvstore']['base']
    self.assertEqual(base_spec['driver'], expected_base_driver)
    self.assertEqual(
        base_spec['path'],
        os.path.join(directory, 'ocdbt.process_13/'),
    )
    self.assertEqual(json_tspec['kvstore']['path'], self.param_name)

  def test_ocdbt_kvstore_with_non_atomic_locking(self) -> None:
    tspec = self.array_write_spec_constructor(
        directory=self.directory,
        relative_array_filename=self.param_name,
        use_zarr3=False,
        use_ocdbt=True,
        process_id=13,
    )
    self.assertTrue(tspec.metadata.use_ocdbt)
    json_tspec = tspec.json
    kvstore_tspec = json_tspec['kvstore']
    self.assertEqual(kvstore_tspec['driver'], 'ocdbt')

    base_spec = kvstore_tspec['base']
    if isinstance(base_spec, dict) and 'file_io_locking' in base_spec:
      self.assertEqual(base_spec['driver'], 'file')
      self.assertEqual(base_spec['file_io_locking'], {'mode': 'non_atomic'})
      self.assertEqual(
          base_spec['path'],
          os.path.join(self.directory, 'ocdbt.process_13/'),
      )
      self.assertEqual(kvstore_tspec['path'], self.param_name)
      self.assertEqual(
          kvstore_tspec['target_data_file_size'],
          ts_utils._DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE,
      )
      self.assertIn('manifest', kvstore_tspec)
      manifest_spec = kvstore_tspec['manifest']
      self.assertEqual(manifest_spec['driver'], ts_utils.DEFAULT_DRIVER)
      self.assertNotIn('file_io_locking', manifest_spec)
    else:
      self.assertNotIn('manifest', kvstore_tspec)

  def test_ocdbt_kvstore_with_non_atomic_locking_gcs_path(self) -> None:
    tspec = self.array_write_spec_constructor(
        directory='gs://gcs_bucket/object_path',
        relative_array_filename=self.param_name,
        use_zarr3=False,
        use_ocdbt=True,
        process_id=0,
    )
    self.assertTrue(tspec.metadata.use_ocdbt)
    kvstore_tspec = tspec.json['kvstore']
    self.assertEqual(kvstore_tspec['driver'], 'ocdbt')
    self.assertEqual(
        kvstore_tspec['base'],
        {
            'driver': 'gcs',
            'bucket': 'gcs_bucket',
            'path': 'object_path/ocdbt.process_0',
        },
    )
    self.assertEqual(kvstore_tspec['path'], self.param_name)
    self.assertEqual(
        kvstore_tspec['target_data_file_size'],
        ts_utils._GCS_OCDBT_TARGET_DATA_FILE_SIZE,
    )
    self.assertNotIn('manifest', kvstore_tspec)

  @parameterized.product(gcs_backend=['gcs', 'gcs_grpc'])
  def test_full_spec_ocdbt_gcs(self, gcs_backend: str):
    with unittest.mock.patch.dict(
        os.environ, {'TENSORSTORE_GCS_BACKEND': gcs_backend}
    ):
      tspec = self.array_write_spec_constructor(
          directory='gs://gcs_bucket/object_path',
          relative_array_filename=self.param_name,
          use_zarr3=False,
          use_ocdbt=True,
          process_id=0,
      )

      expected_spec = {
          'driver': 'zarr',
          'kvstore': {
              'driver': 'ocdbt',
              'base': {
                  'driver': gcs_backend,
                  'bucket': 'gcs_bucket',
                  'path': 'object_path/ocdbt.process_0',
              },
              'path': self.param_name,
              'target_data_file_size': (
                  ts_utils._GCS_OCDBT_TARGET_DATA_FILE_SIZE
              ),
              'cache_pool': 'cache_pool#ocdbt',
              'config': {
                  'max_inline_value_bytes': 1024,
                  'max_decoded_node_bytes': 100000000,
                  'manifest_kind': 'single',
              },
              'experimental_read_coalescing_threshold_bytes': 1000000,
              'experimental_read_coalescing_merged_bytes': 500000000000,
              'experimental_read_coalescing_interval': '1ms',
              'assume_config': True,
          },
          'metadata': {
              'chunks': self.write_shape,
              'compressor': {'id': 'zstd', 'level': 1},
              'shape': self.shape,
          },
          'recheck_cached_data': False,
          'recheck_cached_metadata': False,
          'store_data_equal_to_fill_value': True,
          'dtype': 'int32',
      }
      self.assertEqual(tspec.json, expected_spec)


  @parameterized.named_parameters(
      dict(
          testcase_name='regular_path',
          directory='gs://gcs_bucket/object_path',
      ),
      dict(
          testcase_name='path_with_single_slash',
          directory='gs:/gcs_bucket/object_path',
      ),
  )
  def test_ocdbt_kvstore_with_gcs_path(
      self,
      directory: str,
  ):
    tspec = self.array_write_spec_constructor(
        directory=directory,
        relative_array_filename=self.param_name,
        use_zarr3=False,
        use_ocdbt=True,
        process_id=0,
    )
    self.assertTrue(tspec.metadata.use_ocdbt)
    kvstore_tspec = tspec.json['kvstore']
    self.assertEqual(kvstore_tspec['driver'], 'ocdbt')
    self.assertEqual(
        kvstore_tspec['base'],
        {
            'driver': 'gcs',
            'bucket': 'gcs_bucket',
            'path': 'object_path/ocdbt.process_0',
        },
    )
    self.assertEqual(kvstore_tspec['path'], self.param_name)
    self.assertEqual(
        kvstore_tspec['target_data_file_size'],
        ts_utils._GCS_OCDBT_TARGET_DATA_FILE_SIZE,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='zarr3_None',
          use_zarr3=True,
          directory_override=None,
      ),
      dict(
          testcase_name='zarr3_tfhub',
          use_zarr3=True,
          directory_override='/tfhub/prod/model',
      ),
      dict(
          testcase_name='no_zarr3_None',
          use_zarr3=False,
          directory_override=None,
      ),
      dict(
          testcase_name='no_zarr3_tfhub',
          use_zarr3=False,
          directory_override='/tfhub/prod/model',
      ),
  )
  def test_ocdbt_kvstore_default_target_data_file_size(
      self,
      use_zarr3: bool,
      directory_override: str | None,
  ):
    directory = directory_override or self.directory
    tspec = self.array_write_spec_constructor(
        directory=directory,
        relative_array_filename=self.param_name,
        use_zarr3=use_zarr3,
        use_ocdbt=True,
        process_id=13,
    )
    self.assertEqual(tspec.metadata.use_zarr3, use_zarr3)
    self.assertTrue(tspec.metadata.use_ocdbt)
    self.assertEqual(tspec.json['kvstore']['driver'], 'ocdbt')
    self.assertIn('target_data_file_size', tspec.json['kvstore'])
    self.assertEqual(
        tspec.json['kvstore']['target_data_file_size'],
        ts_utils._DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE,
    )

  @parameterized.named_parameters(
      dict(testcase_name='none', target_data_file_size=None),
      dict(testcase_name='unlimited', target_data_file_size=0),
      dict(testcase_name='custom_limit', target_data_file_size=1024),
  )
  def test_ocdbt_kvstore_target_data_file_size(
      self,
      target_data_file_size: int | None,
  ):
    tspec = self.array_write_spec_constructor(
        directory=self.directory,
        relative_array_filename=self.param_name,
        use_zarr3=False,
        use_ocdbt=True,
        process_id=13,
        ocdbt_target_data_file_size=target_data_file_size,
    )
    self.assertTrue(tspec.metadata.use_ocdbt)
    kvstore_tspec = tspec.json['kvstore']
    self.assertEqual(kvstore_tspec['driver'], 'ocdbt')
    if target_data_file_size is None:
      self.assertIn('target_data_file_size', kvstore_tspec)
      self.assertEqual(
          kvstore_tspec['target_data_file_size'],
          ts_utils._DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE,
      )
    else:
      self.assertEqual(
          kvstore_tspec['target_data_file_size'], target_data_file_size
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='default',
          store_ocdbt_metadata_and_values_separately=None,
          expected_value_data_prefix=None,
          expected_btree_node_data_prefix=None,
          expected_version_tree_node_data_prefix=None,
      ),
      dict(
          testcase_name='disabled',
          store_ocdbt_metadata_and_values_separately=False,
          expected_value_data_prefix=None,
          expected_btree_node_data_prefix=None,
          expected_version_tree_node_data_prefix=None,
      ),
      dict(
          testcase_name='enabled',
          store_ocdbt_metadata_and_values_separately=True,
          expected_value_data_prefix=ts_utils._OCDBT_SPLIT_VALUE_DATA_PREFIX,
          expected_btree_node_data_prefix=ts_utils._OCDBT_SPLIT_META_DATA_PREFIX,
          expected_version_tree_node_data_prefix=ts_utils._OCDBT_SPLIT_META_DATA_PREFIX,
      ),
  )
  def test_ocdbt_kvstore_store_ocdbt_metadata_and_values_separately(
      self,
      store_ocdbt_metadata_and_values_separately: bool,
      expected_value_data_prefix: str | None,
      expected_btree_node_data_prefix: str | None,
      expected_version_tree_node_data_prefix: str | None,
  ):
    metadata_kwargs = {}
    if store_ocdbt_metadata_and_values_separately is not None:
      metadata_kwargs['store_ocdbt_metadata_and_values_separately'] = (
          store_ocdbt_metadata_and_values_separately
      )
    tspec = self.array_write_spec_constructor(
        directory=self.directory,
        relative_array_filename=self.param_name,
        use_zarr3=False,
        use_ocdbt=True,
        process_id=13,
        **metadata_kwargs,
    )
    self.assertTrue(tspec.metadata.use_ocdbt)
    kvstore_tspec = tspec.json['kvstore']
    self.assertEqual(kvstore_tspec['driver'], 'ocdbt')
    self.assertEqual(
        kvstore_tspec.get('value_data_prefix', None), expected_value_data_prefix
    )
    self.assertEqual(
        kvstore_tspec.get('btree_node_data_prefix', None),
        expected_btree_node_data_prefix,
    )
    self.assertEqual(
        kvstore_tspec.get('version_tree_node_data_prefix', None),
        expected_version_tree_node_data_prefix,
    )

  @parameterized.product(
      store_ocdbt_metadata_and_values_separately=(False, True),
  )
  def test_ocdbt_kvstore_merge_mode(
      self,
      store_ocdbt_metadata_and_values_separately: bool,
  ):
    process_spec = ts_utils.OcdbtProcessSpec(process_id='13')
    merge_options = ts_utils.OcdbtKvStoreWriteOptions(
        mode=ts_utils.OcdbtWriteMode.MERGE,
        store_ocdbt_metadata_and_values_separately=(
            store_ocdbt_metadata_and_values_separately
        ),
    )

    with self.subTest('child'):
      child_merge_spec = ts_utils.build_kvstore_tspec(
          directory=self.directory,
          use_ocdbt=True,
          ocdbt_process_spec=process_spec,
          ocdbt_write_options=merge_options,
      )
      self.assertEqual(
          child_merge_spec['base']['path'],
          f'{self.directory}/{process_spec}/',
      )
      # Child merge spec should not contain write-specific fields.
      self.assertNotIn('btree_node_data_prefix', child_merge_spec)
      self.assertNotIn('version_tree_node_data_prefix', child_merge_spec)
      self.assertNotIn('value_data_prefix', child_merge_spec)
      self.assertNotIn('config', child_merge_spec)
      self.assertNotIn('assume_config', child_merge_spec)
      self.assertNotIn('target_data_file_size', child_merge_spec)

    with self.subTest('parent'):
      parent_merge_spec = ts_utils.build_kvstore_tspec(
          directory=self.directory,
          use_ocdbt=True,
          ocdbt_write_options=merge_options,
      )
      self.assertEqual(
          parent_merge_spec['base']['path'],
          f'{self.directory}/',
      )
      # Parent merge spec should contain write-specific fields.
      self.assertIn('config', parent_merge_spec)
      self.assertTrue(parent_merge_spec['assume_config'])
      self.assertEqual(
          parent_merge_spec['target_data_file_size'],
          ts_utils._DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE,
      )
      if store_ocdbt_metadata_and_values_separately:
        self.assertEqual(
            parent_merge_spec['btree_node_data_prefix'], 'ocdbt_meta/'
        )
        self.assertEqual(
            parent_merge_spec['version_tree_node_data_prefix'], 'ocdbt_meta/'
        )
        self.assertEqual(parent_merge_spec['value_data_prefix'], 'ocdbt_data/')
      else:
        self.assertNotIn('btree_node_data_prefix', parent_merge_spec)
        self.assertNotIn('version_tree_node_data_prefix', parent_merge_spec)
        self.assertNotIn('value_data_prefix', parent_merge_spec)

  @parameterized.product(
      use_zarr3=(True, False),
      use_ocdbt=(True, False),
  )
  def test_data_recheck_disabled(self, use_zarr3: bool, use_ocdbt: bool):
    json_tspec = self.array_write_spec_constructor(
        directory=self.directory,
        relative_array_filename=self.param_name,
        use_zarr3=use_zarr3,
        use_ocdbt=use_ocdbt,
        process_id=13,
    ).json
    self.assertFalse(json_tspec['recheck_cached_metadata'])
    self.assertFalse(json_tspec['recheck_cached_data'])

  @parameterized.product(
      use_zarr3=(True, False),
      use_ocdbt=(True, False),
  )
  def test_dtype(self, use_zarr3: bool, use_ocdbt: bool):
    tspec = self.array_write_spec_constructor(
        directory=self.directory,
        relative_array_filename=self.param_name,
        use_zarr3=use_zarr3,
        use_ocdbt=use_ocdbt,
        process_id=42,
    )
    self.assertEqual(tspec.metadata.dtype, self.dtype)
    self.assertEqual(tspec.json['dtype'], 'int32')

  @parameterized.product(
      use_zarr3=(True, False),
      use_ocdbt=(True, False),
  )
  def test_no_casting_if_target_dtype_matches_source(
      self,
      use_zarr3: bool,
      use_ocdbt: bool,
  ):
    tspec = self.array_write_spec_constructor(
        directory=self.directory,
        relative_array_filename=self.param_name,
        use_zarr3=use_zarr3,
        target_dtype=self.dtype,
        use_ocdbt=use_ocdbt,
        process_id=42,
    )
    self.assertEqual(tspec.metadata.dtype, self.dtype)
    self.assertEqual(tspec.json['dtype'], 'int32')
    self.assertEqual(tspec.json['driver'], 'zarr3' if use_zarr3 else 'zarr')

  @parameterized.product(
      use_zarr3=(True, False),
      use_ocdbt=(True, False),
  )
  def test_casts_to_target_dtype(
      self,
      use_zarr3: bool,
      use_ocdbt: bool,
  ):
    target_dtype = np.dtype(np.float32)
    assert target_dtype != self.dtype
    tspec = self.array_write_spec_constructor(
        directory=self.directory,
        relative_array_filename=self.param_name,
        target_dtype=target_dtype,
        use_zarr3=use_zarr3,
        use_ocdbt=use_ocdbt,
        process_id=42,
    )
    self.assertEqual(tspec.metadata.dtype, target_dtype)
    self.assertEqual(tspec.json['driver'], 'cast')
    self.assertEqual(tspec.json['dtype'], 'int32')
    self.assertEqual(tspec.json['base']['dtype'], 'float32')

  @parameterized.product(
      use_zarr3=(True, False),
      use_ocdbt=(True, False),
  )
  def test_compression_uncompressed(self, use_zarr3: bool, use_ocdbt: bool):
    tspec = self.array_write_spec_constructor(
        directory=self.directory,
        relative_array_filename=self.param_name,
        use_zarr3=use_zarr3,
        use_ocdbt=use_ocdbt,
        use_compression=False,
    )
    self.assertEqual(tspec.metadata.compression_algorithm, 'none')
    self.assertIsNone(tspec.metadata.compression_level)

  @parameterized.product(
      use_zarr3=(True, False),
      use_ocdbt=(True, False),
  )
  def test_compression_default_compressed(
      self, use_zarr3: bool, use_ocdbt: bool
  ):
    tspec = self.array_write_spec_constructor(
        directory=self.directory,
        relative_array_filename=self.param_name,
        use_zarr3=use_zarr3,
        use_ocdbt=use_ocdbt,
        use_compression=True,
    )
    self.assertEqual(tspec.metadata.compression_algorithm, 'zstd')
    expected_level = 3 if use_zarr3 else 1
    self.assertEqual(tspec.metadata.compression_level, expected_level)

  @parameterized.product(
      use_zarr3=(True, False),
      use_ocdbt=(True, False),
  )
  def test_compression_with_casting(self, use_zarr3: bool, use_ocdbt: bool):
    tspec = self.array_write_spec_constructor(
        directory=self.directory,
        relative_array_filename=self.param_name,
        target_dtype=np.dtype(np.float32),
        use_zarr3=use_zarr3,
        use_ocdbt=use_ocdbt,
        use_compression=True,
    )
    self.assertEqual(tspec.json['driver'], 'cast')
    self.assertEqual(tspec.metadata.compression_algorithm, 'zstd')
    expected_level = 3 if use_zarr3 else 1
    self.assertEqual(tspec.metadata.compression_level, expected_level)

  def _get_chunk_shape_from_tspec(
      self,
      tspec: ts_utils.JsonSpec,
      use_zarr3: bool,
  ) -> types.Shape:
    try:
      if use_zarr3:
        return tspec['metadata']['codecs'][0]['configuration']['chunk_shape']
      else:
        return tspec['metadata']['chunks']
    except Exception as e:
      raise ValueError(tspec) from e

  @parameterized.product(
      (
          dict(use_ocdbt=False, process_id=None),
          dict(use_ocdbt=True, process_id=13),
      ),
      use_zarr3=(True, False),
      chunk_byte_size=(None, 256, 512, 1024, 1024**2),
  )
  def test_chunk_byte_size(
      self,
      use_ocdbt: bool,
      process_id: int | None,
      use_zarr3: bool,
      chunk_byte_size: int | None,
  ):
    tspec = self.array_write_spec_constructor(
        directory=self.directory,
        relative_array_filename=self.param_name,
        chunk_byte_size=chunk_byte_size,
        use_zarr3=use_zarr3,
        use_ocdbt=use_ocdbt,
        process_id=process_id,
    )
    chunk_shape = self._get_chunk_shape_from_tspec(tspec.json, use_zarr3)
    np.testing.assert_array_equal(chunk_shape, tspec.metadata.chunk_shape)
    if chunk_byte_size is None:
      np.testing.assert_array_equal(chunk_shape, self.write_shape)
    else:
      self.assertTrue(
          subchunking.validate_divisible_shapes(self.write_shape, chunk_shape)
      )
      self.assertLessEqual(
          math.prod(chunk_shape) * self.dtype.itemsize,
          chunk_byte_size,
      )

  @parameterized.product(
      (
          dict(use_ocdbt=False, process_id=None),
          dict(use_ocdbt=True, process_id=13),
      ),
      use_zarr3=(True, False),
  )
  def test_chunk_byte_size_accounts_for_target_dtype(
      self,
      use_ocdbt: bool,
      process_id: int | None,
      use_zarr3: bool,
  ):
    self.shape = (8, 64, 32)
    self.write_shape = (4, 64, 16)
    chunk_byte_size = 100  # In-between of two exact powers of 2.
    target_dtype = np.dtype(np.int16)
    assert target_dtype != self.dtype
    tspec = ts_utils.ArrayWriteSpec(
        directory=self.directory,
        relative_array_filename=self.param_name,
        global_shape=self.shape,
        write_shape=self.write_shape,
        dtype=self.dtype,
        target_dtype=target_dtype,
        chunk_byte_size=chunk_byte_size,
        use_zarr3=use_zarr3,
        use_ocdbt=use_ocdbt,
        process_id=process_id,
    )
    chunk_shape = self._get_chunk_shape_from_tspec(
        tspec.json['base'], use_zarr3
    )
    self.assertEqual(tspec.metadata.dtype, target_dtype)
    np.testing.assert_array_equal(chunk_shape, tspec.metadata.chunk_shape)
    self.assertTrue(
        subchunking.validate_divisible_shapes(self.write_shape, chunk_shape),
        f'Write shape {self.write_shape} is not divisible by chunk shape'
        f' {chunk_shape}.',
    )
    self.assertLessEqual(
        math.prod(chunk_shape) * target_dtype.itemsize,
        chunk_byte_size,
    )
    self.assertGreater(
        math.prod(chunk_shape) * self.dtype.itemsize,
        chunk_byte_size,
    )

  @parameterized.product(
      (
          dict(use_ocdbt=False, process_id=None),
          dict(use_ocdbt=True, process_id=13),
      ),
      use_zarr3=(True, False),
      target_dtype=(None, np.dtype(np.int16)),
      shard_axes=(
          (1, 2),  # both unsharded
          (0, 2),  # one already sharded and another unsharded
      ),
  )
  def test_chunk_byte_size_with_shard_axes(
      self,
      use_ocdbt: bool,
      process_id: int | None,
      use_zarr3: bool,
      target_dtype: np.dtype | None,
      shard_axes: tuple[int, ...],
  ):
    self.shape = (8, 64, 32)
    self.write_shape = (2, 64, 32)
    storage_dtype = target_dtype or self.dtype

    # Value in-between of two exact powers of 2 to check that the chunk shape is
    # adjusted for the target dtype, and small enough to be subchunked on all of
    # the requested shard axes.
    chunk_byte_size = 100
    assert chunk_byte_size < (
        math.prod(self.write_shape) * storage_dtype.itemsize
    ) // 2 ** len(shard_axes)

    tspec = ts_utils.ArrayWriteSpec(
        directory=self.directory,
        relative_array_filename=self.param_name,
        global_shape=self.shape,
        write_shape=self.write_shape,
        dtype=self.dtype,
        target_dtype=target_dtype,
        chunk_byte_size=chunk_byte_size,
        shard_axes=shard_axes,
        use_zarr3=use_zarr3,
        use_ocdbt=use_ocdbt,
        process_id=process_id,
    )
    chunk_shape = self._get_chunk_shape_from_tspec(
        tspec.json['base'] if target_dtype is not None else tspec.json,
        use_zarr3,
    )
    np.testing.assert_array_equal(chunk_shape, tspec.metadata.chunk_shape)
    self.assertTrue(
        subchunking.validate_divisible_shapes(self.write_shape, chunk_shape),
        f'Write shape {self.write_shape} is not divisible by chunk shape'
        f' {chunk_shape}.',
    )
    self.assertEqual(tspec.metadata.dtype, storage_dtype)
    # Byte size within requested limit.
    self.assertLessEqual(
        math.prod(chunk_shape) * storage_dtype.itemsize,
        chunk_byte_size,
    )
    # Write shape fully chunked on both of explicitly requested axes.
    for shard_axis in shard_axes:
      self.assertEqual(chunk_shape[shard_axis], 1)

  @parameterized.product(
      (
          dict(
              chunk_byte_size=None,
              target_data_file_size=None,
              expected_chunk_byte_size_limit=(
                  ts_utils._DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE
              ),
          ),
          dict(
              chunk_byte_size=(5 * GIB),
              target_data_file_size=None,
              expected_chunk_byte_size_limit=(
                  ts_utils._DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE
              ),
          ),
          dict(
              chunk_byte_size=(
                  3 * ts_utils._DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE
              ),
              target_data_file_size=0,
              expected_chunk_byte_size_limit=(
                  3 * ts_utils._DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE
              ),
          ),
          dict(
              chunk_byte_size=(3 * GIB),
              target_data_file_size=(1 * GIB),
              expected_chunk_byte_size_limit=(1 * GIB),
          ),
      ),
      use_zarr3=[True, False],
      target_dtype=[None, np.dtype(np.int16)],
  )
  def test_chunk_byte_size_is_adjusted_for_target_data_file_size(
      self,
      chunk_byte_size: int | None,
      target_data_file_size: int | None,
      expected_chunk_byte_size_limit: int,
      use_zarr3: bool,
      target_dtype: np.dtype | None,
  ):
    self.shape = (8 * 1024, 2 * 1024, 4 * 1024)
    self.write_shape = (2 * 1024, 1024, 2 * 1024)
    storage_dtype = target_dtype or self.dtype

    tspec = ts_utils.ArrayWriteSpec(
        directory=self.directory,
        relative_array_filename=self.param_name,
        global_shape=self.shape,
        write_shape=self.write_shape,
        dtype=self.dtype,
        target_dtype=target_dtype,
        chunk_byte_size=chunk_byte_size,
        use_zarr3=use_zarr3,
        use_ocdbt=True,
        process_id='w13',
        ocdbt_target_data_file_size=target_data_file_size,
    )
    self.assertEqual(tspec.metadata.dtype, storage_dtype)
    chunk_shape = self._get_chunk_shape_from_tspec(
        tspec.json if target_dtype is None else tspec.json['base'],
        use_zarr3,
    )
    np.testing.assert_array_equal(chunk_shape, tspec.metadata.chunk_shape)
    self.assertTrue(
        subchunking.validate_divisible_shapes(self.write_shape, chunk_shape),
        f'Write shape {self.write_shape} is not divisible by chunk shape'
        f' {chunk_shape}.',
    )

    self.assertLessEqual(
        math.prod(chunk_shape) * storage_dtype.itemsize,
        expected_chunk_byte_size_limit,
    )
    if storage_dtype != self.dtype:
      assert storage_dtype.itemsize < self.dtype.itemsize
      self.assertGreater(
          math.prod(chunk_shape) * self.dtype.itemsize,
          expected_chunk_byte_size_limit,
      )

  @parameterized.product(
      chunk_byte_size=[None, 512 * 2**20],
      use_zarr3=[True, False],
  )
  def test_gcs_chunk_byte_size_is_adjusted_for_target_data_file_size(
      self,
      chunk_byte_size: int | None,
      use_zarr3: bool,
  ):
    gcs_dir = 'gs://gcs_bucket/object_path'
    self.shape = (8 * 1024, 2 * 1024, 4 * 1024)
    self.write_shape = (2 * 1024, 1024, 2 * 1024)
    storage_dtype = self.dtype

    tspec = ts_utils.ArrayWriteSpec(
        directory=gcs_dir,
        relative_array_filename=self.param_name,
        global_shape=self.shape,
        write_shape=self.write_shape,
        dtype=self.dtype,
        target_dtype=None,
        chunk_byte_size=chunk_byte_size,
        use_zarr3=use_zarr3,
        use_ocdbt=True,
        process_id='w13',
        ocdbt_target_data_file_size=None,
    )
    self.assertEqual(tspec.metadata.dtype, storage_dtype)
    chunk_shape = self._get_chunk_shape_from_tspec(
        tspec.json,
        use_zarr3=use_zarr3,
    )
    np.testing.assert_array_equal(chunk_shape, tspec.metadata.chunk_shape)
    self.assertTrue(
        subchunking.validate_divisible_shapes(self.write_shape, chunk_shape),
        f'Write shape {self.write_shape} is not divisible by chunk shape'
        f' {chunk_shape}.',
    )

    self.assertLessEqual(
        math.prod(chunk_shape) * storage_dtype.itemsize,
        ts_utils._GCS_OCDBT_TARGET_DATA_FILE_SIZE,
    )

  def test_maybe_cloud_storage(self):
    gs_spec = ts_utils.ArrayWriteSpec(
        directory='gs://some-buck',
        relative_array_filename='path',
        global_shape=(1,),
        write_shape=(1,),
        dtype=np.dtype(np.int32),
        use_ocdbt=True,
    ).json
    self.assertTrue(ts_utils.is_remote_storage(gs_spec))

    local_spec = ts_utils.ArrayWriteSpec(
        directory='/tmp',
        relative_array_filename='checkpoint',
        global_shape=(1,),
        write_shape=(1,),
        dtype=np.dtype(np.int32),
        use_ocdbt=True,
    ).json
    self.assertFalse(ts_utils.is_remote_storage(local_spec))

    nested_tspec = {
        'driver': 'cast',
        'dtype': 'int32',
        'base': {
            'driver': 'zarr',
            'kvstore': {'driver': 'ocdbt', 'base': 's3://some-bucket/path'},
        },
    }
    self.assertTrue(ts_utils.is_remote_storage(nested_tspec))

    grpc_spec = {
        'driver': 'zarr',
        'kvstore': {
            'driver': 'gcs_grpc',
            'bucket': 'some-bucket',
            'path': 'path',
        },
    }
    self.assertTrue(ts_utils.is_remote_storage(grpc_spec))

    nested_grpc_tspec = {
        'driver': 'cast',
        'dtype': 'int32',
        'base': {
            'driver': 'zarr',
            'kvstore': {
                'driver': 'ocdbt',
                'base': {
                    'driver': 'gcs_grpc',
                    'bucket': 'some-bucket',
                    'path': 'path',
                },
            },
        },
    }
    self.assertTrue(ts_utils.is_remote_storage(nested_grpc_tspec))


class BuildArrayTSpecForReadTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.directory = self.create_tempdir().full_path
    self.param_name = 'params/a'

    self.array_read_spec_constructor = functools.partial(
        ts_utils.ArrayReadSpec,
        directory=self.directory,
        relative_array_filename=self.param_name,
    )

  @parameterized.product(
      use_zarr3=(True, False),
      use_ocdbt=(True, False),
  )
  def test_basic(self, use_zarr3: bool, use_ocdbt: bool):
    tspec = self.array_read_spec_constructor(
        use_zarr3=use_zarr3,
        use_ocdbt=use_ocdbt,
    )
    json_spec = tspec.json
    self.assertEqual(json_spec['driver'], 'zarr3' if use_zarr3 else 'zarr')
    self.assertEqual(
        json_spec['kvstore']['driver'],
        'ocdbt' if use_ocdbt else ts_utils.DEFAULT_DRIVER,
    )
    self.assertFalse(json_spec['recheck_cached_data'])
    self.assertFalse(json_spec['recheck_cached_metadata'])
    self.assertFalse(json_spec['fill_missing_data_reads'])
    self.assertNotIn('metadata_key', json_spec)

  def test_metadata_key(self):
    tspec = self.array_read_spec_constructor(
        use_zarr3=False,
        use_ocdbt=False,
        metadata_key='custom_metadata',
    )
    self.assertEqual(tspec.json['metadata_key'], 'custom_metadata')

  @parameterized.parameters(True, False)
  def test_fill_missing_data_reads(self, raise_array_data_missing_error):
    tspec = self.array_read_spec_constructor(
        use_zarr3=False,
        use_ocdbt=False,
        raise_array_data_missing_error=raise_array_data_missing_error,
    )
    self.assertEqual(
        tspec.json['fill_missing_data_reads'],
        not raise_array_data_missing_error,
    )



class GetTsContextTest(parameterized.TestCase):

  @parameterized.product(
      use_ocdbt=(True, False),
      file_io_concurrency_limit=(None, 8),
      data_copy_concurrency_limit=(None, 8),
  )
  def test_get_ts_context(
      self,
      use_ocdbt: bool,
      file_io_concurrency_limit: int | None,
      data_copy_concurrency_limit: int | None,
  ):
    context = ts_utils.get_ts_context(
        use_ocdbt=use_ocdbt,
        file_io_concurrency_limit=file_io_concurrency_limit,
        data_copy_concurrency_limit=data_copy_concurrency_limit,
    )

    expected_spec = {
        'file_io_concurrency': {'limit': file_io_concurrency_limit or 128}
    }
    if use_ocdbt:
      expected_spec |= {'cache_pool#ocdbt': {'total_bytes_limit': 100000000}}
    if data_copy_concurrency_limit is not None:
      expected_spec |= {
          'data_copy_concurrency': {'limit': data_copy_concurrency_limit}
      }

    self.assertDictEqual(expected_spec, context.spec.to_json())

  def test_max_delay_below_initial_delay_is_rejected(self):
    with flagsaver.flagsaver():
      with self.assertRaisesRegex(
          flags.IllegalFlagValueError, 'must not be less than'
      ):
        flags.FLAGS.orbax_file_io_retry_max_delay_secs = 0.5

  def test_unsupported_tensorstore_ignores_retries_with_a_warning(self):
    self.enter_context(flagsaver.flagsaver(orbax_file_io_max_retries=3))
    self.enter_context(
        unittest.mock.patch.object(
            ts_utils, '_FILE_IO_RETRIES_RESOURCE', 'not_a_context_resource'
        )
    )
    # The warning is logged once per process.
    ts_utils._warn_file_io_retries_unsupported.cache_clear()
    self.addCleanup(ts_utils._warn_file_io_retries_unsupported.cache_clear)

    with self.assertLogs(level='WARNING') as logs:
      context = ts_utils.get_ts_context(use_ocdbt=False)

    self.assertDictEqual(
        {'file_io_concurrency': {'limit': 128}}, context.spec.to_json()
    )
    self.assertIn(
        '--orbax_file_io_max_retries is ignored', '\n'.join(logs.output)
    )

  def test_unsupported_tensorstore_does_not_warn_if_retries_are_disabled(self):
    self.enter_context(flagsaver.flagsaver(orbax_file_io_max_retries=0))
    self.enter_context(
        unittest.mock.patch.object(
            ts_utils, '_FILE_IO_RETRIES_RESOURCE', 'not_a_context_resource'
        )
    )
    # The warning is logged once per process.
    ts_utils._warn_file_io_retries_unsupported.cache_clear()

    with self.assertNoLogs(level='WARNING'):
      context = ts_utils.get_ts_context(use_ocdbt=False)

    self.assertDictEqual(
        {'file_io_concurrency': {'limit': 128}}, context.spec.to_json()
    )

  def test_get_ts_context_does_not_require_parsed_flags(self):
    # Flags are not parsed when Orbax creates a context at import time, or in
    # programs that do not use `absl.app`.
    with unittest.mock.patch.dict(
        flags.FLAGS.__dict__, {'__flags_parsed': False}
    ):
      self.assertFalse(flags.FLAGS.is_parsed())
      context = ts_utils.get_ts_context()

    self.assertNotIn('file_io_retries', context.spec.to_json())

  def test_is_context_resource_registered(self):
    self.assertTrue(
        ts_utils._is_context_resource_registered('file_io_concurrency')
    )
    self.assertFalse(
        ts_utils._is_context_resource_registered('not_a_context_resource')
    )


class GetTsContextWithFileIoRetriesTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    if not ts_utils._is_context_resource_registered('file_io_retries'):
      self.skipTest('TensorStore does not support `file_io_retries`.')

  @flagsaver.flagsaver(
      orbax_file_io_max_retries=3,
      orbax_file_io_retry_initial_delay_secs=0.5,
      orbax_file_io_retry_max_delay_secs=10.0,
  )
  def test_delay_flags_set_backoff(self):
    context = ts_utils.get_ts_context()

    self.assertEqual(
        {'max_retries': 3, 'initial_delay': '500ms', 'max_delay': '10s'},
        context.spec.to_json()['file_io_retries'],
    )

  @flagsaver.flagsaver(orbax_file_io_max_retries=4)
  def test_max_retries_flag_set_without_parsing_flags_enables_retries(self):
    with unittest.mock.patch.dict(
        flags.FLAGS.__dict__, {'__flags_parsed': False}
    ):
      self.assertFalse(flags.FLAGS.is_parsed())
      context = ts_utils.get_ts_context()

    self.assertEqual(4, context['file_io_retries'].to_json()['max_retries'])

  def _write_then_read(
      self, array: np.ndarray, *, use_ocdbt: bool
  ) -> tuple[np.ndarray, ts_utils.JsonSpec]:
    """Writes and reads `array` through TensorStore's `file` driver.

    Args:
      array: The array to write.
      use_ocdbt: Whether to use OCDBT.

    Returns:
      The array read back, and the `kvstore` spec of the TensorStore that was
      written to, including the context resources that its drivers use.
    """
    directory = self.create_tempdir().full_path
    with unittest.mock.patch.object(
        ts_utils, 'DEFAULT_DRIVER', ts_utils.FILE_DRIVER
    ):
      write_spec = ts_utils.ArrayWriteSpec(
          directory=directory,
          relative_array_filename='a',
          global_shape=array.shape,
          write_shape=array.shape,
          dtype=array.dtype,
          use_ocdbt=use_ocdbt,
      )
      read_spec = ts_utils.ArrayReadSpec(
          directory=directory,
          relative_array_filename='a',
          use_zarr3=False,
          use_ocdbt=use_ocdbt,
      )
    ts_context = ts_utils.get_ts_context(use_ocdbt=use_ocdbt)
    t_write = ts.open(
        write_spec.json, context=ts_context, create=True, open=True
    ).result()
    t_write.write(array).result()
    t_read = ts.open(read_spec.json, context=ts_context, open=True).result()
    bound_spec = t_write.spec(unbind_context=True).to_json(
        include_defaults=True
    )
    return t_read.read().result(), bound_spec['kvstore']

  @flagsaver.flagsaver(orbax_file_io_max_retries=2)
  def test_ocdbt_data_file_and_manifest_drivers_retry(self):
    array = np.arange(16, dtype=np.int32).reshape((4, 4))

    restored, kvstore_spec = self._write_then_read(array, use_ocdbt=True)

    np.testing.assert_array_equal(restored, array)
    expected_retries = {
        'max_retries': 2,
        'initial_delay': '1s',
        'max_delay': '32s',
    }
    with self.subTest('data_files'):
      self.assertEqual('file', kvstore_spec['base']['driver'])
      self.assertEqual(
          expected_retries, kvstore_spec['base']['file_io_retries']
      )
    with self.subTest('manifest'):
      self.assertEqual('file', kvstore_spec['manifest']['driver'])
      self.assertEqual(
          expected_retries, kvstore_spec['manifest']['file_io_retries']
      )

  @flagsaver.flagsaver(orbax_file_io_max_retries=2)
  def test_non_ocdbt_file_driver_retries(self):
    array = np.arange(16, dtype=np.int32).reshape((4, 4))

    restored, kvstore_spec = self._write_then_read(array, use_ocdbt=False)

    np.testing.assert_array_equal(restored, array)
    self.assertEqual('file', kvstore_spec['driver'])
    self.assertEqual(
        {'max_retries': 2, 'initial_delay': '1s', 'max_delay': '32s'},
        kvstore_spec['file_io_retries'],
    )

  def test_file_driver_does_not_retry_by_default(self):
    array = np.arange(16, dtype=np.int32).reshape((4, 4))

    restored, kvstore_spec = self._write_then_read(array, use_ocdbt=False)

    np.testing.assert_array_equal(restored, array)
    self.assertEqual('file', kvstore_spec['driver'])
    self.assertEqual(
        {'max_retries': 0, 'initial_delay': '1s', 'max_delay': '32s'},
        kvstore_spec['file_io_retries'],
    )


def _is_using_file_driver() -> bool:
  return ts_utils.DEFAULT_DRIVER == 'file'


def _base_file_driver_spec(path: str) -> ts_utils.JsonSpec:
  return {'driver': ts_utils.DEFAULT_DRIVER, 'path': path}


class BuildOcdbtKvStoreTspecWithTemporaryMetadataContextTest(
    parameterized.TestCase
):

  def setUp(self):
    super().setUp()
    self.directory = self.create_tempdir().full_path
    self.temporary_metadata_path = self.enter_context(
        tempfile.TemporaryDirectory()
    )
    self.temporary_metadata_context = ts_utils.OcdbtTemporaryMetadataContext(
        path=epath.Path(self.temporary_metadata_path),
    )
    self.base_tmp_dir_spec = (
        f'{ts_utils.DEFAULT_DRIVER}://{self.temporary_metadata_path}/'
    )

  def _verify_kvstack_spec(
      self,
      actual_spec: ts_utils.JsonSpec,
      expected_base_path: str,
      expected_base_layer_prefix: str | None = None,
  ) -> None:
    base_file_driver_spec = _base_file_driver_spec(expected_base_path)
    if _is_using_file_driver():
      base_file_driver_spec = {
          **base_file_driver_spec,
          'file_io_locking': {'mode': 'non_atomic'}
      }

    base_layer: ts_utils.JsonSpec = {'base': base_file_driver_spec}
    if expected_base_layer_prefix is not None:
      base_layer['prefix'] = expected_base_layer_prefix

    self.assertDictEqual(
        actual_spec,
        {
            'driver': 'kvstack',
            'layers': [
                base_layer,
                {
                    'prefix': 'ocdbt_tmp_meta/',
                    'base': self.base_tmp_dir_spec,
                },
            ],
        },
    )

  @parameterized.product(
      use_process_spec=(True, False),
      context_has_process_spec=(True, False),
  )
  def test_read_mode(
      self,
      use_process_spec: bool,
      context_has_process_spec: bool,
  ):
    process_spec = ts_utils.OcdbtProcessSpec(process_id='w13')
    temporary_metadata_context = ts_utils.OcdbtTemporaryMetadataContext(
        path=epath.Path(self.temporary_metadata_path),
        process_spec=process_spec if context_has_process_spec else None,
    )

    kvstore_tspec = ts_utils.build_kvstore_tspec(
        directory=self.directory,
        use_ocdbt=True,
        ocdbt_process_spec=process_spec if use_process_spec else None,
        ocdbt_temporary_metadata_context=temporary_metadata_context,
    )

    # Manifest spec is set to the temporary metadata path, but prefixes are no
    # longer overridden.
    expected_manifest = (
        f'{self.base_tmp_dir_spec}{process_spec}/ocdbt_tmp_meta/'
        if context_has_process_spec
        else f'{self.base_tmp_dir_spec}ocdbt_tmp_meta/'
    )
    self.assertEqual(kvstore_tspec['manifest'], expected_manifest)
    self.assertNotIn('btree_node_data_prefix', kvstore_tspec)
    self.assertNotIn('version_tree_node_data_prefix', kvstore_tspec)
    self.assertNotIn('value_data_prefix', kvstore_tspec)

    expected_base_path = (
        f'{self.directory}/{process_spec}/'
        if use_process_spec
        else f'{self.directory}/'
    )
    self._verify_kvstack_spec(
        kvstore_tspec['base'],
        expected_base_path,
        expected_base_layer_prefix=(
            f'{process_spec}/' if context_has_process_spec else None
        ),
    )

  @parameterized.product(
      use_process_spec=(True, False),
      context_has_process_spec=(True, False),
      store_ocdbt_metadata_and_values_separately=(True, False),
  )
  def test_write_mode(
      self,
      use_process_spec: bool,
      context_has_process_spec: bool,
      store_ocdbt_metadata_and_values_separately: bool,
  ):
    process_spec = ts_utils.OcdbtProcessSpec(process_id='w13')
    temporary_metadata_context = ts_utils.OcdbtTemporaryMetadataContext(
        path=epath.Path(self.temporary_metadata_path),
        process_spec=process_spec if context_has_process_spec else None,
    )

    kvstore_tspec = ts_utils.build_kvstore_tspec(
        directory=self.directory,
        use_ocdbt=True,
        ocdbt_process_spec=process_spec if use_process_spec else None,
        ocdbt_write_options=ts_utils.OcdbtKvStoreWriteOptions(
            mode=ts_utils.OcdbtWriteMode.WRITE,
            store_ocdbt_metadata_and_values_separately=(
                store_ocdbt_metadata_and_values_separately
            ),
        ),
        ocdbt_temporary_metadata_context=temporary_metadata_context,
    )

    # Manifest spec is set to the temporary metadata path, and prefixes are
    # overridden to match the routing prefix of kvstack layer configured with
    # temporary metadata path.
    expected_manifest = (
        f'{self.base_tmp_dir_spec}{process_spec}/ocdbt_tmp_meta/'
        if context_has_process_spec
        else f'{self.base_tmp_dir_spec}ocdbt_tmp_meta/'
    )
    expected_metadata_prefix = (
        f'ocdbt_tmp_meta/{process_spec}/'
        if context_has_process_spec
        else 'ocdbt_tmp_meta/'
    )
    self.assertEqual(kvstore_tspec['manifest'], expected_manifest)
    self.assertEqual(
        kvstore_tspec['btree_node_data_prefix'], expected_metadata_prefix
    )
    self.assertEqual(
        kvstore_tspec['version_tree_node_data_prefix'],
        expected_metadata_prefix,
    )

    if context_has_process_spec:
      expected_value_prefix = (
          f'{process_spec}/ocdbt_data/'
          if store_ocdbt_metadata_and_values_separately
          else f'{process_spec}/d/'
      )
      self.assertEqual(
          kvstore_tspec['value_data_prefix'], expected_value_prefix
      )
    elif store_ocdbt_metadata_and_values_separately:
      self.assertEqual(kvstore_tspec['value_data_prefix'], 'ocdbt_data/')
    else:
      self.assertNotIn('value_data_prefix', kvstore_tspec)

    expected_base_path = (
        f'{self.directory}/{process_spec}/'
        if use_process_spec
        else f'{self.directory}/'
    )
    self._verify_kvstack_spec(
        kvstore_tspec['base'],
        expected_base_path,
        expected_base_layer_prefix=(
            f'{process_spec}/' if context_has_process_spec else None
        ),
    )

  @parameterized.product(
      use_process_spec=(True, False),
      store_ocdbt_metadata_and_values_separately=(True, False),
  )
  def test_commit_temporary_metadata_mode(
      self,
      use_process_spec: bool,
      store_ocdbt_metadata_and_values_separately: bool,
  ):
    process_spec = None
    if use_process_spec:
      process_spec = ts_utils.OcdbtProcessSpec(process_id='w13')

    kvstore_tspec = ts_utils.build_kvstore_tspec(
        directory=self.directory,
        use_ocdbt=True,
        ocdbt_process_spec=process_spec,
        ocdbt_write_options=ts_utils.OcdbtKvStoreWriteOptions(
            mode=ts_utils.OcdbtWriteMode.COMMIT_TEMPORARY,
            store_ocdbt_metadata_and_values_separately=(
                store_ocdbt_metadata_and_values_separately
            ),
        ),
        ocdbt_temporary_metadata_context=self.temporary_metadata_context,
    )

    expected_base_path = (
        f'{self.directory}/'
        if not use_process_spec
        else f'{self.directory}/{str(process_spec)}/'
    )

    # Manifest spec is not overridden for temporary path but can be overridden
    # for 'file' driver.
    if _is_using_file_driver():
      self.assertEqual(
          kvstore_tspec['manifest'],
          _base_file_driver_spec(expected_base_path),
      )
    else:
      self.assertNotIn('manifest', kvstore_tspec)

    # Prefixes are set according to store_ocdbt_metadata_and_values_separately.
    if store_ocdbt_metadata_and_values_separately:
      self.assertEqual(kvstore_tspec['value_data_prefix'], 'ocdbt_data/')
      self.assertEqual(kvstore_tspec['btree_node_data_prefix'], 'ocdbt_meta/')
      self.assertEqual(
          kvstore_tspec['version_tree_node_data_prefix'], 'ocdbt_meta/'
      )
    else:
      self.assertNotIn('value_data_prefix', kvstore_tspec)
      self.assertNotIn('btree_node_data_prefix', kvstore_tspec)
      self.assertNotIn('version_tree_node_data_prefix', kvstore_tspec)

    # kvstack spec is independent of the mode and write options.
    self._verify_kvstack_spec(kvstore_tspec['base'], expected_base_path)

  def test_commit_temporary_metadata_mode_requires_context(self):
    with self.assertRaisesRegex(
        ValueError,
        'OCDBT commit mode requires temporary metadata context.',
    ):
      ts_utils.build_kvstore_tspec(
          directory=self.directory,
          use_ocdbt=True,
          ocdbt_write_options=ts_utils.OcdbtKvStoreWriteOptions(
              mode=ts_utils.OcdbtWriteMode.COMMIT_TEMPORARY,
          ),
          ocdbt_temporary_metadata_context=None,
      )

  @parameterized.product(
      mode=(
          ts_utils.OcdbtWriteMode.COMMIT_TEMPORARY,
          ts_utils.OcdbtWriteMode.MERGE,
      ),
      use_process_spec=(False, True),
  )
  def test_commit_and_merge_modes_reject_process_spec_in_context(
      self,
      mode: ts_utils.OcdbtWriteMode,
      use_process_spec: bool,
  ):
    process_spec = ts_utils.OcdbtProcessSpec(process_id='h0')
    with self.assertRaisesRegex(
        ValueError,
        f'OCDBT {mode.value} mode does not support per-process temporary',
    ):
      ts_utils.build_kvstore_tspec(
          directory=self.directory,
          use_ocdbt=True,
          ocdbt_process_spec=process_spec if use_process_spec else None,
          ocdbt_write_options=ts_utils.OcdbtKvStoreWriteOptions(
              mode=mode,
          ),
          ocdbt_temporary_metadata_context=(
              ts_utils.OcdbtTemporaryMetadataContext(
                  path=epath.Path(self.temporary_metadata_path),
                  process_spec=process_spec,
              )
          ),
      )

  @parameterized.product(
      write_mode=(None, ts_utils.OcdbtWriteMode.WRITE),
  )
  def test_conflicting_process_specs_raises(
      self,
      write_mode: ts_utils.OcdbtWriteMode | None,
  ):
    write_options = (
        ts_utils.OcdbtKvStoreWriteOptions(mode=write_mode)
        if write_mode is not None
        else None
    )
    with self.assertRaisesRegex(
        ValueError,
        'Conflicting process_spec',
    ):
      ts_utils.build_kvstore_tspec(
          directory=self.directory,
          use_ocdbt=True,
          ocdbt_process_spec=ts_utils.OcdbtProcessSpec(process_id='h0'),
          ocdbt_write_options=write_options,
          ocdbt_temporary_metadata_context=(
              ts_utils.OcdbtTemporaryMetadataContext(
                  path=epath.Path(self.temporary_metadata_path),
                  process_spec=ts_utils.OcdbtProcessSpec(process_id='h1'),
              )
          ),
      )

  @parameterized.product(
      store_ocdbt_metadata_and_values_separately=(True, False),
  )
  def test_merge_mode(
      self,
      store_ocdbt_metadata_and_values_separately: bool,
  ):
    child_process_spec = ts_utils.OcdbtProcessSpec(process_id='h0')
    temporary_metadata_context = ts_utils.OcdbtTemporaryMetadataContext(
        path=epath.Path(self.temporary_metadata_path),
        process_spec=None,
    )

    merge_options = ts_utils.OcdbtKvStoreWriteOptions(
        mode=ts_utils.OcdbtWriteMode.MERGE,
        store_ocdbt_metadata_and_values_separately=(
            store_ocdbt_metadata_and_values_separately
        ),
    )

    expected_base_path = f'{self.directory}/'
    base_file_driver_spec = _base_file_driver_spec(expected_base_path)
    if _is_using_file_driver():
      base_file_driver_spec = {
          **base_file_driver_spec,
          'file_io_locking': {'mode': 'non_atomic'},
      }
    expected_merge_layers = [
        {'base': base_file_driver_spec},
        {
            'prefix': 'ocdbt_tmp_meta/',
            'base': self.base_tmp_dir_spec,
        },
    ]

    with self.subTest('child'):
      child_merge_spec = ts_utils.build_kvstore_tspec(
          directory=self.directory,
          use_ocdbt=True,
          ocdbt_process_spec=child_process_spec,
          ocdbt_write_options=merge_options,
          ocdbt_temporary_metadata_context=temporary_metadata_context,
      )
      self.assertDictEqual(
          child_merge_spec['base'],
          {
              'driver': 'kvstack',
              'layers': expected_merge_layers,
          },
      )
      self.assertEqual(
          child_merge_spec['manifest'],
          f'{self.base_tmp_dir_spec}{child_process_spec}/ocdbt_tmp_meta/',
      )
      self.assertNotIn('btree_node_data_prefix', child_merge_spec)
      self.assertNotIn('version_tree_node_data_prefix', child_merge_spec)
      self.assertNotIn('value_data_prefix', child_merge_spec)
      self.assertNotIn('config', child_merge_spec)
      self.assertNotIn('assume_config', child_merge_spec)
      self.assertNotIn('target_data_file_size', child_merge_spec)
      self.assertIsNotNone(ts.KvStore.Spec(child_merge_spec))

    with self.subTest('parent'):
      parent_merge_spec = ts_utils.build_kvstore_tspec(
          directory=self.directory,
          use_ocdbt=True,
          ocdbt_write_options=merge_options,
          ocdbt_temporary_metadata_context=temporary_metadata_context,
      )
      self.assertDictEqual(
          parent_merge_spec['base'],
          {
              'driver': 'kvstack',
              'layers': expected_merge_layers,
          },
      )
      if _is_using_file_driver():
        self.assertEqual(
            parent_merge_spec['manifest'],
            _base_file_driver_spec(expected_base_path),
        )
      else:
        self.assertNotIn('manifest', parent_merge_spec)

      if store_ocdbt_metadata_and_values_separately:
        self.assertEqual(parent_merge_spec['value_data_prefix'], 'ocdbt_data/')
        self.assertEqual(
            parent_merge_spec['btree_node_data_prefix'], 'ocdbt_meta/'
        )
        self.assertEqual(
            parent_merge_spec['version_tree_node_data_prefix'], 'ocdbt_meta/'
        )
      else:
        self.assertNotIn('value_data_prefix', parent_merge_spec)
        self.assertNotIn('btree_node_data_prefix', parent_merge_spec)
        self.assertNotIn('version_tree_node_data_prefix', parent_merge_spec)

      self.assertIsNotNone(ts.KvStore.Spec(parent_merge_spec))

  @parameterized.product(
      gcs_backend=('gcs', 'gcs_grpc'),
      use_process_spec=(True, False),
      context_has_process_spec=(True, False),
      has_object_path=(True, False),
  )
  def test_gcs_path_with_temporary_metadata_context(
      self,
      gcs_backend: str,
      use_process_spec: bool,
      context_has_process_spec: bool,
      has_object_path: bool,
  ):
    directory = (
        'gs://gcs_bucket/object_path' if has_object_path else 'gs://gcs_bucket'
    )
    process_spec = ts_utils.OcdbtProcessSpec(process_id='w13')
    temporary_metadata_context = ts_utils.OcdbtTemporaryMetadataContext(
        path=epath.Path(self.temporary_metadata_path),
        process_spec=process_spec if context_has_process_spec else None,
    )
    if has_object_path and use_process_spec:
      expected_path = f'object_path/{process_spec}/'
    elif has_object_path:
      expected_path = 'object_path/'
    elif use_process_spec:
      expected_path = f'{process_spec}/'
    else:
      expected_path = ''

    with unittest.mock.patch.dict(
        os.environ, {'TENSORSTORE_GCS_BACKEND': gcs_backend}
    ):
      kvstore_tspec = ts_utils.build_kvstore_tspec(
          directory=directory,
          use_ocdbt=True,
          ocdbt_process_spec=process_spec if use_process_spec else None,
          ocdbt_write_options=ts_utils.OcdbtKvStoreWriteOptions(
              mode=ts_utils.OcdbtWriteMode.WRITE,
          ),
          ocdbt_temporary_metadata_context=temporary_metadata_context,
      )

    self.assertEqual(
        kvstore_tspec['target_data_file_size'],
        ts_utils._GCS_OCDBT_TARGET_DATA_FILE_SIZE,
    )
    self.assertTrue(ts_utils.is_remote_storage(kvstore_tspec))
    expected_base_layer: ts_utils.JsonSpec = {
        'base': {
            'driver': gcs_backend,
            'bucket': 'gcs_bucket',
            'path': expected_path,
        },
    }
    if context_has_process_spec:
      expected_base_layer['prefix'] = f'{process_spec}/'
    self.assertDictEqual(
        kvstore_tspec['base'],
        {
            'driver': 'kvstack',
            'layers': [
                expected_base_layer,
                {
                    'prefix': 'ocdbt_tmp_meta/',
                    'base': self.base_tmp_dir_spec,
                },
            ],
        },
    )
    # Ensure TensorStore accepts the KvStore spec without error.
    self.assertIsNotNone(ts.KvStore.Spec(kvstore_tspec))



class GetTensorStoreRawBytesTest(parameterized.TestCase):

  def test_get_tensorstore_raw_bytes(self):
    bytes_written = ts_utils.get_tensorstore_raw_bytes(
        serialization_types.IoDirection.WRITE
    )
    self.assertIsInstance(bytes_written, int)
    self.assertGreaterEqual(bytes_written, 0)

    bytes_read = ts_utils.get_tensorstore_raw_bytes(
        serialization_types.IoDirection.READ
    )
    self.assertIsInstance(bytes_read, int)
    self.assertGreaterEqual(bytes_read, 0)

  def test_mock_metrics(self):
    fake_metrics = [{
        'name': '/tensorstore/kvstore/file/bytes_written',
        'values': [{'value': 1234}],
    }]
    with unittest.mock.patch.object(
        ts, 'experimental_collect_matching_metrics', return_value=fake_metrics
    ):
      self.assertEqual(
          ts_utils.get_tensorstore_raw_bytes(
              serialization_types.IoDirection.WRITE
          ),
          1234,
      )

  @parameterized.product(
      use_ocdbt=(False, True),
      use_zarr3=(False, True),
  )
  def test_live_tensorstore_configurations(self, use_ocdbt, use_zarr3):
    tmpdir = tempfile.mkdtemp()
    driver = 'zarr3' if use_zarr3 else 'zarr'
    kvstore_spec = {'driver': 'file', 'path': tmpdir}
    if use_ocdbt:
      kvstore_spec = {'driver': 'ocdbt', 'base': kvstore_spec}

    metadata: dict[str, Any] = {'shape': [100, 100]}
    if use_zarr3:
      metadata['data_type'] = 'float32'
      metadata['chunk_grid'] = {
          'name': 'regular',
          'configuration': {'chunk_shape': [50, 50]},
      }
    else:
      metadata['dtype'] = '<f4'
      metadata['chunks'] = [50, 50]
      metadata['compressor'] = None

    spec = {
        'driver': driver,
        'kvstore': kvstore_spec,
        'metadata': metadata,
    }

    init_write = ts_utils.get_tensorstore_raw_bytes(
        serialization_types.IoDirection.WRITE
    )
    init_read = ts_utils.get_tensorstore_raw_bytes(
        serialization_types.IoDirection.READ
    )

    t = ts.open(spec, create=True, open=True).result()
    arr = np.ones((100, 100), dtype=np.float32)
    t.write(arr).result()

    post_write = ts_utils.get_tensorstore_raw_bytes(
        serialization_types.IoDirection.WRITE
    )
    diff_write = post_write - init_write

    _ = t.read().result()
    post_read = ts_utils.get_tensorstore_raw_bytes(
        serialization_types.IoDirection.READ
    )
    diff_read = post_read - init_read

    # Since no compression is used, raw bytes transferred must be at least
    # equal to the uncompressed array size (100 * 100 * 4 = 40,000 bytes) plus
    # any metadata/manifest overhead.
    self.assertGreaterEqual(diff_write, arr.nbytes)
    self.assertGreaterEqual(diff_read, arr.nbytes)


class ZarrMetadataFromTensorstoreTest(parameterized.TestCase):

  @parameterized.product(
      use_zarr3=(False, True),
      wrap_cast=(False, True),
      case=(
          (
              ts_utils.ZstdCompression(level=2),
              value_metadata.Compression('zstd', 2),
          ),
          (
              ts_utils.BloscCompression(cname='zstd', clevel=4),
              value_metadata.Compression('blosc_zstd', 4),
          ),
      ),
  )
  def test_extracts_zarr_metadata_and_unwraps_cast_adapter(
      self,
      use_zarr3: bool,
      wrap_cast: bool,
      case: tuple[ts_utils.CompressionSpec, value_metadata.Compression],
  ):
    compression, expected = case
    tmpdir = self.create_tempdir().full_path
    if use_zarr3:
      metadata = {
          'shape': [4, 4],
          'data_type': 'float32',
          'chunk_grid': {
              'name': 'regular',
              'configuration': {'chunk_shape': [4, 4]},
          },
          'codecs': [
              {'name': 'bytes'},
              compression.zarr3_codec(),
          ],
      }
    else:
      metadata = {
          'shape': [4, 4],
          'dtype': '<f4',
          'chunks': [4, 4],
          'compressor': compression.zarr2_compressor(),
      }
    spec: dict[str, Any] = {
        'driver': 'zarr3' if use_zarr3 else 'zarr',
        'kvstore': {'driver': 'file', 'path': tmpdir},
        'metadata': metadata,
    }
    ts.open(spec, create=True, open=True).result()
    read_spec: dict[str, Any] = {
        'driver': spec['driver'],
        'kvstore': spec['kvstore'],
    }
    if wrap_cast:
      read_spec = {'driver': 'cast', 'dtype': 'bfloat16', 'base': read_spec}
    store = ts.open(read_spec, open=True, read=True).result()
    meta = ts_utils.zarr_metadata_from_tensorstore(store)
    self.assertIsNotNone(meta)
    assert meta is not None
    self.assertEqual(meta.zarr_format, 3 if use_zarr3 else 2)
    self.assertEqual(meta.compression, expected)

  def test_returns_none_when_metadata_unavailable(self):
    self.assertIsNone(
        ts_utils.zarr_metadata_from_tensorstore(ts.array([1, 2, 3]))
    )


class ResolveCompressionSettingsTest(parameterized.TestCase):

  def test_empty(self):
    self.assertEqual(
        ts_utils.resolve_compression_settings([]), ('none', 'None')
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='array_metadata',
          metadatas=[
              ts_utils.ArrayMetadata(
                  param_name='a',
                  shape=(1,),
                  dtype=np.dtype('float32'),
                  write_shape=(1,),
                  chunk_shape=(1,),
                  use_ocdbt=True,
                  use_zarr3=False,
                  compression_algorithm='zstd',
                  compression_level=3,
              )
          ],
      ),
      dict(
          testcase_name='serialized_array_metadata',
          metadatas=[
              ts_utils.SerializedArrayMetadata(
                  param_name='a',
                  write_shape=(1,),
                  chunk_shape=(1,),
                  compression_algorithm='zstd',
                  compression_level=3,
              )
          ],
      ),
      dict(
          testcase_name='zarr_compression',
          metadatas=[
              value_metadata.Compression('zstd', 3),
              value_metadata.Compression('zstd', 3),
          ],
      ),
  )
  def test_uniform_settings(self, metadatas):
    self.assertEqual(
        ts_utils.resolve_compression_settings(metadatas), ('zstd', '3')
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='mixed_algorithm',
          metadatas=[
              value_metadata.Compression('zstd', 3),
              value_metadata.Compression('none'),
          ],
      ),
      dict(
          testcase_name='mixed_level',
          metadatas=[
              value_metadata.Compression('zstd', 1),
              value_metadata.Compression('zstd', 3),
          ],
      ),
      dict(
          testcase_name='mixed_across_types',
          metadatas=[
              ts_utils.SerializedArrayMetadata(
                  param_name='a',
                  write_shape=(1,),
                  chunk_shape=(1,),
                  compression_algorithm='zstd',
                  compression_level=3,
              ),
              value_metadata.Compression('none'),
          ],
      ),
  )
  def test_mixed_settings(self, metadatas):
    self.assertEqual(
        ts_utils.resolve_compression_settings(metadatas), ('mixed', 'mixed')
    )


class ResolveCompressionSpecTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='defaults_to_zstd',
          compression_spec=None,
          use_compression=None,
          expected=ts_utils.ZstdCompression(),
      ),
      dict(
          testcase_name='use_compression_true',
          compression_spec=None,
          use_compression=True,
          expected=ts_utils.ZstdCompression(),
      ),
      dict(
          testcase_name='use_compression_false',
          compression_spec=None,
          use_compression=False,
          expected=ts_utils.NoCompression(),
      ),
      dict(
          testcase_name='explicit_no_compression',
          compression_spec=ts_utils.NoCompression(),
          use_compression=None,
          expected=ts_utils.NoCompression(),
      ),
      dict(
          testcase_name='explicit_zstd_with_level',
          compression_spec=ts_utils.ZstdCompression(level=5),
          use_compression=None,
          expected=ts_utils.ZstdCompression(level=5),
      ),
  )
  def test_resolves_spec(
      self,
      compression_spec: ts_utils.CompressionSpec | None,
      use_compression: bool | None,
      expected: ts_utils.CompressionSpec,
  ):
    self.assertEqual(
        serialization_types.resolve_compression_spec(
            compression_spec=compression_spec,
            use_compression=use_compression,
        ),
        expected,
    )

  def test_rejects_both_arguments(self):
    with self.assertRaisesRegex(
        ValueError, 'Cannot specify both use_compression and compression_spec'
    ):
      serialization_types.resolve_compression_spec(
          compression_spec=ts_utils.ZstdCompression(),
          use_compression=False,
      )



if __name__ == '__main__':
  absltest.main()
