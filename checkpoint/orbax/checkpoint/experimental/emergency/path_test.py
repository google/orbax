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

"""Tests for emergency checkpointing path utilities."""

import json
from unittest import mock

from absl.testing import absltest
import jax
from jax.experimental import multihost_utils
import numpy as np
from orbax.checkpoint.experimental.emergency import path


class PathTest(absltest.TestCase):

  def test_sync_global_data_single_process(self):
    payload = {'process_id': 0, 'steps': [10, 20], 'tag': 'host-0'}
    self.assertEqual(path.sync_global_data(payload), [payload])

  def test_sync_global_data_pads_unequal_payloads_on_host(self):
    peer_payloads = [
        {'process_id': 0, 'note': 'café'},
        {},
        {'process_id': 2, 'steps': [100, 200, 300], 'label': 'longest-payload'},
    ]
    peer_bytes = [
        np.frombuffer(json.dumps(payload).encode('utf-8'), dtype=np.uint8)
        for payload in peer_payloads
    ]
    all_lens = np.array([[len(raw)] for raw in peer_bytes], dtype=np.int32)
    padded_peers = np.zeros(
        (len(peer_bytes), max(map(len, peer_bytes))), dtype=np.uint8
    )
    for i, raw in enumerate(peer_bytes):
      padded_peers[i, : len(raw)] = raw

    self.enter_context(
        mock.patch.object(
            jax,
            'process_count',
            autospec=True,
            return_value=len(peer_payloads),
        )
    )
    mock_allgather = self.enter_context(
        mock.patch.object(
            multihost_utils,
            'process_allgather',
            autospec=True,
            side_effect=[all_lens, padded_peers],
        )
    )

    # Any host-to-device transfer raises under this guard, so a `jnp.max` over
    # the gathered lengths fails here even on CPU.
    with jax.transfer_guard('disallow_explicit'):
      global_data = path.sync_global_data(peer_payloads[0])

    self.assertEqual(global_data, peer_payloads)
    self.assertEqual(mock_allgather.call_count, 2)
    (len_arg,), len_kwargs = mock_allgather.call_args_list[0]
    (data_arg,), data_kwargs = mock_allgather.call_args_list[1]
    self.assertIsInstance(len_arg, np.ndarray)
    self.assertIsInstance(data_arg, np.ndarray)
    self.assertEqual(len_kwargs, {'tiled': False})
    self.assertEqual(data_kwargs, {'tiled': False})
    np.testing.assert_array_equal(len_arg, all_lens[0])
    np.testing.assert_array_equal(data_arg, padded_peers[0])


if __name__ == '__main__':
  absltest.main()
