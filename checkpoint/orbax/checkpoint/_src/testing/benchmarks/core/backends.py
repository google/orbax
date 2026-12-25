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

"""Identifies the JAX backend the benchmarks run on."""

import jax


def platform_version() -> str:
  """Returns the JAX client platform_version string, or empty if unavailable."""
  devices = jax.devices()
  if not devices:
    return ''
  client = getattr(devices[0], 'client', None)
  return str(getattr(client, 'platform_version', '') or '')


def is_simdevice() -> bool:
  """Returns whether JAX runs on SimDevice, simulated TPUs on CPU.

  SimDevice reports its platform as TPU and (since cl/1042282557) may report
  real TPU device_kind strings, so check both the device repr and the canonical
  client platform_version (which works on direct PJRT and Pathways).
  """
  devices = jax.devices()
  if not devices:
    return False
  if str(devices[0]).startswith('SimDevice'):
    return True
  return 'simdevice' in platform_version().lower()
