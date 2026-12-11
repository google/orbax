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

"""Defines policies for when a checkpoint is saved."""

# pylint: disable=g-bad-import-order,g-importing-member,unused-import,unused-wildcard-import,wildcard-import
import sys
from orbax.checkpoint.v0._src.checkpoint_managers import save_decision_policy as _mod
from orbax.checkpoint.v0._src.checkpoint_managers.save_decision_policy import *
from orbax.checkpoint.v0._src.checkpoint_managers.save_decision_policy import _STEP_DURATION_WINDOW_SIZE
from orbax.checkpoint.v0._src.checkpoint_managers.save_decision_policy import _MIN_SAVE_DURATIONS_FOR_DYNAMIC_DEFERRAL
from orbax.checkpoint.v0._src.checkpoint_managers.save_decision_policy import _SAVE_DURATION_WINDOW_SIZE
from orbax.checkpoint.v0._src.checkpoint_managers.save_decision_policy import _ContinuousSaveDecision
from orbax.checkpoint.v0._src.checkpoint_managers.save_decision_policy import _log_save_decision

sys.modules[__name__] = _mod
