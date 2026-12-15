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

"""Utilities for validating and aligning PyTree structures during restore.

`BasePyTreeCheckpointHandler.restore` compares the user-provided `item` against
the on-disk value metadata tree. Depending on the restore mode, the two trees
must match exactly, may differ only at `PLACEHOLDER` leaves, or the metadata
tree is trimmed to the leaves present in `item` (`partial_restore=True`).
"""

# pylint: disable=g-bad-import-order,g-importing-member,unused-import,unused-wildcard-import,wildcard-import
import sys
from orbax.checkpoint.v0._src.handlers import restore_structure_utils as _mod
from orbax.checkpoint.v0._src.handlers.restore_structure_utils import *
from orbax.checkpoint.v0._src.handlers.restore_structure_utils import _structure_mismatch_error
from orbax.checkpoint.v0._src.handlers.restore_structure_utils import _align_structures_for_omission
from orbax.checkpoint.v0._src.handlers.restore_structure_utils import _align_structures_for_placeholders

sys.modules[__name__] = _mod
