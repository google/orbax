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

"""CheckpointOperation telemetry log recorder for Orbax."""

# pylint: disable=g-bad-import-order,g-importing-member,unused-import,unused-wildcard-import,wildcard-import
import sys
from orbax.checkpoint.v0._src.logging import checkpoint_operation_logging as _mod
from orbax.checkpoint.v0._src.logging.checkpoint_operation_logging import *
from orbax.checkpoint.v0._src.logging.checkpoint_operation_logging import _MAX_BACKTRACE_FRAMES
from orbax.checkpoint.v0._src.logging.checkpoint_operation_logging import _MAX_SPANS
from orbax.checkpoint.v0._src.logging.checkpoint_operation_logging import _NS_PER_SEC
from orbax.checkpoint.v0._src.logging.checkpoint_operation_logging import _T
from orbax.checkpoint.v0._src.logging.checkpoint_operation_logging import _ALLOWED_DURATION_SPANS
from orbax.checkpoint.v0._src.logging.checkpoint_operation_logging import _LogProto
from orbax.checkpoint.v0._src.logging.checkpoint_operation_logging import _PROTO_STORAGE_TYPES
from orbax.checkpoint.v0._src.logging.checkpoint_operation_logging import _PROTO_STORAGE_LOCALITIES
from orbax.checkpoint.v0._src.logging.checkpoint_operation_logging import _safe_call
from orbax.checkpoint.v0._src.logging.checkpoint_operation_logging import _detect_runtime
from orbax.checkpoint.v0._src.logging.checkpoint_operation_logging import _get_runtime_metadata
from orbax.checkpoint.v0._src.logging.checkpoint_operation_logging import _populate_storage_metadata
from orbax.checkpoint.v0._src.logging.checkpoint_operation_logging import _set_completion

sys.modules[__name__] = _mod
