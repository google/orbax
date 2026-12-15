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

# pylint: disable=g-bad-import-order,g-importing-member,unused-import,unused-wildcard-import,wildcard-import
import sys
from orbax.checkpoint.v0._src.serialization import ocdbt_utils as _mod
from orbax.checkpoint.v0._src.serialization.ocdbt_utils import *
from orbax.checkpoint.v0._src.serialization.ocdbt_utils import _SHARDING_SUFFIX_RE
from orbax.checkpoint.v0._src.serialization.ocdbt_utils import _ZARR_META_SUFFIX_RE
from orbax.checkpoint.v0._src.serialization.ocdbt_utils import _ZARR2_CHUNK_SUFFIX_RE
from orbax.checkpoint.v0._src.serialization.ocdbt_utils import _CHUNK_SUFFIX_RE
from orbax.checkpoint.v0._src.serialization.ocdbt_utils import _ZARR3_CHUNK_SUFFIX_RE
from orbax.checkpoint.v0._src.serialization.ocdbt_utils import _ZARR2_REL_CHUNK_RE
from orbax.checkpoint.v0._src.serialization.ocdbt_utils import _ZARR3_REL_CHUNK_RE
from orbax.checkpoint.v0._src.serialization.ocdbt_utils import _validate_params
from orbax.checkpoint.v0._src.serialization.ocdbt_utils import _decode
from orbax.checkpoint.v0._src.serialization.ocdbt_utils import _entry_byte_size
from orbax.checkpoint.v0._src.serialization.ocdbt_utils import _collect_ocdbt_node_entries
from orbax.checkpoint.v0._src.serialization.ocdbt_utils import _resolve_ocdbt_tensor_name

sys.modules[__name__] = _mod
