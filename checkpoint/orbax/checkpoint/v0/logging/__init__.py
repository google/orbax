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

"""Defines exported symbols for package orbax.checkpoint.logging.

Note: `CloudLogger` and `CloudLoggerOptions` are optional exports that require
the `google-cloud-logging` package to be installed separately, as Orbax does not
install it automatically.
"""

# pylint: disable=g-importing-member, g-bad-import-order, g-import-not-at-top, unused-import

from orbax.checkpoint.v0._src.logging.abstract_logger import AbstractLogger
from orbax.checkpoint.v0._src.logging.composite_logger import CompositeLogger
from orbax.checkpoint.v0._src.logging.standard_logger import StandardLogger
from orbax.checkpoint.v0.logging import step_statistics

try:
  from orbax.checkpoint.v0._src.logging.cloud_logger import CloudLogger  # pyrefly: ignore[missing-import]
  from orbax.checkpoint.v0._src.logging.cloud_logger import CloudLoggerOptions  # pyrefly: ignore[missing-import]
except ImportError:
  pass
