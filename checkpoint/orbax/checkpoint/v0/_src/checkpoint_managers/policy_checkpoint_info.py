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

"""Checkpoint info for checkpoint policies."""

import datetime
from typing import Any, Protocol, TYPE_CHECKING


class PolicyCheckpointInfo(Protocol):
  """Protocol for info about checkpoint policies."""

  # Declare read-only properties for static type checkers so read-only
  # implementations (such as v1 `CheckpointMetadata`) satisfy this protocol,
  # while keeping plain annotations at runtime so `@dataclass` subclasses that
  # inherit from `PolicyCheckpointInfo` do not inherit read-only descriptors.
  # TODO: b/595691995 - Remove the TYPE_CHECKING guard once external dataclass
  # subclasses stop inheriting from `PolicyCheckpointInfo`.
  if TYPE_CHECKING:

    @property
    def step(self) -> int:
      ...

    @property
    def metrics(self) -> Any | None:
      ...

    @property
    def time(self) -> datetime.datetime:
      ...

  else:
    step: int
    metrics: Any | None
    time: datetime.datetime
