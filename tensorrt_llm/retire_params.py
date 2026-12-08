# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Versioned-execution (RETIRE) request parameters."""

import os
from dataclasses import dataclass

RETIRE_ENV_VAR = "TRTLLM_ENABLE_RETIRE"


def retire_enabled() -> bool:
    """Whether versioned execution was requested for this process.

    The flag is read by both the frontend and the executor; it must be set the
    same way for every process of one deployment.
    """
    return os.environ.get(RETIRE_ENV_VAR, "0").strip() == "1"


@dataclass(slots=True, frozen=True, kw_only=True)
class RetireParams:
    """Execution version of a request under versioned execution (RETIRE).

    Requests that share ``scope_id`` are successive versions of one logical
    execution. Submitting epoch ``e + 1`` supersedes epoch ``e``: the older
    version stops publishing output immediately, is drained, and the newer
    version may reuse the KV cache the older one had committed.

    Args:
        scope_id (str): Stable identifier of the execution being revised.
        epoch (int): Version number within the scope. The first request of a
            scope may use any epoch; each later request must use the previous
            epoch plus one.
    """

    scope_id: str
    epoch: int

    def __post_init__(self) -> None:
        if not isinstance(self.scope_id, str) or not self.scope_id.strip():
            raise ValueError("scope_id must be a non-empty string")
        if isinstance(self.epoch, bool) or not isinstance(self.epoch, int):
            raise TypeError("epoch must be an int")
        if self.epoch < 0:
            raise ValueError("epoch must be non-negative")
