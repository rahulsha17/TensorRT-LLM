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
"""Frontend output authority for versioned execution (RETIRE).

The frontend is the only place a superseded version can still reach a
consumer, so revocation happens here first: before a successor is submitted,
the predecessor's result is closed and every response it has not yet handed
to its consumer is discarded. The executor drains the predecessor afterwards;
its late responses can no longer be observed.
"""

import threading
import weakref
from dataclasses import dataclass
from typing import Optional

from ..llmapi.utils import AsyncQueue
from ..retire_params import RETIRE_ENV_VAR, RetireParams, retire_enabled
from .utils import RequestError


class RequestSupersededError(RequestError):
    """A newer epoch of the request's RETIRE scope replaced it."""

    def __init__(self, scope_id: str, epoch: int, successor_epoch: int):
        super().__init__(
            f"RETIRE scope {scope_id!r}: epoch {epoch} was superseded by epoch {successor_epoch}"
        )
        self.scope_id = scope_id
        self.epoch = epoch
        self.successor_epoch = successor_epoch


class ExecutionGate:
    """Output authority of one result.

    The gate is shared by every view of the result (``RequestOutput`` copies
    the result's attributes), so revocation through any view closes all of
    them. A consumer handles a response only while holding ``lock`` and only
    if the gate is still open; revocation takes the same lock, so a response
    is either handled before revocation or never.
    """

    __slots__ = ("lock", "superseded")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.superseded: Optional[RequestSupersededError] = None

    def revoke(self, error: RequestSupersededError) -> bool:
        """Close the gate. Returns False if it was already closed."""
        with self.lock:
            if self.superseded is not None:
                return False
            self.superseded = error
            return True


@dataclass
class _ScopeVersion:
    epoch: int
    gate: ExecutionGate
    # Wakes a consumer blocked on the result's queue. Held weakly so the
    # registry does not keep finished results alive.
    queue_ref: Optional[weakref.ref]


def _wake(queue, error: RequestSupersededError) -> None:
    """Unblock a consumer waiting on ``queue``; the gate already refuses output."""
    try:
        queue.put(error)
    except AsyncQueue.EventLoopShutdownError:
        # The consumer's event loop is gone, so nobody is waiting.
        pass


class RetireFrontend:
    """Per-executor registry of the current version of each RETIRE scope."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._scopes: dict[str, _ScopeVersion] = {}

    @staticmethod
    def check_enabled() -> None:
        if not retire_enabled():
            raise ValueError(
                f"retire_params requires versioned execution; set "
                f"{RETIRE_ENV_VAR}=1 for the frontend and every executor."
            )

    def advance(self, params: RetireParams) -> ExecutionGate:
        """Validate the version and revoke the one it supersedes.

        Must run before the request is submitted, so the predecessor is closed
        before any successor output exists.

        Returns:
            The new version's gate, to attach to its result with ``bind``.

        Raises:
            ValueError: If the epoch is not the scope's current epoch plus one.
        """
        with self._lock:
            current = self._scopes.get(params.scope_id)
            if current is not None and params.epoch != current.epoch + 1:
                raise ValueError(
                    f"RETIRE scope {params.scope_id!r} is at epoch "
                    f"{current.epoch}; the next request must use epoch "
                    f"{current.epoch + 1}, got {params.epoch}"
                )
            gate = ExecutionGate()
            self._scopes[params.scope_id] = _ScopeVersion(
                epoch=params.epoch, gate=gate, queue_ref=None
            )
        if current is not None:
            error = RequestSupersededError(params.scope_id, current.epoch, params.epoch)
            queue = current.queue_ref() if current.queue_ref is not None else None
            if current.gate.revoke(error) and queue is not None:
                _wake(queue, error)
        return gate

    def bind(self, params: RetireParams, gate: ExecutionGate, queue: object) -> None:
        """Record the queue a later revocation must wake."""
        with self._lock:
            current = self._scopes.get(params.scope_id)
            if current is not None and current.gate is gate:
                current.queue_ref = weakref.ref(queue)
                return
        # A newer epoch was admitted while this one was being submitted; its
        # revocation could not wake this queue yet.
        if gate.superseded is not None:
            _wake(queue, gate.superseded)

    def forget(self, scope_id: str) -> None:
        """Drop a scope; its next request may start at any epoch."""
        with self._lock:
            self._scopes.pop(scope_id, None)
