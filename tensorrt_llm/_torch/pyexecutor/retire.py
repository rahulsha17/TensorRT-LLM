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
"""Executor side of versioned execution (RETIRE) for aggregated serving.

A revision replaces the current version of a scope (the predecessor) with a
new one (the successor). The executor runs it in four steps:

ADVANCE
    When the successor is queued, the predecessor is cancelled through the
    ordinary cancellation path and its KV cache manager is asked to keep the
    predecessor's cache open on release (``retain_on_release``).
FENCE
    The successor stays in the waiting queue until the predecessor has been
    terminated through ``_terminate_request`` and is in no batch whose sampling
    the executor has not yet synchronized. Only then may the successor run.
    A superseded version that no batch in flight includes is terminated as
    soon as the revision is seen, so its successor's fence opens at once.
    A successor takes its predecessor's place in admission order, so a
    revision is admitted ahead of work that arrived after the version it
    replaces, as that version would have been.
ALIGN
    At activation, the certified prefix is the longest common prefix of the
    predecessor's committed tokens and the successor's prompt, in whole
    blocks, short of the prompt's last token, which is always recomputed.
RESUME / RECLAIM
    The successor is admitted normally and matches the retained committed
    pages through the reuse tree. Once its cache exists, the predecessor's
    cache is closed. A hold that no successor adopts is closed when the
    successor leaves, and at the latest after a fixed, non-extendable deadline.
    A held cache is suspended once the fence opens, so its pages may move to a
    lower cache level instead of occupying the GPU. A hold never blocks
    another request: once a resume or allocation fails while a retained cache
    may hold GPU pages (it is not yet suspended, the GPU is the last cache
    level, or the last level is nearly full), every hold is closed, and its
    prefix stays reusable until evicted.

A superseded predecessor is never scheduled again, so it drains after the
batch already in flight. Closes are queued and run by ``flush_releases``,
which the executor calls once the next forward step has been launched, so
reclaiming overlaps GPU work instead of delaying the next schedule.

This class only decides; the executor owns every request and resource.
Physical release is always the KV cache manager's own close, and every
termination still goes through ``_terminate_request``.
"""

import os
import time
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Callable,
    Collection,
    Dict,
    Iterable,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm.retire_params import RetireParams

    from .llm_request import LlmRequest

DEFAULT_HOLD_TIMEOUT_S = 30.0
HOLD_TIMEOUT_ENV_VAR = "TRTLLM_RETIRE_HOLD_TIMEOUT_S"


def hold_timeout_from_env() -> float:
    """How long a retained prefix waits for its successor, in seconds."""
    raw = os.environ.get(HOLD_TIMEOUT_ENV_VAR)
    if raw is None or not raw.strip():
        return DEFAULT_HOLD_TIMEOUT_S
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(
            f"{HOLD_TIMEOUT_ENV_VAR} must be a number of seconds, got {raw!r}"
        ) from None
    if not value > 0 or value == float("inf"):
        raise ValueError(f"{HOLD_TIMEOUT_ENV_VAR} must be positive and finite, got {raw!r}")
    return value


class RetainingKVCacheManager(Protocol):
    """The part of ``KVCacheManagerV2`` the coordinator uses."""

    tokens_per_block: int
    kv_cache_map: Dict[int, object]

    def retain_on_release(self, request_id: int) -> None: ...

    def cancel_retain_on_release(self, request_id: int) -> None: ...

    def has_retained(self, request_id: int) -> bool: ...

    def suspend_retained(self, request_id: int) -> bool: ...

    def retained_committed_tokens(self, request_id: int) -> Optional[Sequence]: ...

    def release_retained(self, request_id: int) -> bool: ...

    def take_retained_capacity_failures(self) -> int: ...


@dataclass
class _Transition:
    """One revision: from a predecessor (maybe already gone) to a successor."""

    scope_id: str
    successor_id: int
    # Request whose drain the successor waits for; None when nothing runs.
    predecessor_id: Optional[int]
    # Namespace of the predecessor's cache, which the successor must share.
    predecessor_namespace: Optional[Tuple[Optional[str], Optional[int]]]
    fenced: bool = False
    # Request id under which the KV cache manager retains the cache.
    hold_id: Optional[int] = None
    hold_deadline: float = 0.0
    successor: Optional["LlmRequest"] = None
    certified_tokens: int = 0
    # Clock readings for the per-stage waits in RetireStats.
    queued_at: float = 0.0
    fenced_at: Optional[float] = None
    activated_at: Optional[float] = None


@dataclass
class _Scope:
    epoch: int
    # Request id of the current epoch while it is queued or running.
    owner_id: Optional[int]


@dataclass
class RetireStats:
    revisions: int = 0
    rejected: int = 0
    predecessors_cancelled: int = 0
    holds: int = 0
    cold_successors: int = 0
    certified_tokens: int = 0
    adopted_tokens: int = 0
    adoption_shortfalls: int = 0
    hold_timeouts: int = 0
    abandoned_holds: int = 0
    # Holds released because an allocation failed while they were kept.
    pressure_releases: int = 0
    fence_iterations: int = 0
    # Seconds summed over revisions: queued until the fence opened, fence until
    # activation, and activation until the successor had a cache.
    fence_wait_s: float = 0.0
    activation_wait_s: float = 0.0
    admission_wait_s: float = 0.0
    admitted_successors: int = 0


class RetireCoordinator:
    """Decides revision order for one single-rank, aggregated executor."""

    def __init__(
        self,
        kv_cache_manager: RetainingKVCacheManager,
        *,
        hold_timeout_s: float = DEFAULT_HOLD_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not 0 < hold_timeout_s < float("inf"):
            raise ValueError("hold_timeout_s must be positive and finite")
        self._kv = kv_cache_manager
        self._hold_timeout_s = float(hold_timeout_s)
        self._clock = clock
        self._scopes: Dict[str, _Scope] = {}
        # Successor request id -> its transition, until the transition ends.
        self._transitions: Dict[int, _Transition] = {}
        # Request ids rejected at intake, with the reason, until validated.
        self._rejected: Dict[int, str] = {}
        # Request id -> scope id of each queued or running version.
        self._versions: Dict[int, str] = {}
        # Successor request id -> the request id whose arrival orders its
        # admission: that of the first version of its scope still in line.
        self._places: Dict[int, int] = {}
        # Request id -> (cache salt, LoRA task) of each activated version.
        self._namespaces: Dict[int, Tuple[Optional[str], Optional[int]]] = {}
        # Superseded versions that must not be scheduled again.
        self._superseded: set[int] = set()
        # Holds whose close waits for flush_releases.
        self._pending_releases: List[int] = []
        self.stats = RetireStats()

    # ADVANCE -------------------------------------------------------------

    def observe_queued(self, items: Iterable[Tuple[int, "RetireParams"]]) -> List[int]:
        """Record newly queued versions and start the revisions they request.

        Args:
            items: ``(request_id, retire_params)`` of each newly queued request
                that carries RETIRE parameters, in arrival order.

        Returns:
            Request ids the executor must cancel: superseded predecessors and
            superseded successors that never started.
        """
        to_cancel: List[int] = []
        now = self._clock()
        for request_id, params in items:
            scope = self._scopes.get(params.scope_id)
            if scope is None:
                self._scopes[params.scope_id] = _Scope(epoch=params.epoch, owner_id=request_id)
                self._versions[request_id] = params.scope_id
                continue
            if params.epoch <= scope.epoch:
                self._rejected[request_id] = (
                    f"RETIRE scope {params.scope_id!r} is at epoch "
                    f"{scope.epoch}; epoch {params.epoch} is stale"
                )
                self.stats.rejected += 1
                continue
            self.stats.revisions += 1
            scope.epoch = params.epoch
            predecessor_id = scope.owner_id
            scope.owner_id = request_id
            self._versions[request_id] = params.scope_id
            if predecessor_id is not None:
                self._places[request_id] = self._places.pop(predecessor_id, predecessor_id)
            pending = self._transitions.get(predecessor_id) if predecessor_id is not None else None
            if pending is not None and pending.successor is None:
                # The superseded version never started: this successor takes
                # over its wait and whatever prefix it was promised.
                del self._transitions[predecessor_id]
                self._versions.pop(predecessor_id, None)
                pending.successor_id = request_id
                pending.queued_at = now
                self._transitions[request_id] = pending
                to_cancel.append(predecessor_id)
                continue
            transition = _Transition(
                scope_id=params.scope_id,
                successor_id=request_id,
                predecessor_id=predecessor_id,
                predecessor_namespace=(
                    self._namespaces.get(predecessor_id) if predecessor_id is not None else None
                ),
                queued_at=now,
            )
            self._transitions[request_id] = transition
            if predecessor_id is not None:
                self._kv.retain_on_release(predecessor_id)
                self._superseded.add(predecessor_id)
                to_cancel.append(predecessor_id)
                self.stats.predecessors_cancelled += 1
        return to_cancel

    @property
    def superseded_ids(self) -> Collection[int]:
        """Superseded versions the executor must no longer schedule."""
        return self._superseded

    # FENCE ---------------------------------------------------------------

    def is_fencing(self, request_id: int) -> bool:
        """Whether a queued successor must stay queued."""
        transition = self._transitions.get(request_id)
        return transition is not None and not transition.fenced

    @property
    def has_fencing(self) -> bool:
        return any(not t.fenced for t in self._transitions.values())

    def poll(self, *, live_ids: Collection[int], unsynchronized_ids: Collection[int]) -> None:
        """Advance every transition; call once per executor iteration.

        Args:
            live_ids: Requests that are queued, active, or awaiting
                termination. A request absent from it has been terminated.
            unsynchronized_ids: Requests in a batch whose sampling the
                executor has not synchronized yet.
        """
        now = self._clock()
        # A failed resume or allocation while retained pages sit on the GPU
        # means they are in the way of running or admitting a request; release
        # every hold, this poll's included, so their prefixes become evictable.
        pressure = self._kv.take_retained_capacity_failures() > 0
        for successor_id, transition in list(self._transitions.items()):
            if not transition.fenced:
                self._poll_fence(transition, live_ids, unsynchronized_ids, now)
                if not transition.fenced:
                    self.stats.fence_iterations += 1
                    continue
            if transition.hold_id is not None:
                self._poll_hold(transition, successor_id in live_ids, now)
            if transition.hold_id is not None and pressure:
                self.stats.pressure_releases += 1
                self._release_hold(transition)
            if transition.hold_id is None and (
                transition.successor is not None or successor_id not in live_ids
            ):
                self._end(successor_id)
        for request_id in [
            r for r in self._versions if r not in live_ids and r not in self._transitions
        ]:
            self._forget_version(request_id)
        for request_id in [r for r in self._rejected if r not in live_ids]:
            del self._rejected[request_id]

    def _poll_fence(
        self,
        transition: _Transition,
        live_ids: Collection[int],
        unsynchronized_ids: Collection[int],
        now: float,
    ) -> None:
        predecessor_id = transition.predecessor_id
        if predecessor_id is not None:
            if predecessor_id in live_ids or predecessor_id in unsynchronized_ids:
                return
            if self._kv.has_retained(predecessor_id):
                transition.hold_id = predecessor_id
                transition.hold_deadline = now + self._hold_timeout_s
                self.stats.holds += 1
                # Nothing in flight reads it any more: let its pages leave
                # the GPU while the hold keeps them owned.
                self._kv.suspend_retained(predecessor_id)
            else:
                # Terminated without a cache, or before the revision arrived.
                self._kv.cancel_retain_on_release(predecessor_id)
            self._forget_version(predecessor_id)
        transition.fenced = True
        transition.fenced_at = now
        self.stats.fence_wait_s += now - transition.queued_at

    def _poll_hold(self, transition: _Transition, successor_live: bool, now: float) -> None:
        successor = transition.successor
        if successor is not None and (successor.py_request_id in self._kv.kv_cache_map):
            adopted = int(getattr(successor, "prepopulated_prompt_len", 0))
            successor.py_retire_adopted_tokens = adopted
            self.stats.adopted_tokens += adopted
            if transition.activated_at is not None:
                self.stats.admission_wait_s += now - transition.activated_at
                self.stats.admitted_successors += 1
            if adopted < transition.certified_tokens:
                self.stats.adoption_shortfalls += 1
                logger.warning(
                    f"RETIRE scope {transition.scope_id!r}: request "
                    f"{successor.py_request_id} reused {adopted} tokens of "
                    f"the {transition.certified_tokens} certified"
                )
            self._release_hold(transition)
        elif not successor_live:
            self.stats.abandoned_holds += 1
            self._release_hold(transition)
        elif now >= transition.hold_deadline:
            self.stats.hold_timeouts += 1
            logger.warning(
                f"RETIRE scope {transition.scope_id!r}: released the retained "
                f"prefix of request {transition.hold_id} after "
                f"{self._hold_timeout_s} s without adoption"
            )
            self._release_hold(transition)

    # ALIGN ---------------------------------------------------------------

    def validate(self, request: "LlmRequest") -> None:
        """Raise ValueError for a versioned request the executor cannot run."""
        reason = self._rejected.pop(request.py_request_id, None)
        if reason is not None:
            raise ValueError(reason)
        if getattr(request, "py_retire_params", None) is None:
            return
        if request.is_child or getattr(request, "child_requests", None):
            raise ValueError("RETIRE supports a single sequence per request")
        if request.sampling_config.beam_width != 1:
            raise ValueError("RETIRE does not support beam search")

    def on_activated(self, request: "LlmRequest") -> None:
        """Record an admitted version and certify its prefix if it succeeds one."""
        request_id = request.py_request_id
        if request_id not in self._versions:
            return
        lora_task_id = getattr(request, "lora_task_id", None)
        namespace = (request.cache_salt, lora_task_id)
        self._namespaces[request_id] = namespace
        transition = self._transitions.get(request_id)
        if transition is None:
            return
        transition.successor = request
        now = self._clock()
        transition.activated_at = now
        if transition.fenced_at is not None:
            self.stats.activation_wait_s += now - transition.fenced_at
        certified = 0
        if transition.hold_id is not None and transition.predecessor_namespace == namespace:
            committed = self._kv.retained_committed_tokens(transition.hold_id)
            certified = self._certify(committed or (), request.get_tokens(0))
        transition.certified_tokens = certified
        request.py_retire_certified_tokens = certified
        self.stats.certified_tokens += certified
        if certified == 0:
            self.stats.cold_successors += 1
            if transition.hold_id is not None:
                self._release_hold(transition)

    def admission_place(self, request_id: int) -> Optional[int]:
        """The arrival that orders a successor's admission, or None for any other request.

        Requests are admitted in arrival (request id) order; a successor is
        admitted as if it had arrived with the first version it replaces.
        """
        return self._places.get(request_id)

    def _certify(self, committed: Sequence, prompt: Sequence[int]) -> int:
        """Whole blocks of the common prefix, short of the prompt's last token.

        Prefix equality is monotone in length, so a binary search over block
        counts with slice comparisons finds the same boundary as a token scan.
        """
        tokens_per_block = self._kv.tokens_per_block
        lo, hi = 0, max(0, min(len(committed), len(prompt) - 1)) // tokens_per_block

        def same(blocks: int) -> bool:
            end = blocks * tokens_per_block
            return list(committed[:end]) == list(prompt[:end])

        if same(hi):
            return hi * tokens_per_block
        while lo < hi - 1:
            mid = (lo + hi) // 2
            if same(mid):
                lo = mid
            else:
                hi = mid
        return lo * tokens_per_block

    # RECLAIM -------------------------------------------------------------

    @property
    def has_holds(self) -> bool:
        return bool(self._pending_releases) or any(
            t.hold_id is not None for t in self._transitions.values()
        )

    @property
    def has_pending(self) -> bool:
        return bool(self._transitions)

    @property
    def needs_poll(self) -> bool:
        """Whether ``poll`` has anything to advance or forget."""
        return bool(self._transitions or self._versions or self._rejected)

    def release_all(self) -> None:
        """Close every retained cache now; transitions continue without a hold."""
        for transition in self._transitions.values():
            if transition.hold_id is not None:
                self._release_hold(transition)
        self.flush_releases()

    def flush_releases(self) -> bool:
        """Close the holds released since the last flush. Returns whether any were."""
        if not self._pending_releases:
            return False
        pending, self._pending_releases = self._pending_releases, []
        for hold_id in pending:
            self._kv.release_retained(hold_id)
        return True

    def _release_hold(self, transition: _Transition) -> None:
        hold_id = transition.hold_id
        transition.hold_id = None
        if hold_id is not None:
            self._pending_releases.append(hold_id)

    def _end(self, successor_id: int) -> None:
        self._transitions.pop(successor_id, None)

    def _forget_version(self, request_id: int) -> None:
        self._superseded.discard(request_id)
        scope_id = self._versions.pop(request_id, None)
        self._namespaces.pop(request_id, None)
        self._places.pop(request_id, None)
        scope = self._scopes.get(scope_id) if scope_id is not None else None
        if scope is not None and scope.owner_id == request_id:
            scope.owner_id = None
