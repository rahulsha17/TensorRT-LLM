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
"""Revision ordering of the versioned-execution (RETIRE) coordinator.

The coordinator decides; these tests drive it with the executor's view of
which requests are live and which are still in an unsynchronized batch, and
check what it asks the KV cache manager to retain and release.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.retire import (
    DEFAULT_HOLD_TIMEOUT_S,
    HOLD_TIMEOUT_ENV_VAR,
    RetireCoordinator,
    hold_timeout_from_env,
)
from tensorrt_llm.retire_params import RetireParams

pytestmark = pytest.mark.cpu_only

TOKENS_PER_BLOCK = 4


class FakeKVCacheManager:
    """Records retention the way KVCacheManagerV2 does, without pages."""

    def __init__(self):
        self.tokens_per_block = TOKENS_PER_BLOCK
        self.kv_cache_map = {}
        self.retain_requested = set()
        self.retained = {}
        self.released = []
        self.capacity_failures = 0
        self.suspended = []

    def retain_on_release(self, request_id):
        self.retain_requested.add(request_id)

    def cancel_retain_on_release(self, request_id):
        self.retain_requested.discard(request_id)

    def has_retained(self, request_id):
        return request_id in self.retained

    def retained_committed_tokens(self, request_id):
        return self.retained.get(request_id)

    def release_retained(self, request_id):
        self.retain_requested.discard(request_id)
        if self.retained.pop(request_id, None) is None:
            return False
        self.released.append(request_id)
        return True

    def suspend_retained(self, request_id):
        if request_id not in self.retained or request_id in self.suspended:
            return False
        self.suspended.append(request_id)
        return True

    def take_retained_capacity_failures(self):
        failures, self.capacity_failures = self.capacity_failures, 0
        return failures

    # Executor-side effect of free_resources on a request with a cache.
    def free(self, request_id, committed_tokens):
        self.kv_cache_map.pop(request_id, None)
        if request_id in self.retain_requested:
            self.retain_requested.discard(request_id)
            self.retained[request_id] = list(committed_tokens)


def make_request(
    request_id, prompt, *, scope="s", epoch=0, cache_salt=None, lora_task_id=None, beam_width=1
):
    return SimpleNamespace(
        py_request_id=request_id,
        py_retire_params=RetireParams(scope_id=scope, epoch=epoch),
        cache_salt=cache_salt,
        lora_task_id=lora_task_id,
        is_child=False,
        child_requests=[],
        sampling_config=SimpleNamespace(beam_width=beam_width),
        prepopulated_prompt_len=0,
        get_tokens=lambda beam: list(prompt),
    )


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def kv():
    return FakeKVCacheManager()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def coordinator(kv, clock):
    return RetireCoordinator(kv, hold_timeout_s=5.0, clock=clock)


def start(coordinator, request):
    """Queue and activate a first version of a scope."""
    params = request.py_retire_params
    assert coordinator.observe_queued([(request.py_request_id, params)]) == []
    coordinator.validate(request)
    coordinator.on_activated(request)


PROMPT = list(range(10, 22))  # 12 tokens, three blocks


def test_first_version_registers_without_cancelling(coordinator, kv):
    request = make_request(1, PROMPT)
    start(coordinator, request)

    assert not coordinator.has_pending
    assert not coordinator.is_fencing(1)
    assert kv.retain_requested == set()


def test_revision_cancels_and_retains_predecessor(coordinator, kv):
    start(coordinator, make_request(1, PROMPT))

    cancelled = coordinator.observe_queued([(2, RetireParams(scope_id="s", epoch=1))])

    assert cancelled == [1]
    assert kv.retain_requested == {1}
    assert coordinator.is_fencing(2)
    assert coordinator.has_fencing
    assert coordinator.stats.revisions == 1


def test_successors_are_admitted_at_their_first_versions_place(coordinator, kv):
    start(coordinator, make_request(1, PROMPT))
    assert coordinator.admission_place(1) is None

    coordinator.observe_queued([(2, RetireParams(scope_id="s", epoch=1))])
    assert coordinator.admission_place(2) == 1
    # Superseding the queued successor, then the running one, keeps the place.
    coordinator.observe_queued([(3, RetireParams(scope_id="s", epoch=2))])
    assert coordinator.admission_place(3) == 1
    coordinator.poll(live_ids={3}, unsynchronized_ids=set())
    coordinator.on_activated(make_request(3, PROMPT, epoch=2))
    coordinator.observe_queued([(4, RetireParams(scope_id="s", epoch=3))])
    assert coordinator.admission_place(4) == 1

    # Forgotten once the version leaves; a revision of a finished version
    # arrives anew.
    coordinator.poll(live_ids=set(), unsynchronized_ids=set())
    assert coordinator.admission_place(4) is None
    coordinator.observe_queued([(5, RetireParams(scope_id="s", epoch=4))])
    assert coordinator.admission_place(5) is None


def test_successor_waits_until_predecessor_is_freed_and_synchronized(coordinator, kv):
    start(coordinator, make_request(1, PROMPT))
    kv.kv_cache_map[1] = object()
    coordinator.observe_queued([(2, RetireParams(scope_id="s", epoch=1))])

    # Still active.
    coordinator.poll(live_ids={1, 2}, unsynchronized_ids={1})
    assert coordinator.is_fencing(2)

    # Terminated, but a batch containing it has not been synchronized.
    kv.free(1, PROMPT[:8])
    coordinator.poll(live_ids={2}, unsynchronized_ids={1})
    assert coordinator.is_fencing(2)
    assert not coordinator.has_holds

    # Fully drained: the retained cache becomes the hold.
    coordinator.poll(live_ids={2}, unsynchronized_ids=set())
    assert not coordinator.is_fencing(2)
    assert coordinator.has_holds
    assert coordinator.stats.holds == 1


def test_predecessor_freed_without_cache_withdraws_retention(coordinator, kv):
    start(coordinator, make_request(1, PROMPT))
    coordinator.observe_queued([(2, RetireParams(scope_id="s", epoch=1))])

    # The predecessor had no cache (e.g. cancelled while queued).
    coordinator.poll(live_ids={2}, unsynchronized_ids=set())

    assert not coordinator.is_fencing(2)
    assert not coordinator.has_holds
    assert kv.retain_requested == set()
    assert kv.suspended == []


def test_revision_after_predecessor_finished_does_not_cancel(coordinator, kv):
    start(coordinator, make_request(1, PROMPT))
    coordinator.poll(live_ids=set(), unsynchronized_ids=set())

    cancelled = coordinator.observe_queued([(2, RetireParams(scope_id="s", epoch=1))])

    assert cancelled == []
    assert kv.retain_requested == set()
    coordinator.poll(live_ids={2}, unsynchronized_ids=set())
    assert not coordinator.is_fencing(2)


def _handed_off(coordinator, kv, committed, successor_prompt, **successor_kw):
    """Run a revision up to the successor's activation."""
    start(coordinator, make_request(1, PROMPT))
    kv.kv_cache_map[1] = object()
    coordinator.observe_queued([(2, RetireParams(scope_id="s", epoch=1))])
    kv.free(1, committed)
    coordinator.poll(live_ids={2}, unsynchronized_ids=set())
    successor = make_request(2, successor_prompt, epoch=1, **successor_kw)
    coordinator.validate(successor)
    coordinator.on_activated(successor)
    return successor


@pytest.mark.parametrize(
    "committed, successor_prompt, expected",
    [
        # Whole shared blocks are certified.
        (PROMPT[:8], PROMPT[:8] + [99, 98, 97], 8),
        # A divergence inside a block certifies only the blocks before it.
        (PROMPT, PROMPT[:6] + [99] * 6, 4),
        # The prompt's last token is always recomputed.
        (PROMPT, PROMPT[:8], 4),
        # Nothing shared.
        (PROMPT, [99] * 12, 0),
    ],
)
def test_certified_prefix_is_block_aligned_common_prefix(
    coordinator, kv, committed, successor_prompt, expected
):
    successor = _handed_off(coordinator, kv, committed, successor_prompt)

    assert successor.py_retire_certified_tokens == expected
    assert coordinator.stats.certified_tokens == expected


def test_cold_successor_releases_hold_at_the_next_flush(coordinator, kv):
    _handed_off(coordinator, kv, PROMPT, [99] * 12)

    # The close waits for the executor's flush, after the next forward launch.
    assert kv.released == []
    assert coordinator.has_holds
    assert coordinator.flush_releases()

    assert kv.released == [1]
    assert not coordinator.has_holds
    assert not coordinator.flush_releases()
    assert coordinator.stats.cold_successors == 1


def test_different_cache_namespace_is_never_certified(coordinator, kv):
    successor = _handed_off(coordinator, kv, PROMPT, PROMPT + [1, 2], cache_salt="other")
    coordinator.flush_releases()

    assert successor.py_retire_certified_tokens == 0
    assert kv.released == [1]


def test_hold_is_released_once_successor_owns_a_cache(coordinator, kv):
    successor = _handed_off(coordinator, kv, PROMPT, PROMPT + [1, 2])
    assert successor.py_retire_certified_tokens == 12

    coordinator.poll(live_ids={2}, unsynchronized_ids=set())
    assert kv.released == []

    kv.kv_cache_map[2] = object()
    successor.prepopulated_prompt_len = 12
    coordinator.poll(live_ids={2}, unsynchronized_ids=set())
    coordinator.flush_releases()

    assert kv.released == [1]
    assert successor.py_retire_adopted_tokens == 12
    assert coordinator.stats.adoption_shortfalls == 0
    assert not coordinator.has_pending


def test_adoption_shortfall_is_counted(coordinator, kv):
    successor = _handed_off(coordinator, kv, PROMPT, PROMPT + [1, 2])

    kv.kv_cache_map[2] = object()
    successor.prepopulated_prompt_len = 4
    coordinator.poll(live_ids={2}, unsynchronized_ids=set())
    coordinator.flush_releases()

    assert kv.released == [1]
    assert coordinator.stats.adoption_shortfalls == 1


def test_hold_is_released_when_successor_leaves_unadopted(coordinator, kv):
    _handed_off(coordinator, kv, PROMPT, PROMPT + [1, 2])

    coordinator.poll(live_ids=set(), unsynchronized_ids=set())
    coordinator.flush_releases()

    assert kv.released == [1]
    assert coordinator.stats.abandoned_holds == 1
    assert not coordinator.has_pending
    # One poll with nothing live settles everything: an idle executor stops
    # polling after it.
    assert not coordinator.needs_poll


def test_hold_deadline_cannot_be_extended(coordinator, kv, clock):
    _handed_off(coordinator, kv, PROMPT, PROMPT + [1, 2])

    clock.now += 4.9
    coordinator.poll(live_ids={2}, unsynchronized_ids=set())
    assert kv.released == []
    # Further polls do not move the deadline.
    clock.now += 0.1
    coordinator.poll(live_ids={2}, unsynchronized_ids=set())
    coordinator.flush_releases()

    assert kv.released == [1]
    assert coordinator.stats.hold_timeouts == 1


def test_failed_allocation_releases_an_adopted_successors_hold(coordinator, kv):
    successor = _handed_off(coordinator, kv, PROMPT, PROMPT + [1, 2])
    assert successor.py_retire_certified_tokens == 12

    kv.capacity_failures = 1
    coordinator.poll(live_ids={2}, unsynchronized_ids=set())
    coordinator.flush_releases()

    assert kv.released == [1]
    assert coordinator.stats.pressure_releases == 1
    assert not coordinator.has_pending
    # The failure is consumed: a later poll releases nothing more.
    coordinator.poll(live_ids={2}, unsynchronized_ids=set())
    assert coordinator.stats.pressure_releases == 1


def test_failed_allocation_releases_a_hold_taken_in_the_same_poll(coordinator, kv):
    start(coordinator, make_request(1, PROMPT))
    kv.kv_cache_map[1] = object()
    coordinator.observe_queued([(2, RetireParams(scope_id="s", epoch=1))])
    kv.free(1, PROMPT)
    kv.capacity_failures = 2

    coordinator.poll(live_ids={2}, unsynchronized_ids=set())
    coordinator.flush_releases()

    assert kv.released == [1]
    assert coordinator.stats.holds == 1
    assert coordinator.stats.pressure_releases == 1
    # The successor is still fenced open and is admitted cold.
    assert not coordinator.is_fencing(2)
    successor = make_request(2, PROMPT + [1, 2], epoch=1)
    coordinator.validate(successor)
    coordinator.on_activated(successor)
    assert successor.py_retire_certified_tokens == 0


def test_holds_survive_polls_without_failed_allocations(coordinator, kv):
    _handed_off(coordinator, kv, PROMPT, PROMPT + [1, 2])

    coordinator.poll(live_ids={2}, unsynchronized_ids=set())
    coordinator.flush_releases()

    assert kv.released == []
    assert coordinator.has_holds
    assert coordinator.stats.pressure_releases == 0


def test_held_cache_is_suspended_once_the_fence_opens(coordinator, kv):
    start(coordinator, make_request(1, PROMPT))
    kv.kv_cache_map[1] = object()
    coordinator.observe_queued([(2, RetireParams(scope_id="s", epoch=1))])
    kv.free(1, PROMPT)

    # Still in the batch in flight: not suspended yet.
    coordinator.poll(live_ids={2}, unsynchronized_ids={1})
    assert kv.suspended == []

    coordinator.poll(live_ids={2}, unsynchronized_ids=set())
    assert kv.suspended == [1]
    assert coordinator.has_holds


def test_release_all_closes_every_hold_once(coordinator, kv):
    _handed_off(coordinator, kv, PROMPT, PROMPT + [1, 2])

    coordinator.release_all()
    coordinator.release_all()

    assert kv.released == [1]
    assert not coordinator.has_holds


def test_stale_epoch_is_rejected_at_activation(coordinator):
    start(coordinator, make_request(1, PROMPT, epoch=3))

    assert coordinator.observe_queued([(2, RetireParams(scope_id="s", epoch=3))]) == []
    with pytest.raises(ValueError, match="stale"):
        coordinator.validate(make_request(2, PROMPT, epoch=3))
    assert coordinator.stats.rejected == 1


def test_rejection_is_forgotten_once_the_request_is_gone(coordinator):
    start(coordinator, make_request(1, PROMPT, epoch=3))
    coordinator.observe_queued([(2, RetireParams(scope_id="s", epoch=2))])

    coordinator.poll(live_ids={1}, unsynchronized_ids=set())

    coordinator.validate(make_request(2, PROMPT, epoch=2))  # nothing left


def test_superseding_a_queued_successor_inherits_its_wait(coordinator, kv):
    start(coordinator, make_request(1, PROMPT))
    kv.kv_cache_map[1] = object()
    coordinator.observe_queued([(2, RetireParams(scope_id="s", epoch=1))])

    cancelled = coordinator.observe_queued([(3, RetireParams(scope_id="s", epoch=2))])

    assert cancelled == [2]
    assert not coordinator.is_fencing(2)
    assert coordinator.is_fencing(3)

    kv.free(1, PROMPT)
    coordinator.poll(live_ids={3}, unsynchronized_ids=set())
    successor = make_request(3, PROMPT + [5], epoch=2)
    coordinator.on_activated(successor)
    assert successor.py_retire_certified_tokens == 12


def test_superseded_versions_are_not_scheduled_until_forgotten(coordinator, kv):
    start(coordinator, make_request(1, PROMPT))
    kv.kv_cache_map[1] = object()
    assert set(coordinator.superseded_ids) == set()

    coordinator.observe_queued([(2, RetireParams(scope_id="s", epoch=1))])
    assert set(coordinator.superseded_ids) == {1}

    # Live and awaiting its cancellation: excluded from scheduling.
    coordinator.poll(live_ids={1, 2}, unsynchronized_ids={1})
    assert set(coordinator.superseded_ids) == {1}

    # Terminated, so no longer schedulable; the fence still waits for the
    # in-flight batch.
    kv.free(1, PROMPT)
    coordinator.poll(live_ids={2}, unsynchronized_ids={1})
    assert set(coordinator.superseded_ids) == set()
    assert coordinator.is_fencing(2)


def test_successor_superseded_before_its_cache_leaves_its_hold_to_expire(coordinator, kv, clock):
    successor = _handed_off(coordinator, kv, PROMPT, PROMPT + [1, 2])
    assert successor.py_retire_certified_tokens == 12
    coordinator.poll(live_ids={2}, unsynchronized_ids=set())

    cancelled = coordinator.observe_queued([(3, RetireParams(scope_id="s", epoch=2))])

    assert cancelled == [2]
    assert set(coordinator.superseded_ids) == {2}
    # Version 3 fences on version 2, whose hold stays until version 2 leaves.
    assert coordinator.is_fencing(3)
    coordinator.poll(live_ids={2, 3}, unsynchronized_ids=set())
    coordinator.flush_releases()
    assert kv.released == []

    coordinator.poll(live_ids={3}, unsynchronized_ids=set())
    coordinator.flush_releases()
    assert kv.released == [1]
    assert coordinator.stats.abandoned_holds == 1
    assert not coordinator.is_fencing(3)
    third = make_request(3, PROMPT + [7, 8], epoch=2)
    coordinator.validate(third)
    coordinator.on_activated(third)
    # Version 2 had no cache, so version 3 starts cold.
    assert third.py_retire_certified_tokens == 0


def test_stage_waits_are_recorded(coordinator, kv, clock):
    start(coordinator, make_request(1, PROMPT))
    kv.kv_cache_map[1] = object()
    coordinator.observe_queued([(2, RetireParams(scope_id="s", epoch=1))])
    clock.now += 0.25
    kv.free(1, PROMPT)
    coordinator.poll(live_ids={2}, unsynchronized_ids=set())
    clock.now += 0.5
    successor = make_request(2, PROMPT + [1], epoch=1)
    coordinator.on_activated(successor)
    clock.now += 2.0
    kv.kv_cache_map[2] = object()
    successor.prepopulated_prompt_len = 12
    coordinator.poll(live_ids={2}, unsynchronized_ids=set())

    stats = coordinator.stats
    assert stats.fence_wait_s == pytest.approx(0.25)
    assert stats.activation_wait_s == pytest.approx(0.5)
    assert stats.admission_wait_s == pytest.approx(2.0)
    assert stats.admitted_successors == 1


def _scan_certify(committed, prompt):
    limit = min(len(committed), len(prompt) - 1)
    common = 0
    while common < limit and committed[common] == prompt[common]:
        common += 1
    return common - common % TOKENS_PER_BLOCK


@pytest.mark.parametrize("seed", range(20))
def test_certification_matches_a_token_scan(coordinator, seed):
    import random

    rng = random.Random(seed)
    committed = [rng.randrange(3) for _ in range(rng.randrange(0, 40))]
    prompt = committed[: rng.randrange(0, len(committed) + 1)] + [
        rng.randrange(3) for _ in range(rng.randrange(0, 12))
    ]

    assert coordinator._certify(committed, prompt) == _scan_certify(committed, prompt)


def test_superseding_a_running_successor_drains_it(coordinator, kv):
    first = _handed_off(coordinator, kv, PROMPT, PROMPT + [1, 2])
    kv.kv_cache_map[2] = object()
    first.prepopulated_prompt_len = 12
    coordinator.poll(live_ids={2}, unsynchronized_ids=set())

    cancelled = coordinator.observe_queued([(3, RetireParams(scope_id="s", epoch=2))])

    assert cancelled == [2]
    assert kv.retain_requested == {2}
    assert coordinator.is_fencing(3)


def test_scopes_are_independent(coordinator, kv):
    start(coordinator, make_request(1, PROMPT, scope="a"))
    start(coordinator, make_request(2, PROMPT, scope="b"))

    cancelled = coordinator.observe_queued([(3, RetireParams(scope_id="a", epoch=1))])

    assert cancelled == [1]
    assert kv.retain_requested == {1}


@pytest.mark.parametrize("field, value", [("beam_width", 2), ("child_requests", [object()])])
def test_unsupported_versioned_requests_are_rejected(coordinator, field, value):
    request = make_request(1, PROMPT)
    if field == "beam_width":
        request.sampling_config.beam_width = value
    else:
        request.child_requests = value

    with pytest.raises(ValueError):
        coordinator.validate(request)


def test_unversioned_requests_are_ignored(coordinator, kv):
    request = make_request(9, PROMPT)
    request.py_retire_params = None

    coordinator.validate(request)
    coordinator.on_activated(request)

    assert not coordinator.needs_poll


@pytest.mark.parametrize(
    "raw, expected", [(None, DEFAULT_HOLD_TIMEOUT_S), ("", DEFAULT_HOLD_TIMEOUT_S), ("2.5", 2.5)]
)
def test_hold_timeout_from_env(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(HOLD_TIMEOUT_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(HOLD_TIMEOUT_ENV_VAR, raw)

    assert hold_timeout_from_env() == expected


@pytest.mark.parametrize("raw", ["0", "-1", "inf", "nan", "soon"])
def test_hold_timeout_from_env_rejects_invalid(monkeypatch, raw):
    monkeypatch.setenv(HOLD_TIMEOUT_ENV_VAR, raw)

    with pytest.raises(ValueError):
        hold_timeout_from_env()
