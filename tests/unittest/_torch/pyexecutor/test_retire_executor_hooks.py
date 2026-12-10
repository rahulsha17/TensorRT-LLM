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
"""PyExecutor hooks of versioned execution (RETIRE).

Each hook is checked with and without a coordinator: shared executor paths
(admission, scheduler hold probe, stop predicate, prefix reset) must behave as
before when RETIRE is off.
"""

from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import pytest
from _torch.pyexecutor.executor_test_utils import make_partial_executor

from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.request_inputs import ExecutorRequest, PythonRequestInputs
from tensorrt_llm._torch.pyexecutor.retire import RetireCoordinator
from tensorrt_llm._torch.pyexecutor.scheduler.waiting_queue import FCFSWaitingQueue
from tensorrt_llm.retire_params import RETIRE_ENV_VAR, RetireParams

pytestmark = pytest.mark.cpu_only


def _supported_executor(**attrs):
    kv_cache_manager = Mock()
    kv_cache_manager.retained_release_unsupported_reason.return_value = None
    state = dict(
        _is_kv_manager_v2=True,
        kv_cache_manager=kv_cache_manager,
        drafter=None,
        model_engine=SimpleNamespace(spec_config=None),
    )
    state.update(attrs)
    return make_partial_executor(**state)


# Construction ------------------------------------------------------------


def test_no_coordinator_without_the_flag(monkeypatch):
    monkeypatch.delenv(RETIRE_ENV_VAR, raising=False)
    executor = _supported_executor(_is_kv_manager_v2=False)

    assert executor._create_retire_coordinator() is None


def test_coordinator_for_a_supported_executor(monkeypatch):
    monkeypatch.setenv(RETIRE_ENV_VAR, "1")

    coordinator = _supported_executor()._create_retire_coordinator()

    assert isinstance(coordinator, RetireCoordinator)


def test_coordinator_lets_blocked_context_preempt(monkeypatch):
    monkeypatch.setenv(RETIRE_ENV_VAR, "1")
    scheduler = Mock(spec=["enable_blocked_context_preemption"])

    _supported_executor(scheduler=scheduler)._create_retire_coordinator()

    scheduler.enable_blocked_context_preemption.assert_called_once_with()


@pytest.mark.parametrize(
    "attrs, reason",
    [
        (dict(_is_kv_manager_v2=False), "V1"),
        (dict(dist=SimpleNamespace(world_size=2)), "more than one rank"),
        (dict(kv_cache_transceiver=Mock()), "disaggregated"),
        (dict(enable_attention_dp=True), "attention data parallelism"),
        (dict(drafter=Mock()), "speculative decoding"),
        (dict(model_engine=SimpleNamespace(spec_config=Mock())), "speculative decoding"),
    ],
)
def test_unsupported_configurations_fail_at_startup(monkeypatch, attrs, reason):
    monkeypatch.setenv(RETIRE_ENV_VAR, "1")

    with pytest.raises(ValueError, match=reason):
        _supported_executor(**attrs)._create_retire_coordinator()


def test_kv_cache_manager_reason_fails_at_startup(monkeypatch):
    monkeypatch.setenv(RETIRE_ENV_VAR, "1")
    executor = _supported_executor()
    executor.kv_cache_manager.retained_release_unsupported_reason.return_value = "a lender"

    with pytest.raises(ValueError, match="a lender"):
        executor._create_retire_coordinator()


# Validation ---------------------------------------------------------------


def test_versioned_request_needs_the_flag_on_the_executor():
    executor = make_partial_executor()
    request = Mock(py_retire_params=RetireParams(scope_id="s", epoch=0))

    with pytest.raises(ValueError, match=RETIRE_ENV_VAR):
        executor._validate_request(request)


def test_coordinator_validates_requests():
    retire = Mock()
    retire.validate.side_effect = ValueError("stale")
    executor = make_partial_executor(_retire=retire)

    with pytest.raises(ValueError, match="stale"):
        executor._validate_request(Mock())


# ADVANCE ------------------------------------------------------------------


def _item(request_id, retire_params=None):
    inputs = PythonRequestInputs(retire_params=retire_params)
    return RequestQueueItem(request_id, ExecutorRequest(Mock(), inputs))


def test_advance_cancels_superseded_requests_once():
    retire = Mock()
    retire.observe_queued.return_value = [1]
    executor = make_partial_executor(_retire=retire, canceled_req_ids=[1])
    params = RetireParams(scope_id="s", epoch=1)

    executor._retire_advance([_item(2, params), _item(3)])

    retire.observe_queued.assert_called_once_with([(2, params)])
    assert executor.canceled_req_ids == [1]


def test_advance_ignores_unversioned_items():
    retire = Mock()
    executor = make_partial_executor(_retire=retire)

    executor._retire_advance([_item(3)])

    retire.observe_queued.assert_not_called()


# FENCE --------------------------------------------------------------------


def test_poll_reports_live_and_unsynchronized_requests():
    retire = Mock(needs_poll=True, superseded_ids=set())
    previous = SimpleNamespace(
        scheduled_requests=SimpleNamespace(all_requests=lambda: [Mock(py_request_id=4)])
    )
    executor = make_partial_executor(
        _retire=retire,
        waiting_queue=FCFSWaitingQueue([RequestQueueItem(1)]),
        active_requests=[Mock(py_request_id=2)],
        _pending_response_terminations=[Mock(py_request_id=3)],
        previous_batch=previous,
    )

    executor._retire_poll(executor.waiting_queue)

    retire.poll.assert_called_once_with(live_ids={1, 2, 3}, unsynchronized_ids={4})


def test_poll_terminates_superseded_versions_with_nothing_in_flight():
    retire = Mock(needs_poll=True, superseded_ids={5, 6})
    idle, in_flight, other = (Mock(py_request_id=i) for i in (5, 6, 7))
    previous = SimpleNamespace(scheduled_requests=SimpleNamespace(all_requests=lambda: [in_flight]))
    executor = make_partial_executor(
        _retire=retire,
        active_requests=[idle, in_flight, other],
        canceled_req_ids=[5, 6],
        previous_batch=previous,
        _pending_transfer_responses=[],
        _pending_response_terminations=[],
    )
    executor._is_preemption_pending = Mock(return_value=False)
    executor._flush_pending_transfer_responses = Mock()

    with patch("tensorrt_llm._torch.pyexecutor.py_executor.prepare_response", return_value="final"):
        executor._retire_poll(executor.waiting_queue)

    # The idle version finishes now; the one in flight keeps the ordinary path.
    idle.finish_by_reason.assert_called_once()
    in_flight.finish_by_reason.assert_not_called()
    assert executor.active_requests == [in_flight, other]
    assert executor.canceled_req_ids == [6]
    assert executor._pending_transfer_responses == [(5, "final")]
    assert executor._pending_response_terminations == [idle]
    executor._flush_pending_transfer_responses.assert_called_once_with()
    retire.poll.assert_called_once_with(live_ids={5, 6, 7}, unsynchronized_ids={6})


def test_poll_is_skipped_with_nothing_to_advance():
    retire = Mock(needs_poll=False)
    executor = make_partial_executor(_retire=retire)

    executor._retire_poll(executor.waiting_queue)

    retire.poll.assert_not_called()
    # Releases left by an iteration without a forward step still close.
    retire.flush_releases.assert_called_once_with()


class _RecordingQueue(FCFSWaitingQueue):
    def __init__(self, requests):
        super().__init__(requests)
        self.admitted = []

    def mark_admitted(self, requests):
        self.admitted.extend(item.id for item in requests)


def _pop(retire):
    queue = _RecordingQueue([RequestQueueItem(i) for i in (1, 2, 3)])
    executor = make_partial_executor(_retire=retire, max_num_active_requests=8)
    with patch.object(PyExecutor, "_get_request_admission_capacity", return_value=8):
        popped, placement = executor._pop_from_waiting_queue(queue, 0)
    return [item.id for item in popped], placement, queue


def test_fencing_successor_stays_queued_and_others_are_admitted():
    retire = Mock(has_fencing=True)
    retire.is_fencing.side_effect = lambda request_id: request_id == 2

    popped, placement, queue = _pop(retire)

    assert popped == [1, 3]
    assert placement == {}
    assert [item.id for item in queue] == [2]
    assert queue.admitted == [1, 3]


def test_successor_takes_its_predecessors_place():
    def req(request_id, place=None):
        request = SimpleNamespace(py_request_id=request_id)
        if place is not None:
            request.py_retire_place = place
        return request

    # 6 is an earlier successor placed at 2; 7 was just activated at the end.
    successor = req(7)
    executor = make_partial_executor(
        active_requests=[req(3), req(6, place=2), req(5), req(9), successor]
    )

    executor._retire_take_place(successor, 4)

    assert [r.py_request_id for r in executor.active_requests] == [3, 6, 7, 5, 9]
    assert successor.py_retire_place == 4


@pytest.mark.parametrize("retire", [None, Mock(has_fencing=False)])
def test_admission_is_unchanged_without_fencing(retire):
    popped, _, queue = _pop(retire)

    assert popped == [1, 2, 3]
    assert len(queue) == 0
    assert queue.admitted == [1, 2, 3]


class _ReachedScheduler(Exception):
    pass


@pytest.mark.parametrize("superseded", [set(), {1}])
def test_superseded_versions_are_not_scheduled(superseded):
    predecessor, other = (
        Mock(py_request_id=1, lora_task_id=None),
        Mock(py_request_id=2, lora_task_id=None),
    )
    retire = Mock(superseded_ids=superseded)
    executor = make_partial_executor(
        _retire=retire,
        active_requests=[predecessor, other],
        kv_cache_manager=Mock(),
        scheduler=Mock(),
        ctx_decoder_batcher=None,
        _pending_response_terminations=[],
    )
    executor.scheduler.schedule_request.side_effect = _ReachedScheduler
    executor._held_transfer_failures = lambda: {}

    with (
        patch.object(PyExecutor, "_cancelled_disagg_model_request_ids", return_value=set()),
        patch.object(PyExecutor, "_maybe_record_hang_diagnostic_phase"),
        pytest.raises(_ReachedScheduler),
    ):
        executor._schedule()

    expected = [other] if superseded else [predecessor, other]
    executor.scheduler.schedule_request.assert_called_once_with(expected, executor.inflight_req_ids)
    # Exclusion is an admission decision: the request stays active.
    assert executor.active_requests == [predecessor, other]


# Shared predicates ----------------------------------------------------------


@pytest.mark.parametrize(
    "retire, expected",
    [(None, False), (Mock(has_holds=False), False), (Mock(has_holds=True), True)],
)
def test_scheduler_hold_probe_includes_retained_prefixes(retire, expected):
    executor = make_partial_executor(_retire=retire)
    executor._held_transfer_failures = lambda: []
    disagg = Mock(has_local_retiring_gen_receives=False)

    with patch.object(PyExecutor, "disagg", new_callable=PropertyMock, return_value=disagg):
        assert executor._has_scheduler_transfer_holds() is expected


@pytest.mark.parametrize(
    "retire, expected",
    [(None, True), (Mock(has_pending=False), True), (Mock(has_pending=True), False)],
)
def test_shutdown_waits_for_pending_revisions(retire, expected):
    executor = make_partial_executor(_retire=retire, is_shutdown=True)
    disagg = Mock(has_retiring_gen_receives=False)

    with (
        patch.object(PyExecutor, "disagg", new_callable=PropertyMock, return_value=disagg),
        patch.object(PyExecutor, "_has_pending_connector_transfers", return_value=False),
        patch.object(PyExecutor, "_has_pending_native_sends", return_value=False),
        patch.object(PyExecutor, "_has_pending_context_retirement", return_value=False),
    ):
        assert executor.should_stop_processing is expected


def test_prefix_reset_releases_retained_prefixes_first():
    order = Mock()
    executor = make_partial_executor(
        _retire=order.retire,
        kv_cache_manager=order.kv_cache_manager,
        enable_joint_kv_cache_reuse=False,
    )

    executor.reset_prefix_cache()

    assert [c[0] for c in order.mock_calls] == [
        "retire.release_all",
        "kv_cache_manager.reset_reuse_state",
    ]
