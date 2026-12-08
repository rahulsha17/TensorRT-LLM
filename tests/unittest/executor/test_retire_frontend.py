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
"""Frontend output authority of versioned execution (RETIRE)."""

import threading
from queue import Queue

import pytest

from tensorrt_llm.executor.retire import ExecutionGate, RequestSupersededError, RetireFrontend
from tensorrt_llm.retire_params import RETIRE_ENV_VAR, RetireParams

pytestmark = pytest.mark.cpu_only


def params(epoch, scope="s"):
    return RetireParams(scope_id=scope, epoch=epoch)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        (dict(scope_id="", epoch=0), ValueError),
        (dict(scope_id="  ", epoch=0), ValueError),
        (dict(scope_id="s", epoch=-1), ValueError),
        (dict(scope_id="s", epoch=True), TypeError),
        (dict(scope_id="s", epoch=1.0), TypeError),
    ],
)
def test_retire_params_validation(kwargs, error):
    with pytest.raises(error):
        RetireParams(**kwargs)


def test_first_epoch_of_a_scope_is_free():
    frontend = RetireFrontend()

    gate = frontend.advance(params(7))

    assert gate.superseded is None


def test_next_epoch_revokes_and_wakes_predecessor():
    frontend = RetireFrontend()
    old_gate = frontend.advance(params(0))
    old_queue = Queue()
    frontend.bind(params(0), old_gate, old_queue)

    new_gate = frontend.advance(params(1))

    assert new_gate is not old_gate
    assert isinstance(old_gate.superseded, RequestSupersededError)
    assert old_gate.superseded.successor_epoch == 1
    assert old_queue.get_nowait() is old_gate.superseded
    assert new_gate.superseded is None


@pytest.mark.parametrize("epoch", [0, 2, 5])
def test_only_the_next_epoch_is_accepted(epoch):
    frontend = RetireFrontend()
    gate = frontend.advance(params(0))

    with pytest.raises(ValueError, match="must use epoch 1"):
        frontend.advance(params(epoch))

    assert gate.superseded is None


def test_scopes_are_independent():
    frontend = RetireFrontend()
    a = frontend.advance(params(0, "a"))
    frontend.advance(params(0, "b"))

    frontend.advance(params(1, "b"))

    assert a.superseded is None


def test_revocation_before_bind_wakes_on_bind():
    frontend = RetireFrontend()
    gate = frontend.advance(params(0))
    frontend.advance(params(1))
    queue = Queue()

    frontend.bind(params(0), gate, queue)

    assert queue.get_nowait() is gate.superseded


def test_revocation_does_not_keep_finished_results_alive():
    frontend = RetireFrontend()
    gate = frontend.advance(params(0))
    frontend.bind(params(0), gate, Queue())  # nobody holds the queue

    frontend.advance(params(1))

    assert gate.superseded is not None


def test_gate_revokes_once():
    gate = ExecutionGate()
    first = RequestSupersededError("s", 0, 1)

    assert gate.revoke(first) is True
    assert gate.revoke(RequestSupersededError("s", 0, 2)) is False
    assert gate.superseded is first


def test_revocation_waits_for_a_response_in_progress():
    """A consumer holding the gate finishes its response before revocation."""
    gate = ExecutionGate()
    handling = threading.Event()
    revoked = threading.Event()

    def revoke():
        handling.wait(timeout=10)
        gate.revoke(RequestSupersededError("s", 0, 1))
        revoked.set()

    thread = threading.Thread(target=revoke)
    thread.start()
    with gate.lock:
        assert gate.superseded is None
        handling.set()
        assert not revoked.wait(timeout=0.05)
    thread.join(timeout=10)

    assert revoked.is_set()
    assert gate.superseded is not None


def test_forget_restarts_a_scope():
    frontend = RetireFrontend()
    frontend.advance(params(3))

    frontend.forget("s")

    assert frontend.advance(params(0)).superseded is None


def test_check_enabled(monkeypatch):
    monkeypatch.delenv(RETIRE_ENV_VAR, raising=False)
    with pytest.raises(ValueError, match=RETIRE_ENV_VAR):
        RetireFrontend.check_enabled()

    monkeypatch.setenv(RETIRE_ENV_VAR, "1")
    RetireFrontend.check_enabled()
