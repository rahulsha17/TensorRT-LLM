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
"""How results and the executor enforce RETIRE output authority."""

from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm.executor.executor import GenerationExecutor
from tensorrt_llm.executor.result import GenerationResult
from tensorrt_llm.executor.retire import RequestSupersededError, RetireFrontend
from tensorrt_llm.retire_params import RETIRE_ENV_VAR, RetireParams
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


def make_result(gate=None):
    """A result whose response handling is recorded instead of decoded."""
    result = object.__new__(GenerationResult)
    result.queue = Queue()
    result._done = False
    result._terminal_error = None
    result._retire_gate = gate
    result._handle_response = Mock()
    return result


def test_ungated_result_handles_every_response():
    result = make_result()
    result.queue.put("r0")

    result._result_step()

    result._handle_response.assert_called_once_with("r0")


def test_superseded_result_discards_queued_responses():
    frontend = RetireFrontend()
    gate = frontend.advance(RetireParams(scope_id="s", epoch=0))
    result = make_result(gate)
    frontend.bind(RetireParams(scope_id="s", epoch=0), gate, result.queue)
    result.queue.put("r0")
    result._result_step()
    # Queued before the revision, consumed after it: never reaches the consumer.
    result.queue.put("r1")

    frontend.advance(RetireParams(scope_id="s", epoch=1))

    with pytest.raises(RequestSupersededError):
        result._result_step()
    result._handle_response.assert_called_once_with("r0")
    assert result._done
    # Sticky: the result stays failed.
    with pytest.raises(RequestSupersededError):
        result.result()


def test_revocation_unblocks_a_waiting_consumer():
    frontend = RetireFrontend()
    gate = frontend.advance(RetireParams(scope_id="s", epoch=0))
    result = make_result(gate)
    frontend.bind(RetireParams(scope_id="s", epoch=0), gate, result.queue)

    frontend.advance(RetireParams(scope_id="s", epoch=1))

    with pytest.raises(RequestSupersededError):
        result._result_step(timeout=10)
    result._handle_response.assert_not_called()


def _executor(order):
    executor = SimpleNamespace()

    def submit(request):
        order.append(("submit", request))
        return make_result()

    executor.submit = submit
    return executor


def test_versioned_submit_revokes_predecessor_before_submitting(monkeypatch):
    monkeypatch.setenv(RETIRE_ENV_VAR, "1")
    order = []
    executor = _executor(order)
    request = SimpleNamespace(sampling_params=SamplingParams())

    first = GenerationExecutor._submit_versioned(
        executor, request, RetireParams(scope_id="s", epoch=0)
    )
    order.append(("check", first._retire_gate.superseded))
    second = GenerationExecutor._submit_versioned(
        executor, request, RetireParams(scope_id="s", epoch=1)
    )

    assert order[0][0] == "submit" and order[1] == ("check", None)
    assert order[2][0] == "submit"
    assert isinstance(first._retire_gate.superseded, RequestSupersededError)
    assert second._retire_gate.superseded is None


def test_versioned_submit_requires_the_flag(monkeypatch):
    monkeypatch.delenv(RETIRE_ENV_VAR, raising=False)
    order = []

    with pytest.raises(ValueError, match=RETIRE_ENV_VAR):
        GenerationExecutor._submit_versioned(
            _executor(order),
            SimpleNamespace(sampling_params=SamplingParams()),
            RetireParams(scope_id="s", epoch=0),
        )
    assert order == []


@pytest.mark.parametrize(
    "sampling",
    [
        dict(n=2, temperature=0.8),
        dict(best_of=2, temperature=0.8),
        dict(use_beam_search=True, n=2),
    ],
)
def test_versioned_submit_rejects_multiple_sequences(monkeypatch, sampling):
    monkeypatch.setenv(RETIRE_ENV_VAR, "1")
    order = []

    with pytest.raises(ValueError, match="single sampled sequence"):
        GenerationExecutor._submit_versioned(
            _executor(order),
            SimpleNamespace(sampling_params=SamplingParams(**sampling)),
            RetireParams(scope_id="s", epoch=0),
        )
    assert order == []
