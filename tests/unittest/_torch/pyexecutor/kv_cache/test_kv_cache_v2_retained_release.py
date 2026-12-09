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
"""KVCacheManagerV2 retained release, the storage half of versioned execution.

A retained request is released like any other except that its KvCache stays
open, so its committed pages stay locked for a successor, until
``release_retained`` closes it. Managers that never retain behave as before.
"""

from collections import deque
from unittest.mock import Mock

import pytest
from test_common.interface_checks import verify_instance

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

pytestmark = pytest.mark.cpu_only


def _manager(*request_ids: int) -> tuple[KVCacheManagerV2, dict[int, Mock]]:
    """A manager whose `free_resources` runs for real on mock KvCaches."""
    manager = object.__new__(KVCacheManagerV2)
    caches = {request_id: Mock(beam_width=1) for request_id in request_ids}
    manager.kv_cache_map = dict(caches)
    manager.impl = Mock()
    manager.index_mapper = Mock()
    manager.num_pools = 1
    manager.sparse_metadata_batch = None
    manager.is_draft = False
    manager.kv_connector_manager = None
    manager.is_estimating_kv_cache = False
    verify_instance(
        manager,
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2",
        members=("is_estimating_kv_cache", "kv_connector_manager"),
    )
    manager.conversation_manager = None
    manager._early_freed_index_requests = set()
    manager._deferred_closes = deque()
    manager._pending_preemption = {}
    manager._allocated_draft_lens = {}
    manager._inflight_draft_lens = {}
    manager._retained_generation_allocations = {}
    manager._request_stats_enabled_ids = set()
    manager._fresh_pages_filled = {}
    manager._disagg_receive_ready = {}
    manager._on_allocation_stream = set()
    manager._allocation_ready = {}
    manager._mixed_precision_low_prefix_len = {}
    return manager, caches


def _request(request_id: int, *, is_dummy: bool = False) -> Mock:
    return Mock(py_request_id=request_id, is_generation_only_request=False, is_dummy=is_dummy)


def test_retained_release_keeps_the_cache_open_until_released() -> None:
    manager, caches = _manager(7)
    cache = caches[7]
    assert not manager.has_retained(7)
    manager.retain_on_release(7)
    assert not manager.has_retained(7)

    manager.free_resources(_request(7))

    # Everything but the close happens now; the request id is free for reuse.
    cache.close.assert_not_called()
    manager.index_mapper.remove_sequence.assert_called_once_with(7)
    assert 7 not in manager.kv_cache_map
    assert manager.num_retained_caches == 1
    assert manager.has_retained(7)
    assert not manager.has_retained(8)
    assert manager.retained_committed_tokens(7) is cache.committed_tokens
    manager.impl.clear_stats_excluded.assert_not_called()

    assert manager.release_retained(7) is True

    cache.close.assert_called_once_with()
    manager.impl.clear_stats_excluded.assert_called_once_with(7)
    manager.index_mapper.remove_sequence.assert_called_once_with(7)
    assert manager.num_retained_caches == 0
    assert not manager.has_retained(7)
    assert manager.retained_committed_tokens(7) is None
    # Releasing twice closes once.
    assert manager.release_retained(7) is False
    cache.close.assert_called_once_with()


def test_retention_applies_only_to_the_requested_id() -> None:
    manager, caches = _manager(7, 8)
    manager.retain_on_release(7)

    manager.free_resources(_request(8))

    caches[8].close.assert_called_once_with()
    assert manager.num_retained_caches == 0


def test_a_manager_that_never_retains_releases_as_before() -> None:
    manager, caches = _manager(7)

    manager.free_resources(_request(7))

    caches[7].close.assert_called_once_with()
    assert manager.num_retained_caches == 0
    assert manager.release_retained(7) is False
    assert manager.release_all_retained() == 0


def test_withdrawn_retention_releases_as_before() -> None:
    manager, caches = _manager(7)
    manager.retain_on_release(7)
    manager.cancel_retain_on_release(7)

    manager.free_resources(_request(7))

    caches[7].close.assert_called_once_with()
    assert manager.num_retained_caches == 0


def test_dummy_requests_are_never_retained() -> None:
    manager, caches = _manager(7)
    manager.retain_on_release(7)

    manager.free_resources(_request(7, is_dummy=True))

    caches[7].close.assert_called_once_with()
    assert manager.num_retained_caches == 0


def test_a_request_without_a_cache_consumes_its_retention() -> None:
    manager, _ = _manager()
    manager.retain_on_release(7)

    manager.free_resources(_request(7))

    assert manager.num_retained_caches == 0
    manager.impl.clear_stats_excluded.assert_called_once_with(7)
    # A later request reusing the id is released normally.
    later = Mock(beam_width=1)
    manager.kv_cache_map[7] = later
    manager.free_resources(_request(7))
    later.close.assert_called_once_with()


def test_release_all_retained_closes_each_once() -> None:
    manager, caches = _manager(7, 8)
    for request_id in (7, 8):
        manager.retain_on_release(request_id)
        manager.free_resources(_request(request_id))

    assert manager.release_all_retained() == 2
    assert manager.release_all_retained() == 0

    caches[7].close.assert_called_once_with()
    caches[8].close.assert_called_once_with()


def test_a_close_that_raises_still_forgets_its_cache() -> None:
    manager, caches = _manager(7)
    manager.retain_on_release(7)
    manager.free_resources(_request(7))
    caches[7].close.side_effect = RuntimeError("close failed")

    with pytest.raises(RuntimeError, match="close failed"):
        manager.release_retained(7)

    manager.impl.clear_stats_excluded.assert_called_once_with(7)
    assert manager.num_retained_caches == 0


def test_reuse_reset_closes_retained_caches_before_clearing() -> None:
    manager, caches = _manager(7)
    manager.retain_on_release(7)
    manager.free_resources(_request(7))
    order = Mock()
    order.attach_mock(caches[7].close, "close")
    order.attach_mock(manager.impl.clear_reusable_blocks, "clear")
    manager._clear_reuse_metadata = Mock()
    manager.event_manager = None

    manager.reset_reuse_state()

    assert [c[0] for c in order.mock_calls] == ["close", "clear"]
    assert manager.num_retained_caches == 0


@pytest.mark.parametrize(
    "attribute, value, reason",
    [
        ("is_draft", True, "draft"),
        ("enable_block_reuse", False, "block reuse"),
        ("is_disagg", True, "disaggregated"),
        ("kv_connector_manager", object(), "connector"),
        ("_sharing", object(), "lender"),
        ("_host_history_reservations", object(), "host history"),
    ],
)
def test_retention_is_refused_where_unsupported(attribute, value, reason) -> None:
    manager, _ = _manager()
    manager.enable_block_reuse = True
    manager.is_disagg = False
    assert manager.retained_release_unsupported_reason() is None

    setattr(manager, attribute, value)

    assert reason in manager.retained_release_unsupported_reason()


def test_failed_allocations_are_counted_only_while_a_cache_is_retained() -> None:
    manager, caches = _manager(7, 8)
    manager._ensure_generation_beam_width = lambda req, kv_cache: True
    manager._generation_draft_slots = lambda req: 0
    manager._has_cp_helix = False
    # The GPU is the only cache level, so a retained cache always holds GPU pages.
    manager.impl.cache_tier_list = [object()]
    caches[8].capacity = 10
    caches[8].resize.return_value = False

    assert manager.try_allocate_generation(_request(8)) is False
    assert manager.take_retained_capacity_failures() == 0

    manager.retain_on_release(7)
    manager.free_resources(_request(7))
    assert manager.try_allocate_generation(_request(8)) is False
    assert manager.try_allocate_generation(_request(8)) is False

    assert manager.take_retained_capacity_failures() == 2
    # Taking the count resets it.
    assert manager.take_retained_capacity_failures() == 0
    manager.release_retained(7)
    assert manager.try_allocate_generation(_request(8)) is False
    assert manager.take_retained_capacity_failures() == 0


def test_a_suspended_retained_cache_is_not_pressure_with_a_lower_level() -> None:
    manager, caches = _manager(7, 8)
    manager._ensure_generation_beam_width = lambda req, kv_cache: True
    manager._generation_draft_slots = lambda req: 0
    manager._has_cp_helix = False
    manager.impl.cache_tier_list = [object(), object()]
    manager.impl.any_remote_level_failed = False
    caches[8].capacity = 10
    caches[8].resize.return_value = False
    manager.retain_on_release(7)
    manager.free_resources(_request(7))

    caches[7].is_active = True
    assert manager.try_allocate_generation(_request(8)) is False
    assert manager.take_retained_capacity_failures() == 1

    caches[7].is_active = False
    manager.impl.get_storage_statistics.return_value = [Mock(total=1600, available=800)]
    assert manager.try_allocate_generation(_request(8)) is False
    assert manager.take_retained_capacity_failures() == 0

    # A nearly full lower level leaves suspended pages on the GPU.
    manager.impl.get_storage_statistics.return_value = [Mock(total=1600, available=99)]
    assert manager.try_allocate_generation(_request(8)) is False
    assert manager.take_retained_capacity_failures() == 1


def test_suspend_retained_unlocks_only_an_active_retained_cache() -> None:
    manager, caches = _manager(7, 8)
    assert manager.suspend_retained(7) is False

    manager.retain_on_release(7)
    manager.free_resources(_request(7))
    caches[7].is_active = True
    assert manager.suspend_retained(7) is True
    caches[7].suspend.assert_called_once_with()

    caches[7].is_active = False
    assert manager.suspend_retained(7) is False
    caches[7].suspend.assert_called_once_with()
    # A live, unretained cache is never touched.
    assert manager.suspend_retained(8) is False
    caches[8].suspend.assert_not_called()
