"""RequestRegistry 内存状态/事件总线单元测试。"""
from __future__ import annotations

import asyncio

from gateway.config import GatewayConfig
from gateway.contracts import RequestContext
from gateway.monitor import RequestRegistry, _prompt_chars, _ratio


def _ctx(request_id="r1", payload=None, started_at=100.0):
    return RequestContext(
        request_id=request_id,
        api="/completions",
        stream=True,
        started_at=started_at,
        client_ip="127.0.0.1",
        request_bytes=10,
        original_payload=payload or {"prompt": "hello"},
    )


def test_prompt_chars_and_ratio_helpers():
    assert _prompt_chars({"prompt": "abc"}) == 3
    assert _prompt_chars({"messages": [{"content": "ab"}, {"content": {"x": 1}}]}) > 2
    assert _prompt_chars({"prompt": [1, 2, 3]}) == len("[1, 2, 3]")
    assert _prompt_chars({}) == 0
    assert _ratio(None, 1) is None
    assert _ratio(0, 1) is None
    assert _ratio(10, None) is None
    assert _ratio(10, 4) == 0.4


def test_register_snapshot_complete_and_queries():
    cfg = GatewayConfig(
        monitor_history_size=2,
        monitor_event_ring_size=3,
        monitor_instance_id="inst-x",
    )
    completed: list[dict] = []
    registry = RequestRegistry("single", on_completed=completed.append, cfg=cfg)
    assert registry.instance_id == "inst-x"

    ctx = _ctx(payload={"messages": [{"content": "hello"}]})
    registry.register(ctx)
    assert ctx.prompt_chars == 5
    active = registry.active_snapshot(now=101.0)
    assert len(active) == 1
    assert active[0]["state"] == "active"
    assert active[0]["status"] == "running"
    assert active[0]["elapsed_ms"] == 1000.0
    assert registry.get("r1")["state"] == "active"

    ctx.first_chunk_at = 100.5
    ctx.first_content_at = 100.75
    ctx.prefill_done_at = 100.6
    ctx.status_label = "200"
    ctx.reported_cached_tokens = 2
    ctx.cached_tokens_reported = True
    ctx.prompt_tokens = 10
    ctx.completion_tokens = 3
    event = registry.complete(ctx)
    assert event["event"] == "request.completed"
    assert event["status"] == 200
    assert event["cached_tokens"] == 2
    assert event["cache_hit_ratio"] == 0.2
    assert event["first_response_ms"] == 500.0
    assert event["first_content_ms"] == 750.0
    assert event["prefill_ms"] == 600.0
    assert registry.active == {}
    assert completed and completed[0]["request_id"] == "r1"
    assert registry.get("r1")["state"] == "completed"
    assert registry.get("missing") is None

    for i in range(3):
        c = _ctx(request_id=f"x{i}", started_at=200.0 + i)
        registry.register(c)
        registry.complete(c)
    assert len(registry.history) == 2
    assert [item["request_id"] for item in registry.recent(10)] == ["x1", "x2"]
    assert [item["request_id"] for item in registry.recent(1)] == ["x2"]
    assert len(registry.events) == 3
    assert [e["event"] for e in registry.events_since(0)][-2:] == [
        "request.started",
        "request.completed",
    ]


def test_event_bus_slow_subscriber_drops_oldest_and_callback_error():
    async def run():
        cfg = GatewayConfig(monitor_subscriber_queue_size=1)
        registry = RequestRegistry("pd", cfg=cfg)
        queue = registry.subscribe()
        ctx = _ctx()
        registry.register(ctx)
        registry.complete(ctx)
        assert registry.subscriber_dropped == 1
        event = queue.get_nowait()
        assert event["event"] == "request.completed"

        def bad_callback(_event):
            raise RuntimeError("sink failed")

        registry2 = RequestRegistry("pd", on_completed=bad_callback, cfg=cfg)
        ctx2 = _ctx(request_id="r2")
        registry2.register(ctx2)
        registry2.complete(ctx2)
        assert registry2.sink_dropped == 1
        registry.unsubscribe(queue)
        assert registry.stats()["subscribers"] == 0

    asyncio.run(run())


def test_direct_history_and_device_identity_injection():
    cfg = GatewayConfig(monitor_instance_id="from-cfg")
    registry = RequestRegistry("pd", cfg=cfg, instance_id="explicit")
    assert registry.instance_id == "explicit"
    ctx = _ctx(request_id="a")
    registry.register(ctx)
    registry.complete(ctx)
    assert registry.events[0]["instance_id"] == "explicit"
    assert registry.stats()["active"] == 0
    assert registry.stats()["history"] == 1
