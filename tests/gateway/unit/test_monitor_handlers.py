"""只读 /monitor/* HTTP 适配层单元测试。"""
from __future__ import annotations

import asyncio
import json

import httpx

from gateway.app import Gateway
from gateway.config import GatewayConfig
from gateway.contracts import RequestContext
from gateway.routes import monitor as monitor_routes
from tests.helpers.backends import FakePassClient, FakeStreamResponse
from tests.helpers.gateway import FakeBackend, FakeTopology
from tests.helpers.http import get_request


def _gateway(monkeypatch=None, **cfg_overrides):
    cfg = GatewayConfig(**cfg_overrides)
    topology = FakeTopology(backends={"single": FakeBackend("single", port=8300)})
    return Gateway(topology, cfg), topology


def _register_completed(gateway, request_id="r1"):
    ctx = RequestContext(
        request_id=request_id,
        api="/completions",
        stream=True,
        started_at=1.0,
        client_ip="127.0.0.1",
        request_bytes=3,
        original_payload={"prompt": "abc"},
    )
    gateway.registry.register(ctx)
    return ctx


def test_monitor_disabled_and_token_auth():
    gateway, _ = _gateway(monitor_enabled=False)
    assert monitor_routes.handle_monitor_active(gateway, get_request()).status_code == 404

    gateway, _ = _gateway(monitor_token="s")
    assert monitor_routes.handle_monitor_active(gateway, get_request()).status_code == 401
    assert (
        monitor_routes.handle_monitor_active(gateway, get_request(auth="Bearer s")).status_code
        == 200
    )


def test_active_and_stats_payloads_with_spool_stats():
    gateway, _ = _gateway(monitor_enabled=True)
    _register_completed(gateway)
    active = json.loads(monitor_routes.handle_monitor_active(gateway, get_request()).body)
    assert active["count"] == 1
    assert active["by_api"] == {"/completions": 1}
    assert active["mode"] == "fake"

    class _Spool:
        def stats(self):
            return {"pending": 1, "acked": 2}

    class _Writer:
        def stats(self):
            return {"queue_depth": 3}

    assert "spool" not in json.loads(monitor_routes.handle_monitor_stats(gateway, get_request()).body)
    gateway._spool = _Spool()
    gateway._spool_writer = _Writer()
    stats = json.loads(monitor_routes.handle_monitor_stats(gateway, get_request()).body)
    assert stats["registry"]["active"] == 1
    assert stats["spool"] == {"pending": 1, "acked": 2, "queue_depth": 3}


def test_requests_list_limit_validation_and_get():
    gateway, _ = _gateway(monitor_history_size=2)
    for i in range(3):
        c = _register_completed(gateway, f"r{i}")
        gateway.registry.complete(c)
    assert (
        monitor_routes.handle_monitor_requests(
            gateway, get_request(query={"limit": "bad"})
        ).status_code
        == 400
    )
    assert (
        monitor_routes.handle_monitor_requests(
            gateway, get_request(query={"limit": "0"})
        ).status_code
        == 400
    )
    body = json.loads(
        monitor_routes.handle_monitor_requests(
            gateway, get_request(query={"limit": "10"})
        ).body
    )
    assert body["count"] == 2
    assert [r["request_id"] for r in body["requests"]] == ["r1", "r2"]

    missing = monitor_routes.handle_monitor_request(gateway, get_request(), "missing")
    assert missing.status_code == 404
    found = monitor_routes.handle_monitor_request(gateway, get_request(), "r2")
    assert found.status_code == 200
    assert json.loads(found.body)["request_id"] == "r2"


def test_monitor_events_validation_backlog_and_stream_close():
    async def run():
        gateway, _ = _gateway()
        assert (
            monitor_routes.handle_monitor_events(
                gateway, get_request(query={"since_seq": "bad"})
            ).status_code
            == 400
        )
        assert (
            monitor_routes.handle_monitor_events(
                gateway, get_request(query={"since_seq": "-1"})
            ).status_code
            == 400
        )
        ctx = _register_completed(gateway)
        gateway.registry.complete(ctx)
        response = monitor_routes.handle_monitor_events(
            gateway, get_request(query={"since_seq": "0"})
        )
        iterator = response.body_iterator
        chunk = await iterator.__anext__()
        assert chunk.startswith(b"id: ")
        assert b"request.started" in chunk
        await iterator.aclose()
        assert gateway.registry.stats()["subscribers"] == 0

    asyncio.run(run())


def test_monitor_backends_and_vllm_metrics_proxy():
    async def run():
        client = FakePassClient(
            [
                FakeStreamResponse(
                    status_code=200,
                    headers={"content-type": "text/plain"},
                    content=b"metric 1\n",
                ),
                httpx.ConnectError("down"),
                FakeStreamResponse(status_code=500, content=b"err"),
            ]
        )
        cfg = GatewayConfig()
        topology = FakeTopology(backends={"single": FakeBackend("single", "1.2.3.4", 8300, client)})
        gateway = Gateway(topology, cfg)
        backends = json.loads(
            monitor_routes.handle_monitor_backends(gateway, get_request()).body
        )
        assert backends["backends"] == [
            {
                "role": "single",
                "host": "1.2.3.4",
                "port": 8300,
                "ready": True,
                "metrics_path": "/monitor/vllm/single/metrics",
            }
        ]
        unknown = await monitor_routes.handle_monitor_vllm_metrics(gateway, get_request(), "x")
        assert unknown.status_code == 404

        ok = await monitor_routes.handle_monitor_vllm_metrics(
            gateway, get_request(), "single"
        )
        assert ok.status_code == 200
        assert ok.body == b"metric 1\n"
        assert ok.media_type == "text/plain"

        down = await monitor_routes.handle_monitor_vllm_metrics(
            gateway, get_request(), "single"
        )
        assert down.status_code == 502
        assert json.loads(down.body)["error"]["code"] == "backend_unavailable"

        bad_status = await monitor_routes.handle_monitor_vllm_metrics(
            gateway, get_request(), "single"
        )
        assert bad_status.status_code == 502
        assert "HTTP 500" in json.loads(bad_status.body)["error"]["message"]

    asyncio.run(run())
