"""Gateway 监控、请求生命周期与 monitor API 集成测试。"""
from __future__ import annotations

import asyncio
import json

from gateway import config
from gateway.app import Gateway
from gateway.topologies.single import SingleTopology
from tests.helpers.backends import DummyClient
from tests.helpers.gateway import make_cfg
from tests.helpers.http import body_of, get_request, make_request


def _make_gateway(monkeypatch) -> tuple[Gateway, SingleTopology]:
    monkeypatch.setattr(config, "MONITOR_SPOOL_DIR", "")
    monkeypatch.setattr(config, "MONITOR_TOKEN", "")
    monkeypatch.setattr(config, "MONITOR_ENABLED", True)
    monkeypatch.setattr(config, "CAPTURE_TOKEN_IDS", False)
    monkeypatch.setattr(config, "REPETITION_WATCH", False)
    topology = SingleTopology(make_cfg(), "127.0.0.1", 3, client=DummyClient())
    topology.monitor.set_ready("single", True)
    return Gateway(topology, make_cfg()), topology


def test_stream_usage_injection_hides_internal_usage_chunk(monkeypatch):
    async def run():
        gateway, topology = _make_gateway(monkeypatch)
        seen: list[dict] = []

        async def fake_single(api, req_data, request_id):
            seen.append(dict(req_data))
            yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            yield (
                b'data: {"choices":[],"usage":{"prompt_tokens":10,'
                b'"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":4}}}\n\n'
            )
            yield b"data: [DONE]\n\n"

        monkeypatch.setattr(topology, "stream_single_response", fake_single)
        response = await gateway.handle_generation(
            "/completions",
            make_request(
                {"model": "m", "prompt": "hello", "max_tokens": 8, "stream": True},
                headers={"X-Request-Id": "client-abc"},
            ),
        )
        body = await body_of(response)

        assert response.status_code == 200
        assert seen[0]["stream_options"] == {"include_usage": True}
        assert b"prompt_tokens" not in body
        assert b"[DONE]" in body
        request_id = response.headers["x-request-id"]

        record = gateway.registry.get(request_id)
        assert record is not None
        assert record["state"] == "completed"
        assert record["client_request_id"] == "client-abc"
        assert record["status"] == 200
        assert record["prompt_tokens"] == 10
        assert record["completion_tokens"] == 3
        assert record["cached_tokens"] == 4
        assert record["cache_hit_ratio"] == 0.4
        assert record["first_content_ms"] is not None
        assert record["error_code"] is None
        assert gateway.active_requests == 0

    asyncio.run(run())


def test_client_requested_usage_is_forwarded_and_preserved(monkeypatch):
    async def run():
        gateway, topology = _make_gateway(monkeypatch)
        seen: list[dict] = []

        async def fake_single(api, req_data, request_id):
            seen.append(dict(req_data))
            yield b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'
            yield (
                b'data: {"choices":[],"usage":{"prompt_tokens":5,'
                b'"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":0}}}\n\n'
            )
            yield b"data: [DONE]\n\n"

        monkeypatch.setattr(topology, "stream_single_response", fake_single)
        response = await gateway.handle_generation(
            "/completions",
            make_request(
                {
                    "prompt": "p",
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
            ),
        )
        body = await body_of(response)

        assert seen[0]["stream_options"] == {"include_usage": True}
        assert b'"usage"' in body
        record = gateway.registry.get(response.headers["x-request-id"])
        assert record["completion_tokens"] == 1
        assert record["prompt_tokens"] == 5
        assert record["cache_hit_ratio"] == 0.0

    asyncio.run(run())


def test_active_snapshot_during_stream_then_completion(monkeypatch):
    async def run():
        gateway, topology = _make_gateway(monkeypatch)
        release = asyncio.Event()

        async def fake_single(api, req_data, request_id):
            yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
            await release.wait()
            yield b'data: {"choices":[{"delta":{"content":"bb"}}]}\n\n'
            yield b"data: [DONE]\n\n"

        monkeypatch.setattr(topology, "stream_single_response", fake_single)
        response = await gateway.handle_generation(
            "/completions", make_request({"prompt": "p", "stream": True})
        )
        iterator = response.body_iterator
        first = await iterator.__anext__()
        assert b'"content"' in first

        active = json.loads(gateway.handle_monitor_active(get_request()).body)
        assert active["count"] == 1
        item = active["requests"][0]
        assert item["request_id"] == response.headers["x-request-id"]
        assert item["state"] == "active"
        assert item["phase"] == "streaming"
        assert item["output_chars"] == 1
        assert item["prompt_chars"] == 1
        assert item["elapsed_ms"] >= 0

        release.set()
        rest = b"".join([chunk async for chunk in iterator])
        assert b"bb" in rest
        assert gateway.active_requests == 0
        assert gateway.registry.active == {}
        record = gateway.registry.get(item["request_id"])
        assert record["state"] == "completed"
        assert record["output_chars"] == 3

    asyncio.run(run())


def test_registry_event_bus_and_monitor_auth(monkeypatch):
    async def run():
        gateway, topology = _make_gateway(monkeypatch)
        queue = gateway.registry.subscribe()

        async def fake_single(api, req_data, request_id):
            yield b'{"choices":[{"message":{"content":"ok"}}],"usage":{"completion_tokens":1}}'

        monkeypatch.setattr(topology, "stream_single_response", fake_single)
        response = await gateway.handle_generation(
            "/completions", make_request({"prompt": "p"})
        )
        await body_of(response)

        started = await asyncio.wait_for(queue.get(), timeout=1.0)
        completed = await asyncio.wait_for(queue.get(), timeout=1.0)
        assert started["event"] == "request.started"
        assert completed["event"] == "request.completed"
        assert completed["seq"] == started["seq"] + 1
        assert completed["status"] == 200
        gateway.registry.unsubscribe(queue)
        assert gateway.registry.events_since(started["seq"])[0]["event"] == "request.completed"

        monkeypatch.setattr(config, "MONITOR_TOKEN", "secret")
        assert gateway.handle_monitor_active(get_request()).status_code == 401
        assert (
            gateway.handle_monitor_active(get_request(auth="Bearer secret")).status_code
            == 200
        )
        assert (
            gateway.handle_monitor_request(
                get_request(auth="Bearer secret"), completed["request_id"]
            ).status_code
            == 200
        )
        assert gateway.handle_monitor_requests(
            get_request(query={"limit": "bad"}, auth="Bearer secret")
        ).status_code == 400
        backends = json.loads(
            gateway.handle_monitor_backends(
                get_request(auth="Bearer secret")
            ).body
        )
        assert backends["backends"][0]["role"] == "single"

    asyncio.run(run())
