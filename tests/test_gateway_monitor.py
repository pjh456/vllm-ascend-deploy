"""Gateway 监控、请求生命周期与本地 spool 回归测试。"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from starlette.requests import Request

SHIM = Path(__file__).resolve().parents[1] / "shim"
if str(SHIM) not in sys.path:
    sys.path.insert(0, str(SHIM))

from gateway import config  # noqa: E402
from gateway.app import Gateway  # noqa: E402
from gateway.spool import BatchExporter, SpoolWriter, SqliteSpool  # noqa: E402
from gateway.topologies.single import SingleTopology  # noqa: E402


class _DummyClient:
    async def aclose(self) -> None:
        return None


class _Resp:
    def raise_for_status(self):
        return None


def _cfg() -> config.GatewayConfig:
    return config.GatewayConfig(host="127.0.0.1", port=8080, max_retries=1, retry_delay=0.0)


def _make_request(payload: dict, headers: dict | None = None) -> Request:
    body = json.dumps(payload).encode("utf-8")
    sent = False
    raw_headers = [(b"content-type", b"application/json")]
    for key, value in (headers or {}).items():
        raw_headers.append((key.lower().encode(), value.encode()))

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.Event().wait()

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/completions",
            "headers": raw_headers,
            "query_string": b"",
            "http_version": "1.1",
            "scheme": "http",
            "server": ("testserver", 80),
            "client": ("127.0.0.1", 12345),
        },
        receive,
    )


def _make_gateway(monkeypatch) -> tuple[Gateway, SingleTopology]:
    monkeypatch.setattr(config, "MONITOR_SPOOL_DIR", "")
    monkeypatch.setattr(config, "MONITOR_TOKEN", "")
    monkeypatch.setattr(config, "MONITOR_ENABLED", True)
    monkeypatch.setattr(config, "CAPTURE_TOKEN_IDS", False)
    monkeypatch.setattr(config, "REPETITION_WATCH", False)
    topology = SingleTopology(_cfg(), "127.0.0.1", 3, client=_DummyClient())
    topology.monitor.set_ready("single", True)
    return Gateway(topology, _cfg()), topology


def _get(path: str, query: dict | None = None, auth: str | None = None) -> SimpleNamespace:
    headers = {"authorization": auth} if auth else {}
    return SimpleNamespace(headers=headers, query_params=query or {})


async def _body_of(response) -> bytes:
    if hasattr(response, "body_iterator"):
        return b"".join([chunk async for chunk in response.body_iterator])
    return response.body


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
            _make_request(
                {"model": "m", "prompt": "hello", "max_tokens": 8, "stream": True},
                headers={"X-Request-Id": "client-abc"},
            ),
        )
        body = await _body_of(response)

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
            _make_request(
                {
                    "prompt": "p",
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
            ),
        )
        body = await _body_of(response)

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
            "/completions", _make_request({"prompt": "p", "stream": True})
        )
        iterator = response.body_iterator
        first = await iterator.__anext__()
        assert b'"content"' in first

        active = json.loads(gateway.handle_monitor_active(_get("/monitor/active")).body)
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
            "/completions", _make_request({"prompt": "p"})
        )
        await _body_of(response)

        started = await asyncio.wait_for(queue.get(), timeout=1.0)
        completed = await asyncio.wait_for(queue.get(), timeout=1.0)
        assert started["event"] == "request.started"
        assert completed["event"] == "request.completed"
        assert completed["seq"] == started["seq"] + 1
        assert completed["status"] == 200
        gateway.registry.unsubscribe(queue)
        assert gateway.registry.events_since(started["seq"])[0]["event"] == "request.completed"

        monkeypatch.setattr(config, "MONITOR_TOKEN", "secret")
        assert gateway.handle_monitor_active(_get("/monitor/active")).status_code == 401
        assert (
            gateway.handle_monitor_active(_get("/monitor/active", auth="Bearer secret")).status_code
            == 200
        )
        assert (
            gateway.handle_monitor_request(
                _get("/monitor/requests", auth="Bearer secret"), completed["request_id"]
            ).status_code
            == 200
        )
        assert gateway.handle_monitor_requests(
            _get("/monitor/requests", query={"limit": "bad"}, auth="Bearer secret")
        ).status_code == 400
        backends = json.loads(
            gateway.handle_monitor_backends(
                _get("/monitor/backends", auth="Bearer secret")
            ).body
        )
        assert backends["backends"][0]["role"] == "single"

    asyncio.run(run())


def test_sqlite_spool_batch_bounds_and_ack(tmp_path):
    path = str(tmp_path / "spool.db")
    spool = SqliteSpool(path, max_events=2, max_bytes=1024 * 1024, ttl_s=3600)
    events = [
        {
            "event_id": f"e{i}",
            "instance_id": "inst",
            "seq": i,
            "event": "request.completed",
            "request_id": f"r{i}",
        }
        for i in range(1, 4)
    ]
    dropped = spool.write_batch(events)
    assert dropped == 1
    rows = spool.fetch_batch(10)
    assert [row["event_id"] for row in rows] == ["e2", "e3"]
    # 重复 event_id 不计入也不报错
    spool.write_batch([events[1]])
    spool.ack(["e2"])
    assert spool.fetch_batch(10)[0]["event_id"] == "e3"
    spool.purge()
    stats = spool.stats()
    assert stats["pending"] == 1 and stats["acked"] == 0
    spool.close()


def test_spool_writer_flushes_and_respects_queue_limit(tmp_path, monkeypatch):
    async def run():
        monkeypatch.setattr(config, "MONITOR_QUEUE_SIZE", 1)
        monkeypatch.setattr(config, "MONITOR_BATCH_SIZE", 2)
        monkeypatch.setattr(config, "MONITOR_FLUSH_INTERVAL_S", 0.02)
        spool = SqliteSpool(str(tmp_path / "writer.db"))
        writer = SpoolWriter(spool)
        event1 = {"event_id": "w1", "instance_id": "i", "seq": 1, "event": "request.completed"}
        event2 = {"event_id": "w2", "instance_id": "i", "seq": 2, "event": "request.completed"}
        assert writer.enqueue(event1) is True
        assert writer.enqueue(event2) is False
        assert writer.dropped_total == 1
        writer.start()
        for _ in range(100):
            if spool.stats()["pending"] >= 1:
                break
            await asyncio.sleep(0.02)
        await writer.stop()
        reopened = SqliteSpool(str(tmp_path / "writer.db"))
        assert [row["event_id"] for row in reopened.fetch_batch(10)] == ["w1"]
        reopened.close()

    asyncio.run(run())


def test_batch_exporter_sends_batches_and_acks(tmp_path, monkeypatch):
    async def run():
        spool = SqliteSpool(str(tmp_path / "export.db"))
        events = [
            {
                "event_id": f"x{i}",
                "instance_id": "i",
                "seq": i,
                "event": "request.completed",
                "request_id": f"r{i}",
            }
            for i in range(5)
        ]
        spool.write_batch(events)
        batches: list[list[dict]] = []

        class _Sink:
            async def publish_batch(self, batch):
                batches.append(batch)

        exporter = BatchExporter(
            spool, _Sink(), batch_size=2, interval_s=0.01, max_events_per_s=0
        )
        exporter.start()
        for _ in range(100):
            if spool.stats()["pending"] == 0:
                break
            await asyncio.sleep(0.02)
        await exporter.stop()
        assert [ev["event_id"] for batch in batches for ev in batch] == [
            "x0", "x1", "x2", "x3", "x4"
        ]
        assert all(1 <= len(batch) <= 2 for batch in batches)
        assert spool.stats()["pending"] == 0
        assert spool.stats()["acked"] == 5
        spool.close()

    asyncio.run(run())
