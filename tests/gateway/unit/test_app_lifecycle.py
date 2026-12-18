"""Gateway 错误路径、计数释放、日志与 spool 生命周期单元测试。"""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3

import pytest

from gateway import app as app_module
from gateway.app import Gateway, setup_logging
from gateway.config import GatewayConfig
from gateway.contracts import BackendUnavailable, UpstreamHTTPError
from gateway.sse import OutputEvent
from tests.helpers.gateway import FakeTopology
from tests.helpers.http import body_of, make_request


def _gateway(topology=None, **cfg_overrides):
    topology = topology or FakeTopology()
    cfg = GatewayConfig(metrics_enabled=False, **cfg_overrides)
    return Gateway(topology, cfg), topology


def test_setup_logging_writes_file_and_restores_handlers(tmp_path):
    root = logging.getLogger()
    old_handlers = list(root.handlers)
    old_level = root.level
    old_gateway_level = logging.getLogger("gateway").level
    try:
        log_file = tmp_path / "gw.log"
        setup_logging("DEBUG", str(log_file))
        assert logging.getLogger("gateway").level == logging.DEBUG
        logging.getLogger("gateway").info("hello-log")
        for h in root.handlers:
            h.flush()
        assert "hello-log" in log_file.read_text(encoding="utf-8")
    finally:
        for h in list(root.handlers):
            root.removeHandler(h)
        for h in old_handlers:
            root.addHandler(h)
        root.setLevel(old_level)
        logging.getLogger("gateway").setLevel(old_gateway_level)


def test_generation_validation_and_inflight_limits():
    async def run():
        gateway, _ = _gateway(max_body_bytes=5)
        resp = await gateway.handle_generation(
            "/completions", make_request(body_bytes=b'{"abcdef": 1}')
        )
        assert resp.status_code == 413
        assert json.loads(resp.body)["error"]["code"] == "body_too_large"

        gateway2, _ = _gateway()
        resp2 = await gateway2.handle_generation(
            "/completions", make_request(body_bytes=b"{bad")
        )
        assert resp2.status_code == 400
        assert json.loads(resp2.body)["error"]["code"] == "invalid_json"
        resp3 = await gateway2.handle_generation(
            "/completions", make_request(body_bytes=b"[]")
        )
        assert resp3.status_code == 400
        assert json.loads(resp3.body)["error"]["code"] == "invalid_json"

        gateway3, _ = _gateway(max_inflight=1)
        gateway3.active_requests = 1
        resp4 = await gateway3.handle_generation(
            "/completions", make_request({"prompt": "p"})
        )
        assert resp4.status_code == 429
        assert resp4.headers["retry-after"] == "1"
        assert json.loads(resp4.body)["error"]["code"] == "too_many_requests"

    asyncio.run(run())


def test_generation_upstream_error_mapping_and_release():
    async def run():
        gateway, _ = _gateway(FakeTopology(open_error=UpstreamHTTPError(418, b"tea", "text/plain")))
        resp = await gateway.handle_generation(
            "/completions", make_request({"prompt": "p"})
        )
        assert resp.status_code == 418
        assert resp.body == b"tea"
        assert resp.media_type == "text/plain"
        rid = resp.headers["x-request-id"]
        record = gateway.registry.get(rid)
        assert record["status"] == 418
        assert record["error_code"] == "upstream_http_418"
        assert gateway.active_requests == 0
        assert gateway.total_requests == 1

        gateway2, _ = _gateway(FakeTopology(open_error=BackendUnavailable("nope", "down")))
        resp2 = await gateway2.handle_generation(
            "/completions", make_request({"prompt": "p"})
        )
        assert resp2.status_code == 502
        assert json.loads(resp2.body)["error"]["code"] == "down"

        gateway3, _ = _gateway(FakeTopology(open_error=RuntimeError("boom")))
        resp3 = await gateway3.handle_generation(
            "/completions", make_request({"prompt": "p"})
        )
        assert resp3.status_code == 500
        assert json.loads(resp3.body)["error"]["code"] == "internal_error"

    asyncio.run(run())


def test_generation_empty_nonstream_and_stream_failure_paths():
    async def run():
        gateway, _ = _gateway(FakeTopology(generation=[]))
        resp = await gateway.handle_generation(
            "/completions", make_request({"prompt": "p", "stream": False})
        )
        assert resp.status_code == 502
        assert json.loads(resp.body)["error"]["code"] == "empty_upstream_response"

        closed = {"called": False}

        async def failing_events():
            from gateway.sse import OutputEvent

            try:
                if False:
                    yield OutputEvent(opcode=None)
                raise RuntimeError("stream broke")
            finally:
                closed["called"] = True

        async def open_failing(api, payload, ctx):
            return failing_events()

        class _FailTopology(FakeTopology):
            async def open_generation(self, api, payload, ctx):
                return await open_failing(api, payload, ctx)

        gateway2, _ = _gateway(_FailTopology())
        resp2 = await gateway2.handle_generation(
            "/completions", make_request({"prompt": "p", "stream": False})
        )
        assert resp2.status_code == 502
        assert json.loads(resp2.body)["error"]["code"] == "stream_failed"
        assert gateway2.active_requests == 0
        assert closed["called"] is True

    asyncio.run(run())


def test_generation_cancellation_finalizes_once():
    async def run():
        class _CancelTopology(FakeTopology):
            async def open_generation(self, api, payload, ctx):
                raise asyncio.CancelledError

        gateway, _ = _gateway(_CancelTopology())
        with pytest.raises(asyncio.CancelledError):
            await gateway.handle_generation(
                "/completions", make_request({"prompt": "p"})
            )
        assert gateway.active_requests == 0
        assert gateway.registry.active == {}
        assert gateway.total_requests == 1
        assert gateway.registry.history[-1]["error_code"] == "cancelled"

    asyncio.run(run())


def test_generation_streams_and_injects_usage(monkeypatch):
    async def run():
        events = [
            OutputEvent(obj={"choices": [{"delta": {"content": "hi"}}]}),
            OutputEvent(
                obj={
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 4,
                        "completion_tokens": 1,
                        "prompt_tokens_details": {"cached_tokens": 2},
                    },
                }
            ),
            OutputEvent(raw=b"data: [DONE]"),
        ]
        gateway, topology = _gateway(FakeTopology(generation=events))
        resp = await gateway.handle_generation(
            "/completions", make_request({"prompt": "p", "stream": True})
        )
        body = await body_of(resp)
        assert resp.status_code == 200
        assert resp.media_type == "text/event-stream; charset=utf-8"
        assert b"prompt_tokens" not in body
        assert b"[DONE]" in body
        assert topology.open_calls[0][1]["stream_options"] == {"include_usage": True}
        rec = gateway.registry.get(resp.headers["x-request-id"])
        assert rec["completion_tokens"] == 1
        assert rec["prompt_tokens"] == 4
        assert rec["cached_tokens"] == 2

    asyncio.run(run())


def test_lifespan_owns_spool_and_closes_topology(tmp_path):
    async def run():
        topology = FakeTopology()
        cfg = GatewayConfig(
            metrics_enabled=False,
            monitor_spool_dir=str(tmp_path),
            monitor_queue_size=8,
            monitor_batch_size=2,
            monitor_flush_interval_s=0.01,
        )
        gateway = Gateway(topology, cfg)
        app = gateway.build_app()
        async with app.router.lifespan_context(app):
            assert topology.started is True
            assert gateway._spool is not None
            assert (tmp_path / "spool.db").exists()
            gateway._spool_writer.enqueue(
                {
                    "event_id": "e1",
                    "instance_id": "i",
                    "seq": 1,
                    "event": "request.completed",
                }
            )
        assert topology.closed is True
        assert gateway._spool is None
        assert gateway._spool_writer is None
        conn = sqlite3.connect(tmp_path / "spool.db")
        count = conn.execute("SELECT COUNT(*) FROM gateway_events").fetchone()[0]
        conn.close()
        assert count == 1

    asyncio.run(run())
