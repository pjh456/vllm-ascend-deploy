"""SingleTopology 单元测试（httpx.MockTransport，无网络、无真实 sleep）。"""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from gateway.config import GatewayConfig
from gateway.contracts import BackendUnavailable, RequestContext, UpstreamHTTPError
from gateway.topologies.single import SingleTopology


def _cfg(**overrides):
    values = dict(
        metrics_enabled=False,
        max_retries=2,
        retry_delay=0.0,
        backend_failures_before_down=2,
        monitor_instance_id="test",
    )
    values.update(overrides)
    return GatewayConfig(**values)


class ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks, error=None):
        self.chunks = list(chunks)
        self.error = error

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.error is not None:
            raise self.error


def _topology(handler, **cfg_overrides):
    cfg = _cfg(**cfg_overrides)
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://single.test",
    )
    topo = SingleTopology(
        cfg,
        "127.0.0.1",
        8300,
        client=client,
        sleep_fn=fake_sleep,
        random_fn=lambda: 1.0,
    )
    return topo, sleeps


def _ctx(**overrides):
    values = dict(
        request_id="rid-1",
        api="/completions",
        stream=True,
        started_at=1.0,
        client_ip="127.0.0.1",
        request_bytes=10,
        original_payload={"prompt": "p"},
    )
    values.update(overrides)
    return RequestContext(**values)


def test_single_open_generation_forwards_payload_and_streams_events():
    async def run():
        calls = []

        def handler(request):
            calls.append(request)
            data = (
                b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                b'data: {"choices":[],"usage":{"completion_tokens":1}}\n\n'
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=ChunkStream([data]),
            )

        topo, _ = _topology(handler, openai_api_key="sk")
        try:
            topo.monitor.set_ready("single", True)
            assert topo.healthcheck_fields() == {
                "ready_single": True,
                "single_instances": 1,
            }
            payload = {
                "prompt": "p",
                "max_tokens": 9,
                "stream": True,
                "kv_transfer_params": {"keep": True},
            }
            events = await topo.open_generation("/completions", payload, _ctx())
            objs = [event.obj async for event in events if event.obj is not None]
            assert len(objs) == 2
            body = json.loads(calls[0].content)
            assert body["max_tokens"] == 9
            assert body["kv_transfer_params"] == {"keep": True}
            assert "return_token_ids" not in body
            assert calls[0].headers["x-request-id"] == "rid-1"
            assert calls[0].headers["authorization"] == "Bearer sk"
            assert calls[0].url.path == "/v1/completions"
        finally:
            await topo.close()

    asyncio.run(run())


def test_single_capture_injects_return_token_ids():
    async def run():
        calls = []

        def handler(request):
            calls.append(json.loads(request.content))
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=ChunkStream(
                    [b'data: {"choices":[{"delta":{"content":"a"},"token_ids":[5]}]}\n\n']
                ),
            )

        class _Capture:
            token_ids = [1]

            def feed_obj(self, obj):
                pass

        topo, _ = _topology(handler)
        try:
            topo.monitor.set_ready("single", True)
            events = await topo.open_generation(
                "/completions", {"prompt": "p", "stream": True}, _ctx(capture=_Capture())
            )
            _ = [event async for event in events]
            assert calls[0]["return_token_ids"] is True
        finally:
            await topo.close()

    asyncio.run(run())


def test_single_stream_retries_before_first_chunk_and_errors_after_first():
    async def run():
        calls = []

        def handler(request):
            calls.append(request)
            if len(calls) == 1:
                return httpx.Response(500, content=b"busy")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=ChunkStream([b"first"]),
            )

        topo, sleeps = _topology(handler)
        try:
            chunks = [
                chunk
                async for chunk in topo.stream_single_response(
                    "/completions", {"prompt": "p", "stream": True}, "r"
                )
            ]
            assert chunks == [b"first"]
            assert len(calls) == 2
            assert len(sleeps) == 1
        finally:
            await topo.close()

        calls2 = []

        def handler_first_then_error(request):
            calls2.append(request)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=ChunkStream([b"first"], error=httpx.ReadError("broken")),
            )

        topo2, sleeps2 = _topology(handler_first_then_error)
        try:
            got = []
            with pytest.raises(httpx.ReadError):
                async for chunk in topo2.stream_single_response(
                    "/completions", {"prompt": "p", "stream": True}, "r"
                ):
                    got.append(chunk)
            assert got == [b"first"]
            assert len(calls2) == 1
            assert sleeps2 == []
        finally:
            await topo2.close()

    asyncio.run(run())


def test_single_400_error_maps_upstream_and_never_retries():
    async def run():
        calls = []

        def handler(request):
            calls.append(request)
            return httpx.Response(400, json={"error": "bad"})

        topo, _ = _topology(handler)
        try:
            with pytest.raises(UpstreamHTTPError) as exc:
                await topo.open_generation(
                    "/completions", {"prompt": "p", "stream": True}, _ctx()
                )
            assert exc.value.status_code == 400
            assert len(calls) == 1
        finally:
            await topo.close()

        def raise_handler(request):
            raise httpx.ConnectError("down")

        topo2, sleeps = _topology(raise_handler)
        try:
            with pytest.raises(BackendUnavailable):
                await topo2.open_generation(
                    "/completions", {"prompt": "p", "stream": False}, _ctx(stream=False)
                )
            assert len(sleeps) == 1
        finally:
            await topo2.close()

    asyncio.run(run())


def test_single_models_reset_passthrough_and_health():
    async def run():
        calls = []

        def handler(request):
            calls.append((request.method, request.url.path))
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "m"}]})
            if request.url.path == "/reset_prefix_cache":
                return httpx.Response(200, json={})
            return httpx.Response(200, json={})

        topo, _ = _topology(handler)
        try:
            topo.monitor.set_ready("single", True)
            assert topo.is_ready() is True
            assert topo.backend_readiness() == {"single": True}
            content = await topo.fetch_models("r")
            assert json.loads(content)["data"][0]["id"] == "m"
            assert await topo.reset_prefix_cache({"timeout": "1"}) == []
            assert topo.route_passthrough("POST", "/tokenize").backends == ("single",)
            assert not topo.route_passthrough("GET", "/unknown").supported
            assert topo.backend_client("single") is topo.backend
            with pytest.raises(KeyError):
                topo.backend_client("prefill")
        finally:
            await topo.close()

        def bad_handler(request):
            return httpx.Response(500)

        topo2, _ = _topology(bad_handler)
        try:
            with pytest.raises(BackendUnavailable):
                await topo2.fetch_models("r")
            assert await topo2.reset_prefix_cache({}) == ["127.0.0.1"]
        finally:
            await topo2.close()

    asyncio.run(run())
