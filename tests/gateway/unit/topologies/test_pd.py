"""PDTopology 单元测试（httpx.MockTransport，无网络、无真实 sleep）。"""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from gateway.config import GatewayConfig
from gateway.contracts import BackendUnavailable, RequestContext, UpstreamHTTPError
from gateway.topologies.pd import PDTopology


def _cfg(**overrides):
    values = dict(
        metrics_enabled=False,
        max_retries=2,
        retry_delay=0.0,
        prefill_retry_delay=0.0,
        max_recompute_retries=3,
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


def _client(handler):
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://backend.test",
    )


def _ctx(**overrides):
    values = dict(
        request_id="rid-1",
        api="/completions",
        stream=False,
        started_at=1.0,
        client_ip="127.0.0.1",
        request_bytes=10,
        original_payload={"prompt": "p"},
    )
    values.update(overrides)
    return RequestContext(**values)


def _topology(prefill_handler, decode_handler, **cfg_overrides):
    cfg = _cfg(**cfg_overrides)
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    topo = PDTopology(
        cfg,
        "127.0.0.1",
        8100,
        "127.0.0.1",
        8200,
        prefill_client=_client(prefill_handler),
        decode_client=_client(decode_handler),
        enable_startup_logs=False,
        sleep_fn=fake_sleep,
        random_fn=lambda: 1.0,
    )
    return topo, sleeps


def test_send_prefill_request_rewrites_payload_headers_and_retries():
    async def run():
        calls = []

        def handler(request: httpx.Request):
            calls.append(request)
            if len(calls) == 1:
                return httpx.Response(500, json={"error": "busy"})
            return httpx.Response(200, json={"usage": {}, "kv_transfer_params": {"x": 1}})

        topo, sleeps = _topology(handler, lambda r: httpx.Response(200), openai_api_key="sk")
        try:
            resp = await topo.send_prefill_request(
                "/completions",
                {
                    "prompt": "hello",
                    "max_tokens": 8,
                    "max_completion_tokens": 4,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "return_token_ids": True,
                },
                "rid-1",
            )
            assert resp.status_code == 200
            assert len(calls) == 2
            assert len(sleeps) == 1
            body = json.loads(calls[0].content)
            assert body["max_tokens"] == 1
            assert body["min_tokens"] == 1
            assert body["stream"] is False
            assert body["max_completion_tokens"] == 1
            assert body["kv_transfer_params"]["do_remote_decode"] is True
            assert body["kv_transfer_params"]["do_remote_prefill"] is False
            assert "stream_options" not in body
            assert "return_token_ids" not in body
            assert calls[0].headers["x-request-id"] == "rid-1"
            assert calls[0].headers["authorization"] == "Bearer sk"
            assert calls[0].url.path == "/v1/completions"
        finally:
            await topo.close()

    asyncio.run(run())


def test_send_prefill_request_400_no_retry_and_request_error_exhausts():
    async def run():
        calls = []

        def handler(request):
            calls.append(request)
            return httpx.Response(400, json={"error": "bad"})

        topo, sleeps = _topology(handler, lambda r: httpx.Response(200))
        try:
            with pytest.raises(httpx.HTTPStatusError):
                await topo.send_prefill_request("/completions", {"prompt": "p"}, "r")
            assert len(calls) == 1
            assert sleeps == []
        finally:
            await topo.close()

        def raise_handler(request):
            raise httpx.ConnectError("refused")

        topo2, sleeps2 = _topology(raise_handler, lambda r: httpx.Response(200))
        try:
            with pytest.raises(httpx.ConnectError):
                await topo2.send_prefill_request("/completions", {"prompt": "p"}, "r")
            assert len(sleeps2) == 1  # max_retries=2 -> 两次尝试，一次退避
        finally:
            await topo2.close()

    asyncio.run(run())


def test_stream_decode_retries_before_first_chunk_and_400_no_retry():
    async def run():
        calls = []

        def handler(request):
            calls.append(request)
            if len(calls) == 1:
                return httpx.Response(500, content=b"busy")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=ChunkStream([b"data: 1\n\n", b"data: [DONE]\n\n"]),
            )

        topo, sleeps = _topology(lambda r: httpx.Response(200), handler)
        try:
            chunks = [
                chunk
                async for chunk in topo.stream_decode_response("/completions", {"prompt": "p"}, "r")
            ]
            assert chunks == [b"data: 1\n\n", b"data: [DONE]\n\n"]
            assert len(calls) == 2
            assert len(sleeps) == 1
            assert json.loads(calls[0].content)["prompt"] == "p"
        finally:
            await topo.close()

        calls2 = []

        def handler400(request):
            calls2.append(request)
            return httpx.Response(400, content=b"bad")

        topo2, _ = _topology(lambda r: httpx.Response(200), handler400)
        try:
            with pytest.raises(httpx.HTTPStatusError):
                async for _ in topo2.stream_decode_response("/completions", {"prompt": "p"}, "r"):
                    pass
            assert len(calls2) == 1
        finally:
            await topo2.close()

    asyncio.run(run())


def test_stream_decode_error_after_first_chunk_never_retries():
    async def run():
        calls = []

        def handler(request):
            calls.append(request)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=ChunkStream([b"first"], error=httpx.ReadError("broken pipe")),
            )

        topo, sleeps = _topology(lambda r: httpx.Response(200), handler)
        try:
            got = []
            with pytest.raises(httpx.ReadError):
                async for chunk in topo.stream_decode_response(
                    "/completions", {"prompt": "p"}, "r"
                ):
                    got.append(chunk)
            assert got == [b"first"]
            assert len(calls) == 1
            assert sleeps == []
        finally:
            await topo.close()

    asyncio.run(run())


def test_open_generation_normal_nonstream_merges_cache_and_kv_params():
    async def run():
        prefill_calls = []
        decode_calls = []

        def prefill(request):
            prefill_calls.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "kv_transfer_params": {"remote_block_ids": [1, 2]},
                    "usage": {
                        "prompt_tokens": 12,
                        "prompt_tokens_details": {"cached_tokens": 7},
                    },
                },
            )

        def decode(request):
            decode_calls.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "hi"}, "stop_reason": None}],
                    "usage": {
                        "completion_tokens": 1,
                        "prompt_tokens": 12,
                        "prompt_tokens_details": {"cached_tokens": 2},
                    },
                },
            )

        topo, _ = _topology(prefill, decode)
        try:
            topo.monitor.set_ready("prefill", True)
            topo.monitor.set_ready("decode", True)
            ctx = _ctx(stream=False)
            events = await topo.open_generation(
                "/completions",
                {
                    "prompt": "p",
                    "max_tokens": 8,
                    "messages": [{"role": "user", "content": "x"}],
                },
                ctx,
            )
            objs = [event.obj async for event in events if event.obj is not None]
            assert len(objs) == 1
            assert objs[0]["choices"][0]["message"]["content"] == "hi"
            assert objs[0]["usage"]["prompt_tokens_details"]["cached_tokens"] == 7
            assert "\"kv_transfer_params\": {\"remote_block_ids\": [1, 2]}" in json.dumps(decode_calls[0])
            assert "return_token_ids" not in decode_calls[0]
            assert ctx.prompt_tokens == 12
            assert ctx.reported_cached_tokens == 7
            assert ctx.prefill_done_at is not None
        finally:
            await topo.close()

    asyncio.run(run())


def test_open_generation_capture_injects_token_ids_and_recompute_loop():
    async def run():
        prefill_calls = []
        decode_calls = []

        def prefill(request):
            body = json.loads(request.content)
            prefill_calls.append(body)
            if len(prefill_calls) == 1:
                return httpx.Response(
                    200,
                    json={"kv_transfer_params": {"remote_block_ids": [1]}, "usage": {}},
                )
            return httpx.Response(200, json={"usage": {}})

        def decode(request):
            body = json.loads(request.content)
            decode_calls.append(body)
            if len(decode_calls) == 1:
                data = (
                    b'data: {"choices":[{"delta":{"content":"he"},"stop_reason":"recomputed"}]}\n\n'
                )
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=ChunkStream([data]),
                )
            data = b'data: {"choices":[{"delta":{"content":"llo"}}]}\n\n'
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=ChunkStream([data, b"data: [DONE]\n\n"]),
            )

        class _Capture:
            token_ids = [11, 12]

            def feed_obj(self, obj):
                pass

        topo, _ = _topology(prefill, decode)
        try:
            topo.monitor.set_ready("prefill", True)
            topo.monitor.set_ready("decode", True)
            ctx = _ctx(stream=True, capture=_Capture())
            events = await topo.open_generation(
                "/completions", {"prompt": "orig", "max_tokens": 16}, ctx
            )
            chunks = [event async for event in events]
            assert chunks
            assert decode_calls[0]["return_token_ids"] is True
            assert prefill_calls[0]["max_tokens"] == 1
            # recompute: 第二次 prefill 的 prompt 已拼上第一段输出
            assert prefill_calls[1]["prompt"] == "orighe"
            # 第二次 P 未返回 kv_transfer_params，旧值必须清掉
            assert "kv_transfer_params" not in decode_calls[1]
            assert ctx.retry_count == 1
        finally:
            await topo.close()

    asyncio.run(run())


def test_pd_fetch_models_reset_prefix_cache_and_healthcheck():
    async def run():
        calls = []

        def prefill(request):
            calls.append(("prefill", request.url.path))
            if request.url.path == "/v1/models":
                return httpx.Response(500, content=b"down")
            return httpx.Response(200, json={})

        def decode(request):
            calls.append(("decode", request.url.path))
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "m"}]})
            if request.method == "POST":
                return httpx.Response(200, json={})
            return httpx.Response(200, json={})

        topo, _ = _topology(prefill, decode)
        try:
            topo.monitor.set_ready("prefill", True)
            topo.monitor.set_ready("decode", True)
            assert topo.healthcheck_fields() == {
                "prefill_instances": 1,
                "decode_instances": 1,
                "ready_prefill": True,
                "ready_decode": True,
            }
            content = await topo.fetch_models("r")
            assert json.loads(content)["data"][0]["id"] == "m"
            assert calls[:2] == [("prefill", "/v1/models"), ("decode", "/v1/models")]
            assert await topo.reset_prefix_cache({"timeout": "1"}) == []
            assert topo.backend_client("prefill").host == "127.0.0.1"
            with pytest.raises(KeyError):
                topo.backend_client("other")
        finally:
            await topo.close()

        def fail_all(request):
            return httpx.Response(503)

        topo2, _ = _topology(fail_all, fail_all)
        try:
            with pytest.raises(BackendUnavailable):
                await topo2.fetch_models("r")
            failures = await topo2.reset_prefix_cache({})
            assert failures == ["127.0.0.1", "127.0.0.1"]
        finally:
            await topo2.close()

    asyncio.run(run())


def test_pd_start_disables_log_tail_and_closes_monitor():
    async def run():
        def ok(request):
            return httpx.Response(200, json={})

        topo, _ = _topology(ok, ok)
        topo.monitor.set_ready("prefill", True)
        topo.monitor.set_ready("decode", True)
        await topo.start()
        assert topo._tail_task is None
        assert topo.monitor._task is not None
        await topo.close()
        assert topo.monitor._task is None

        def bad(request):
            return httpx.Response(500)

        topo2, _ = _topology(bad, bad)
        topo2.monitor.set_ready("prefill", True)
        topo2.monitor.set_ready("decode", True)
        await topo2.monitor.check_once()
        await topo2.monitor.check_once()
        assert topo2.monitor.snapshot() == {"prefill": False, "decode": False}
        await topo2.close()

    asyncio.run(run())
