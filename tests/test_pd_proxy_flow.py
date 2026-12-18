"""Gateway + topology 端到端回归测试（不启动真实 vLLM 后端）。

覆盖：
- PD 两跳：SSE 跨 chunk 拆分/recompute 续写/缓存 token 合并；
- single 一跳：请求不被改写、流式响应与 PD 走同一中继契约；
- 健康检查与透传路由决策。
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from starlette.requests import Request

SHIM = Path(__file__).resolve().parents[1] / "shim"
if str(SHIM) not in sys.path:
    sys.path.insert(0, str(SHIM))

from gateway import config  # noqa: E402
from gateway.app import Gateway  # noqa: E402
from gateway.topologies.pd import PDTopology  # noqa: E402
from gateway.topologies.single import SingleTopology  # noqa: E402


class _FakePrefillResponse:
    def __init__(self, data: dict) -> None:
        self._data = data

    def json(self) -> dict:
        return self._data

    @property
    def content(self) -> bytes:
        return json.dumps(self._data).encode("utf-8")


class _DummyClient:
    async def aclose(self) -> None:
        pass


def _cfg() -> config.GatewayConfig:
    return config.GatewayConfig(host="127.0.0.1", port=8080, max_retries=1, retry_delay=0.0)


def _make_request(payload: dict, path: str = "/v1/completions", headers: dict | None = None) -> Request:
    body = json.dumps(payload).encode("utf-8")
    sent = False
    raw_headers = [(b"content-type", b"application/json")]
    for k, v in (headers or {}).items():
        raw_headers.append((k.lower().encode(), v.encode()))

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        # 模拟“客户端一直在线”：不要返回 http.disconnect，否则会触发取消路径。
        await asyncio.Event().wait()

    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": raw_headers,
        "query_string": b"",
        "http_version": "1.1",
        "scheme": "http",
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 12345),
    }
    return Request(scope, receive)


async def _body_of(response) -> bytes:
    if hasattr(response, "body_iterator"):
        return b"".join([chunk async for chunk in response.body_iterator])
    return response.body


def _make_pd_gateway() -> tuple[Gateway, PDTopology]:
    topology = PDTopology(
        _cfg(),
        "127.0.0.1",
        1,
        "127.0.0.1",
        2,
        prefill_client=_DummyClient(),
        decode_client=_DummyClient(),
    )
    topology.monitor.set_ready("prefill", True)
    topology.monitor.set_ready("decode", True)
    return Gateway(topology, _cfg()), topology


def _make_single_gateway() -> tuple[Gateway, SingleTopology]:
    topology = SingleTopology(_cfg(), "127.0.0.1", 3, client=_DummyClient())
    topology.monitor.set_ready("single", True)
    return Gateway(topology, _cfg()), topology


def test_pd_recompute_handles_split_sse_and_clears_kv_params(monkeypatch):
    async def run():
        gateway, topology = _make_pd_gateway()
        prefill_calls: list[dict] = []
        decode_calls: list[dict] = []

        async def fake_prefill(api, req_data, request_id):
            prefill_calls.append(req_data.copy())
            if len(prefill_calls) == 1:
                return _FakePrefillResponse(
                    {"kv_transfer_params": {"remote_block_ids": [1]}, "usage": {}}
                )
            return _FakePrefillResponse({"usage": {}})

        async def fake_decode(api, req_data, request_id):
            decode_calls.append(req_data.copy())
            if len(decode_calls) == 1:
                # 故意把事件拆到三个 chunk，并让第一个事件含两个 token。
                yield b'data: {"choices":[{"delta":{"content":"he"}}]}\n\n'
                yield b'data: {"choices":[{"delta":{"content":"llo"},'
                yield b'"stop_reason":"recomputed"}]}\n\n'
            else:
                yield b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
                yield b"data: [DONE]\n\n"

        monkeypatch.setattr(topology, "send_prefill_request", fake_prefill)
        monkeypatch.setattr(topology, "stream_decode_response", fake_decode)

        response = await gateway.handle_generation(
            "/completions",
            _make_request({"prompt": "orig", "max_tokens": 16, "stream": True}),
        )
        body = await _body_of(response)

        assert response.status_code == 200
        assert b"world" in body
        assert len(prefill_calls) == 2
        # recompute 时把第一段输出拼回 prompt。
        assert prefill_calls[1]["prompt"] == "orighello"
        # 第二次 P 没返回 kv_transfer_params，不能沿用第一次的 block ids。
        assert "kv_transfer_params" not in decode_calls[1]
        assert gateway.active_requests == 0

    asyncio.run(run())


def test_pd_non_stream_buffers_and_merges_cached_tokens(monkeypatch):
    async def run():
        gateway, topology = _make_pd_gateway()

        async def fake_prefill(api, req_data, request_id):
            return _FakePrefillResponse(
                {
                    "usage": {
                        "prompt_tokens": 12,
                        "prompt_tokens_details": {"cached_tokens": 7},
                    },
                    "kv_transfer_params": {"remote_block_ids": [1]},
                }
            )

        async def fake_decode(api, req_data, request_id):
            # 非流式响应被拆成多个 chunk。
            yield b'{"choices":[{"message":{"content":"hi"},"stop_reason":null}],'
            yield (
                b'"usage":{"completion_tokens":1,"prompt_tokens":12,'
                b'"prompt_tokens_details":{"cached_tokens":2}}}'
            )

        monkeypatch.setattr(topology, "send_prefill_request", fake_prefill)
        monkeypatch.setattr(topology, "stream_decode_response", fake_decode)

        response = await gateway.handle_generation(
            "/completions",
            _make_request({"prompt": "p", "max_tokens": 8, "stream": False}),
        )
        body = await _body_of(response)
        obj = json.loads(body)

        assert response.status_code == 200
        assert obj["choices"][0]["message"]["content"] == "hi"
        # 取 P/D 两侧最大值。
        assert obj["usage"]["prompt_tokens_details"]["cached_tokens"] == 7
        record = gateway.registry.get(response.headers["x-request-id"])
        assert record["prompt_tokens"] == 12
        assert record["cached_tokens"] == 7
        assert record["completion_tokens"] == 1
        assert abs(record["cache_hit_ratio"] - 7 / 12) < 1e-6

    asyncio.run(run())


def test_single_forwards_once_without_pd_mutation_and_relays_stream(monkeypatch):
    async def run():
        gateway, topology = _make_single_gateway()
        calls: list[tuple[str, dict]] = []
        payload = {
            "model": "m",
            "prompt": "hello",
            "max_tokens": 17,
            "stream": True,
            "kv_transfer_params": {"client_marker": True},
        }

        async def fake_single(api, req_data, request_id):
            calls.append((api, dict(req_data)))
            yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            yield b'data: {"choices":[],"usage":{"completion_tokens":1}}\n\n'
            yield b"data: [DONE]\n\n"

        monkeypatch.setattr(topology, "stream_single_response", fake_single)

        response = await gateway.handle_generation(
            "/chat/completions", _make_request(payload, path="/v1/chat/completions")
        )
        body = await _body_of(response)

        assert response.status_code == 200
        assert len(calls) == 1
        assert calls[0][0] == "/chat/completions"
        # single 一跳：不注入 kv_transfer_params、不改 max_tokens/stream。
        assert calls[0][1]["max_tokens"] == 17
        assert calls[0][1]["stream"] is True
        assert calls[0][1]["kv_transfer_params"] == {"client_marker": True}
        first_payload = body.split(b"\n\n", 1)[0].removeprefix(b"data: ")
        assert json.loads(first_payload)["choices"][0]["delta"]["content"] == "hi"
        assert b"[DONE]" in body
        assert gateway.active_requests == 0

    asyncio.run(run())


def test_single_not_ready_returns_unified_503():
    async def run():
        topology = SingleTopology(_cfg(), "127.0.0.1", 3, client=_DummyClient())
        gateway = Gateway(topology, _cfg())
        response = await gateway.handle_generation(
            "/completions", _make_request({"prompt": "p", "max_tokens": 1})
        )
        obj = json.loads(response.body)
        assert response.status_code == 503
        assert obj["error"]["code"] == "backends_not_ready"

    asyncio.run(run())


def test_health_endpoint_schema_is_shared_across_topologies():
    gateway_pd, _ = _make_pd_gateway()
    gateway_single, _ = _make_single_gateway()
    for gateway, mode in ((gateway_pd, "pd"), (gateway_single, "single")):
        resp = gateway.build_health_response()
        obj = json.loads(resp.body)
        assert resp.status_code == 200
        assert obj["status"] == "ok"
        assert obj["mode"] == mode
        assert isinstance(obj["backends"], dict)
        assert "active_requests" in obj and "total_requests" in obj


def test_passthrough_routes_are_explicit_per_topology():
    _, pd_topo = _make_pd_gateway()
    _, single_topo = _make_single_gateway()

    assert single_topo.route_passthrough("POST", "/tokenize").backends == ("single",)
    assert single_topo.route_passthrough("POST", "/start_profile").backends == ("single",)
    assert pd_topo.route_passthrough("POST", "/tokenize").backends == ("decode", "prefill")
    assert pd_topo.route_passthrough("POST", "/start_profile").aggregate == "all"
    assert not single_topo.route_passthrough("GET", "/unknown").supported


def test_single_capture_injects_and_strips_token_id_fields(monkeypatch, tmp_path):
    async def run():
        monkeypatch.setattr(config, "CAPTURE_TOKEN_IDS", True)
        monkeypatch.setattr(config, "CAPTURE_DIR", str(tmp_path))
        monkeypatch.setattr(config, "REPETITION_WATCH", False)
        gateway, topology = _make_single_gateway()
        seen: list[dict] = []

        async def fake_single(api, req_data, request_id):
            seen.append(dict(req_data))
            yield (
                b'data: {"prompt_token_ids":[1,2],"choices":[{"token_ids":[3],'
                b'"delta":{"content":"hi"}}],"usage":{"completion_tokens":1}}\n\n'
            )
            yield b"data: [DONE]\n\n"

        monkeypatch.setattr(topology, "stream_single_response", fake_single)
        response = await gateway.handle_generation(
            "/completions",
            _make_request({"prompt": "p", "max_tokens": 4, "stream": True}),
        )
        body = await _body_of(response)

        assert response.status_code == 200
        assert seen[0]["return_token_ids"] is True
        assert b"prompt_token_ids" not in body
        assert b'"token_ids"' not in body
        assert (tmp_path / "requests.jsonl").exists()

    asyncio.run(run())


def test_single_reset_prefix_cache_hits_backend_once():
    async def run():
        calls: list[tuple[str, dict]] = []

        class _Resp:
            def raise_for_status(self):
                return None

        class _Client:
            async def post(self, path, params=None, timeout=None):
                calls.append((path, dict(params or {})))
                return _Resp()

            async def aclose(self):
                return None

        topology = SingleTopology(_cfg(), "127.0.0.1", 3, client=_Client())
        gateway = Gateway(topology, _cfg())
        request = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/reset_prefix_cache",
                "headers": [],
                "query_string": b"timeout=1",
                "http_version": "1.1",
                "scheme": "http",
                "server": ("testserver", 80),
                "client": ("127.0.0.1", 12345),
            },
            lambda: asyncio.sleep(0),
        )
        response = await gateway.handle_reset_prefix_cache(request)
        assert response.status_code == 200
        assert calls == [("/reset_prefix_cache", {"timeout": "1"})]

    asyncio.run(run())
