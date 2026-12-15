"""handle_pd 的端到端（ASGI 层）回归测试：不启动真实 P/D。

覆盖：
- SSE 事件跨 chunk 拆分时 recompute 仍能被识别；
- recompute 后 prompt 拼接、KV 参数不沿用旧值；
- 非流式整包返回并合并 cached_tokens。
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

import pd_proxy  # noqa: E402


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


def _install_runtime() -> None:
    rt = pd_proxy.Runtime(
        prefiller=("127.0.0.1", 1),
        decoder=("127.0.0.1", 2),
        prefill_client=_DummyClient(),
        decode_client=_DummyClient(),
    )
    rt.ready_prefill = True
    rt.ready_decode = True
    pd_proxy._runtime = rt


def _make_request(payload: dict) -> Request:
    body = json.dumps(payload).encode("utf-8")
    sent = False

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
        "path": "/v1/completions",
        "headers": [(b"content-type", b"application/json")],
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


def test_recompute_handles_split_sse_and_clears_kv_params(monkeypatch):
    async def run():
        _install_runtime()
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

        monkeypatch.setattr(pd_proxy, "send_prefill_request", fake_prefill)
        monkeypatch.setattr(pd_proxy, "stream_decode_response", fake_decode)

        response = await pd_proxy.handle_pd(
            "/completions", _make_request({"prompt": "orig", "max_tokens": 16, "stream": True})
        )
        body = await _body_of(response)

        assert response.status_code == 200
        assert b"world" in body
        assert len(prefill_calls) == 2
        # recompute 时把第一段输出拼回 prompt。
        assert prefill_calls[1]["prompt"] == "orighello"
        # 第二次 P 没返回 kv_transfer_params，不能沿用第一次的 block ids。
        assert "kv_transfer_params" not in decode_calls[1]

    asyncio.run(run())


def test_non_stream_buffers_and_merges_cached_tokens(monkeypatch):
    async def run():
        _install_runtime()

        async def fake_prefill(api, req_data, request_id):
            return _FakePrefillResponse(
                {
                    "usage": {"prompt_tokens_details": {"cached_tokens": 7}},
                    "kv_transfer_params": {"remote_block_ids": [1]},
                }
            )

        async def fake_decode(api, req_data, request_id):
            # 非流式响应被拆成多个 chunk。
            yield b'{"choices":[{"message":{"content":"hi"},"stop_reason":null}],'
            yield b'"usage":{"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":2}}}'

        monkeypatch.setattr(pd_proxy, "send_prefill_request", fake_prefill)
        monkeypatch.setattr(pd_proxy, "stream_decode_response", fake_decode)

        response = await pd_proxy.handle_pd(
            "/completions", _make_request({"prompt": "p", "max_tokens": 8, "stream": False})
        )
        body = await _body_of(response)
        obj = json.loads(body)

        assert response.status_code == 200
        assert obj["choices"][0]["message"]["content"] == "hi"
        # 取 P/D 两侧最大值。
        assert obj["usage"]["prompt_tokens_details"]["cached_tokens"] == 7

    asyncio.run(run())
