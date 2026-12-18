"""Gateway + PDTopology 端到端回归测试（不启动真实 vLLM 后端）。"""
from __future__ import annotations

import asyncio
import json

from tests.helpers.backends import FakePrefillResponse
from tests.helpers.gateway import make_pd_gateway
from tests.helpers.http import body_of, make_request


def test_pd_recompute_handles_split_sse_and_clears_kv_params(monkeypatch):
    async def run():
        gateway, topology = make_pd_gateway()
        prefill_calls: list[dict] = []
        decode_calls: list[dict] = []

        async def fake_prefill(api, req_data, request_id):
            prefill_calls.append(req_data.copy())
            if len(prefill_calls) == 1:
                return FakePrefillResponse(
                    {"kv_transfer_params": {"remote_block_ids": [1]}, "usage": {}}
                )
            return FakePrefillResponse({"usage": {}})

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
            make_request({"prompt": "orig", "max_tokens": 16, "stream": True}),
        )
        body = await body_of(response)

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
        gateway, topology = make_pd_gateway()

        async def fake_prefill(api, req_data, request_id):
            return FakePrefillResponse(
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
            make_request({"prompt": "p", "max_tokens": 8, "stream": False}),
        )
        body = await body_of(response)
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


def test_health_endpoint_schema_is_shared_across_topologies():
    from tests.helpers.gateway import make_single_gateway

    gateway_pd, _ = make_pd_gateway()
    gateway_single, _ = make_single_gateway()
    for gateway, mode in ((gateway_pd, "pd"), (gateway_single, "single")):
        resp = gateway.build_health_response()
        obj = json.loads(resp.body)
        assert resp.status_code == 200
        assert obj["status"] == "ok"
        assert obj["mode"] == mode
        assert isinstance(obj["backends"], dict)
        assert "active_requests" in obj and "total_requests" in obj
