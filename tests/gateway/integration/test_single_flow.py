"""Gateway + SingleTopology 端到端回归测试（不启动真实 vLLM 后端）。"""
from __future__ import annotations

import asyncio
import json

from gateway import config
from tests.helpers.backends import RecordingPostClient
from tests.helpers.gateway import make_cfg, make_single_gateway
from tests.helpers.http import body_of, make_request


def test_single_forwards_once_without_pd_mutation_and_relays_stream(monkeypatch):
    async def run():
        gateway, topology = make_single_gateway()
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
            "/chat/completions", make_request(payload, path="/v1/chat/completions")
        )
        body = await body_of(response)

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
        from gateway.app import Gateway
        from gateway.topologies.single import SingleTopology
        from tests.helpers.backends import DummyClient

        cfg = make_cfg()
        topology = SingleTopology(cfg, "127.0.0.1", 3, client=DummyClient())
        gateway = Gateway(topology, cfg)
        response = await gateway.handle_generation(
            "/completions", make_request({"prompt": "p", "max_tokens": 1})
        )
        obj = json.loads(response.body)
        assert response.status_code == 503
        assert obj["error"]["code"] == "backends_not_ready"

    asyncio.run(run())


def test_single_capture_injects_and_strips_token_id_fields(monkeypatch, tmp_path):
    async def run():
        monkeypatch.setattr(config, "CAPTURE_TOKEN_IDS", True)
        monkeypatch.setattr(config, "CAPTURE_DIR", str(tmp_path))
        monkeypatch.setattr(config, "REPETITION_WATCH", False)
        gateway, topology = make_single_gateway()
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
            make_request({"prompt": "p", "max_tokens": 4, "stream": True}),
        )
        body = await body_of(response)

        assert response.status_code == 200
        assert seen[0]["return_token_ids"] is True
        assert b"prompt_token_ids" not in body
        assert b'"token_ids"' not in body
        assert (tmp_path / "requests.jsonl").exists()

    asyncio.run(run())


def test_single_reset_prefix_cache_hits_backend_once():
    async def run():
        from gateway.app import Gateway
        from gateway.topologies.single import SingleTopology

        client = RecordingPostClient()
        cfg = make_cfg()
        topology = SingleTopology(cfg, "127.0.0.1", 3, client=client)
        gateway = Gateway(topology, cfg)
        request = make_request(
            path="/reset_prefix_cache",
            method="POST",
            query_string=b"timeout=1",
            body_bytes=b"",
        )
        response = await gateway.handle_reset_prefix_cache(request)
        assert response.status_code == 200
        assert client.calls == [("/reset_prefix_cache", {"timeout": "1"})]

    asyncio.run(run())
