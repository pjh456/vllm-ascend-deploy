"""Gateway 生成请求纯逻辑单元测试。"""
from __future__ import annotations

import asyncio
import json

from gateway.contracts import RequestContext
from gateway.request import (
    error_payload,
    is_hidden_usage_chunk,
    observe_chunk,
    prepare_forward_payload,
    relay_events,
    rid_headers,
    sse_event_bytes,
)
from gateway.sse import OutputEvent


def _ctx(**overrides):
    values = dict(
        request_id="r1",
        api="/completions",
        stream=True,
        started_at=1.0,
        client_ip="127.0.0.1",
        request_bytes=1,
        original_payload={},
    )
    values.update(overrides)
    return RequestContext(**values)


def test_error_payload_rid_headers_and_sse_event_bytes():
    assert error_payload("m", "t", "c") == {"error": {"message": "m", "type": "t", "code": "c"}}
    assert rid_headers("abc") == {"X-Request-Id": "abc"}
    raw = sse_event_bytes({"seq": 3, "event": "request.completed", "x": "中"})
    assert raw.startswith(b"id: 3\nevent: request.completed\ndata: ")
    assert raw.endswith(b"\n\n")
    assert json.loads(raw.split(b"data: ", 1)[1].strip()) == {
        "seq": 3,
        "event": "request.completed",
        "x": "中",
    }


def test_prepare_forward_payload_usage_injection():
    ctx = _ctx(stream=True)
    data = prepare_forward_payload({"prompt": "p", "stream": True}, True, ctx)
    assert data["stream_options"] == {"include_usage": True}
    assert ctx.injected_usage is True
    assert ctx.client_requested_usage is False

    ctx2 = _ctx(stream=True)
    data2 = prepare_forward_payload(
        {
            "prompt": "p",
            "stream": True,
            "stream_options": {"include_usage": True, "x": 1},
        },
        True,
        ctx2,
    )
    assert data2["stream_options"] == {"include_usage": True, "x": 1}
    assert ctx2.injected_usage is False
    assert ctx2.client_requested_usage is True

    ctx3 = _ctx(stream=False)
    payload = {"prompt": "p", "stream_options": {"include_usage": True}}
    data3 = prepare_forward_payload(payload, False, ctx3)
    assert data3 == payload and data3 is not payload
    assert ctx3.injected_usage is False


def test_hidden_usage_chunk_detection():
    ctx = _ctx(stream=True, injected_usage=True, client_requested_usage=False)
    assert is_hidden_usage_chunk(ctx, {"choices": [], "usage": {}}) is True
    assert is_hidden_usage_chunk(ctx, {"choices": [{}], "usage": {}}) is False
    assert is_hidden_usage_chunk(ctx, {"choices": [], "usage": None}) is False
    ctx.injected_usage = False
    assert is_hidden_usage_chunk(ctx, {"choices": [], "usage": {}}) is False
    ctx2 = _ctx(stream=True, injected_usage=True, client_requested_usage=True)
    assert is_hidden_usage_chunk(ctx2, {"choices": [], "usage": {}}) is False


def test_observe_chunk_content_reasoning_tools_usage_and_cached():
    ctx = _ctx()
    observe_chunk(
        ctx,
        {
            "choices": [
                {
                    "delta": {
                        "content": "hi",
                        "reasoning": "think",
                        "tool_calls": [{"id": "1"}],
                    }
                }
            ]
        },
    )
    assert ctx.chunks == 1
    assert ctx.generated_text == "hi"
    assert ctx.output_chars == 2 + 5 + len(json.dumps([{"id": "1"}]))
    assert ctx.completion_tokens == 1
    assert ctx.first_content_at is not None

    ctx2 = _ctx(stream=False)
    observe_chunk(
        ctx2,
        {
            "choices": [{"text": "abc"}],
            "usage": {
                "prompt_tokens": 9,
                "completion_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": 3},
            },
        },
    )
    assert ctx2.generated_text == "abc"
    assert ctx2.completion_tokens == 4
    assert ctx2.prompt_tokens == 9
    assert ctx2.cached_tokens_reported is True
    assert ctx2.reported_cached_tokens == 3
    # 较小的 cached 值不覆盖已有最大值
    observe_chunk(
        ctx2,
        {"choices": [], "usage": {"prompt_tokens_details": {"cached_tokens": 1}}},
    )
    assert ctx2.reported_cached_tokens == 3


def test_observe_chunk_message_and_reasoning_content():
    ctx = _ctx(stream=False)
    observe_chunk(
        ctx,
        {"choices": [{"message": {"content": "x", "reasoning_content": "rr"}}]},
    )
    assert ctx.generated_text == "x"
    assert ctx.output_chars == 3


def test_relay_events_streams_raw_and_strips_debug_with_capture():
    async def run():
        class _Capture:
            def __init__(self):
                self.objects = []

            def feed_obj(self, obj):
                self.objects.append(dict(obj))

        capture = _Capture()
        ctx = _ctx(stream=True, capture=capture)
        closed = {"called": False}

        async def events():
            from gateway.contracts import RequestContext  # noqa: F401

            try:
                yield OutputEvent(raw=b"data: [DONE]")
                yield OutputEvent(
                    obj={
                        "prompt_token_ids": [1],
                        "choices": [{"token_ids": [2], "delta": {"content": "a"}}],
                    }
                )
            finally:
                closed["called"] = True

        chunks = [c async for c in relay_events(events(), ctx)]
        assert ctx.first_chunk_at is not None
        assert ctx.phase == "streaming"
        assert ctx.generated_text == "a"
        assert chunks[0] == b"data: [DONE]\n\n"
        assert b"token_ids" not in chunks[1]
        assert capture.objects and "prompt_token_ids" in capture.objects[0]
        assert closed["called"] is True

        ctx2 = _ctx(stream=False)
        chunks2 = [
            c
            async for c in relay_events(
                _agen([OutputEvent(obj={"choices": [{"text": "x"}]})]), ctx2
            )
        ]
        assert chunks2 == [b'{"choices": [{"text": "x"}]}']

    asyncio.run(run())


async def _agen(items):
    for item in items:
        yield item


def test_relay_events_drops_hidden_usage_chunk():
    async def run():
        ctx = _ctx(stream=True)
        ctx.injected_usage = True
        ctx.client_requested_usage = False
        events = [
            OutputEvent(obj={"choices": [{"delta": {"content": "a"}}]}),
            OutputEvent(
                obj={
                    "choices": [],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                }
            ),
        ]
        chunks = [c async for c in relay_events(_agen(events), ctx)]
        assert len(chunks) == 1
        assert b"prompt_tokens" not in chunks[0]
        assert ctx.completion_tokens == 1

    asyncio.run(run())
