"""Gateway SSE/JSON 纯函数单元测试。"""
from __future__ import annotations

import asyncio

from gateway import sse


async def _fake_stream(chunks):
    for chunk in chunks:
        yield chunk


def _events(chunks, stream_flag=True):
    async def run():
        return [event async for event in sse.iter_stream_events(_fake_stream(chunks), stream_flag)]

    return asyncio.run(run())


def test_two_sse_events_in_one_chunk():
    chunks = [b'data: {"a":1}\n\ndata: {"b":2}\n\n']
    events = _events(chunks)
    assert len(events) == 2
    assert sse.event_payload(events[0][0], True) == b'{"a":1}'
    assert sse.event_payload(events[1][0], True) == b'{"b":2}'


def test_sse_event_split_across_chunks():
    chunks = [b'data: {"a":', b'1}\n\ndata: {"b":2}\n\n']
    events = _events(chunks)
    assert [sse.loads(sse.event_payload(e, True)) for e, _ in events] == [{"a": 1}, {"b": 2}]


def test_done_and_comment_are_forwarded_verbatim():
    events = _events([b"data: [DONE]\n\n: keepalive\n\n"])
    assert sse.event_payload(events[0][0], True) is None
    assert sse.event_payload(events[1][0], True) is None


def test_non_stream_fragments_are_reassembled():
    events = _events([b'{"usage":', b'{"completion_tokens":3}}'], stream_flag=False)
    assert len(events) == 1
    assert sse.loads(events[0][0])["usage"]["completion_tokens"] == 3


def test_strip_debug_fields_removes_choice_prompt_token_ids():
    obj = {
        "prompt_token_ids": [1],
        "choices": [{"token_ids": [2], "prompt_token_ids": [3], "text": "x"}],
    }
    sse.strip_debug_fields(obj)
    assert "prompt_token_ids" not in obj
    assert "token_ids" not in obj["choices"][0]
    assert "prompt_token_ids" not in obj["choices"][0]
    assert obj["choices"][0]["text"] == "x"


def test_merge_cached_tokens_keeps_max():
    obj = {"usage": {"prompt_tokens_details": {"cached_tokens": 5}}}
    assert sse.merge_cached_tokens_in_chunk(obj, 10) is True
    assert obj["usage"]["prompt_tokens_details"]["cached_tokens"] == 10

    obj = {"usage": {"prompt_tokens_details": {"cached_tokens": 20}}}
    assert sse.merge_cached_tokens_in_chunk(obj, 10) is True
    assert obj["usage"]["prompt_tokens_details"]["cached_tokens"] == 20

    assert sse.merge_cached_tokens_in_chunk({}, 10) is False
