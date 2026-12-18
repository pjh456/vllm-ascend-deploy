"""gateway 纯函数模块的回归测试（不依赖 FastAPI/httpx）。

覆盖 SSE 块边界、usage 合并、输出捕获的计数/尾部偏移——这些都是压测里
最容易“静默错”的地方。
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

SHIM = Path(__file__).resolve().parents[1] / "shim"
if str(SHIM) not in sys.path:
    sys.path.insert(0, str(SHIM))

from gateway import sse  # noqa: E402
from gateway.capture import _capture_flags  # noqa: E402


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


def test_other_scripts_counts_characters():
    flags = _capture_flags("Привет мир", [])
    assert flags["other_scripts"]["cyrillic"] == 9


def test_repetition_scan_keeps_absolute_offsets():
    text = "x" * 10000 + "完整完整"
    flags = _capture_flags(text, [])
    assert flags["repetition_spans"]
    # 记录的 span 必须是全文绝对偏移（而不是尾部窗口内的相对偏移）。
    for start, end, chunk in flags["repetition_spans"]:
        assert text[start:end] == chunk
