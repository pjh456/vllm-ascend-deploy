"""Token capture / repetition detection 纯逻辑单元测试。"""
from __future__ import annotations

from gateway.capture import _capture_flags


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


import asyncio
import json

from gateway.capture import (
    CaptureWriter,
    TokenCapture,
    _capture_flags,
    _repetitive_spans,
    _maybe_record_repetition,
)
from gateway.config import GatewayConfig


def test_capture_flags_detects_out_of_range_duplicate_and_replacement():
    flags = _capture_flags("a\ufffd\ufffd b b b", [1, 1, 1, -1, 999], vocab_size=100)
    assert flags["replacement_char"] == 2
    assert flags["out_of_range_ids"] == [-1, 999]
    assert flags["duplicate_runs"] == [[1, 3]]
    assert "完整完整" == "完整完整"
    assert _repetitive_spans("x" * 20 + "完整完整")
    assert _capture_flags("short", []) == {}


def test_capture_writer_writes_and_rotates(tmp_path):
    cfg = GatewayConfig(capture_dir=str(tmp_path), capture_max_bytes=5)
    writer = CaptureWriter(cfg)
    writer.write_capture({"a": 1})
    first = (tmp_path / "requests.jsonl").read_text(encoding="utf-8")
    assert json.loads(first.strip())["a"] == 1
    writer.write_capture({"a": 2})
    assert (tmp_path / "requests.jsonl.1").exists()
    hit_path = writer.write_capture({"hit": True}, hits=True)
    assert hit_path.endswith("hits.jsonl")
    rep_path = writer.write_repetition({"r": 1})
    assert rep_path.endswith("events.jsonl")


def test_token_capture_stream_and_nonstream_records(tmp_path):
    cfg = GatewayConfig(
        capture_dir=str(tmp_path),
        capture_max_text=5,
        capture_max_tokens=2,
        capture_store_prompt=True,
        repetition_watch=False,
    )
    stream = TokenCapture("r1", {"prompt": "hello", "temperature": 0.2}, True, cfg=cfg)
    stream.feed_obj(
        {
            "prompt_token_ids": [1, 2, 3],
            "choices": [{"token_ids": [4, 5, 6], "delta": {"content": "abcdef"}}],
        }
    )
    assert stream.prompt_ids == 3
    assert stream.token_ids == [4, 5]
    assert stream.text == "abcde"
    stream.finish("abcdef", 2, 1, 0, 0.5, True)
    records = [
        json.loads(line)
        for line in (tmp_path / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert records[-1]["request_id"] == "r1"
    assert records[-1]["text"] == "abcde"
    assert records[-1]["temperature"] == 0.2
    assert records[-1]["prompt"] == "hello"

    nonstream = TokenCapture("r2", {"prompt": "p"}, False, cfg=cfg)
    nonstream.feed(b'{"choices":[{"message":{"content":"ok"}}],"usage":{"completion_tokens":1}}')
    nonstream.finish("ok", 1, 0, 0, 0.1, False)
    last = json.loads(
        (tmp_path / "requests.jsonl").read_text(encoding="utf-8").splitlines()[-1]
    )
    assert last["request_id"] == "r2"
    assert last["parse_errors"] == 0


def test_token_capture_uses_injected_writer_and_records_hits():
    calls = []

    class _Writer:
        def write_capture(self, record, hits=False):
            calls.append(("capture", hits, record["request_id"]))
            return "x"

        def write_repetition(self, record):
            calls.append(("repetition", False, record["request_id"]))
            return "y"

    cfg = GatewayConfig(repetition_dir="/unused", capture_dir="/unused")
    cap = TokenCapture("rid", {"prompt": "p"}, True, cfg=cfg, writer=_Writer())
    cap.feed_obj(
        {"choices": [{"token_ids": [1, 1, 1], "delta": {"content": "Привет"}}]}
    )
    cap.finish("Привет", 1, 0, 0, 0.1, True)
    assert calls[0] == ("capture", False, "rid")
    assert calls[1] == ("capture", True, "rid")


def test_maybe_record_repetition_threshold_and_writer(tmp_path):
    cfg = GatewayConfig(repetition_dir=str(tmp_path), repetition_watch=True)
    calls = []

    class _Writer:
        def write_repetition(self, record):
            calls.append(record)
            return str(tmp_path / "events.jsonl")

    _maybe_record_repetition(
        "rid",
        {"prompt": "p", "model": "m"},
        "abcdefghijklmnopqrstuvwxyz0123456789!@#$%^&*()_+",
        10,
        0,
        0,
        cfg=cfg,
        writer=_Writer(),
    )
    assert calls == []
    _maybe_record_repetition(
        "rid",
        {"prompt": "p", "model": "m"},
        "x" * 50 + "完整完整完整完整完整完整",
        10,
        0,
        0,
        cfg=cfg,
        writer=_Writer(),
    )
    assert len(calls) == 1
    assert calls[0]["request_id"] == "rid"
    assert calls[0]["spans"]
