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
