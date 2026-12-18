"""scripts/kv_stress.py 纯函数/统计/解析单元测试。"""
from __future__ import annotations

import random
import time

import pytest

from scripts import kv_stress


def test_parse_id_text_and_fit_ids():
    assert kv_stress._parse_id_text("") == []
    assert kv_stress._parse_id_text("[1, 2, 3]") == [1, 2, 3]
    assert kv_stress._parse_id_text("1,2 #comment\n3 4") == [1, 2, 3, 4]
    assert kv_stress.fit_ids([1, 2, 3], 0) == [1, 2, 3]
    assert kv_stress.fit_ids([1, 2, 3], 2) == [1, 2]
    assert kv_stress.fit_ids([1, 2, 3], 5) == [1, 2, 3, 1, 2]
    assert kv_stress.fit_ids([], 5) == []


def test_choose_prompt_random_fixed_and_jitter():
    args = kv_stress.parse_args(
        [
            "--input-len",
            "10",
            "--shared-prefix-len",
            "4",
            "--random-len-jitter",
            "0.2",
            "--random-ratio",
            "0.5",
            "--fixed-prompt-ids",
            "7,8,9",
            "--max-model-len",
            "500",
        ]
    )
    rng = random.Random(1)
    prompt, strategy = kv_stress.choose_prompt(rng, args, [1, 2, 3, 4], [7, 8, 9], False)
    assert strategy in ("random", "fixed")
    assert len(prompt) <= 12
    # random_ratio=0 强制 fixed
    args2 = kv_stress.parse_args(
        ["--random-ratio", "0", "--fixed-prompt-ids", "7,8,9", "--input-len", "10", "--max-model-len", "500"]
    )
    prompt2, strategy2 = kv_stress.choose_prompt(rng, args2, [1, 2], [7, 8, 9], False)
    assert strategy2 == "fixed" and prompt2 == [7, 8, 9]
    # shared_prefix_len > input_len 时截断
    args3 = kv_stress.parse_args(["--input-len", "3", "--shared-prefix-len", "3", "--random-ratio", "1", "--max-model-len", "500"])
    prompt3, _ = kv_stress.choose_prompt(rng, args3, [1, 2, 3], None, False)
    assert prompt3 == [1, 2, 3]


def test_budget_rate_limiter_and_percentile():
    budget = kv_stress.Budget(2)
    assert budget.claim() is True and budget.claim() is True and budget.claim() is False
    assert budget.exhausted() is True and budget.inflight() == 2
    unlimited = kv_stress.Budget(0)
    assert unlimited.claim() is True and unlimited.exhausted() is False

    limiter = kv_stress.RateLimiter(0)
    stop = __import__("threading").Event()
    assert limiter.acquire(stop) is True
    limiter2 = kv_stress.RateLimiter(1000)
    assert limiter2.acquire(stop) is True
    stop.set()
    # 停止信号已置位，需要等待时直接返回 False
    limiter3 = kv_stress.RateLimiter(0.001)
    limiter3.acquire(stop)
    assert limiter3.acquire(stop) is False

    assert kv_stress.percentile([], 0.5) is None
    assert kv_stress.percentile([1.0, 2.0, 3.0], 0.5) == 2.0
    assert kv_stress.percentile([1.0, 2.0, 3.0], 0.99) == 2.0


def test_stats_record_report_summary(capsys):
    stats = kv_stress.Stats()
    stats.record(
        {
            "status": 200,
            "latency_s": 0.5,
            "ttft_s": 0.1,
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "strategy": "random",
        }
    )
    stats.record({"status": 502, "error": "HTTP 502: bad", "latency_s": 0.2, "strategy": "fixed"})
    stats.report(1.0, kv_stress.Budget(0))
    out = capsys.readouterr().out
    assert "total=2 ok=1 fail=1" in out
    assert "errors={'HTTP 502: bad': 1}" in out

    args = kv_stress.parse_args(["--input-len", "10", "--fixed-prompt-ids", "1", "--random-ratio", "0", "--max-model-len", "500"])
    summary = stats.summary(2.0, args)
    assert summary["type"] == "summary"
    assert summary["requests"] == {"ok": 1, "fail": 1, "total": 2}
    assert summary["strategies"] == {"random": 1, "fixed": 1}
    assert summary["prompt_tokens"] == 10
    assert summary["completion_tokens"] == 4
    assert summary["rps"] == 1.0
    assert summary["config"]["input_len"] == 10
    assert summary["latency_s"]["p50"] == 0.2


def test_parse_stream_and_run_one_with_fake_client():
    class _FakeResp:
        status = 200

        def __init__(self, chunks, ctype="text/event-stream"):
            self._chunks = list(chunks)
            self._ctype = ctype

        def getheader(self, name):
            return self._ctype if name == "Content-Type" else None

        def read(self, n=4096):
            if not self._chunks:
                return b""
            return self._chunks.pop(0)

    resp = _FakeResp(
        [
            b'data: {"choices":[{"text":"hi"}]}\n',
            b'data: {"choices":[{"text":"!","finish_reason":"stop"}]}\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n',
        ]
    )
    parsed = kv_stress._parse_stream(resp, time.perf_counter())
    assert parsed["status"] == 200
    assert parsed["ttft_s"] is not None
    assert parsed["prompt_tokens"] == 3
    assert parsed["completion_tokens"] == 2
    assert parsed["finish_reason"] == "stop"
    assert parsed["text_chars"] == 3

    class _Client:
        def __init__(self, response):
            self.response = response
            self.calls = []
            self.closed = False

        def post(self, payload):
            self.calls.append(payload)
            return self.response

        def close(self):
            self.closed = True

    args = kv_stress.parse_args(["--max-tokens", "3", "--max-model-len", "500", "--input-len", "10"])
    client = _Client(_FakeResp([b'{"choices":[{"text":"ok"}],"usage":{"completion_tokens":2}}'], ctype="application/json"))
    result = kv_stress.run_one(client, [1, 2], args)
    assert result["status"] == 200 and result["completion_tokens"] == 2
    assert result["finish_reason"] is None

    bad_client = _Client(_FakeResp([b"bad"], ctype="application/json"))
    bad = kv_stress.run_one(bad_client, [1], args)
    assert bad["status"] is None
    assert "error" in bad


def test_parse_args_validation_errors():
    with pytest.raises(SystemExit):
        kv_stress.parse_args(["--input-len", "0"])
    with pytest.raises(SystemExit):
        kv_stress.parse_args(["--input-len", "10", "--shared-prefix-len", "11"])
    with pytest.raises(SystemExit):
        kv_stress.parse_args(["--random-ratio", "0.5"])  # 缺少 fixed prompt
    with pytest.raises(SystemExit):
        kv_stress.parse_args(
            ["--input-len", "100", "--max-tokens", "10", "--max-model-len", "50"]
        )
    args = kv_stress.parse_args(["--fixed-prompt-ids", "1,2"])
    assert args.summary == "kv_stress.jsonl.summary.json"
