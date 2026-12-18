"""scripts/bench_long.py 纯函数单元测试（无 requests/网络也适用）。"""
from __future__ import annotations

import json
import random
from types import SimpleNamespace

from scripts import bench_long


def test_prompt_generators_are_unique_and_sized():
    rng1 = random.Random("a")
    rng2 = random.Random("b")
    p1 = bench_long.make_text_prompt(rng1, 50, 4.0)
    p2 = bench_long.make_text_prompt(rng2, 50, 4.0)
    assert len(p1) >= 50 * 4
    assert p1 != p2 and p1.startswith("n")
    ids1 = bench_long.make_token_prompt(random.Random(1), 20)
    ids2 = bench_long.make_token_prompt(random.Random(1), 20)
    assert len(ids1) == 20 == len(ids2)
    assert ids1 == ids2
    assert len(bench_long.make_token_prompt(random.Random(1), 0)) == 1
    assert all(100 <= x < 100000 for x in ids1)


def test_pct_and_summarize():
    assert bench_long.pct([], 0.5) != bench_long.pct([], 0.5)
    assert bench_long.pct([1.0, 2.0, 3.0], 0.5) == 2.0
    ok = [
        {
            "ok": True,
            "status": 200,
            "ttft_ms": 100.0,
            "prompt_tokens": 1000,
            "output_tokens": 10,
            "chunks": 5,
            "cached_prompt_tokens": 2,
            "elapsed_s": 1.0,
        },
        {
            "ok": True,
            "status": 200,
            "ttft_ms": 200.0,
            "prompt_tokens": 500,
            "output_tokens": 5,
            "chunks": 5,
            "cached_prompt_tokens": 0,
            "elapsed_s": 1.0,
        },
    ]
    failed = [
        {"ok": False, "status": 502, "error": "HTTP 502: bad", "elapsed_s": 0.1},
        {"ok": False, "status": 0, "error": "boom", "elapsed_s": 0.1},
    ]
    summary = bench_long.summarize(ok, failed, 2.0)
    assert summary["requests_ok"] == 2
    assert summary["requests_failed"] == 2
    assert summary["error_counts"] == {"502": 1, "transport": 1}
    assert summary["prompt_tokens_total"] == 1500
    assert summary["output_tokens_total"] == 15
    assert summary["ttft_ms_p50"] == 100.0
    assert summary["ttft_ms_max"] == 200.0
    assert summary["prompt_tokens_per_s"] == 750.0
    assert summary["tokens_per_chunk"] == 1.5


def test_print_plan_json_and_text(capsys):
    args = SimpleNamespace(
        input_len=100,
        num_prompts=2,
        reps=2,
        output_len=10,
        ref_prefill_tok_s=100.0,
        seed=1,
        prompt_format="text",
        chars_per_token=4.0,
        model="m",
        concurrency=2,
        stagger_ms=0.0,
        json=True,
        token_min=100,
        token_max=100000,
        timeout=10,
        url="http://x",
    )
    bench_long.print_plan(args, "http://x")
    out = json.loads(capsys.readouterr().out)
    assert out["plan"] is True
    assert out["requests_total"] == 4
    assert out["prompt_tokens_total"] == 400
    assert out["prompt_sample"]

    args.json = False
    args.prompt_format = "token_ids"
    bench_long.print_plan(args, "http://x")
    text = capsys.readouterr().out
    assert "PLAN (no network)" in text and "random token ids" in text
