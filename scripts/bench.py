#!/usr/bin/env python3
"""A tiny streaming load generator for the deployed vLLM endpoint.

Reports the numbers that matter for decode speed: TTFT, TPOT/ITL and
throughput, so different stack configurations can be compared without
guessing.  Only needs `requests` (already present on the deploy host); it
does not import vLLM, so it runs on the host next to the container.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import random
import time

try:
    import requests
except ImportError:  # pragma: no cover - deploy host has requests
    requests = None

SAMPLE_TEXT = (
    "The quick brown fox jumps over the lazy dog while the deployment keeps "
    "streaming tokens at a steady rate. "
)

# 宿主机 shell 常带 http_proxy，而 no_proxy 的 CIDR（100.64.0.0/10）requests
# 不支持，会把本地端点也送进代理并拿到 503。被测端点一律直连。
SESSION = requests.Session() if requests is not None else None
if SESSION is not None:
    SESSION.trust_env = False
_COUNT_ERRORS = (
    ((requests.RequestException,) if requests is not None else ())
    + (ValueError, KeyError)
)


def build_prompt(
    base_url: str,
    model: str,
    target_tokens: int,
    timeout: float,
    tag: str = "",
    session=None,
) -> str:
    """Grow a synthetic prompt until the server tokenizer reports the target size."""
    text = f"{tag} {SAMPLE_TEXT}" if tag else SAMPLE_TEXT
    for _ in range(64):
        n = count_tokens(base_url, model, text, timeout, session=session)
        if n >= target_tokens:
            return fit_prompt(base_url, model, text, target_tokens, timeout, session=session)
        text = text + text
    return text


def fit_prompt(
    base_url: str,
    model: str,
    text: str,
    target_tokens: int,
    timeout: float,
    session=None,
) -> str:
    tokens = count_tokens(base_url, model, text, timeout, session=session)
    if tokens <= 0:
        return text
    chars_per_token = len(text) / tokens
    approx = int(target_tokens * chars_per_token)
    return text[: max(approx, 1)]


def count_tokens(
    base_url: str, model: str, text: str, timeout: float, session=None
) -> int:
    sess = session or SESSION
    try:
        resp = sess.post(
            f"{base_url}/tokenize", json={"model": model, "prompt": text}, timeout=timeout
        )
        resp.raise_for_status()
        return int(resp.json()["count"])
    except _COUNT_ERRORS:
        # Rough fallback: 4 characters per token.
        return max(len(text) // 4, 1)


def one_request(
    base_url: str,
    model: str,
    prompt: str,
    output_len: int,
    timeout: float,
    session=None,
) -> dict:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": output_len,
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    ttft = None
    stamps: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    sess = session or SESSION
    with sess.post(
        f"{base_url}/v1/completions", json=payload, stream=True, timeout=timeout
    ) as resp:
        resp.raise_for_status()
        for raw in resp.iter_lines():
            if not raw:
                continue
            line = raw.decode("utf-8", "ignore")
            if not line.startswith("data: "):
                continue
            body = line[len("data: ") :]
            if body.strip() == "[DONE]":
                break
            chunk = json.loads(body)
            usage = chunk.get("usage") or {}
            if usage.get("prompt_tokens"):
                prompt_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens"):
                completion_tokens = int(usage["completion_tokens"])
            choices = chunk.get("choices") or []
            if not choices:
                continue
            text = choices[0].get("text") or ""
            if not text:
                continue
            now = time.perf_counter()
            if ttft is None:
                ttft = now - start
            stamps.append(now)
    end = time.perf_counter()
    if ttft is None:
        raise RuntimeError("no tokens streamed")
    # A streamed chunk may carry several tokens (speculative decoding ships the
    # whole accepted run at once), so chunk count is NOT the token count: trust
    # the server's usage, and only fall back to chunks when it is missing.
    output_tokens = completion_tokens or len(stamps)
    itls = [b - a for a, b in itertools.pairwise(stamps)]
    decode_s = (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0
    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "chunks": len(stamps),
        "ttft_ms": ttft * 1e3,
        "tpot_ms": (decode_s * 1e3 / (output_tokens - 1)) if output_tokens > 1 else float("nan"),
        "step_ms": (decode_s * 1e3 / max(len(itls), 1)) if itls else float("nan"),
        "itls_ms": [x * 1e3 for x in itls],
        "elapsed_s": end - start,
    }


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(int(q * (len(ordered) - 1)), len(ordered) - 1)
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--input-len", type=int, default=1024)
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--prompt-tag",
        default="",
        help="prefix the synthetic prompt with this text, so a warmup run does not "
        "prime the prefix cache that the measured run would otherwise hit",
    )
    parser.add_argument("--json-out", default="")
    parser.add_argument(
        "--summary-line",
        action="store_true",
        help="print one human-readable line instead of JSON (handy for warmup)",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    base_url = args.url.rstrip("/")
    prompt = build_prompt(base_url, args.model, args.input_len, args.timeout, args.prompt_tag)

    results, errors = [], []
    wall = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(
                one_request, base_url, args.model, prompt, args.output_len, args.timeout
            )
            for _ in range(args.num_prompts)
        ]
        for future in concurrent.futures.as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:  # noqa: BLE001 - report and keep the rest
                errors.append(repr(exc))
    wall = time.perf_counter() - wall

    if not results:
        print(json.dumps({"errors": errors}, indent=2))
        return 1

    ttfts = [r["ttft_ms"] for r in results]
    tpots = [r["tpot_ms"] for r in results if r["tpot_ms"] == r["tpot_ms"]]
    itls = [x for r in results for x in r["itls_ms"]]
    out_tokens = sum(r["output_tokens"] for r in results)
    chunks = sum(r["chunks"] for r in results)
    prompt_tokens = max(r["prompt_tokens"] for r in results)
    summary = {
        "requests": len(results),
        "errors": errors,
        "concurrency": args.concurrency,
        "prompt_tokens": prompt_tokens,
        "output_tokens_per_request": args.output_len,
        "wall_s": round(wall, 3),
        "output_tokens_per_s": round(out_tokens / wall, 2),
        "total_tokens_per_s": round((out_tokens + prompt_tokens * len(results)) / wall, 2),
        "ttft_ms_p50": round(pct(ttfts, 0.5), 2),
        "ttft_ms_p90": round(pct(ttfts, 0.9), 2),
        "tpot_ms_p50": round(pct(tpots, 0.5), 2),
        "tpot_ms_p90": round(pct(tpots, 0.9), 2),
        "decode_tokens_per_s_per_seq": (
            round(1e3 / pct(tpots, 0.5), 2)
            if tpots and pct(tpots, 0.5) > 0
            else None
        ),
        # Speculative decoding ships a whole accepted run per step, so one SSE
        # chunk is one engine step, not one token.
        "chunk_ms_p50": round(pct(itls, 0.5), 2),
        "tokens_per_chunk": round(out_tokens / chunks, 2) if chunks else None,
    }
    if args.summary_line:
        print(
            f"input={summary['prompt_tokens']} ttft={summary['ttft_ms_p50']:.0f}ms "
            f"tpot={summary['tpot_ms_p50']:.1f}ms "
            f"chunk={summary['chunk_ms_p50']:.1f}ms "
            f"tok/s={summary['decode_tokens_per_s_per_seq']}"
        )
    else:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
