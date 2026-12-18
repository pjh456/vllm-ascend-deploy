#!/usr/bin/env python3
"""Cold ultra-long-prefill TTFT harness (A/B harness for PD prefill config).

Why this exists: `scripts/bench.py` reuses ONE synthetic prompt for every
request in a run, so after the first request the router/P prefix cache serves
the rest and TTFT stops measuring prefill (STATE.md §5).  This harness sends N
*distinct* long prompts so every request pays full prefill, which is what an
A/B on `max_num_batched_tokens` (16384 vs 32768) needs.

How it talks to the stack (verified against scripts/bench.py + shim/*):
  * Same transport: OpenAI-compatible `POST {url}/v1/completions`, SSE stream,
    `stream_options.include_usage=true`, greedy (`temperature=0`,
    `ignore_eos=True`).  No API key is sent: bench.py sends none, and the
    proxies only add `Authorization` on the P/D hop using their own env var.
  * Same proxy bypass: a requests Session with `trust_env = False`, because the
    host shell exports http_proxy and `no_proxy` CIDR is not honoured for
    100.64.0.0/10 (bench.py:26-29).  We keep one Session per worker thread.
  * Same TTFT definition (bench.py:76-109): `perf_counter()` immediately
    before the POST, then the first SSE `data:` frame carrying a non-empty
    `choices[0].text`.  With speculative decoding that frame can hold several
    tokens, so this is "first visible token", not "first engine step".
  * Same percentile convention (bench.py:131-136): nearest-lower index
    `int(q * (n - 1))`, so numbers stay comparable with archived runs.

Known discrepancies / caveats vs bench.py:
  1. bench.py sizes prompts by calling `{url}/tokenize`; neither router proxy
     implements it, so it always falls back to 4 chars/token and overshoots
     (baseline: requested 1024 -> actual 1424 prompt tokens).  Here the
     requested `--input-len` is a *target* in text mode; the authoritative
     length reported is `usage.prompt_tokens` per request.  Use
     `--prompt-format token_ids` for exact lengths (see 2).
  2. `bench.py` computes `total_tokens_per_s` as
     `(output_tokens + prompt_tokens * requests) / wall` using the *max*
     prompt length; we sum each request's actual prompt tokens (and also
     report `prompt_tokens_per_s`, the prefill supply rate).
  3. Posthoc error policy differs: bench.py reports exceptions but never
     retries; we also never retry, but classify HTTP status (502 vs 503) so a
     PD hop failure is not conflated with "backends not ready".
  4. Request starts are staggered by a small random jitter by default (see
     --stagger-ms).  bench.py submits everything at once.

Prompt uniqueness: every request gets a fresh `random.Random(f"{seed}:{rep}:{i}")`
stream.  The prompt always begins with `n<64-bit nonce>`, so the *first* cache
block hash differs between requests; the body is an independent random word
stream, so a longer-prefix block match is also impossible.  With text mode the
tokenizer boundary may split the nonce, but the 16-token block still contains
16 random hex chars.  Token-id mode uses ids in [100, 100000) (below the
Qwen3 vocab, above special tokens), so uniqueness and length are exact by
construction.

Usage:
  scripts/bench_long.py --url http://100.69.1.8:8080 --model qwen4 \\
      --input-len 32768 --concurrency 8 --num-prompts 8 --reps 3 --json
  scripts/bench_long.py --input-len 98304 --concurrency 32 --dry-run
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
import threading
import time

try:
    import requests
except ImportError:  # pragma: no cover - deploy host has requests
    requests = None
_HTTP_ERRORS = (requests.HTTPError,) if requests is not None else ()

# A 256-word pool: high entropy over thousands of body tokens, still English so
# the tokenizer density is close to prose (~4 chars/token).
WORDS = """
kernel prefill decode tensor shard buffer stream layer token batch cache graph
matrix vector scalar block rank node cluster fabric socket bridge window offset
harbor meadow canyon tundra glacier lagoon ridge summit valley prairie orchard
lantern compass anchor beacon signal channel conduit pivot lever spindle gear
copper silver cobalt indigo violet amber crimson ivory onyx quartz slate basalt
falcon heron osprey ibis condor raven finch sparrow swallow kestrel plover crane
brisk quiet steady nimble rugged gentle vivid mellow candid lucid terse ample
gather measure verify mirror invert compose unfold refine prune anchor stitch
north south east west upper lower inner outer early late broad narrow dense
river delta ridge basin shelf slope crest trough plain marsh scrub heath moor
clock pulse frame phase cycle rhythm tempo cadence meter scale chord tone node
""".split()

_LOCAL = threading.local()


def session() -> "requests.Session":
    """One requests Session per worker thread; same env bypass as bench.py."""
    if requests is None:
        raise RuntimeError("requests is required to run bench_long")
    sess = getattr(_LOCAL, "sess", None)
    if sess is None:
        sess = requests.Session()
        sess.trust_env = False
        _LOCAL.sess = sess
    return sess


def make_text_prompt(rng: random.Random, target_tokens: int, chars_per_token: float) -> str:
    nonce = f"{rng.getrandbits(64):016x}"
    header = f"n{nonce} unique cold prefill request "
    target_chars = max(int(round(target_tokens * chars_per_token)), len(header) + 16)
    out = [header]
    size = len(header)
    while size < target_chars:
        word = WORDS[rng.randrange(len(WORDS))]
        out.append(word)
        size += len(word) + 1
    # A mid-word cut is fine: the server tokenizes the final string.
    return " ".join(out)[:target_chars]


def make_token_prompt(rng: random.Random, target_tokens: int) -> list[int]:
    """Exact length, unique by construction. Ids stay inside the Qwen3 vocab and
    above special-token ids; the proxy forwards list[int] prompts untouched."""
    return [rng.randrange(100, 100_000) for _ in range(max(target_tokens, 1))]


def one_request(
    base_url: str,
    model: str,
    prompt,
    output_len: int,
    timeout: float,
    stagger_s: float,
) -> dict:
    if stagger_s > 0:
        time.sleep(stagger_s)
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
    chunks = 0
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    status = 0
    try:
        with session().post(
            f"{base_url}/v1/completions", json=payload, stream=True, timeout=timeout
        ) as resp:
            status = resp.status_code
            resp.raise_for_status()
            for raw in resp.iter_lines():
                if not raw:
                    continue
                line = raw.decode("utf-8", "ignore")
                if not line.startswith("data:"):
                    continue
                body = line[len("data:") :].strip()
                if body == "[DONE]":
                    break
                chunk = json.loads(body)
                usage = chunk.get("usage") or {}
                if usage.get("prompt_tokens"):
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens"):
                    completion_tokens = int(usage["completion_tokens"])
                details = usage.get("prompt_tokens_details") or {}
                if details.get("cached_tokens"):
                    cached_tokens = int(details["cached_tokens"])
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                text = choices[0].get("text") or ""
                if not text:
                    continue
                if ttft is None:
                    ttft = time.perf_counter() - start
                chunks += 1
    except _HTTP_ERRORS as exc:
        return {
            "ok": False,
            "status": status,
            "error": f"HTTP {status}: {exc}",
            "elapsed_s": time.perf_counter() - start,
        }
    except Exception as exc:  # noqa: BLE001 - classify and keep the run going
        return {
            "ok": False,
            "status": status,
            "error": repr(exc),
            "elapsed_s": time.perf_counter() - start,
        }
    if ttft is None:
        return {
            "ok": False,
            "status": status,
            "error": "no tokens streamed",
            "elapsed_s": time.perf_counter() - start,
        }
    return {
        "ok": True,
        "status": status,
        "ttft_ms": ttft * 1e3,
        "prompt_tokens": prompt_tokens or (len(prompt) if isinstance(prompt, list) else 0),
        "output_tokens": completion_tokens or chunks,
        "chunks": chunks,
        "cached_prompt_tokens": cached_tokens,
        "elapsed_s": time.perf_counter() - start,
    }


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(int(q * (len(ordered) - 1)), len(ordered) - 1)]


def summarize(ok: list[dict], failed: list[dict], wall: float) -> dict:
    ttfts = [r["ttft_ms"] for r in ok]
    prompt_tokens = sum(r["prompt_tokens"] for r in ok)
    out_tokens = sum(r["output_tokens"] for r in ok)
    chunks = sum(r["chunks"] for r in ok)
    error_counts: dict[str, int] = {}
    for r in failed:
        key = str(r.get("status") or "transport")
        error_counts[key] = error_counts.get(key, 0) + 1
    return {
        "requests_ok": len(ok),
        "requests_failed": len(failed),
        "errors": [r["error"] for r in failed],
        "error_counts": error_counts,
        "wall_s": round(wall, 3),
        "ttft_ms_p50": round(pct(ttfts, 0.5), 2),
        "ttft_ms_p90": round(pct(ttfts, 0.9), 2),
        "ttft_ms_p99": round(pct(ttfts, 0.99), 2),
        "ttft_ms_max": round(max(ttfts), 2) if ttfts else float("nan"),
        "prompt_tokens_total": prompt_tokens,
        "prompt_tokens_actual_p50": int(pct([r["prompt_tokens"] for r in ok], 0.5)) if ok else None,
        "cached_prompt_tokens_total": sum(r["cached_prompt_tokens"] for r in ok),
        "output_tokens_total": out_tokens,
        "chunks_total": chunks,
        "chunks_per_request_p50": int(pct([r["chunks"] for r in ok], 0.5)) if ok else None,
        "tokens_per_chunk": round(out_tokens / chunks, 2) if chunks else None,
        "prompt_tokens_per_s": round(prompt_tokens / wall, 2) if wall > 0 else 0.0,
        "output_tokens_per_s": round(out_tokens / wall, 2) if wall > 0 else 0.0,
        "total_tokens_per_s": round((prompt_tokens + out_tokens) / wall, 2) if wall > 0 else 0.0,
    }


def run_rep(args, base_url: str, rep: int) -> tuple[dict, list[dict], list[dict], float]:
    rng = random.Random(f"{args.seed}:{rep}")
    prompts = []
    for idx in range(args.num_prompts):
        prng = random.Random(f"{args.seed}:{rep}:{idx}")
        if args.prompt_format == "token_ids":
            prompts.append(make_token_prompt(prng, args.input_len))
        else:
            prompts.append(make_text_prompt(prng, args.input_len, args.chars_per_token))
    # Scheduling jitter is independent of prompt content.
    offsets = [
        rng.uniform(0.0, args.stagger_ms / 1e3) if args.stagger_ms > 0 else 0.0
        for _ in range(args.num_prompts)
    ]
    ok: list[dict] = []
    failed: list[dict] = []
    wall = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(
                one_request,
                base_url,
                args.model,
                prompts[i],
                args.output_len,
                args.timeout,
                offsets[i],
            )
            for i in range(args.num_prompts)
        ]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            (ok if result["ok"] else failed).append(result)
    wall = time.perf_counter() - wall
    return summarize(ok, failed, wall), ok, failed, wall


def print_plan(args, base_url: str) -> None:
    per_rep_tokens = args.input_len * args.num_prompts
    all_tokens = per_rep_tokens * args.reps
    total_out = args.output_len * args.num_prompts * args.reps
    est_wall = all_tokens / args.ref_prefill_tok_s if args.ref_prefill_tok_s > 0 else float("nan")
    rng = random.Random(f"{args.seed}:0:0")
    if args.prompt_format == "token_ids":
        sample = f"<{args.input_len} random token ids in [100, 100000)>"
        disp = sample
    else:
        prompt = make_text_prompt(rng, args.input_len, args.chars_per_token)
        disp = prompt[:160].replace("\n", " ") + " ..."
    out = {
        "plan": True,
        "url": base_url,
        "model": args.model,
        "prompt_format": args.prompt_format,
        "input_len_requested": args.input_len,
        "chars_per_token": args.chars_per_token if args.prompt_format == "text" else None,
        "output_len": args.output_len,
        "concurrency": args.concurrency,
        "num_prompts": args.num_prompts,
        "reps": args.reps,
        "stagger_ms": args.stagger_ms,
        "requests_total": args.num_prompts * args.reps,
        "prompt_tokens_per_rep": per_rep_tokens,
        "prompt_tokens_total": all_tokens,
        "output_tokens_total": total_out,
        "est_wall_s_at_ref": round(est_wall, 2) if est_wall == est_wall else None,
        "ref_prefill_tok_s": args.ref_prefill_tok_s,
        "prompt_sample": disp,
    }
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return
    print(f"PLAN (no network)  url={base_url} model={args.model}")
    print(
        f"  {args.num_prompts} prompts x {args.reps} reps, concurrency={args.concurrency}, "
        f"input={args.input_len} tok ({args.prompt_format}), output={args.output_len} tok"
    )
    print(
        f"  stagger=uniform(0, {args.stagger_ms:g} ms) between submits; "
        f"prefix cache defeated by per-request 64-bit nonce"
    )
    print(
        f"  prompt tokens: {per_rep_tokens} per rep, {all_tokens} total "
        f"({total_out} output tokens total)"
    )
    if est_wall == est_wall:
        print(
            f"  est. wall >= {est_wall:.1f}s at {args.ref_prefill_tok_s:g} prefill tok/s "
            f"(STATE.md §3 wall; queueing only makes it longer)"
        )
    print(f"  sample prompt: {disp}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Cold long-prefill TTFT harness for the PD router.",
    )
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen4", help="served model name (hosts/*/.env COMMON_SERVED_NAME)")
    parser.add_argument("--input-len", type=int, default=8192, help="target prompt tokens (per request)")
    parser.add_argument("--output-len", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--num-prompts", type=int, default=8, help="distinct prompts per rep (p99 needs ~100+ samples)")
    parser.add_argument("--reps", type=int, default=1, help="repeat the whole measurement; each rep is cold")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=3600.0, help="per-read timeout, seconds")
    parser.add_argument(
        "--stagger-ms",
        type=float,
        default=100.0,
        help="max random submit delay (uniform 0..N ms); 0 disables. "
        "Defaults to 100ms: ~1/3 of the smallest TTFT here and <0.1%% of a 32k prefill, "
        "enough to decorrelate bursts without inflating wall time.",
    )
    parser.add_argument(
        "--prompt-format",
        choices=["text", "token_ids"],
        default="text",
        help="text: tokenizer-dependent length, exact length reported from usage; "
        "token_ids: exact --input-len, sent as list[int] (proxy forwards it; note the "
        "pd_proxy recompute path concatenates strings and would 500 on retry).",
    )
    parser.add_argument("--chars-per-token", type=float, default=4.0, help="text-mode length estimate")
    parser.add_argument("--ref-prefill-tok-s", type=float, default=14500.0, help="dry-run wall estimate only")
    parser.add_argument("--json", action="store_true", help="print JSON to stdout")
    parser.add_argument("--json-out", default="", help="also write the summary JSON here")
    parser.add_argument("--dry-run", action="store_true", help="print the request plan, no network calls")
    args = parser.parse_args()

    if args.concurrency < 1 or args.num_prompts < 1 or args.reps < 1 or args.input_len < 1:
        parser.error("concurrency, num-prompts, reps and input-len must be >= 1")
    base_url = args.url.rstrip("/")

    if args.dry_run:
        print_plan(args, base_url)
        return 0

    rep_summaries, all_ok, total_wall, all_failed = [], [], 0.0, []
    for rep in range(args.reps):
        summary, ok, failed, wall = run_rep(args, base_url, rep)
        rep_summaries.append({"rep": rep, **summary})
        all_ok.extend(ok)
        all_failed.extend(failed)
        total_wall += wall
        print(
            f"[bench_long] rep {rep + 1}/{args.reps} ok={summary['requests_ok']} "
            f"fail={summary['requests_failed']} wall={summary['wall_s']:.1f}s "
            f"ttft_p50={summary['ttft_ms_p50']:.0f}ms",
            file=sys.stderr,
        )

    pooled = summarize(all_ok, all_failed, total_wall)
    result = {
        "url": base_url,
        "model": args.model,
        "prompt_format": args.prompt_format,
        "input_len_requested": args.input_len,
        "output_len": args.output_len,
        "concurrency": args.concurrency,
        "num_prompts": args.num_prompts,
        "reps": args.reps,
        "stagger_ms": args.stagger_ms,
        "seed": args.seed,
        **pooled,
        "per_rep": rep_summaries,
    }

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"url={base_url} model={args.model} input={args.input_len} "
              f"({args.prompt_format}, actual p50={result['prompt_tokens_actual_p50']}) "
              f"output={args.output_len} conc={args.concurrency} "
              f"prompts={args.num_prompts} reps={args.reps}")
        print(f"wall={result['wall_s']:.1f}s ok={result['requests_ok']} "
              f"fail={result['requests_failed']} errors={result['error_counts'] or '{}'} "
              f"cached_prompt_tokens={result['cached_prompt_tokens_total']}")
        print(f"TTFT ms  p50={result['ttft_ms_p50']:.0f} p90={result['ttft_ms_p90']:.0f} "
              f"p99={result['ttft_ms_p99']:.0f} max={result['ttft_ms_max']:.0f}")
        print(f"prompt_tok/s={result['prompt_tokens_per_s']:.1f} "
              f"output_tok/s={result['output_tokens_per_s']:.1f} "
              f"total_tok/s={result['total_tokens_per_s']:.1f} "
              f"chunks/req p50={result['chunks_per_request_p50']} "
              f"tok/chunk={result['tokens_per_chunk']}")
        if args.reps > 1:
            for rep in rep_summaries:
                print(f"  rep{rep['rep']}: ttft_p50={rep['ttft_ms_p50']:.0f}ms "
                      f"p90={rep['ttft_ms_p90']:.0f}ms wall={rep['wall_s']:.1f}s "
                      f"fail={rep['requests_failed']}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
