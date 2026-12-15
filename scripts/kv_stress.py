#!/usr/bin/env python3
"""Continuous KV-cache / offload stress generator for vLLM-Ascend PD.

Designed for the 1.2-style deployment:
  router :8080 -> prefill :8100 + decode :8200
  AscendStore (memcache host_shm) + PreemptOffloadConnector

Prompt strategies
-----------------
Each request randomly picks one of two strategies:

  * random : prompt token ids generated from --token-min/--token-max.
             The first --shared-prefix-len ids are identical across requests;
             the rest are unique.  Length is --input-len, optionally varied by
             --random-len-jitter (e.g. 0.2 = +/-20%).
  * fixed  : a fixed prompt supplied by --fixed-prompt-text / --fixed-prompt-file
             (text, tokenized once by the server via /v1/completions) or
             --fixed-prompt-ids / --fixed-prompt-ids-file (token ids, no probe).
             --fixed-prompt-len truncates/repeats it to an exact length.

--random-ratio P selects the random strategy with probability P and the fixed
strategy with probability 1-P.  Default 1.0 (all random); set e.g. 0.7 for a
30% fixed-prompt mix.  The fixed prompt is useful to exercise AscendStore
prefix hits / load, while random prompts keep putting new KV and drive
preemption/offload.

Examples
--------
# All random: 8k input (4k shared + 4k unique), 128 concurrent, 128 output
python3 scripts/kv_stress.py \
  --url http://100.69.1.2:8080 --model qwen4 \
  --input-len 8192 --shared-prefix-len 4096 \
  --max-tokens 128 --concurrency 128 --duration 0 \
  --output /tmp/kv_stress_8k_c128.jsonl

# 70% random 8k +/-20% + 30% fixed 8k prompt from a real text file
python3 scripts/kv_stress.py \
  --url http://100.69.1.2:8080 --model qwen4 \
  --input-len 8192 --random-len-jitter 0.2 --random-ratio 0.7 \
  --fixed-prompt-file /tmp/real_prompt.txt --fixed-prompt-len 8192 \
  --tokenize-url http://100.69.1.2:8100 \
  --max-tokens 128 --concurrency 128 --duration 0 \
  --output /tmp/kv_stress_mix.jsonl

# Background
nohup python3 scripts/kv_stress.py ... > /tmp/kv_stress.log 2>&1 &
touch /tmp/kv_stress.stop            # graceful stop

# Server-side watcher
ssh ubuntu@100.69.1.2 \
  'bash /home/ubuntu/vllm-ascend-deploy/scripts/kv_watch.sh vllm-1-2 5m' \
  | tee /tmp/kv_watch.log

Notes
-----
* Random prompt content is meaningless on purpose; the tokenizer is never used.
* A fixed text prompt is tokenized once at startup by sending a 1-token
  /v1/completions probe and reading prompt_token_ids from the response.
  If the server does not return prompt_token_ids, it falls back to sending the
  text per request (exact --fixed-prompt-len cannot be enforced in that mode).
* --max-tokens with --ignore-eos makes the model generate exactly that many
  tokens, which drives decode-side KV growth / preemption.
* Run it on 1.2 (or anywhere that can reach the router). Only the Python
  standard library is required.
"""

from __future__ import annotations

import argparse
import collections
import http.client
import json
import os
import random
import signal
import socket
import sys
import threading
import time
from urllib.parse import urlparse


# --------------------------------------------------------------------------- #
# HTTP client
# --------------------------------------------------------------------------- #


class Client:
    """One persistent HTTP connection per worker, reconnected on errors."""

    def __init__(self, host: str, port: int, path: str, timeout: float, headers: dict[str, str]):
        self.host = host
        self.port = port
        self.path = path
        self.timeout = timeout
        self.headers = headers
        self.conn: http.client.HTTPConnection | None = None

    def _ensure(self) -> http.client.HTTPConnection:
        if self.conn is None:
            self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        return self.conn

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None

    def post(self, payload: dict) -> http.client.HTTPResponse:
        conn = self._ensure()
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        conn.request("POST", self.path, body=body, headers=self.headers)
        return conn.getresponse()


# --------------------------------------------------------------------------- #
# Request execution
# --------------------------------------------------------------------------- #


def _usage_int(usage: dict | None, key: str) -> int | None:
    if not isinstance(usage, dict):
        return None
    value = usage.get(key)
    return int(value) if isinstance(value, (int, float)) else None


def _parse_stream(resp: http.client.HTTPResponse, t0: float) -> dict:
    """Parse vLLM SSE chunks. Returns a result dict."""
    ttft = None
    usage = None
    finish_reason = None
    text_chars = 0
    buf = b""
    while True:
        chunk = resp.read(4096)
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if not line or not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                continue
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            for choice in obj.get("choices") or []:
                text = choice.get("text")
                if text:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    text_chars += len(text)
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
    latency = time.perf_counter() - t0
    return {
        "status": 200,
        "latency_s": latency,
        "ttft_s": ttft,
        "prompt_tokens": _usage_int(usage, "prompt_tokens"),
        "completion_tokens": _usage_int(usage, "completion_tokens"),
        "finish_reason": finish_reason,
        "text_chars": text_chars,
    }


def run_one(client: Client, prompt: list[int] | str, args: argparse.Namespace) -> dict:
    payload: dict = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "ignore_eos": args.ignore_eos,
        "stream": args.stream,
    }
    if args.stream:
        payload["stream_options"] = {"include_usage": True}

    t0 = time.perf_counter()
    try:
        resp = client.post(payload)
        status = resp.status
        ctype = (resp.getheader("Content-Type") or "").lower()
        if status != 200:
            body = resp.read(4096).decode("utf-8", "replace")
            return {
                "status": status,
                "latency_s": time.perf_counter() - t0,
                "error": f"HTTP {status}: {body[:300]}",
            }
        if args.stream and "text/event-stream" in ctype:
            return _parse_stream(resp, t0)
        raw = resp.read()
        obj = json.loads(raw)
        choice = (obj.get("choices") or [{}])[0]
        usage = obj.get("usage") or {}
        return {
            "status": 200,
            "latency_s": time.perf_counter() - t0,
            "ttft_s": None,
            "prompt_tokens": _usage_int(usage, "prompt_tokens"),
            "completion_tokens": _usage_int(usage, "completion_tokens"),
            "finish_reason": choice.get("finish_reason"),
            "text_chars": len(choice.get("text") or ""),
        }
    except (socket.timeout, TimeoutError) as exc:
        client.close()
        return {
            "status": None,
            "latency_s": time.perf_counter() - t0,
            "error": f"timeout: {exc}",
        }
    except Exception as exc:  # noqa: BLE001 - stress runner must not die
        client.close()
        return {
            "status": None,
            "latency_s": time.perf_counter() - t0,
            "error": f"{type(exc).__name__}: {exc}",
        }


# --------------------------------------------------------------------------- #
# Fixed prompt loading / strategy selection
# --------------------------------------------------------------------------- #


def _parse_id_text(raw: str) -> list[int]:
    raw = raw.strip()
    if not raw:
        return []
    if raw.startswith("["):
        data = json.loads(raw)
        return [int(x) for x in data]
    tokens = [tok for tok in raw.replace(",", " ").split() if tok and not tok.startswith("#")]
    return [int(tok) for tok in tokens]


def fit_ids(ids: list[int], length: int) -> list[int]:
    """Truncate or repeat `ids` to exactly `length` tokens (length <= 0: as-is)."""
    if not ids:
        return ids
    if length <= 0 or length == len(ids):
        return list(ids)
    if length < len(ids):
        return list(ids[:length])
    reps, rem = divmod(length, len(ids))
    return list(ids) * reps + list(ids[:rem])


def _tokenize_via_endpoint(args: argparse.Namespace, text: str) -> list[int] | None:
    """Use the vLLM /tokenize endpoint (e.g. prefill :8100) for exact ids."""
    parsed = urlparse(args.tokenize_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Connection": "close",
    }
    client = Client(host, port, "/tokenize", args.timeout, headers)
    try:
        resp = client.post({"model": args.model, "prompt": text})
        if resp.status != 200:
            body = resp.read(4096).decode("utf-8", "replace")
            print(f"[fixed] /tokenize HTTP {resp.status}: {body[:200]}", flush=True)
            return None
        obj = json.loads(resp.read())
        tokens = obj.get("tokens")
        if not isinstance(tokens, list) or not tokens:
            print("[fixed] /tokenize returned no tokens", flush=True)
            return None
        print(f"[fixed] /tokenize -> {len(tokens)} tokens", flush=True)
        return [int(x) for x in tokens]
    except Exception as exc:  # noqa: BLE001
        print(f"[fixed] /tokenize failed: {type(exc).__name__}: {exc}", flush=True)
        return None
    finally:
        client.close()


def probe_tokenize(args: argparse.Namespace, text: str) -> list[int] | None:
    """Tokenize a fixed text prompt once by asking the server for token ids."""
    if args.tokenize_url:
        return _tokenize_via_endpoint(args, text)
    client = client_for(args)
    # The probe is a non-stream JSON request regardless of --stream; some
    # routers omit prompt_token_ids when Accept: text/event-stream is set.
    client.headers = dict(client.headers)
    client.headers["Accept"] = "application/json"
    payload = {
        "model": args.model,
        "prompt": text,
        "max_tokens": 1,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": False,
    }
    try:
        resp = client.post(payload)
        if resp.status != 200:
            body = resp.read(4096).decode("utf-8", "replace")
            print(f"[fixed] tokenize probe HTTP {resp.status}: {body[:200]}", flush=True)
            return None
        obj = json.loads(resp.read())
        ids = obj.get("prompt_token_ids")
        if not isinstance(ids, list) or not ids:
            print("[fixed] tokenize probe returned no prompt_token_ids; using text mode", flush=True)
            return None
        print(f"[fixed] tokenized fixed prompt -> {len(ids)} tokens", flush=True)
        return [int(x) for x in ids]
    except Exception as exc:  # noqa: BLE001
        print(f"[fixed] tokenize probe failed: {type(exc).__name__}: {exc}", flush=True)
        return None
    finally:
        client.close()


def load_fixed_prompt(args: argparse.Namespace) -> tuple[list[int] | str | None, bool]:
    """Return (fixed_prompt, is_text). is_text means the server tokenizes it."""
    sources = [
        args.fixed_prompt_text is not None,
        args.fixed_prompt_ids is not None,
        bool(args.fixed_prompt_file),
        bool(args.fixed_prompt_ids_file),
    ]
    if sum(sources) == 0:
        return None, False
    if sum(sources) > 1:
        raise SystemExit("use only one of --fixed-prompt-text/--fixed-prompt-ids/--fixed-prompt-file/--fixed-prompt-ids-file")

    if args.fixed_prompt_ids_file:
        with open(args.fixed_prompt_ids_file, encoding="utf-8") as fh:
            ids = _parse_id_text(fh.read())
    elif args.fixed_prompt_ids is not None:
        ids = _parse_id_text(args.fixed_prompt_ids)
    else:
        text = args.fixed_prompt_text
        if text is None:
            with open(args.fixed_prompt_file, encoding="utf-8") as fh:
                text = fh.read()
        if not text or not text.strip():
            raise SystemExit("fixed prompt text is empty")
        ids = probe_tokenize(args, text)
        if ids is None:
            if args.fixed_prompt_len > 0:
                print(
                    "[fixed] WARN: tokenization probe failed; text mode cannot enforce "
                    "--fixed-prompt-len exactly",
                    flush=True,
                )
            return text, True

    if not ids:
        raise SystemExit("fixed prompt token id list is empty")
    if len(ids) + args.max_tokens > args.max_model_len:
        raise SystemExit(
            f"fixed prompt has {len(ids)} tokens; + max_tokens exceeds --max-model-len {args.max_model_len}"
        )
    fitted = fit_ids(ids, args.fixed_prompt_len)
    if fitted and len(fitted) + args.max_tokens > args.max_model_len:
        raise SystemExit(
            f"--fixed-prompt-len {len(fitted)} + max_tokens exceeds --max-model-len {args.max_model_len}"
        )
    print(
        f"[fixed] loaded {len(ids)} token ids; using {len(fitted)} per fixed request",
        flush=True,
    )
    return fitted, False


def choose_prompt(
    rng: random.Random,
    args: argparse.Namespace,
    shared: list[int],
    fixed: list[int] | str | None,
    fixed_is_text: bool,
) -> tuple[list[int] | str, str]:
    """Pick random or fixed per request. Returns (prompt, strategy_label)."""
    use_fixed = fixed is not None and rng.random() >= args.random_ratio
    if use_fixed:
        return fixed, "fixed"

    length = args.input_len
    if args.random_len_jitter > 0:
        scale = 1.0 + rng.uniform(-args.random_len_jitter, args.random_len_jitter)
        length = int(round(length * scale))
        length = max(1, min(length, args.max_model_len - args.max_tokens))
    if length <= len(shared):
        return shared[:length], "random"
    suffix = [rng.randint(args.token_min, args.token_max) for _ in range(length - len(shared))]
    return shared + suffix, "random"


# --------------------------------------------------------------------------- #
# Concurrency control / stats
# --------------------------------------------------------------------------- #


class Budget:
    def __init__(self, total: int):
        self.total = total
        self.issued = 0
        self.lock = threading.Lock()

    def claim(self) -> bool:
        with self.lock:
            if self.total and self.issued >= self.total:
                return False
            self.issued += 1
            return True

    def exhausted(self) -> bool:
        with self.lock:
            return bool(self.total) and self.issued >= self.total

    def inflight(self) -> int:
        with self.lock:
            return self.issued


class RateLimiter:
    def __init__(self, qps: float):
        self.qps = qps
        self.lock = threading.Lock()
        self.next_time = time.monotonic()

    def acquire(self, stop: threading.Event) -> bool:
        if self.qps <= 0:
            return True
        with self.lock:
            now = time.monotonic()
            if self.next_time < now:
                self.next_time = now
            wait = self.next_time - now
            self.next_time += 1.0 / self.qps
        return not (wait > 0 and stop.wait(wait))


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(p * (len(ordered) - 1))))
    return ordered[idx]


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.ok = 0
        self.fail = 0
        self.statuses: collections.Counter[str] = collections.Counter()
        self.errors: collections.Counter[str] = collections.Counter()
        self.strategies: collections.Counter[str] = collections.Counter()
        self.latencies: collections.deque[float] = collections.deque(maxlen=200_000)
        self.ttfts: collections.deque[float] = collections.deque(maxlen=200_000)
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.last_time = time.monotonic()
        self.last_ok = 0
        self.last_completion = 0

    def record(self, result: dict) -> None:
        with self.lock:
            if result.get("status") == 200:
                self.ok += 1
            else:
                self.fail += 1
            self.statuses[str(result.get("status"))] += 1
            self.strategies[str(result.get("strategy", "?"))] += 1
            if result.get("error"):
                self.errors[str(result["error"])[:300]] += 1
            latency = result.get("latency_s")
            if latency is not None:
                self.latencies.append(float(latency))
            ttft = result.get("ttft_s")
            if ttft is not None:
                self.ttfts.append(float(ttft))
            self.prompt_tokens += int(result.get("prompt_tokens") or 0)
            self.completion_tokens += int(result.get("completion_tokens") or 0)

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "ok": self.ok,
                "fail": self.fail,
                "statuses": dict(self.statuses),
                "errors": dict(self.errors.most_common(5)),
                "strategies": dict(self.strategies),
                "latencies": list(self.latencies),
                "ttfts": list(self.ttfts),
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
            }

    def report(self, elapsed: float, budget: Budget, label: str = "progress") -> None:
        snap = self.snapshot()
        now = time.monotonic()
        with self.lock:
            dt = max(now - self.last_time, 1e-9)
            delta_ok = self.ok - self.last_ok
            delta_completion = self.completion_tokens - self.last_completion
            self.last_time = now
            self.last_ok = self.ok
            self.last_completion = self.completion_tokens

        total = snap["ok"] + snap["fail"]
        lat = snap["latencies"]
        ttft = snap["ttfts"]
        p50 = percentile(lat, 0.50)
        p90 = percentile(lat, 0.90)
        p99 = percentile(lat, 0.99)
        t50 = percentile(ttft, 0.50)
        t99 = percentile(ttft, 0.99)

        def ms(value: float | None) -> str:
            return "-" if value is None else f"{value * 1000:.0f}ms"

        print(
            f"[{label}] t={elapsed:.1f}s total={total} ok={snap['ok']} fail={snap['fail']} "
            f"inflight={max(0, budget.inflight() - total)} "
            f"rps={delta_ok / dt:.2f} out_tok/s={delta_completion / dt:.1f} "
            f"p50={ms(p50)} p90={ms(p90)} p99={ms(p99)} "
            f"ttft50={ms(t50)} ttft99={ms(t99)} "
            f"strategy={snap['strategies']} status={snap['statuses']}"
            + (f" errors={snap['errors']}" if snap["errors"] else ""),
            flush=True,
        )

    def summary(self, elapsed: float, args: argparse.Namespace) -> dict:
        snap = self.snapshot()
        lat = snap["latencies"]
        ttft = snap["ttfts"]
        total = snap["ok"] + snap["fail"]
        return {
            "type": "summary",
            "elapsed_s": elapsed,
            "requests": {"ok": snap["ok"], "fail": snap["fail"], "total": total},
            "strategies": snap["strategies"],
            "rps": (total / elapsed) if elapsed > 0 else None,
            "output_tokens_per_s": (snap["completion_tokens"] / elapsed) if elapsed > 0 else None,
            "latency_s": {
                "p50": percentile(lat, 0.50),
                "p90": percentile(lat, 0.90),
                "p99": percentile(lat, 0.99),
                "max": max(lat) if lat else None,
            },
            "ttft_s": {
                "p50": percentile(ttft, 0.50),
                "p90": percentile(ttft, 0.90),
                "p99": percentile(ttft, 0.99),
                "max": max(ttft) if ttft else None,
            },
            "status": snap["statuses"],
            "errors": snap["errors"],
            "prompt_tokens": snap["prompt_tokens"],
            "completion_tokens": snap["completion_tokens"],
            "config": {
                "url": args.url,
                "model": args.model,
                "input_len": args.input_len,
                "shared_prefix_len": args.shared_prefix_len,
                "random_len_jitter": args.random_len_jitter,
                "random_ratio": args.random_ratio,
                "fixed_prompt_len": args.fixed_prompt_len,
                "max_tokens": args.max_tokens,
                "concurrency": args.concurrency,
                "duration": args.duration,
                "requests": args.requests,
                "qps": args.qps,
                "stream": args.stream,
                "ignore_eos": args.ignore_eos,
                "temperature": args.temperature,
                "seed": args.seed,
                "token_min": args.token_min,
                "token_max": args.token_max,
            },
        }


class ResultWriter:
    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        self.file = open(path, "a", buffering=1, encoding="utf-8")

    def write(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with self.lock:
            self.file.write(line + "\n")

    def close(self) -> None:
        with self.lock:
            self.file.flush()
            self.file.close()


# --------------------------------------------------------------------------- #
# Worker / main
# --------------------------------------------------------------------------- #


def make_shared(args: argparse.Namespace) -> list[int]:
    count = args.input_len if args.shared_prefix_len < 0 else args.shared_prefix_len
    rng = random.Random(args.seed)
    return [rng.randint(args.token_min, args.token_max) for _ in range(count)]


def client_for(args: argparse.Namespace) -> Client:
    parsed = urlparse(args.url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    path = parsed.path if parsed.path and parsed.path != "/" else args.endpoint
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if args.stream else "application/json",
        "Connection": "keep-alive",
    }
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"
    for item in args.header or []:
        key, _, value = item.partition(":")
        headers[key.strip()] = value.strip()
    return Client(host, port, path, args.timeout, headers)


def worker(
    index: int,
    args: argparse.Namespace,
    shared: list[int],
    fixed: list[int] | str | None,
    fixed_is_text: bool,
    budget: Budget,
    limiter: RateLimiter,
    stats: Stats,
    writer: ResultWriter,
    stop: threading.Event,
) -> None:
    rng = random.Random(args.seed + 1000 + index)
    client = client_for(args)
    try:
        while not stop.is_set():
            if not budget.claim():
                break
            if not limiter.acquire(stop):
                break
            prompt, strategy = choose_prompt(rng, args, shared, fixed, fixed_is_text)
            result = run_one(client, prompt, args)
            result["strategy"] = strategy
            result["worker"] = index
            result["ts"] = time.time()
            stats.record(result)
            writer.write(result)
    finally:
        client.close()


def do_warmup(
    args: argparse.Namespace,
    shared: list[int],
    fixed: list[int] | str | None,
) -> None:
    if args.warmup <= 0:
        return
    prompt = fixed if fixed is not None else shared
    if not prompt:
        print("[warmup] skipped: no fixed prompt and --shared-prefix-len is 0", flush=True)
        return
    client = client_for(args)
    try:
        for i in range(args.warmup):
            result = run_one(client, prompt, args)
            latency = result.get("latency_s")
            suffix = f"latency={latency:.3f}s" if latency is not None else "latency=-"
            print(
                f"[warmup] {i + 1}/{args.warmup} status={result.get('status')} "
                f"{suffix} prompt_tokens={result.get('prompt_tokens')} error={result.get('error')}",
                flush=True,
            )
    finally:
        client.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continuous KV/offload stress generator for vLLM-Ascend PD.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="router base URL")
    parser.add_argument("--endpoint", default="/v1/completions", help="request path")
    parser.add_argument("--model", default="qwen4", help="served model name")
    parser.add_argument("--input-len", type=int, default=8192, help="random-strategy prompt token count")
    parser.add_argument(
        "--shared-prefix-len",
        type=int,
        default=0,
        help="leading random tokens shared by all requests; -1 means all random tokens shared",
    )
    parser.add_argument(
        "--random-len-jitter",
        type=float,
        default=0.0,
        help="random-strategy length multiplier, e.g. 0.2 = +/-20%%; 0 = exact",
    )
    parser.add_argument(
        "--random-ratio",
        type=float,
        default=1.0,
        help="probability of the random strategy; fixed = 1 - this",
    )
    parser.add_argument("--fixed-prompt-text", default=None, help="fixed prompt text (tokenized once)")
    parser.add_argument("--fixed-prompt-file", default="", help="fixed prompt text file (tokenized once)")
    parser.add_argument("--fixed-prompt-ids", default=None, help="fixed prompt as comma/space separated token ids")
    parser.add_argument("--fixed-prompt-ids-file", default="", help="fixed prompt token ids file (JSON or whitespace)")
    parser.add_argument(
        "--tokenize-url",
        default="",
        help="vLLM /tokenize base URL (e.g. http://100.69.1.2:8100) for exact fixed-text ids",
    )
    parser.add_argument(
        "--fixed-prompt-len",
        type=int,
        default=0,
        help="truncate/repeat the fixed prompt to this many tokens; 0 = source length",
    )
    parser.add_argument("--max-tokens", type=int, default=128, help="output token count")
    parser.add_argument("--concurrency", type=int, default=32, help="parallel in-flight requests")
    parser.add_argument("--duration", type=float, default=0, help="seconds to run; 0 = until stopped")
    parser.add_argument("--requests", type=int, default=0, help="total request cap; 0 = unlimited")
    parser.add_argument("--qps", type=float, default=0, help="global requests/sec cap; 0 = unlimited")
    parser.add_argument("--timeout", type=float, default=600, help="per-request socket timeout (s)")
    parser.add_argument(
        "--stop-grace",
        type=float,
        default=30,
        help="seconds to wait for in-flight requests on stop before exiting (s)",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="sampling temperature")
    parser.add_argument("--ignore-eos", action=argparse.BooleanOptionalAction, default=True, help="force max_tokens")
    parser.add_argument("--stream", action=argparse.BooleanOptionalAction, default=True, help="stream for TTFT")
    parser.add_argument("--warmup", type=int, default=0, help="serial warmup requests with fixed/shared prompt")
    parser.add_argument("--seed", type=int, default=20261211, help="RNG seed")
    parser.add_argument("--token-min", type=int, default=1000, help="random prompt token id lower bound")
    parser.add_argument("--token-max", type=int, default=30000, help="random prompt token id upper bound")
    parser.add_argument("--max-model-len", type=int, default=307200, help="server max_model_len guard")
    parser.add_argument("--output", default="kv_stress.jsonl", help="per-request JSONL output")
    parser.add_argument("--summary", default="", help="summary JSON path (default: <output>.summary.json)")
    parser.add_argument("--report-interval", type=float, default=10, help="progress print interval (s)")
    parser.add_argument("--stop-file", default="/tmp/kv_stress.stop", help="touch this file to stop")
    parser.add_argument("--pid-file", default="", help="optional PID file")
    parser.add_argument("--api-key", default="", help="optional bearer token")
    parser.add_argument("--header", action="append", help="extra 'Key: Value' header (repeatable)")
    args = parser.parse_args(argv)

    if args.input_len <= 0:
        parser.error("--input-len must be > 0")
    if args.shared_prefix_len > args.input_len:
        parser.error("--shared-prefix-len cannot exceed --input-len")
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be > 0")
    if args.concurrency <= 0:
        parser.error("--concurrency must be > 0")
    if args.token_min < 0 or args.token_max <= args.token_min:
        parser.error("--token-min/--token-max must be a non-empty non-negative range")
    if not 0.0 <= args.random_ratio <= 1.0:
        parser.error("--random-ratio must be in [0, 1]")
    if not 0.0 <= args.random_len_jitter <= 1.0:
        parser.error("--random-len-jitter must be in [0, 1]")
    if args.fixed_prompt_len < 0:
        parser.error("--fixed-prompt-len must be >= 0")
    sources = [
        args.fixed_prompt_text is not None,
        args.fixed_prompt_ids is not None,
        bool(args.fixed_prompt_file),
        bool(args.fixed_prompt_ids_file),
    ]
    if sum(sources) > 1:
        parser.error("use only one --fixed-prompt-* source")
    if args.random_ratio < 1.0 and sum(sources) == 0:
        parser.error("--random-ratio < 1 requires one --fixed-prompt-* source")
    max_random_len = args.input_len * (1.0 + args.random_len_jitter)
    if max_random_len + args.max_tokens > args.max_model_len:
        parser.error(
            f"max random length {max_random_len:.0f} + max_tokens {args.max_tokens} "
            f"exceeds --max-model-len {args.max_model_len}"
        )
    if not args.summary:
        args.summary = args.output + ".summary.json"
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    shared = make_shared(args)
    fixed, fixed_is_text = load_fixed_prompt(args)
    if args.pid_file:
        with open(args.pid_file, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()) + "\n")

    fixed_desc = "none"
    if fixed is not None:
        fixed_desc = f"text({len(fixed)} chars)" if fixed_is_text else f"ids({len(fixed)})"
    print(
        f"[start] url={args.url} model={args.model} "
        f"random_len={args.input_len} shared={len(shared)} jitter={args.random_len_jitter} "
        f"random_ratio={args.random_ratio} fixed={fixed_desc} "
        f"max_tokens={args.max_tokens} concurrency={args.concurrency} "
        f"duration={args.duration or 'inf'} requests={args.requests or 'inf'} "
        f"qps={args.qps or 'unlimited'} stream={args.stream} output={args.output}",
        flush=True,
    )
    print(f"[start] stop file: {args.stop_file}", flush=True)

    do_warmup(args, shared, fixed)

    stop = threading.Event()
    budget = Budget(args.requests)
    limiter = RateLimiter(args.qps)
    stats = Stats()
    writer = ResultWriter(args.output)
    started = time.monotonic()

    def handle_signal(signum, _frame):  # noqa: ANN001
        signals_seen[0] += 1
        print(f"[stop] signal {signum} ({signals_seen[0]})", flush=True)
        stop.set()
        if signals_seen[0] >= 2:
            # 第二次 Ctrl-C/SIGTERM 立即退出，不等阻塞在 socket read 的 worker。
            print("[stop] second signal, hard exit", flush=True)
            os._exit(130)

    signals_seen = [0]
    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    threads = [
        threading.Thread(
            target=worker,
            args=(i, args, shared, fixed, fixed_is_text, budget, limiter, stats, writer, stop),
            name=f"kv-stress-{i}",
            daemon=True,
        )
        for i in range(args.concurrency)
    ]
    for thread in threads:
        thread.start()

    last_report = started
    try:
        while not stop.is_set():
            elapsed = time.monotonic() - started
            if args.duration and elapsed >= args.duration:
                break
            if os.path.exists(args.stop_file):
                print(f"[stop] found {args.stop_file}", flush=True)
                break
            if budget.exhausted():
                break
            time.sleep(0.2)
            now = time.monotonic()
            if now - last_report >= args.report_interval:
                stats.report(now - started, budget)
                last_report = now
    finally:
        stop.set()
        # Let in-flight requests finish briefly; second signal force-exits.
        print(f"[stop] waiting up to {args.stop_grace:.0f}s for in-flight requests", flush=True)
        for thread in threads:
            thread.join(timeout=args.stop_grace)
        elapsed = time.monotonic() - started
        stats.report(elapsed, budget, label="final")
        summary = stats.summary(elapsed, args)
        with open(args.summary, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        writer.close()
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        print(f"[done] summary={args.summary} jsonl={args.output}", flush=True)

    return 1 if stats.fail else 0


if __name__ == "__main__":
    sys.exit(main())
