"""输出捕获与结巴（重复）现场记录。

默认关闭，只在调试“静默乱码 / 重复输出”时打开。所有写入都限制大小并放在
线程里执行（调用方用 ``asyncio.to_thread``），避免长输出阻塞事件循环。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections import deque
from .config import GatewayConfig
from .sse import loads

logger = logging.getLogger("gateway.capture")

_REPETITION_ALLOW = frozenset(
    {
        "哈哈",
        "谢谢",
        "看看",
        "试试",
        "想想",
        "说说",
        "慢慢",
        "刚刚",
        "常常",
        "天天",
        "人人",
        "处处",
        "好好",
        "多多",
    }
)

_CAPTURE_SCRIPTS = (
    ("cyrillic", re.compile(r"[\u0400-\u04FF]")),
    ("arabic", re.compile(r"[\u0600-\u06FF]")),
    ("thai", re.compile(r"[\u0E00-\u0E7F]")),
    ("hangul", re.compile(r"[\uAC00-\uD7AF]")),
    ("kana", re.compile(r"[\u3040-\u30FF]")),
    ("devanagari", re.compile(r"[\u0900-\u097F]")),
)


def _capture_rotate(path: str, max_bytes: int) -> None:
    try:
        if os.path.getsize(path) < max_bytes:
            return
    except OSError:
        return
    for i in range(3, 0, -1):
        src, dst = f"{path}.{i}", f"{path}.{i + 1}"
        if os.path.exists(src):
            try:
                os.replace(src, dst)
            except OSError:
                pass
    try:
        os.replace(path, path + ".1")
    except OSError:
        pass


class CaptureWriter:
    """把 capture/repetition 记录追加写入 JSONL，负责建目录、轮转与容错。"""

    def __init__(self, cfg: GatewayConfig) -> None:
        self.cfg = cfg

    def write_jsonl(
        self,
        directory: str,
        name: str,
        record: dict,
        *,
        max_bytes: int | None = None,
    ) -> str | None:
        try:
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, name)
            if max_bytes is not None:
                _capture_rotate(path, max_bytes)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            return path
        except Exception:
            logger.exception("token capture write failed")
            return None

    def write_capture(self, record: dict, *, hits: bool = False) -> str | None:
        name = "hits.jsonl" if hits else "requests.jsonl"
        return self.write_jsonl(
            self.cfg.capture_dir,
            name,
            record,
            max_bytes=self.cfg.capture_max_bytes,
        )

    def write_repetition(self, record: dict) -> str | None:
        return self.write_jsonl(self.cfg.repetition_dir, "events.jsonl", record)


def _capture_write(name: str, record: dict, cfg: GatewayConfig | None = None) -> str | None:
    """兼容旧调用：按配置写入 capture 目录。"""
    return CaptureWriter(cfg or GatewayConfig()).write_jsonl(
        (cfg or GatewayConfig()).capture_dir,
        name,
        record,
        max_bytes=(cfg or GatewayConfig()).capture_max_bytes,
    )


def _capture_prompt_text(req_data: dict) -> str:
    prompt = req_data.get("prompt")
    if prompt is None:
        prompt = req_data.get("messages")
    if isinstance(prompt, str):
        return prompt
    try:
        return json.dumps(prompt, ensure_ascii=False)
    except Exception:
        return str(prompt)


def _repetitive_spans(text: str, max_len: int = 6) -> list[tuple[int, int]]:
    """Return spans of immediately repeated units (``完整完整``, ``跟跟``)."""
    if len(text) < 8:
        return []
    spans: list[tuple[int, int]] = []
    for length in range(1, max_len + 1):
        for match in re.finditer(r"(.{%d})\1" % length, text):
            unit = match.group(1)
            if not unit.strip() or unit in _REPETITION_ALLOW or unit * 2 in _REPETITION_ALLOW:
                continue
            if all(ch in "0123456789.%-_=+*/\\|" for ch in unit):
                continue
            start, end = match.span()
            if any(start < other_end and other_start < end for other_start, other_end in spans):
                continue
            spans.append((start, end))
    return spans


def _capture_flags(
    text: str,
    token_ids: list[int],
    *,
    vocab_size: int = 248320,
    scan_chars: int = 4000,
) -> dict:
    flags: dict = {}
    if "\ufffd" in text:
        flags["replacement_char"] = text.count("\ufffd")
    bad = [i for i in token_ids if i < 0 or i >= vocab_size]
    if bad:
        flags["out_of_range_ids"] = bad[:20]
    runs: list[list[int]] = []
    cur = 1
    for i in range(1, len(token_ids)):
        if token_ids[i] == token_ids[i - 1]:
            cur += 1
        else:
            if cur >= 3:
                runs.append([token_ids[i - 1], cur])
            cur = 1
    if cur >= 3 and token_ids:
        runs.append([token_ids[-1], cur])
    if runs:
        flags["duplicate_runs"] = runs[:20]
    scripts = {}
    for name, pat in _CAPTURE_SCRIPTS:
        found = pat.findall(text)
        if found:
            scripts[name] = len(found)
    if scripts:
        flags["other_scripts"] = scripts
    # 重复检测只扫尾部，避免长输出在高并发下阻塞事件循环。
    scan_text = text[-scan_chars:]
    offset = len(text) - len(scan_text)
    spans = _repetitive_spans(scan_text)
    if len(spans) >= 2 or any(end - start >= 6 for start, end in spans):
        flags["repetition_spans"] = [
            [s + offset, e + offset, text[s + offset : e + offset]] for s, e in spans[:8]
        ]
    return flags


class TokenCapture:
    """Collect vLLM ``token_ids`` deltas for one request and dump them on finish."""

    def __init__(
        self,
        request_id: str,
        req_data: dict,
        stream: bool,
        cfg: GatewayConfig | None = None,
        writer: CaptureWriter | None = None,
    ) -> None:
        self.cfg = cfg or GatewayConfig()
        self.writer = writer or CaptureWriter(self.cfg)
        self.request_id = request_id
        self.prompt_text = _capture_prompt_text(req_data)
        self.sampling = {
            key: req_data.get(key)
            for key in (
                "max_tokens",
                "max_completion_tokens",
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "presence_penalty",
                "repetition_penalty",
                "seed",
                "stop",
                "stop_token_ids",
                "ignore_eos",
                "include_reasoning",
                "reasoning_effort",
                "chat_template_kwargs",
                "stream_options",
                "cache_salt",
            )
        }
        self.stream = stream
        self.buf = b""
        self.prompt_ids = 0
        self.token_ids: list[int] = []
        self.text = ""
        self.reasoning = ""
        self.pieces: deque[dict] = deque(maxlen=2000)
        self.events = 0
        self.parse_errors = 0
        self.recompute_seen = False

    def feed(self, chunk: bytes) -> None:
        if not self.stream:
            self.buf += chunk
            return
        self.buf += chunk.replace(b"\r\n", b"\n")
        while True:
            idx = self.buf.find(b"\n\n")
            if idx < 0:
                break
            event, self.buf = self.buf[:idx], self.buf[idx + 2 :]
            self._event(event)

    def feed_obj(self, obj: dict) -> None:
        """Consume an already-decoded response chunk (gateway relay path)."""
        if isinstance(obj, dict):
            self._apply(obj)

    def _event(self, event: bytes) -> None:
        payload = None
        for line in event.split(b"\n"):
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if not raw or raw == b"[DONE]":
                continue
            try:
                payload = loads(raw)
            except Exception:
                self.parse_errors += 1
        if payload is not None:
            self._apply(payload)

    def _apply(self, obj: dict) -> None:
        self.events += 1
        prompt_ids = obj.get("prompt_token_ids")
        if isinstance(prompt_ids, list) and prompt_ids:
            self.prompt_ids = len(prompt_ids)
        for choice in obj.get("choices") or []:
            ids = choice.get("token_ids") or []
            if ids and len(self.token_ids) < self.cfg.capture_max_tokens:
                room = self.cfg.capture_max_tokens - len(self.token_ids)
                self.token_ids.extend(ids[:room])
            delta = choice.get("delta") or {}
            message = choice.get("message") or {}
            text = delta.get("content") or message.get("content") or choice.get("text") or ""
            reasoning = (
                delta.get("reasoning")
                or delta.get("reasoning_content")
                or message.get("reasoning")
                or message.get("reasoning_content")
                or ""
            )
            if text and len(self.text) < self.cfg.capture_max_text:
                self.text += text[: self.cfg.capture_max_text - len(self.text)]
            if reasoning and len(self.reasoning) < self.cfg.capture_max_text:
                self.reasoning += reasoning[
                    : self.cfg.capture_max_text - len(self.reasoning)
                ]
            if ids or text or reasoning:
                self.pieces.append({"ids": list(ids), "text": text, "reasoning": reasoning})

    def finish(
        self,
        generated: str,
        completion_tokens: int,
        retry_count: int,
        reported_cached: int,
        elapsed: float,
        stream_flag: bool,
    ) -> None:
        if not self.stream and self.buf:
            try:
                self._apply(loads(self.buf.strip()))
            except Exception:
                self.parse_errors += 1
        text = generated or self.text
        reasoning = self.reasoning
        flags = _capture_flags(
            text + "\n" + reasoning,
            self.token_ids,
            vocab_size=self.cfg.capture_vocab_size,
            scan_chars=self.cfg.repetition_scan_chars,
        )
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "request_id": self.request_id,
            "stream": stream_flag,
            "prompt_chars": len(self.prompt_text),
            "prompt_sha256": hashlib.sha256(
                self.prompt_text.encode("utf-8", "ignore")
            ).hexdigest(),
            "prompt_head": self.prompt_text[:256],
            "prompt_tail": self.prompt_text[-256:],
            "prompt_token_ids": self.prompt_ids,
            "max_tokens": None,
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "presence_penalty": None,
            "repetition_penalty": None,
            "seed": None,
            "completion_tokens": completion_tokens,
            "recompute_retries": retry_count,
            "reported_cached_tokens": reported_cached,
            "elapsed_s": round(elapsed, 3),
            "n_token_ids": len(self.token_ids),
            "token_ids": self.token_ids,
            "text_chars": len(text),
            "text": text[: self.cfg.capture_max_text],
            "reasoning_chars": len(reasoning),
            "reasoning": reasoning[: self.cfg.capture_max_text],
            "pieces": list(self.pieces),
            "parse_errors": self.parse_errors,
            "events": self.events,
            "flags": flags,
        }
        # Sampling params are read from the original request body.
        for key, value in self.sampling.items():
            if value is not None:
                record[key] = value
        if self.cfg.capture_store_prompt:
            record["prompt"] = self.prompt_text[:2_000_000]
        self.writer.write_capture(record)
        strong = any(
            key in flags
            for key in ("replacement_char", "out_of_range_ids", "other_scripts", "repetition_spans")
        )
        if strong:
            self.writer.write_capture(record, hits=True)
            logger.warning(
                "req=%s token capture hit flags=%s ids=%d text=%d reasoning=%d -> %s/hits.jsonl",
                self.request_id,
                ",".join(sorted(flags)),
                len(self.token_ids),
                len(text),
                len(reasoning),
                self.cfg.capture_dir,
            )


def _maybe_record_repetition(
    request_id: str,
    req_data: dict,
    generated: str,
    completion_tokens: int,
    retry_count: int,
    reported_cached: int,
    cfg: GatewayConfig | None = None,
    writer: CaptureWriter | None = None,
) -> None:
    cfg = cfg or GatewayConfig()
    writer = writer or CaptureWriter(cfg)
    if not cfg.repetition_watch or len(generated) < 40:
        return
    scan = generated[-cfg.repetition_scan_chars :]
    offset = len(generated) - len(scan)
    spans = [(s + offset, e + offset) for s, e in _repetitive_spans(scan)]
    # One duplicated multi-char unit can be legitimate; require two hits or a
    # long (>=3 char) unit repeated back to back.
    if len(spans) < 2 and not any(end - start >= 6 for start, end in spans):
        return
    try:
        prompt = req_data.get("prompt")
        if prompt is None:
            prompt = req_data.get("messages")
        prompt_text = prompt if isinstance(prompt, str) else json.dumps(prompt, ensure_ascii=False)
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "request_id": request_id,
            "model": req_data.get("model"),
            "prompt_chars": len(prompt_text),
            "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8", "ignore")).hexdigest(),
            "prompt_head": prompt_text[:256],
            "prompt_tail": prompt_text[-256:],
            "max_tokens": req_data.get("max_tokens"),
            "temperature": req_data.get("temperature"),
            "top_p": req_data.get("top_p"),
            "top_k": req_data.get("top_k"),
            "repetition_penalty": req_data.get("repetition_penalty"),
            "output_chars": len(generated),
            "completion_tokens": completion_tokens,
            "recompute_retries": retry_count,
            "reported_cached_tokens": reported_cached,
            "span_count": len(spans),
            "spans": [[s, e, generated[s:e]] for s, e in spans[:8]],
            "output_head": generated[:512],
            "output_tail": generated[-512:],
        }
        if cfg.repetition_store_prompt:
            record["prompt"] = prompt_text
            record["output"] = generated[:8192]
        path = writer.write_repetition(record)
        logger.warning(
            "req=%s repetition detected: spans=%d retries=%d chars=%d -> %s",
            request_id,
            len(spans),
            retry_count,
            len(generated),
            path,
        )
    except Exception:
        # The deploy mounts pd_capture rw (root_init.sh fixes ownership/mode);
        # stdout still keeps the record in docker logs so a rare event is
        # recoverable if the filesystem write fails.
        try:
            fallback = locals().get("record", {"request_id": request_id, "spans": spans})
            logger.warning("repetition record req=%s %s", request_id, json.dumps(fallback, ensure_ascii=False))
        finally:
            logger.exception("repetition recorder failed for req=%s", request_id)


# 兼容旧私有名；新代码请使用公开名。
_TokenCapture = TokenCapture
capture_flags = _capture_flags
maybe_record_repetition = _maybe_record_repetition
