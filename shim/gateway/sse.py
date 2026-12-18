"""SSE / JSON 流编解码与统一事件类型。

这里只做与框架无关的纯函数，方便单独测试；FastAPI 依赖不进入本模块。
优先用 orjson（镜像自带），缺失时自动回退标准库。
"""
from __future__ import annotations

import json as _json
import logging
from dataclasses import dataclass
from typing import AsyncIterator

try:  # pragma: no cover - orjson 在部署镜像里存在，本地可能没有
    import orjson as _orjson
except ImportError:  # pragma: no cover
    _orjson = None

logger = logging.getLogger("gateway.sse")


@dataclass
class OutputEvent:
    """拓扑适配器交给 gateway 中继层的客户端可见事件。

    obj: 已解析的 JSON 响应块（gateway 负责重新编码与观测）
    raw: 无法解析/无需解析的原始内容（SSE 注释、[DONE]、非法 JSON 等）
    """

    obj: dict | None = None
    raw: bytes | None = None


def loads(data: bytes | str):
    if _orjson is not None:
        return _orjson.loads(data)
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    return _json.loads(data)


def dumps_bytes(obj) -> bytes:
    if _orjson is not None:
        return _orjson.dumps(obj)
    return _json.dumps(obj, ensure_ascii=False).encode("utf-8")


async def iter_stream_events(
    gen: AsyncIterator[bytes], stream_flag: bool
) -> AsyncIterator[tuple[bytes, bool]]:
    """把字节流切成完整的 SSE 事件（非流式则聚合成单个 JSON 体）。

    httpx 的 ``aiter_bytes`` 块边界与 SSE 事件边界无关：一个事件可能被拆到两个
    chunk，一个 chunk 也可能含多个事件。逐 chunk 解析会漏掉 ``recomputed`` 和
    ``usage``，所以必须先按 ``\\n\\n`` 缓冲再解析。
    """
    if not stream_flag:
        buf = b""
        async for chunk in gen:
            buf += chunk
        if buf.strip():
            yield buf, False
        return
    buf = b""
    async for chunk in gen:
        buf += chunk.replace(b"\r\n", b"\n")
        while True:
            idx = buf.find(b"\n\n")
            if idx < 0:
                break
            event, buf = buf[:idx], buf[idx + 2 :]
            if event.strip():
                yield event, True
    if buf.strip():
        yield buf, True


def event_payload(event: bytes, is_sse: bool) -> bytes | None:
    """取 SSE 事件的 data 载荷；``[DONE]``/注释/非 data 行返回 None。"""
    if not is_sse:
        return event.strip() or None
    payload = None
    for line in event.split(b"\n"):
        if not line.startswith(b"data:"):
            continue
        raw = line[5:].strip()
        if raw and raw != b"[DONE]":
            payload = raw
    return payload


async def iter_output_events(
    gen: AsyncIterator[bytes], stream_flag: bool
) -> AsyncIterator[OutputEvent]:
    """把上游原始字节流解码成统一的 OutputEvent 流。

    所有拓扑共用同一解码规则，保证非法 JSON、SSE 注释、[DONE] 的透传行为一致。
    """
    async for event, is_sse in iter_stream_events(gen, stream_flag):
        payload = event_payload(event, is_sse)
        if payload is None:
            yield OutputEvent(raw=event)
            continue
        try:
            obj = loads(payload)
        except (ValueError, TypeError):
            yield OutputEvent(raw=event)
            continue
        if not isinstance(obj, dict):
            yield OutputEvent(raw=event)
            continue
        yield OutputEvent(obj=obj)


def encode_response_chunk(chunk_json: dict, is_sse: bool) -> bytes:
    chunk = dumps_bytes(chunk_json)
    return b"data: " + chunk + b"\n\n" if is_sse else chunk


def extract_cached_tokens(response_json: dict) -> int:
    """取 usage.prompt_tokens_details.cached_tokens, 取不到为 0."""
    usage = response_json.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    return cached if isinstance(cached, int) else 0


def merge_cached_tokens_in_chunk(chunk_json: dict, prefiller_cached_tokens: int) -> bool:
    """把 P/D 两侧 cached_tokens 合并进 chunk 的 usage, 报 max(P, D).

    旧版无条件用 P 的值覆盖 D (P 未上报时为 0), 会把 D 侧真实的前缀缓存命中清零。
    """
    usage = chunk_json.get("usage")
    if not isinstance(usage, dict):
        return False
    details = usage.get("prompt_tokens_details")
    decoder_cached = None
    if isinstance(details, dict):
        raw = details.get("cached_tokens")
        decoder_cached = raw if isinstance(raw, int) else None
    reported = max(prefiller_cached_tokens, decoder_cached or 0)
    if not isinstance(details, dict):
        details = {}
    details["cached_tokens"] = reported
    usage["prompt_tokens_details"] = details
    logger.debug(
        "cached_tokens merged: prefiller=%d decoder=%s -> reported=%d",
        prefiller_cached_tokens,
        decoder_cached if decoder_cached is not None else "absent",
        reported,
    )
    return True


def strip_debug_fields(obj: dict) -> None:
    """Remove vLLM's token-id extensions before forwarding to the client."""
    obj.pop("prompt_token_ids", None)
    for choice in obj.get("choices") or []:
        if isinstance(choice, dict):
            choice.pop("token_ids", None)
            # completions 会把 prompt_token_ids 放在每个 choice 里，不是顶层。
            choice.pop("prompt_token_ids", None)


def sanitize_sse_event(event: bytes) -> bytes:
    lines = event.split(b"\n")
    out: list[bytes] = []
    for line in lines:
        if line.startswith(b"data:"):
            raw = line[5:].strip()
            if raw and raw != b"[DONE]":
                try:
                    obj = loads(raw)
                    strip_debug_fields(obj)
                    line = b"data: " + dumps_bytes(obj)
                except Exception:
                    pass
        out.append(line)
    return b"\n".join(out) + b"\n\n"


async def aclose_quietly(gen) -> None:
    aclose = getattr(gen, "aclose", None)
    if aclose is None:
        return
    try:
        await aclose()
    except Exception:
        pass
