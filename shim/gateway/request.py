"""生成请求的纯逻辑：错误载荷、usage 注入/隐藏、响应块观测与中继。"""
from __future__ import annotations

import json
import time
from typing import AsyncIterator

from .contracts import RequestContext
from .sse import (
    OutputEvent,
    aclose_quietly,
    encode_response_chunk,
    strip_debug_fields,
)


def error_payload(message: str, error_type: str, code: str) -> dict:
    return {"error": {"message": message, "type": error_type, "code": code}}


def rid_headers(request_id: str) -> dict[str, str]:
    return {"X-Request-Id": request_id}


def sse_event_bytes(event: dict) -> bytes:
    data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
    return (
        f"id: {event.get('seq')}\n"
        f"event: {event.get('event')}\n"
        f"data: {data}\n\n"
    ).encode("utf-8")


def prepare_forward_payload(
    payload: dict, stream_flag: bool, ctx: RequestContext
) -> dict:
    """为流式请求内部注入 include_usage，以获取精确 token/cache 统计。"""
    data = dict(payload)
    if not stream_flag:
        return data
    opts = payload.get("stream_options")
    requested = isinstance(opts, dict) and bool(opts.get("include_usage"))
    ctx.client_requested_usage = requested
    if not requested:
        merged = dict(opts) if isinstance(opts, dict) else {}
        merged["include_usage"] = True
        data["stream_options"] = merged
        ctx.injected_usage = True
    return data


def is_hidden_usage_chunk(ctx: RequestContext, obj: dict) -> bool:
    return (
        ctx.stream
        and ctx.injected_usage
        and not ctx.client_requested_usage
        and not obj.get("choices")
        and isinstance(obj.get("usage"), dict)
    )


def observe_chunk(ctx: RequestContext, obj: dict) -> None:
    """从上游响应块累计输出字符/usage/缓存命中统计到 RequestContext。"""
    choices = obj.get("choices") or []
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    if choices:
        ctx.chunks += 1
        choice = choices[0] if isinstance(choices[0], dict) else {}
        delta = choice.get("delta") or {}
        message = choice.get("message") or {}
        raw_content = delta.get("content") or message.get("content")
        content = raw_content if isinstance(raw_content, str) else ""
        if not content and isinstance(choice.get("text"), str):
            content = choice["text"]
        raw_reasoning = delta.get("reasoning") or delta.get("reasoning_content")
        if raw_reasoning is None:
            raw_reasoning = message.get("reasoning") or message.get("reasoning_content")
        reasoning = raw_reasoning if isinstance(raw_reasoning, str) else ""
        tool_calls = delta.get("tool_calls") or message.get("tool_calls") or []
        chunk_chars = len(content) + len(reasoning)
        if tool_calls:
            try:
                chunk_chars += len(json.dumps(tool_calls, ensure_ascii=False))
            except Exception:
                chunk_chars += 1
        if content:
            ctx.generated_text += content
        if chunk_chars:
            ctx.output_chars += chunk_chars
            if ctx.stream and ctx.first_content_at is None:
                ctx.first_content_at = time.time()
    usage_completion = usage.get("completion_tokens")
    if isinstance(usage_completion, int):
        ctx.completion_tokens = usage_completion
    elif choices and ctx.stream:
        ctx.completion_tokens += 1
    usage_prompt = usage.get("prompt_tokens")
    if isinstance(usage_prompt, int):
        ctx.prompt_tokens = usage_prompt
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        ctx.cached_tokens_reported = True
        cached = details["cached_tokens"]
        if cached > ctx.reported_cached_tokens:
            ctx.reported_cached_tokens = cached


async def relay_events(
    events: AsyncIterator[OutputEvent], ctx: RequestContext
) -> AsyncIterator[bytes]:
    try:
        async for event in events:
            if ctx.first_chunk_at is None:
                ctx.first_chunk_at = time.time()
                if ctx.phase in ("pending", "prefill", "decode", "waiting_first_token"):
                    ctx.phase = "streaming"
            if event.obj is None:
                raw = event.raw or b""
                yield raw + b"\n\n" if ctx.stream else raw
                continue
            obj = event.obj
            if ctx.capture is not None:
                ctx.capture.feed_obj(obj)
                strip_debug_fields(obj)
            observe_chunk(ctx, obj)
            if is_hidden_usage_chunk(ctx, obj):
                continue
            yield encode_response_chunk(obj, ctx.stream)
    finally:
        await aclose_quietly(events)
