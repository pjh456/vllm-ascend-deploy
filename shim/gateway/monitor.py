"""请求生命周期登记、完成事件与监控数据源。

对外 HTTP/SSE 接口在 app/routes；这里只负责内存状态与事件分发，不依赖 FastAPI。
"""
from __future__ import annotations

import asyncio
import json
import logging
import socket
import time
import uuid
from collections import deque
from typing import Callable

from .config import GatewayConfig
from .contracts import RequestContext

logger = logging.getLogger("gateway.monitor")


def _prompt_chars(payload: dict) -> int:
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        return len(prompt)
    messages = payload.get("messages")
    if isinstance(messages, list):
        total = 0
        for item in messages:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if isinstance(content, str):
                total += len(content)
            elif content is not None:
                try:
                    total += len(json.dumps(content, ensure_ascii=False))
                except Exception:
                    total += len(str(content))
        return total
    if isinstance(prompt, list):
        try:
            return len(json.dumps(prompt, ensure_ascii=False))
        except Exception:
            return 0
    return 0


def _ratio(prompt_tokens: int | None, cached_tokens: int | None) -> float | None:
    if prompt_tokens is None or prompt_tokens <= 0 or cached_tokens is None:
        return None
    return round(cached_tokens / prompt_tokens, 6)


class RequestRegistry:
    """内存活跃表 + 有界完成历史 + SSE 事件广播 + 完成事件回调。"""

    schema_version = 1

    def __init__(
        self,
        mode: str,
        on_completed: Callable[[dict], None] | None = None,
        cfg: GatewayConfig | None = None,
        *,
        instance_id: str | None = None,
    ) -> None:
        self.mode = mode
        self.cfg = cfg or GatewayConfig()
        self.instance_id = (
            instance_id
            or self.cfg.monitor_instance_id
            or socket.gethostname()
        )
        self.on_completed = on_completed
        self.active: dict[str, RequestContext] = {}
        self.history: deque[dict] = deque(
            maxlen=max(1, self.cfg.monitor_history_size)
        )
        self.events: deque[dict] = deque(
            maxlen=max(1, self.cfg.monitor_event_ring_size)
        )
        self._subscribers: set[asyncio.Queue] = set()
        self._seq = 0
        self.subscriber_dropped = 0
        self.sink_dropped = 0

    # ---- 基础 ---------------------------------------------------------------
    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _base_event(self, event_type: str, ctx: RequestContext) -> dict:
        return {
            "schema_version": self.schema_version,
            "event_id": str(uuid.uuid4()),
            "event": event_type,
            "seq": self._next_seq(),
            "instance_id": self.instance_id,
            "mode": self.mode,
            "request_id": ctx.request_id,
            "client_request_id": ctx.client_request_id,
            "api": ctx.api,
            "stream": ctx.stream,
            "started_at": round(ctx.started_at, 6),
        }

    def _publish(self, event: dict) -> None:
        self.events.append(event)
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                # 慢消费者不阻塞请求路径：丢弃其最旧事件，保留最新事件。
                self.subscriber_dropped += 1
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                try:
                    queue.put_nowait(event)
                except asyncio.QueueFull:
                    pass

    # ---- 生命周期 -----------------------------------------------------------
    def register(self, ctx: RequestContext) -> None:
        ctx.prompt_chars = _prompt_chars(ctx.original_payload)
        ctx.phase = ctx.phase or "pending"
        self.active[ctx.request_id] = ctx
        event = self._base_event("request.started", ctx)
        event.update(
            {
                "state": "active",
                "phase": ctx.phase,
                "client_ip": ctx.client_ip,
                "request_bytes": ctx.request_bytes,
                "prompt_chars": ctx.prompt_chars,
            }
        )
        self._publish(event)

    def snapshot(self, ctx: RequestContext, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        started = ctx.started_at
        first_response_ms = (
            round((ctx.first_chunk_at - started) * 1000, 3)
            if ctx.first_chunk_at is not None
            else None
        )
        first_content_ms = (
            round((ctx.first_content_at - started) * 1000, 3)
            if ctx.first_content_at is not None
            else None
        )
        prefill_ms = (
            round((ctx.prefill_done_at - started) * 1000, 3)
            if ctx.prefill_done_at is not None
            else None
        )
        cached = ctx.reported_cached_tokens if ctx.cached_tokens_reported else None
        return {
            "schema_version": self.schema_version,
            "instance_id": self.instance_id,
            "mode": self.mode,
            "state": "active" if ctx.request_id in self.active else "completed",
            "request_id": ctx.request_id,
            "client_request_id": ctx.client_request_id,
            "api": ctx.api,
            "stream": ctx.stream,
            "phase": ctx.phase,
            "status": "running" if ctx.request_id in self.active else _status_value(ctx.status_label),
            "error_code": ctx.error_code,
            "started_at": round(started, 6),
            "elapsed_ms": round(max(0.0, now - started) * 1000, 3),
            "client_ip": ctx.client_ip,
            "request_bytes": ctx.request_bytes,
            "prompt_chars": ctx.prompt_chars,
            "output_chars": ctx.output_chars,
            "chunks": ctx.chunks,
            "first_response_ms": first_response_ms,
            "first_content_ms": first_content_ms,
            # 与历史指标/日志保持一致的 TTFT 口径：首个上游响应事件。
            "ttft_ms": first_response_ms,
            "prefill_ms": prefill_ms,
            "prompt_tokens": ctx.prompt_tokens,
            "completion_tokens": ctx.completion_tokens,
            "cached_tokens": cached,
            "cache_hit_ratio": _ratio(ctx.prompt_tokens, cached),
            "retries": ctx.retry_count,
        }

    def active_snapshot(self, now: float | None = None) -> list[dict]:
        now = time.time() if now is None else now
        items = [self.snapshot(ctx, now) for ctx in self.active.values()]
        items.sort(key=lambda item: item["started_at"])
        return items

    def complete(self, ctx: RequestContext) -> dict:
        self.active.pop(ctx.request_id, None)
        finished = time.time()
        event = self._base_event("request.completed", ctx)
        snapshot = self.snapshot(ctx, finished)
        snapshot.update(
            {
                "event_id": event["event_id"],
                "event": event["event"],
                "seq": event["seq"],
                "state": "completed",
                "status": _status_value(ctx.status_label),
                "finished_at": round(finished, 6),
                "elapsed_ms": round(max(0.0, finished - ctx.started_at) * 1000, 3),
                "decode_ms": (
                    round((finished - ctx.prefill_done_at) * 1000, 3)
                    if ctx.prefill_done_at is not None
                    else None
                ),
            }
        )
        event.update(snapshot)
        self.history.append(event)
        self._publish(event)
        if self.on_completed is not None:
            try:
                self.on_completed(event)
            except Exception:
                self.sink_dropped += 1
                logger.exception("monitor completion sink enqueue failed")
        return event

    # ---- 查询 ---------------------------------------------------------------
    def get(self, request_id: str) -> dict | None:
        ctx = self.active.get(request_id)
        if ctx is not None:
            return self.snapshot(ctx)
        for item in reversed(self.history):
            if item.get("request_id") == request_id:
                return item
        return None

    def recent(self, limit: int) -> list[dict]:
        if limit <= 0:
            limit = len(self.history)
        items = list(self.history)
        return items[-limit:]

    # ---- 事件订阅 -----------------------------------------------------------
    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(
            maxsize=max(1, self.cfg.monitor_subscriber_queue_size)
        )
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self._subscribers.discard(queue)

    def events_since(self, since_seq: int) -> list[dict]:
        return [event for event in self.events if event.get("seq", 0) > since_seq]

    def stats(self) -> dict:
        return {
            "active": len(self.active),
            "history": len(self.history),
            "events": len(self.events),
            "subscribers": len(self._subscribers),
            "subscriber_dropped": self.subscriber_dropped,
            "sink_dropped": self.sink_dropped,
        }


def _status_value(label: str) -> int | str:
    try:
        return int(label)
    except (TypeError, ValueError):
        return label
