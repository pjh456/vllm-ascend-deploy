"""只读 /monitor/* HTTP 适配：鉴权、参数校验、SSE 输出与 JSON 拼装。"""
from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..request import error_payload, sse_event_bytes


def monitor_guard(gateway, request: Request) -> Response | None:
    if not gateway.cfg.monitor_enabled:
        return JSONResponse(status_code=404, content={"detail": "Not Found"})
    if gateway.cfg.monitor_token:
        if request.headers.get("authorization", "") != f"Bearer {gateway.cfg.monitor_token}":
            return JSONResponse(status_code=401, content={"error": "unauthorized"})
    return None


def handle_monitor_active(gateway, request: Request) -> Response:
    denied = monitor_guard(gateway, request)
    if denied is not None:
        return denied
    items = gateway.registry.active_snapshot()
    by_api: dict[str, int] = {}
    for item in items:
        by_api[item["api"]] = by_api.get(item["api"], 0) + 1
    return JSONResponse(
        {
            "now": round(time.time(), 6),
            "instance_id": gateway.registry.instance_id,
            "mode": gateway.topology.name,
            "count": len(items),
            "by_api": by_api,
            "requests": items,
        }
    )


def handle_monitor_stats(gateway, request: Request) -> Response:
    denied = monitor_guard(gateway, request)
    if denied is not None:
        return denied
    payload = {
        "mode": gateway.topology.name,
        "registry": gateway.registry.stats(),
        "backends": gateway.topology.backend_readiness(),
    }
    if gateway._spool is not None:
        payload["spool"] = gateway._spool.stats()
        if gateway._spool_writer is not None:
            payload["spool"].update(gateway._spool_writer.stats())
    return JSONResponse(payload)


def handle_monitor_requests(gateway, request: Request) -> Response:
    denied = monitor_guard(gateway, request)
    if denied is not None:
        return denied
    raw_limit = request.query_params.get("limit", "100")
    try:
        limit = int(raw_limit)
    except ValueError:
        return JSONResponse(status_code=400, content={"error": "limit 必须是正整数"})
    if limit <= 0:
        return JSONResponse(status_code=400, content={"error": "limit 必须是正整数"})
    limit = min(limit, max(1, gateway.cfg.monitor_history_size))
    items = gateway.registry.recent(limit)
    return JSONResponse(
        {"mode": gateway.topology.name, "count": len(items), "requests": items}
    )


def handle_monitor_request(gateway, request: Request, request_id: str) -> Response:
    denied = monitor_guard(gateway, request)
    if denied is not None:
        return denied
    record = gateway.registry.get(request_id)
    if record is None:
        return JSONResponse(status_code=404, content={"error": "request not found"})
    return JSONResponse(record)


def handle_monitor_events(gateway, request: Request) -> Response:
    denied = monitor_guard(gateway, request)
    if denied is not None:
        return denied
    raw_since = request.query_params.get("since_seq")
    since_seq: int | None = None
    if raw_since is not None:
        try:
            since_seq = int(raw_since)
        except ValueError:
            return JSONResponse(status_code=400, content={"error": "since_seq 必须是整数"})
        if since_seq < 0:
            return JSONResponse(status_code=400, content={"error": "since_seq 不能为负"})
    queue = gateway.registry.subscribe()
    backlog = gateway.registry.events_since(since_seq) if since_seq is not None else []

    async def event_stream() -> AsyncIterator[bytes]:
        try:
            for event in backlog:
                yield sse_event_bytes(event)
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield b": keepalive\n\n"
                    continue
                yield sse_event_bytes(event)
        finally:
            gateway.registry.unsubscribe(queue)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def handle_monitor_backends(gateway, request: Request) -> Response:
    denied = monitor_guard(gateway, request)
    if denied is not None:
        return denied
    readiness = gateway.topology.backend_readiness()
    backends = []
    for role, ready in readiness.items():
        backend = gateway.topology.backend_client(role)
        backends.append(
            {
                "role": role,
                "host": backend.host,
                "port": backend.port,
                "ready": bool(ready),
                "metrics_path": f"/monitor/vllm/{role}/metrics",
            }
        )
    return JSONResponse({"mode": gateway.topology.name, "backends": backends})


async def handle_monitor_vllm_metrics(gateway, request: Request, role: str) -> Response:
    denied = monitor_guard(gateway, request)
    if denied is not None:
        return denied
    readiness = gateway.topology.backend_readiness()
    if role not in readiness:
        return JSONResponse(status_code=404, content={"error": f"unknown backend role: {role}"})
    backend = gateway.topology.backend_client(role)
    try:
        resp = await backend.client.get("/metrics", timeout=3.0)
    except (httpx.RequestError, httpx.HTTPStatusError) as exc:
        return JSONResponse(
            status_code=502,
            content=error_payload(
                f"Failed to fetch vLLM metrics from {role}: {exc}",
                "upstream_error",
                "backend_unavailable",
            ),
        )
    if resp.status_code >= 400:
        return JSONResponse(
            status_code=502,
            content=error_payload(
                f"vLLM metrics from {role} returned HTTP {resp.status_code}",
                "upstream_error",
                "backend_unavailable",
            ),
        )
    return Response(
        content=resp.content,
        media_type=resp.headers.get(
            "content-type", "text/plain; version=0.0.4; charset=utf-8"
        ),
    )


def register_monitor_routes(app: FastAPI, gateway) -> None:
    @app.get("/monitor/active")
    async def monitor_active(request: Request):
        return handle_monitor_active(gateway, request)

    @app.get("/monitor/stats")
    async def monitor_stats(request: Request):
        return handle_monitor_stats(gateway, request)

    @app.get("/monitor/requests")
    async def monitor_requests(request: Request):
        return handle_monitor_requests(gateway, request)

    @app.get("/monitor/requests/{request_id}")
    async def monitor_request(request: Request, request_id: str):
        return handle_monitor_request(gateway, request, request_id)

    @app.get("/monitor/events")
    async def monitor_events(request: Request):
        return handle_monitor_events(gateway, request)

    @app.get("/monitor/backends")
    async def monitor_backends(request: Request):
        return handle_monitor_backends(gateway, request)

    @app.get("/monitor/vllm/{role}/metrics")
    async def monitor_vllm_metrics(request: Request, role: str):
        return await handle_monitor_vllm_metrics(gateway, request, role)
