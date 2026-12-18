"""生成/健康/管理路由与客户端断开取消包装。"""
from __future__ import annotations

import asyncio
import logging
from functools import wraps

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

logger = logging.getLogger("gateway")


async def listen_for_disconnect(request: Request) -> None:
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            break


def with_cancellation(handler_func):
    @wraps(handler_func)
    async def wrapper(*args, **kwargs):
        request = kwargs["request"]
        handler_task = asyncio.create_task(handler_func(*args, **kwargs))
        cancellation_task = asyncio.create_task(listen_for_disconnect(request))
        done, pending = await asyncio.wait(
            [handler_task, cancellation_task], return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
        if pending:
            # 等取消真正落地：release()/capture.finish()/上游流关闭都在 finally 里。
            await asyncio.gather(*pending, return_exceptions=True)
        if handler_task in done:
            return handler_task.result()
        return None

    return wrapper


def register_core_routes(app: FastAPI, gateway) -> None:
    @app.post("/v1/completions")
    @with_cancellation
    async def handle_completions(request: Request):
        return await gateway.handle_generation("/completions", request)

    @app.post("/v1/chat/completions")
    @with_cancellation
    async def handle_chat_completions(request: Request):
        return await gateway.handle_generation("/chat/completions", request)

    @app.get("/v1/models")
    async def handle_models(request: Request):
        return await gateway.handle_models(request)

    @app.get("/healthcheck")
    @app.get("/health")
    async def handle_health():
        return gateway.build_health_response()

    @app.get("/metrics")
    async def handle_metrics():
        rendered = gateway.metrics.render()
        if rendered is None:
            return JSONResponse(status_code=404, content={"error": "metrics disabled"})
        payload, content_type = rendered
        return Response(content=payload, media_type=content_type)

    @app.post("/reset_prefix_cache")
    async def handle_reset_prefix_cache(request: Request):
        return await gateway.handle_reset_prefix_cache(request)
