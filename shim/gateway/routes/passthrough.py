"""显式白名单透传接口的 HTTP 适配与后端选择。"""
from __future__ import annotations

import asyncio
import logging
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..contracts import UpstreamHTTPError
from ..request import error_payload

logger = logging.getLogger("gateway")

_HOP_BY_HOP = {
    "host",
    "content-length",
    "connection",
    "transfer-encoding",
    "keep-alive",
    "upgrade",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
}


def passthrough_headers(gateway, request: Request) -> dict[str, str]:
    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in _HOP_BY_HOP
    }
    api_key = gateway.cfg.openai_api_key
    if api_key and "authorization" not in {k.lower() for k in headers}:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


async def passthrough_first(
    gateway,
    method: str,
    target: str,
    body: bytes,
    headers: dict,
    roles: tuple[str, ...],
) -> Response:
    last_error: Exception | None = None
    for role in roles:
        backend = gateway.topology.backend_client(role)
        try:
            req = backend.client.build_request(method, target, content=body, headers=headers)
            resp = await backend.client.send(req, stream=True)
        except httpx.RequestError as exc:
            last_error = exc
            logger.warning("passthrough %s %s -> %s failed: %s", method, target, role, exc)
            continue
        if resp.status_code >= 500:
            content = await resp.aread()
            media_type = resp.headers.get("content-type", "application/json")
            await resp.aclose()
            last_error = UpstreamHTTPError(resp.status_code, content, media_type)
            logger.warning(
                "passthrough %s %s -> %s HTTP %d", method, target, role, resp.status_code
            )
            continue
        media_type = resp.headers.get("content-type")

        async def stream_body(resp=resp) -> AsyncIterator[bytes]:
            try:
                async for chunk in resp.aiter_bytes():
                    yield chunk
            finally:
                await resp.aclose()

        return StreamingResponse(
            stream_body(), status_code=resp.status_code, media_type=media_type
        )
    if isinstance(last_error, UpstreamHTTPError):
        return Response(
            content=last_error.content,
            status_code=last_error.status_code,
            media_type=last_error.media_type,
        )
    return JSONResponse(
        status_code=502,
        content=error_payload(
            f"Backend request failed: {last_error or 'no backend'}",
            "upstream_error",
            "backend_unavailable",
        ),
    )


async def passthrough_all(
    gateway,
    method: str,
    target: str,
    body: bytes,
    headers: dict,
    roles: tuple[str, ...],
) -> Response:
    async def call(role: str):
        backend = gateway.topology.backend_client(role)
        return await backend.client.request(method, target, content=body, headers=headers)

    results = await asyncio.gather(*(call(role) for role in roles), return_exceptions=True)
    failed = [
        role
        for role, res in zip(roles, results)
        if isinstance(res, Exception) or res.status_code >= 400
    ]
    if failed:
        logger.warning("passthrough %s %s failed on %s", method, target, failed)
        return JSONResponse(
            status_code=502,
            content=error_payload(
                f"Backend passthrough failed on {','.join(failed)}",
                "upstream_error",
                "backend_unavailable",
            ),
        )
    first = results[0]
    return Response(
        content=first.content,
        status_code=first.status_code,
        media_type=first.headers.get("content-type", "application/json"),
    )


async def handle_passthrough(gateway, request: Request) -> Response:
    method = request.method.upper()
    path = request.url.path
    route = gateway.topology.route_passthrough(method, path)
    if not route.supported:
        return JSONResponse(status_code=404, content={"detail": "Not Found"})
    body = await request.body()
    headers = passthrough_headers(gateway, request)
    target = path + (f"?{request.url.query}" if request.url.query else "")
    if route.aggregate == "all":
        return await passthrough_all(gateway, method, target, body, headers, route.backends)
    return await passthrough_first(gateway, method, target, body, headers, route.backends)


def register_passthrough_routes(app: FastAPI, gateway) -> None:
    from ..contracts import PASSTHROUGH_PATHS

    # 显式白名单透传：明确支持的后端原生接口，不做隐式 catch-all。
    def passthrough_endpoint(path_template: str):
        async def endpoint(request: Request):
            return await handle_passthrough(gateway, request)

        endpoint.__name__ = "passthrough_" + path_template.strip("/").replace("/", "_").replace(
            "{rest:path}", "rest"
        )
        return endpoint

    for path, methods in PASSTHROUGH_PATHS.exact_routes():
        app.add_api_route(path, passthrough_endpoint(path), methods=list(methods))
    for prefix, methods in PASSTHROUGH_PATHS.prefix_routes():
        app.add_api_route(
            prefix + "{rest:path}",
            passthrough_endpoint(prefix + "{rest:path}"),
            methods=list(methods),
        )
