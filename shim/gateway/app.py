"""统一推理网关：对外接口契约、请求生命周期、监控接口与响应中继。"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from functools import wraps
from typing import AsyncIterator

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.requests import ClientDisconnect

from . import metrics
from .capture import TokenCapture, maybe_record_repetition
from .config import GatewayConfig
from .contracts import (
    PASSTHROUGH_PATHS,
    BackendUnavailable,
    RequestContext,
    Topology,
    UpstreamHTTPError,
    next_req_id,
)
from .monitor import RequestRegistry
from .spool import SqliteSpool, SpoolWriter
from .sse import (
    OutputEvent,
    aclose_quietly,
    encode_response_chunk,
    loads as json_loads,
    strip_debug_fields,
)

logger = logging.getLogger("gateway")


def setup_logging(log_level: str, log_file: str = "/tmp/pd_proxy.log") -> None:
    """双写: 日志文件 + stdout (容器 runtime 捕获 stdout -> docker logs)."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(fmt)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    root.addHandler(file_handler)
    root.addHandler(stream_handler)
    root.setLevel(logging.WARNING)
    logging.getLogger("gateway").setLevel(getattr(logging, log_level.upper()))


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


def _error_payload(message: str, error_type: str, code: str) -> dict:
    return {"error": {"message": message, "type": error_type, "code": code}}


def _rid_headers(request_id: str) -> dict[str, str]:
    return {"X-Request-Id": request_id}


def _sse_event_bytes(event: dict) -> bytes:
    data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
    return (
        f"id: {event.get('seq')}\n"
        f"event: {event.get('event')}\n"
        f"data: {data}\n\n"
    ).encode("utf-8")


class Gateway:
    def __init__(self, topology: Topology, cfg: GatewayConfig) -> None:
        self.topology = topology
        self.cfg = cfg
        self.metrics = metrics.Metrics(cfg.metrics_enabled)
        self.active_requests = 0
        self.total_requests = 0
        self.registry = RequestRegistry(
            topology.name, on_completed=self._on_completed_event, cfg=cfg
        )
        self._spool: SqliteSpool | None = None
        self._spool_writer: SpoolWriter | None = None

    def _on_completed_event(self, event: dict) -> None:
        writer = self._spool_writer
        if writer is not None and not writer.enqueue(event):
            self.registry.sink_dropped += 1

    # ---- 生命周期 -----------------------------------------------------------
    def build_app(self) -> FastAPI:
        @asynccontextmanager
        async def lifespan(_app: FastAPI):
            self.metrics.set_inflight(0)
            self.metrics.set_active_requests(self.topology.name, 0)
            for role in self.topology.backend_readiness():
                self.metrics.set_backend_ready(role, False)
            await self.topology.start()
            if self.cfg.monitor_spool_dir:
                spool_path = os.path.join(self.cfg.monitor_spool_dir, "spool.db")
                spool = SqliteSpool(spool_path, cfg=self.cfg)
                writer = SpoolWriter(spool, cfg=self.cfg)
                writer.start()
                self._spool = spool
                self._spool_writer = writer
                logger.info("monitor spool enabled: %s", spool_path)
            logger.info(
                "gateway up; mode=%s active_requests=%d", self.topology.name, self.active_requests
            )
            try:
                yield
            finally:
                if self._spool_writer is not None:
                    try:
                        await self._spool_writer.stop()
                    finally:
                        self._spool_writer = None
                if self._spool is not None:
                    try:
                        await asyncio.to_thread(self._spool.close)
                    finally:
                        self._spool = None
                await self.topology.close()

        app = FastAPI(lifespan=lifespan)

        @app.post("/v1/completions")
        @with_cancellation
        async def handle_completions(request: Request):
            return await self.handle_generation("/completions", request)

        @app.post("/v1/chat/completions")
        @with_cancellation
        async def handle_chat_completions(request: Request):
            return await self.handle_generation("/chat/completions", request)

        @app.get("/v1/models")
        async def handle_models(request: Request):
            return await self.handle_models(request)

        @app.get("/healthcheck")
        @app.get("/health")
        async def handle_health():
            return self.build_health_response()

        @app.get("/metrics")
        async def handle_metrics():
            rendered = self.metrics.render()
            if rendered is None:
                return JSONResponse(status_code=404, content={"error": "metrics disabled"})
            payload, content_type = rendered
            return Response(content=payload, media_type=content_type)

        @app.post("/reset_prefix_cache")
        async def handle_reset_prefix_cache(request: Request):
            return await self.handle_reset_prefix_cache(request)

        # ---- 只读监控接口 ---------------------------------------------------
        @app.get("/monitor/active")
        async def monitor_active(request: Request):
            return self.handle_monitor_active(request)

        @app.get("/monitor/stats")
        async def monitor_stats(request: Request):
            return self.handle_monitor_stats(request)

        @app.get("/monitor/requests")
        async def monitor_requests(request: Request):
            return self.handle_monitor_requests(request)

        @app.get("/monitor/requests/{request_id}")
        async def monitor_request(request: Request, request_id: str):
            return self.handle_monitor_request(request, request_id)

        @app.get("/monitor/events")
        async def monitor_events(request: Request):
            return self.handle_monitor_events(request)

        @app.get("/monitor/backends")
        async def monitor_backends(request: Request):
            return self.handle_monitor_backends(request)

        @app.get("/monitor/vllm/{role}/metrics")
        async def monitor_vllm_metrics(request: Request, role: str):
            return await self.handle_monitor_vllm_metrics(request, role)

        # 显式白名单透传：明确支持的后端原生接口，不做隐式 catch-all。
        def passthrough_endpoint(path_template: str):
            async def endpoint(request: Request):
                return await self.handle_passthrough(request)

            endpoint.__name__ = "passthrough_" + path_template.strip("/").replace("/", "_").replace(
                "{rest:path}", "rest"
            )
            return endpoint

        for path, methods in PASSTHROUGH_PATHS.exact_routes():
            app.add_api_route(path, passthrough_endpoint(path), methods=list(methods))
        for prefix, methods in PASSTHROUGH_PATHS.prefix_routes():
            app.add_api_route(
                prefix + "{rest:path}", passthrough_endpoint(prefix + "{rest:path}"), methods=list(methods)
            )

        return app

    # ---- 健康/管理接口 ------------------------------------------------------
    def build_health_response(self) -> JSONResponse:
        readiness = self.topology.backend_readiness()
        ready = self.topology.is_ready()
        payload = {
            "status": "ok" if ready else "degraded",
            "mode": self.topology.name,
            "backends": readiness,
            "active_requests": self.active_requests,
            "total_requests": self.total_requests,
        }
        payload.update(self.topology.healthcheck_fields())
        return JSONResponse(status_code=200 if ready else 503, content=payload)

    async def handle_models(self, request: Request) -> Response:
        request_id = next_req_id()
        try:
            content = await self.topology.fetch_models(request_id)
            return Response(content=content, media_type="application/json")
        except BackendUnavailable:
            return JSONResponse(
                status_code=503,
                content={"error": "All backend instances failed to serve /v1/models"},
            )

    async def handle_reset_prefix_cache(self, request: Request) -> Response:
        if self.cfg.reset_token:
            if request.headers.get("authorization", "") != f"Bearer {self.cfg.reset_token}":
                return JSONResponse(status_code=401, content={"error": "unauthorized"})
        params = dict(request.query_params)
        failures = await self.topology.reset_prefix_cache(params)
        if failures:
            return JSONResponse(status_code=500, content={"failed": failures})
        return Response(status_code=200)

    # ---- 监控接口 -----------------------------------------------------------
    def _monitor_guard(self, request: Request) -> Response | None:
        if not self.cfg.monitor_enabled:
            return JSONResponse(status_code=404, content={"detail": "Not Found"})
        if self.cfg.monitor_token:
            if request.headers.get("authorization", "") != f"Bearer {self.cfg.monitor_token}":
                return JSONResponse(status_code=401, content={"error": "unauthorized"})
        return None

    def handle_monitor_active(self, request: Request) -> Response:
        denied = self._monitor_guard(request)
        if denied is not None:
            return denied
        items = self.registry.active_snapshot()
        by_api: dict[str, int] = {}
        for item in items:
            by_api[item["api"]] = by_api.get(item["api"], 0) + 1
        return JSONResponse(
            {
                "now": round(time.time(), 6),
                "instance_id": self.registry.instance_id,
                "mode": self.topology.name,
                "count": len(items),
                "by_api": by_api,
                "requests": items,
            }
        )

    def handle_monitor_stats(self, request: Request) -> Response:
        denied = self._monitor_guard(request)
        if denied is not None:
            return denied
        payload = {
            "mode": self.topology.name,
            "registry": self.registry.stats(),
            "backends": self.topology.backend_readiness(),
        }
        if self._spool is not None:
            payload["spool"] = self._spool.stats()
            if self._spool_writer is not None:
                payload["spool"].update(self._spool_writer.stats())
        return JSONResponse(payload)

    def handle_monitor_requests(self, request: Request) -> Response:
        denied = self._monitor_guard(request)
        if denied is not None:
            return denied
        raw_limit = request.query_params.get("limit", "100")
        try:
            limit = int(raw_limit)
        except ValueError:
            return JSONResponse(status_code=400, content={"error": "limit 必须是正整数"})
        if limit <= 0:
            return JSONResponse(status_code=400, content={"error": "limit 必须是正整数"})
        limit = min(limit, max(1, self.cfg.monitor_history_size))
        items = self.registry.recent(limit)
        return JSONResponse(
            {"mode": self.topology.name, "count": len(items), "requests": items}
        )

    def handle_monitor_request(self, request: Request, request_id: str) -> Response:
        denied = self._monitor_guard(request)
        if denied is not None:
            return denied
        record = self.registry.get(request_id)
        if record is None:
            return JSONResponse(status_code=404, content={"error": "request not found"})
        return JSONResponse(record)

    def handle_monitor_events(self, request: Request) -> Response:
        denied = self._monitor_guard(request)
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
        queue = self.registry.subscribe()
        backlog = self.registry.events_since(since_seq) if since_seq is not None else []

        async def event_stream() -> AsyncIterator[bytes]:
            try:
                for event in backlog:
                    yield _sse_event_bytes(event)
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        yield b": keepalive\n\n"
                        continue
                    yield _sse_event_bytes(event)
            finally:
                self.registry.unsubscribe(queue)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream; charset=utf-8",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    def handle_monitor_backends(self, request: Request) -> Response:
        denied = self._monitor_guard(request)
        if denied is not None:
            return denied
        readiness = self.topology.backend_readiness()
        backends = []
        for role, ready in readiness.items():
            backend = self.topology.backend_client(role)
            backends.append(
                {
                    "role": role,
                    "host": backend.host,
                    "port": backend.port,
                    "ready": bool(ready),
                    "metrics_path": f"/monitor/vllm/{role}/metrics",
                }
            )
        return JSONResponse(
            {"mode": self.topology.name, "backends": backends}
        )

    async def handle_monitor_vllm_metrics(self, request: Request, role: str) -> Response:
        denied = self._monitor_guard(request)
        if denied is not None:
            return denied
        readiness = self.topology.backend_readiness()
        if role not in readiness:
            return JSONResponse(status_code=404, content={"error": f"unknown backend role: {role}"})
        backend = self.topology.backend_client(role)
        try:
            resp = await backend.client.get("/metrics", timeout=3.0)
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            return JSONResponse(
                status_code=502,
                content=_error_payload(
                    f"Failed to fetch vLLM metrics from {role}: {exc}",
                    "upstream_error",
                    "backend_unavailable",
                ),
            )
        if resp.status_code >= 400:
            return JSONResponse(
                status_code=502,
                content=_error_payload(
                    f"vLLM metrics from {role} returned HTTP {resp.status_code}",
                    "upstream_error",
                    "backend_unavailable",
                ),
            )
        return Response(
            content=resp.content,
            media_type=resp.headers.get("content-type", "text/plain; version=0.0.4; charset=utf-8"),
        )

    # ---- 透传接口 -----------------------------------------------------------
    def _passthrough_headers(self, request: Request) -> dict[str, str]:
        hop_by_hop = {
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
        headers = {
            key: value
            for key, value in request.headers.items()
            if key.lower() not in hop_by_hop
        }
        api_key = self.cfg.openai_api_key
        if api_key and "authorization" not in {k.lower() for k in headers}:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    async def handle_passthrough(self, request: Request) -> Response:
        method = request.method.upper()
        path = request.url.path
        route = self.topology.route_passthrough(method, path)
        if not route.supported:
            return JSONResponse(status_code=404, content={"detail": "Not Found"})
        body = await request.body()
        headers = self._passthrough_headers(request)
        target = path + (f"?{request.url.query}" if request.url.query else "")
        if route.aggregate == "all":
            return await self._passthrough_all(method, target, body, headers, route.backends)
        return await self._passthrough_first(method, target, body, headers, route.backends)

    async def _passthrough_first(
        self, method: str, target: str, body: bytes, headers: dict, roles: tuple[str, ...]
    ) -> Response:
        last_error: Exception | None = None
        for role in roles:
            backend = self.topology.backend_client(role)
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
            content=_error_payload(
                f"Backend request failed: {last_error or 'no backend'}", "upstream_error", "backend_unavailable"
            ),
        )

    async def _passthrough_all(
        self, method: str, target: str, body: bytes, headers: dict, roles: tuple[str, ...]
    ) -> Response:
        async def call(role: str):
            backend = self.topology.backend_client(role)
            return await backend.client.request(method, target, content=body, headers=headers)

        results = await asyncio.gather(*(call(role) for role in roles), return_exceptions=True)
        failed = [role for role, res in zip(roles, results) if isinstance(res, Exception) or res.status_code >= 400]
        if failed:
            logger.warning("passthrough %s %s failed on %s", method, target, failed)
            return JSONResponse(
                status_code=502,
                content=_error_payload(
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

    # ---- 生成请求 -----------------------------------------------------------
    @staticmethod
    def _prepare_forward_payload(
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

    @staticmethod
    def _is_hidden_usage_chunk(ctx: RequestContext, obj: dict) -> bool:
        return (
            ctx.stream
            and ctx.injected_usage
            and not ctx.client_requested_usage
            and not obj.get("choices")
            and isinstance(obj.get("usage"), dict)
        )

    async def handle_generation(self, api: str, request: Request):
        if not self.topology.is_ready():
            logger.warning(
                "%s rejected: backends not ready (%s)", api, self.topology.backend_readiness()
            )
            self.metrics.observe_request(api, False, 503, 0.0)
            return JSONResponse(
                status_code=503,
                content=_error_payload(
                    "Inference backends are starting; retry shortly",
                    "server_error",
                    "backends_not_ready",
                ),
            )
        if self.cfg.max_inflight > 0 and self.active_requests >= self.cfg.max_inflight:
            logger.warning(
                "%s rejected: inflight %d >= limit %d",
                api,
                self.active_requests,
                self.cfg.max_inflight,
            )
            self.metrics.observe_request(api, False, 429, 0.0)
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": "1"},
                content=_error_payload(
                    f"Proxy inflight limit ({self.cfg.max_inflight}) reached; retry shortly",
                    "rate_limit_error",
                    "too_many_requests",
                ),
            )
        try:
            req_body = await request.body()
        except ClientDisconnect:
            return Response(status_code=499)
        if self.cfg.max_body_bytes > 0 and len(req_body) > self.cfg.max_body_bytes:
            return JSONResponse(
                status_code=413,
                content=_error_payload(
                    f"Request body exceeds {self.cfg.max_body_bytes} bytes",
                    "invalid_request_error",
                    "body_too_large",
                ),
            )
        try:
            req_data = json_loads(req_body)
        except (ValueError, TypeError):
            return JSONResponse(
                status_code=400,
                content=_error_payload(
                    "Request body is not valid JSON", "invalid_request_error", "invalid_json"
                ),
            )
        if not isinstance(req_data, dict):
            return JSONResponse(
                status_code=400,
                content=_error_payload(
                    "Request body must be a JSON object", "invalid_request_error", "invalid_json"
                ),
            )

        stream_flag = bool(req_data.get("stream", False))
        request_length = len(req_body)
        client_request_id = (request.headers.get("x-request-id") or "").strip()[:200] or None
        request_id = next_req_id()
        self.active_requests += 1
        self.total_requests += 1
        self.metrics.set_inflight(self.active_requests)
        self.metrics.set_active_requests(self.topology.name, self.active_requests)
        request_start = time.time()
        client_ip = (
            (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
            or (request.client.host if request.client else "-")
        )
        logger.info(
            "req=%s ip=%s api=%s stream=%s bytes=%d",
            request_id,
            client_ip,
            api,
            stream_flag,
            request_length,
        )
        capture = (
            TokenCapture(request_id, req_data, stream_flag, cfg=self.cfg)
            if self.cfg.capture_token_ids
            else None
        )
        ctx = RequestContext(
            request_id=request_id,
            api=api,
            stream=stream_flag,
            started_at=request_start,
            client_ip=client_ip,
            request_bytes=request_length,
            original_payload=req_data,
            client_request_id=client_request_id,
            capture=capture,
        )
        self.registry.register(ctx)
        released = False
        response_headers = _rid_headers(request_id)

        async def finalize(
            status_label: str | None = None, error_code: str | None = None
        ) -> None:
            nonlocal released
            if status_label is not None:
                ctx.status_label = status_label
            if error_code is not None:
                ctx.error_code = error_code
            if released:
                return
            released = True
            ctx.phase = "completed"
            self.active_requests = max(0, self.active_requests - 1)
            self.metrics.set_inflight(self.active_requests)
            self.metrics.set_active_requests(self.topology.name, self.active_requests)

            def _finish_observability() -> None:
                if capture is not None:
                    capture.finish(
                        ctx.generated_text,
                        ctx.completion_tokens,
                        ctx.retry_count,
                        ctx.reported_cached_tokens,
                        time.time() - request_start,
                        stream_flag,
                    )
                maybe_record_repetition(
                    request_id,
                    req_data,
                    ctx.generated_text,
                    ctx.completion_tokens,
                    ctx.retry_count,
                    ctx.reported_cached_tokens,
                    cfg=self.cfg,
                )

            # 抓取/结巴检测是同步 CPU+文件 IO，放线程里，别阻塞事件循环。
            try:
                await asyncio.shield(asyncio.to_thread(_finish_observability))
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("req=%s observability flush failed", request_id)

            event = self.registry.complete(ctx)
            try:
                self.metrics.observe_completion(
                    self.topology.name,
                    ctx.prompt_tokens,
                    ctx.completion_tokens,
                    ctx.reported_cached_tokens or None,
                    event.get("cache_hit_ratio"),
                )
            except Exception:
                logger.exception("req=%s monitor metrics update failed", request_id)

            elapsed = time.time() - request_start
            ttft = ctx.ttft
            prefill_elapsed = ctx.prefill_elapsed
            self.metrics.observe_request(
                api, stream_flag, ctx.status_label, elapsed, ttft, prefill_elapsed
            )
            logger.info(
                "req=%s ip=%s api=%s done: stream=%s status=%s tokens=%d retries=%d "
                "reported_cached=%d prefill=%.2fs ttft=%.2fs elapsed=%.2fs",
                request_id,
                client_ip,
                api,
                stream_flag,
                ctx.status_label,
                ctx.completion_tokens,
                ctx.retry_count,
                ctx.reported_cached_tokens,
                prefill_elapsed if prefill_elapsed is not None else 0.0,
                ttft if ttft is not None else -1.0,
                elapsed,
            )

        forward_payload = self._prepare_forward_payload(req_data, stream_flag, ctx)
        try:
            events = await self.topology.open_generation(api, forward_payload, ctx)
        except asyncio.CancelledError:
            await finalize("499", "cancelled")
            logger.warning("req=%s client cancelled; releasing", request_id)
            raise
        except UpstreamHTTPError as exc:
            await finalize(str(exc.status_code), f"upstream_http_{exc.status_code}")
            return Response(
                content=exc.content,
                status_code=exc.status_code,
                media_type=exc.media_type,
                headers=response_headers,
            )
        except BackendUnavailable as exc:
            await finalize("502", exc.code)
            return JSONResponse(
                status_code=502,
                headers=response_headers,
                content=_error_payload(exc.message, "upstream_error", exc.code),
            )
        except Exception:
            logger.exception("req=%s upstream open failed", request_id)
            await finalize("500", "internal_error")
            return JSONResponse(
                status_code=500,
                headers=response_headers,
                content=_error_payload("Internal gateway error", "server_error", "internal_error"),
            )

        if not stream_flag:
            try:
                body = b"".join([chunk async for chunk in self._relay(events, ctx)])
            except asyncio.CancelledError:
                await finalize("499", "cancelled")
                logger.warning("req=%s client cancelled; releasing", request_id)
                raise
            except Exception:
                logger.exception("req=%s non-stream generation failed", request_id)
                await finalize("502", "stream_failed")
                return JSONResponse(
                    status_code=502,
                    headers=response_headers,
                    content=_error_payload(
                        "Upstream stream failed before completion", "upstream_error", "stream_failed"
                    ),
                )
            if not body:
                await finalize("502", "empty_upstream_response")
                return JSONResponse(
                    status_code=502,
                    headers=response_headers,
                    content=_error_payload(
                        "Upstream backend returned an empty response",
                        "upstream_error",
                        "empty_upstream_response",
                    ),
                )
            await finalize("200")
            return Response(content=body, media_type="application/json", headers=response_headers)

        async def stream_body() -> AsyncIterator[bytes]:
            try:
                async for chunk in self._relay(events, ctx):
                    yield chunk
            except asyncio.CancelledError:
                ctx.status_label = "499"
                ctx.error_code = "cancelled"
                logger.warning("req=%s client cancelled; releasing", request_id)
                raise
            except Exception as exc:
                ctx.status_label = "502"
                ctx.error_code = "stream_failed"
                logger.exception("req=%s upstream stream error", request_id)
                yield encode_response_chunk(
                    _error_payload(f"Upstream stream failed: {exc}", "upstream_error", "stream_failed"),
                    True,
                )
                raise
            finally:
                await finalize()

        return StreamingResponse(
            stream_body(),
            media_type="text/event-stream; charset=utf-8",
            headers=response_headers,
        )

    async def _relay(
        self, events: AsyncIterator[OutputEvent], ctx: RequestContext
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
                self._observe_chunk(ctx, obj)
                if self._is_hidden_usage_chunk(ctx, obj):
                    continue
                yield encode_response_chunk(obj, ctx.stream)
        finally:
            await aclose_quietly(events)

    @staticmethod
    def _observe_chunk(ctx: RequestContext, obj: dict) -> None:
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


def create_app(topology: Topology, cfg: GatewayConfig) -> FastAPI:
    return Gateway(topology, cfg).build_app()


def main(topology: Topology, cfg: GatewayConfig) -> None:
    setup_logging(cfg.log_level, cfg.lb_proxy_log_file)
    # 关掉 uvicorn 的 access log：/healthcheck 每 5-15 秒一次会把日志刷满，
    # 真正的请求生命周期日志由 gateway logger 输出（req=... prefill=... ttft=...）。
    # graceful shutdown：滚动重启时给在途请求最多 30s 收尾。
    uvicorn.run(
        create_app(topology, cfg),
        host=cfg.host,
        port=cfg.port,
        access_log=False,
        timeout_graceful_shutdown=30,
        timeout_keep_alive=30,
        backlog=2048,
    )
