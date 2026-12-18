"""统一推理网关：对外接口契约、请求生命周期、监控接口与响应中继。"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.requests import ClientDisconnect

from . import metrics
from .capture import TokenCapture, maybe_record_repetition
from .config import GatewayConfig
from .contracts import (
    BackendUnavailable,
    RequestContext,
    Topology,
    UpstreamHTTPError,
    next_req_id,
)
from .monitor import RequestRegistry
from .request import (
    error_payload as _error_payload,
    is_hidden_usage_chunk,
    observe_chunk,
    prepare_forward_payload,
    relay_events,
    rid_headers as _rid_headers,
)
from .routes import register_routes
from .routes import monitor as monitor_routes
from .routes import passthrough as passthrough_routes
from .spool import SqliteSpool, SpoolWriter
from .sse import OutputEvent, encode_response_chunk, loads as json_loads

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
        register_routes(app, self)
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

    # ---- 监控接口（实现见 routes/monitor.py）---------------------------------
    def _monitor_guard(self, request: Request) -> Response | None:
        return monitor_routes.monitor_guard(self, request)

    def handle_monitor_active(self, request: Request) -> Response:
        return monitor_routes.handle_monitor_active(self, request)

    def handle_monitor_stats(self, request: Request) -> Response:
        return monitor_routes.handle_monitor_stats(self, request)

    def handle_monitor_requests(self, request: Request) -> Response:
        return monitor_routes.handle_monitor_requests(self, request)

    def handle_monitor_request(self, request: Request, request_id: str) -> Response:
        return monitor_routes.handle_monitor_request(self, request, request_id)

    def handle_monitor_events(self, request: Request) -> Response:
        return monitor_routes.handle_monitor_events(self, request)

    def handle_monitor_backends(self, request: Request) -> Response:
        return monitor_routes.handle_monitor_backends(self, request)

    async def handle_monitor_vllm_metrics(self, request: Request, role: str) -> Response:
        return await monitor_routes.handle_monitor_vllm_metrics(self, request, role)

    # ---- 透传接口（实现见 routes/passthrough.py）-------------------------------
    def _passthrough_headers(self, request: Request) -> dict[str, str]:
        return passthrough_routes.passthrough_headers(self, request)

    async def handle_passthrough(self, request: Request) -> Response:
        return await passthrough_routes.handle_passthrough(self, request)

    async def _passthrough_first(
        self, method: str, target: str, body: bytes, headers: dict, roles: tuple[str, ...]
    ) -> Response:
        return await passthrough_routes.passthrough_first(
            self, method, target, body, headers, roles
        )

    async def _passthrough_all(
        self, method: str, target: str, body: bytes, headers: dict, roles: tuple[str, ...]
    ) -> Response:
        return await passthrough_routes.passthrough_all(
            self, method, target, body, headers, roles
        )

    # ---- 生成请求 -----------------------------------------------------------
    @staticmethod
    def _prepare_forward_payload(
        payload: dict, stream_flag: bool, ctx: RequestContext
    ) -> dict:
        return prepare_forward_payload(payload, stream_flag, ctx)

    @staticmethod
    def _is_hidden_usage_chunk(ctx: RequestContext, obj: dict) -> bool:
        return is_hidden_usage_chunk(ctx, obj)

    @staticmethod
    def _observe_chunk(ctx: RequestContext, obj: dict) -> None:
        observe_chunk(ctx, obj)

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
        async for chunk in relay_events(events, ctx):
            yield chunk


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
