"""单实例（聚合）拓扑：一次请求直达单个 vLLM 后端。"""
from __future__ import annotations

import asyncio
import logging
import random
from typing import AsyncIterator, Callable

import httpx

from .. import metrics
from ..backends import Backend, ReadinessMonitor
from ..config import GatewayConfig
from ..contracts import (
    PASSTHROUGH_PATHS,
    BackendUnavailable,
    PassthroughRoute,
    RequestContext,
    UpstreamHTTPError,
    auth_headers,
)
from ..sse import OutputEvent, aclose_quietly, iter_output_events

logger = logging.getLogger("gateway.topology.single")


class SingleTopology:
    name = "single"

    def __init__(
        self,
        cfg: GatewayConfig,
        host: str,
        port: int,
        client: httpx.AsyncClient | None = None,
        *,
        sleep_fn: Callable[[float], object] | None = None,
        random_fn: Callable[[], float] | None = None,
    ) -> None:
        self.cfg = cfg
        self.metrics = metrics.Metrics(cfg.metrics_enabled)
        self.backend = Backend(
            "single", host, port, client=client, display_name="Single", cfg=cfg
        )
        self._sleep = sleep_fn or asyncio.sleep
        self._random = random_fn or random.random
        self.monitor = ReadinessMonitor(
            {"single": self.backend},
            cfg.backend_check_interval,
            cfg=cfg,
            on_ready_change=self.metrics.set_backend_ready,
        )

    def backend_readiness(self) -> dict[str, bool]:
        return self.monitor.snapshot()

    def is_ready(self) -> bool:
        return self.monitor.all_ready

    def healthcheck_fields(self) -> dict:
        ready = self.monitor.ready["single"]
        return {"ready_single": ready, "single_instances": 1}

    def backend_client(self, role: str) -> Backend:
        if role != "single":
            raise KeyError(role)
        return self.backend

    async def start(self) -> None:
        self.monitor.start()

    async def close(self) -> None:
        await self.monitor.stop()
        await self.backend.aclose()

    async def stream_single_response(
        self, api: str, req_data: dict, request_id: str
    ) -> AsyncIterator[bytes]:
        """单后端流式请求；首个 chunk 发出前允许按配置重试。"""
        max_attempts = max(1, self.cfg.max_retries)
        headers = auth_headers(request_id, self.cfg.openai_api_key)
        for attempt in range(1, max_attempts + 1):
            first_chunk_sent = False
            try:
                request = self.backend.client.build_request(
                    "POST", f"/v1{api}", json=req_data, headers=headers
                )
                response = await self.backend.client.send(request, stream=True)
            except httpx.RequestError as exc:
                if attempt == max_attempts:
                    raise BackendUnavailable(f"Single backend request to {api} failed: {exc}") from exc
                logger.warning(
                    "req=%s single attempt %d failed: %s", request_id, attempt, exc
                )
            else:
                try:
                    if response.status_code >= 400:
                        content = await response.aread()
                        media_type = response.headers.get("content-type", "application/json")
                        if response.status_code == 400 or attempt == max_attempts:
                            raise UpstreamHTTPError(
                                response.status_code, content, media_type=media_type
                            )
                        logger.warning(
                            "req=%s single attempt %d failed: HTTP %d",
                            request_id,
                            attempt,
                            response.status_code,
                        )
                    else:
                        try:
                            async for chunk in response.aiter_bytes():
                                first_chunk_sent = True
                                yield chunk
                            return
                        except httpx.RequestError as exc:
                            if first_chunk_sent:
                                logger.error(
                                    "req=%s single stream interrupted after sending: %s",
                                    request_id,
                                    exc,
                                )
                                raise
                            if attempt == max_attempts:
                                raise
                            logger.warning(
                                "req=%s single attempt %d failed: %s", request_id, attempt, exc
                            )
                finally:
                    await response.aclose()
            delay = self.cfg.retry_delay * (2 ** (attempt - 1))
            await self._sleep(delay * (0.5 + self._random() * 0.5))

    async def open_generation(
        self, api: str, payload: dict, ctx: RequestContext
    ) -> AsyncIterator[OutputEvent]:
        req_data = dict(payload)
        ctx.phase = "waiting_first_token"
        if ctx.capture is not None:
            req_data["return_token_ids"] = True
        gen = self.stream_single_response(api, req_data, ctx.request_id)
        try:
            first = await gen.__anext__()
        except StopAsyncIteration:
            first = b""
        except UpstreamHTTPError:
            await aclose_quietly(gen)
            raise
        except BackendUnavailable:
            await aclose_quietly(gen)
            raise
        except Exception:
            await aclose_quietly(gen)
            raise

        async def replay() -> AsyncIterator[bytes]:
            try:
                if first:
                    yield first
                async for chunk in gen:
                    yield chunk
            finally:
                await aclose_quietly(gen)

        return iter_output_events(replay(), ctx.stream)

    async def fetch_models(self, request_id: str) -> bytes:
        try:
            resp = await self.backend.client.get(
                "/v1/models",
                headers=auth_headers(request_id, self.cfg.openai_api_key),
                timeout=3.0,
            )
            resp.raise_for_status()
            return resp.content
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            logger.warning("GET /models from single failed: %s", exc)
            raise BackendUnavailable("Single backend failed to serve /v1/models") from exc

    async def reset_prefix_cache(self, params: dict) -> list[str]:
        failed: list[str] = []
        try:
            resp = await self.backend.client.post(
                "/reset_prefix_cache", params=params, timeout=10.0
            )
            resp.raise_for_status()
        except Exception as exc:
            logger.error("reset_prefix_cache failed for %s: %s", self.backend.host, exc)
            failed.append(self.backend.host)
        return failed

    def route_passthrough(self, method: str, path: str) -> PassthroughRoute:
        if not PASSTHROUGH_PATHS.allows(method, path):
            return PassthroughRoute()
        return PassthroughRoute(backends=("single",), aggregate="first")
