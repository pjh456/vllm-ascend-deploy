"""Prometheus 指标（可选，镜像自带 prometheus_client；缺失时自动降级为 no-op）。

只暴露低基数标签：api / stream / status / backend。压测时用 :port/metrics 直接看
inflight、TTFT、prefill 和错误率，不必再翻 docker logs。
"""
from __future__ import annotations

import logging

from . import config

logger = logging.getLogger("gateway.metrics")

try:  # pragma: no cover - 部署镜像里有，本地/精简镜像可能没有
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        Counter,
        Gauge,
        Histogram,
        generate_latest,
    )

    _AVAILABLE = True
except ImportError:  # pragma: no cover - 本地/精简镜像可能没有
    _AVAILABLE = False
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"


class _NoopMetric:
    def labels(self, *args, **kwargs):
        return self

    def inc(self, *_args, **_kwargs) -> None:
        return None

    def observe(self, *_args, **_kwargs) -> None:
        return None

    def set(self, *_args, **_kwargs) -> None:
        return None


_BUCKETS = (
    0.01,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0,
    30.0,
    60.0,
    120.0,
    300.0,
    600.0,
    1800.0,
)

if _AVAILABLE:
    REQUESTS = Counter(
        "pd_proxy_requests_total",
        "Proxy requests by api/stream/status",
        ["api", "stream", "status"],
    )
    REQUEST_SECONDS = Histogram(
        "pd_proxy_request_seconds",
        "End-to-end proxy request duration",
        ["api"],
        buckets=_BUCKETS,
    )
    TTFT_SECONDS = Histogram(
        "pd_proxy_ttft_seconds",
        "Time from request start to first decode chunk",
        ["api"],
        buckets=_BUCKETS,
    )
    PREFILL_SECONDS = Histogram(
        "pd_proxy_prefill_seconds",
        "Prefill phase duration",
        ["api"],
        buckets=_BUCKETS,
    )
    INFLIGHT = Gauge("pd_proxy_inflight_requests", "Requests currently held by the proxy")
    BACKEND_READY = Gauge(
        "pd_proxy_backend_ready", "Backend readiness (1 ready, 0 down)", ["backend"]
    )
    ACTIVE_REQUESTS = Gauge(
        "gateway_active_requests", "Active generation requests", ["mode"]
    )
    PROMPT_TOKENS = Counter(
        "gateway_prompt_tokens_total", "Prompt tokens reported by backends", ["mode"]
    )
    COMPLETION_TOKENS = Counter(
        "gateway_completion_tokens_total", "Completion tokens reported by backends", ["mode"]
    )
    CACHED_TOKENS = Counter(
        "gateway_cached_tokens_total", "Cached prompt tokens reported by backends", ["mode"]
    )
    CACHE_HIT_RATIO = Histogram(
        "gateway_cache_hit_ratio",
        "Cache hit ratio cached_tokens / prompt_tokens",
        ["mode"],
        buckets=(0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
    )
else:  # pragma: no cover
    REQUESTS = _NoopMetric()
    REQUEST_SECONDS = _NoopMetric()
    TTFT_SECONDS = _NoopMetric()
    PREFILL_SECONDS = _NoopMetric()
    INFLIGHT = _NoopMetric()
    BACKEND_READY = _NoopMetric()
    ACTIVE_REQUESTS = _NoopMetric()
    PROMPT_TOKENS = _NoopMetric()
    COMPLETION_TOKENS = _NoopMetric()
    CACHED_TOKENS = _NoopMetric()
    CACHE_HIT_RATIO = _NoopMetric()


def observe_request(
    api: str,
    stream: bool,
    status: str | int,
    elapsed: float | None = None,
    ttft: float | None = None,
    prefill: float | None = None,
) -> None:
    if not config.METRICS_ENABLED:
        return
    REQUESTS.labels(api, "true" if stream else "false", str(status)).inc()
    if elapsed is not None:
        REQUEST_SECONDS.labels(api).observe(elapsed)
    if ttft is not None and ttft >= 0:
        TTFT_SECONDS.labels(api).observe(ttft)
    if prefill is not None and prefill >= 0:
        PREFILL_SECONDS.labels(api).observe(prefill)


def set_inflight(count: int) -> None:
    if config.METRICS_ENABLED:
        INFLIGHT.set(count)


def set_backend_ready(backend: str, ready: bool) -> None:
    if config.METRICS_ENABLED:
        BACKEND_READY.labels(backend).set(1 if ready else 0)


def render() -> tuple[bytes, str] | None:
    if not config.METRICS_ENABLED or not _AVAILABLE:
        return None
    try:
        return generate_latest(), CONTENT_TYPE_LATEST
    except Exception:  # pragma: no cover - 指标异常不能拖垮代理
        logger.exception("failed to render metrics")
        return None


def set_active_requests(mode: str, count: int) -> None:
    if config.METRICS_ENABLED:
        ACTIVE_REQUESTS.labels(mode).set(count)


def observe_completion(
    mode: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    cached_tokens: int | None,
    cache_hit_ratio: float | None,
) -> None:
    if not config.METRICS_ENABLED:
        return
    if prompt_tokens:
        PROMPT_TOKENS.labels(mode).inc(prompt_tokens)
    if completion_tokens:
        COMPLETION_TOKENS.labels(mode).inc(completion_tokens)
    if cached_tokens:
        CACHED_TOKENS.labels(mode).inc(cached_tokens)
    if cache_hit_ratio is not None:
        CACHE_HIT_RATIO.labels(mode).observe(cache_hit_ratio)
