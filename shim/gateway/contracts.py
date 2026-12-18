"""Gateway 与拓扑适配器之间的稳定契约。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, AsyncIterator, Protocol

from .sse import OutputEvent

if TYPE_CHECKING:  # pragma: no cover
    from .capture import _TokenCapture


@dataclass
class RequestContext:
    """单次生成请求的生命周期与观测状态。

    后续监控层可在这里扩展活跃请求登记、按 request_id 跟踪、长度/耗时导出等，
    不需要侵入各拓扑实现。
    """

    request_id: str
    api: str
    stream: bool
    started_at: float
    client_ip: str
    request_bytes: int
    original_payload: dict
    client_request_id: str | None = None
    capture: "_TokenCapture | None" = None
    phase: str = "pending"
    prefill_done_at: float | None = None
    first_chunk_at: float | None = None
    first_content_at: float | None = None
    chunks: int = 0
    completion_tokens: int = 0
    prompt_tokens: int | None = None
    retry_count: int = 0
    reported_cached_tokens: int = 0
    cached_tokens_reported: bool = False
    generated_text: str = ""
    output_chars: int = 0
    prompt_chars: int = 0
    status_label: str = "200"
    error_code: str | None = None
    client_requested_usage: bool = False
    injected_usage: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def ttft(self) -> float | None:
        if self.stream and self.first_chunk_at is not None:
            return self.first_chunk_at - self.started_at
        return None

    @property
    def prefill_elapsed(self) -> float | None:
        if self.prefill_done_at is not None:
            return self.prefill_done_at - self.started_at
        return None


class UpstreamHTTPError(Exception):
    """上游返回了非 2xx HTTP 响应，需要把原始状态码/响应体透传给客户端。"""

    def __init__(self, status_code: int, content: bytes, media_type: str = "application/json"):
        super().__init__(f"upstream HTTP {status_code}")
        self.status_code = status_code
        self.content = content
        self.media_type = media_type


class BackendUnavailable(Exception):
    """上游连接失败/不可用；gateway 统一转换为标准 502。"""

    def __init__(self, message: str, code: str = "backend_unavailable"):
        super().__init__(message)
        self.message = message
        self.code = code



class PassthroughPaths:
    """显式允许透传给后端的 vLLM 原生接口白名单。

    生成接口与 gateway 自有接口（/health、/healthcheck、/metrics）不在此列。
    不在白名单内的路径统一 404，不做隐式 catch-all 反向代理。
    """

    _EXACT = {
        "/tokenize": ("POST",),
        "/detokenize": ("POST",),
        "/start_profile": ("POST",),
        "/stop_profile": ("POST",),
        "/pooling": ("POST",),
        "/score": ("POST",),
        "/v1/score": ("POST",),
        "/v1/rerank": ("POST",),
        "/v1/embeddings": ("POST",),
        "/v1/responses": ("POST",),
        "/v1/messages": ("POST",),
    }
    _PREFIXES = (
        ("/v1/models/", ("GET",)),
    )

    @classmethod
    def allows(cls, method: str, path: str) -> bool:
        method = method.upper()
        methods = cls._EXACT.get(path)
        if methods and method in methods:
            return True
        return any(path.startswith(prefix) and method in methods for prefix, methods in cls._PREFIXES)

    @classmethod
    def exact_routes(cls):
        return tuple(cls._EXACT.items())

    @classmethod
    def prefix_routes(cls):
        return tuple(cls._PREFIXES)


PASSTHROUGH_PATHS = PassthroughPaths()

@dataclass(frozen=True)
class PassthroughRoute:
    """非生成接口的显式路由决策。"""

    backends: tuple[str, ...] = ()
    aggregate: str = "first"  # "first": 依次尝试；"all": 全部下发

    @property
    def supported(self) -> bool:
        return bool(self.backends)


class Topology(Protocol):
    """部署拓扑适配器协议。

    gateway 只依赖这个协议；PD 两跳、单实例一跳等差异全部封装在实现内。
    """

    name: str

    async def start(self) -> None: ...

    async def close(self) -> None: ...

    def backend_readiness(self) -> dict[str, bool]: ...

    def is_ready(self) -> bool: ...

    def healthcheck_fields(self) -> dict: ...

    async def open_generation(
        self, api: str, payload: dict, ctx: RequestContext
    ) -> AsyncIterator[OutputEvent]:
        """执行该拓扑的生成请求，返回客户端可见 OutputEvent 流。

        必须在返回前完成上游状态码校验；上游非 2xx 抛 UpstreamHTTPError，
        连接失败抛 BackendUnavailable。
        """
        ...

    async def fetch_models(self, request_id: str) -> bytes: ...

    async def reset_prefix_cache(self, params: dict) -> list[str]: ...

    def route_passthrough(self, method: str, path: str) -> PassthroughRoute: ...

    def backend_client(self, role: str): ...


def auth_headers(request_id: str) -> dict[str, str]:
    import os

    headers = {"X-Request-Id": request_id}
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def next_req_id() -> str:
    import uuid

    return str(uuid.uuid4())


def utc_now() -> float:
    return time.time()
