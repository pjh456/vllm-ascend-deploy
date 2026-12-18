"""后端客户端与通用就绪轮询。"""
from __future__ import annotations

import asyncio
import ipaddress
import logging
from typing import Callable

import httpx

from .config import GatewayConfig

logger = logging.getLogger("gateway.backends")


def build_server_url(host: str, port: int) -> str:
    url = f"http://{host}:{port}"
    try:
        ip = ipaddress.ip_address(host)
        if isinstance(ip, ipaddress.IPv6Address):
            url = f"http://[{host}]:{port}"
    except ValueError:
        pass
    return url


class Backend:
    """单个 vLLM 后端客户端（根路径 base_url，兼容 /v1 与原生管理接口）。"""

    def __init__(
        self,
        role: str,
        host: str,
        port: int,
        client: httpx.AsyncClient | None = None,
        display_name: str | None = None,
        cfg: GatewayConfig | None = None,
    ) -> None:
        self.role = role
        self.host = host
        self.port = port
        self.display_name = display_name or role.capitalize()
        self.cfg = cfg or GatewayConfig()
        if client is None:
            limits = httpx.Limits(max_connections=100000, max_keepalive_connections=100000)
            timeout = httpx.Timeout(
                connect=self.cfg.connect_timeout_s,
                read=None,
                write=self.cfg.write_timeout_s,
                pool=self.cfg.connect_timeout_s,
            )
            client = httpx.AsyncClient(
                timeout=timeout,
                base_url=build_server_url(host, port),
                limits=limits,
            )
        self.client = client

    @property
    def address(self) -> str:
        return f"{self.host}:{self.port}"

    async def check_ready(self) -> bool:
        try:
            resp = await self.client.get(
                "/v1/models", timeout=self.cfg.backend_check_timeout_s
            )
            return resp.status_code == 200
        except (httpx.RequestError, httpx.HTTPStatusError):
            return False

    async def aclose(self) -> None:
        await self.client.aclose()


class ReadinessMonitor:
    """轮询各后端 /v1/models；连续失败达到阈值才摘除，恢复后自动重新服务。"""

    def __init__(
        self,
        backends: dict[str, Backend],
        interval: float = 15.0,
        cfg: GatewayConfig | None = None,
        *,
        ready_interval_s: float | None = None,
        on_ready_change: Callable[[str, bool], None] | None = None,
        sleep: Callable[[float], object] | None = None,
    ) -> None:
        self.backends = backends
        self.interval = interval
        self.cfg = cfg or GatewayConfig()
        self.ready_interval_s = (
            self.cfg.backend_ready_interval_s
            if ready_interval_s is None
            else ready_interval_s
        )
        self.on_ready_change = on_ready_change
        self._sleep = sleep or asyncio.sleep
        self.ready: dict[str, bool] = {role: False for role in backends}
        self._failures: dict[str, int] = {role: 0 for role in backends}
        self._task: asyncio.Task | None = None

    @property
    def all_ready(self) -> bool:
        return all(self.ready.values())

    def snapshot(self) -> dict[str, bool]:
        return dict(self.ready)

    def _notify(self, role: str, value: bool) -> None:
        if self.on_ready_change is not None:
            self.on_ready_change(role, value)

    def set_ready(self, role: str, value: bool) -> None:
        """测试/启动期直接设置就绪状态。"""
        if role not in self.ready:
            raise KeyError(role)
        self.ready[role] = value
        self._notify(role, value)

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def check_once(self) -> dict[str, bool]:
        """检查一轮各后端就绪状态，返回更新后的快照（便于确定性测试）。"""
        all_ready = True
        for role, backend in self.backends.items():
            ok = await backend.check_ready()
            if ok:
                self._failures[role] = 0
                if not self.ready[role]:
                    self.ready[role] = True
                    logger.info("%s backend ready", backend.display_name)
            else:
                self._failures[role] += 1
                if (
                    self.ready[role]
                    and self._failures[role] >= self.cfg.backend_failures_before_down
                ):
                    self.ready[role] = False
                    logger.warning(
                        "%s backend unavailable (%d consecutive checks); "
                        "rejecting new requests until it recovers",
                        backend.display_name,
                        self._failures[role],
                    )
            self._notify(role, self.ready[role])
            if not self.ready[role]:
                all_ready = False
        return self.snapshot()

    async def _loop(self) -> None:
        while True:
            snapshot = await self.check_once()
            await self._sleep(
                self.ready_interval_s if all(snapshot.values()) else self.interval
            )
