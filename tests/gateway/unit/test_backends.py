"""Backend 客户端与 ReadinessMonitor 单元测试。"""
from __future__ import annotations

import asyncio

import httpx
import pytest

from gateway.backends import Backend, ReadinessMonitor, build_server_url
from gateway.config import GatewayConfig


def test_build_server_url_ipv4_ipv6_and_hostname():
    assert build_server_url("127.0.0.1", 8000) == "http://127.0.0.1:8000"
    assert build_server_url("::1", 8000) == "http://[::1]:8000"
    assert build_server_url("localhost", 8000) == "http://localhost:8000"


class _FakeResponse:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class _FakeClient:
    def __init__(self, result):
        self.result = result
        self.calls = []
        self.closed = False

    async def get(self, path, timeout=None):
        self.calls.append((path, timeout))
        if isinstance(self.result, Exception):
            raise self.result
        return _FakeResponse(self.result)

    async def aclose(self):
        self.closed = True


def test_backend_check_ready_uses_injected_client_and_timeout():
    async def run():
        cfg = GatewayConfig(backend_check_timeout_s=1.25)
        client = _FakeClient(200)
        backend = Backend("decode", "127.0.0.1", 8200, client=client, cfg=cfg)
        assert await backend.check_ready() is True
        assert client.calls == [("/v1/models", 1.25)]
        assert backend.address == "127.0.0.1:8200"
        assert backend.display_name == "Decode"
        await backend.aclose()
        assert client.closed is True

    asyncio.run(run())


def test_backend_check_ready_handles_errors():
    async def run():
        for result in (500, httpx.ConnectError("boom")):
            backend = Backend("single", "127.0.0.1", 8300, client=_FakeClient(result))
            assert await backend.check_ready() is False

    asyncio.run(run())


class _ToggleBackend:
    def __init__(self, results: list[bool]) -> None:
        self.results = iter(results)
        self.display_name = "Fake"

    async def check_ready(self) -> bool:
        return next(self.results)

    async def aclose(self) -> None:
        return None


def test_readiness_monitor_failure_threshold_recovery_and_callback():
    async def run():
        cfg = GatewayConfig(backend_failures_before_down=2)
        backend = _ToggleBackend([True, False, False, True])
        events: list[tuple[str, bool]] = []
        monitor = ReadinessMonitor(
            {"decode": backend},
            interval=1.0,
            cfg=cfg,
            on_ready_change=lambda role, ready: events.append((role, ready)),
        )
        assert monitor.all_ready is False
        await monitor.check_once()
        assert monitor.ready == {"decode": True}
        await monitor.check_once()  # 1 次失败，不摘除
        assert monitor.ready["decode"] is True
        await monitor.check_once()  # 连续 2 次失败，摘除
        assert monitor.ready["decode"] is False
        await monitor.check_once()  # 恢复
        assert monitor.ready["decode"] is True
        assert events[-1] == ("decode", True)
        assert monitor.snapshot() is not monitor.ready
        with pytest.raises(KeyError):
            monitor.set_ready("unknown", True)

    asyncio.run(run())


def test_readiness_monitor_set_ready_notifies_and_loop_interval():
    async def run():
        cfg = GatewayConfig()
        monitor = ReadinessMonitor(
            {"single": _ToggleBackend([True])},
            interval=2.5,
            cfg=cfg,
            ready_interval_s=7.5,
            on_ready_change=lambda r, v: None,
        )
        monitor.set_ready("single", True)
        seen: list[float] = []

        async def fake_sleep(delay):
            seen.append(delay)
            raise asyncio.CancelledError

        monitor._sleep = fake_sleep
        with pytest.raises(asyncio.CancelledError):
            await monitor._loop()
        assert seen == [7.5]

        monitor2 = ReadinessMonitor(
            {"single": _ToggleBackend([False])},
            interval=2.5,
            cfg=cfg,
            ready_interval_s=7.5,
        )

        async def fake_sleep2(delay):
            seen.append(delay)
            raise asyncio.CancelledError

        monitor2._sleep = fake_sleep2
        with pytest.raises(asyncio.CancelledError):
            await monitor2._loop()
        assert seen[-1] == 2.5

    asyncio.run(run())


def test_readiness_monitor_start_and_stop_without_real_sleep():
    async def run():
        async def fake_sleep(delay):
            await asyncio.Event().wait()

        monitor = ReadinessMonitor(
            {"single": _ToggleBackend([True, True])},
            cfg=GatewayConfig(),
            sleep=fake_sleep,
        )
        monitor.start()
        await asyncio.sleep(0)
        assert monitor.ready["single"] is True
        await monitor.stop()
        assert monitor._task is None

    asyncio.run(run())
