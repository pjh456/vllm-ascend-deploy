"""FastAPI 路由注册：只做 HTTP 适配，业务委托给 Gateway/拓扑。"""
from __future__ import annotations

from .core import register_core_routes
from .monitor import register_monitor_routes
from .passthrough import register_passthrough_routes


def register_routes(app, gateway) -> None:
    register_core_routes(app, gateway)
    register_monitor_routes(app, gateway)
    register_passthrough_routes(app, gateway)
