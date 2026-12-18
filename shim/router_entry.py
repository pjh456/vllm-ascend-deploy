#!/usr/bin/env python3
"""Router 入口：按部署模式选择 gateway 拓扑。

  STACK_MODE=single         单实例拓扑：一跳直达 single 后端
  STACK_MODE=pd（默认）      PD 拓扑（ROUTER_IMPL=pd）：P-first 两跳
  STACK_MODE=pd + layerwise  官方 D-first layerwise proxy（独立进程，暂未收进 gateway）

gateway 的对外接口契约（/v1/completions、/v1/chat/completions、/v1/models、
/health、/healthcheck、/metrics、/reset_prefix_cache 及显式白名单透传接口）
在两种拓扑下保持一致。
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Mapping

SHIM = os.path.dirname(os.path.abspath(__file__))
LAYERWISE_PROXY = f"{SHIM}/load_balance_proxy_layerwise_server_example.py"

PD_ALIASES = {"", "pd", "pfirst", "p-first"}
LAYERWISE_ALIASES = {"layerwise", "d-first", "dfirst"}


def _ensure_shim_path() -> None:
    if SHIM not in sys.path:
        sys.path.insert(0, SHIM)


def _env(name: str, default: str = "", env: Mapping[str, str] | None = None) -> str:
    if env is None:
        raw = os.getenv(name)
    else:
        raw = env.get(name)
    return (raw or default).strip()


def _env_int(name: str, default: int, env: Mapping[str, str] | None = None) -> int:
    raw = _env(name, "", env)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是整数: {raw!r}") from exc


def parse_args(
    argv: list[str] | None = None, env: Mapping[str, str] | None = None
) -> argparse.Namespace:
    default_mode = (_env("ROUTER_MODE", "", env) or _env("STACK_MODE", "", env) or "pd").lower()
    default_bind = _env("BIND_IP", "0.0.0.0", env)
    parser = argparse.ArgumentParser(description="vLLM deployment gateway")
    parser.add_argument("--mode", default=default_mode, choices=["pd", "single"])
    parser.add_argument("--host", default=_env("GATEWAY_HOST", "", env) or default_bind)
    try:
        default_port = _env_int("ROUTER_PORT", 8080, env)
        default_p_port = _env_int("P_PORT", 8100, env)
        default_d_port = _env_int("D_PORT", 8200, env)
        default_s_port = _env_int("S_PORT", 8300, env)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument("--prefiller-host", default=default_bind)
    parser.add_argument("--prefiller-port", type=int, default=default_p_port)
    parser.add_argument("--decoder-host", default=default_bind)
    parser.add_argument("--decoder-port", type=int, default=default_d_port)
    parser.add_argument("--single-host", default=default_bind)
    parser.add_argument("--single-port", type=int, default=default_s_port)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=0.001)
    parser.add_argument("--prefill-retry-delay", type=float, default=0.001)
    parser.add_argument("--backend-check-interval", type=float, default=15.0)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser.parse_args(argv)


def normalize_mode(mode: str) -> str:
    mode = mode.strip().lower()
    if mode not in ("pd", "single"):
        raise ValueError(f"STACK_MODE 只能是 pd 或 single: {mode!r}")
    return mode


def resolve_impl(mode: str, env: Mapping[str, str] | None = None) -> str:
    """返回 single / pd / layerwise；非法组合抛 ValueError。"""
    mode = normalize_mode(mode)
    if mode == "single":
        return "single"
    impl = _env("ROUTER_IMPL", "pd", env).lower()
    if impl in LAYERWISE_ALIASES:
        return "layerwise"
    if impl not in PD_ALIASES:
        raise ValueError(f"ROUTER_IMPL 只能是 pd 或 layerwise: {impl!r}")
    return "pd"


def build_config(args: argparse.Namespace, env: Mapping[str, str] | None = None):
    from dataclasses import replace

    from gateway.config import load_settings

    return replace(
        load_settings(env),
        host=args.host,
        port=args.port,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
        prefill_retry_delay=args.prefill_retry_delay,
        backend_check_interval=args.backend_check_interval,
        log_level=args.log_level,
    )


def layerwise_argv(args: argparse.Namespace) -> list[str]:
    return [
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--prefiller-hosts",
        args.prefiller_host,
        "--prefiller-ports",
        str(args.prefiller_port),
        "--decoder-hosts",
        args.decoder_host,
        "--decoder-ports",
        str(args.decoder_port),
        "--max-retries",
        str(args.max_retries),
        "--retry-delay",
        str(args.retry_delay),
    ]


def create_topology(args: argparse.Namespace, impl: str, cfg):
    if impl == "single":
        from gateway.topologies.single import SingleTopology

        return SingleTopology(cfg, args.single_host, args.single_port)
    if impl == "pd":
        from gateway.topologies.pd import PDTopology

        return PDTopology(
            cfg,
            args.prefiller_host,
            args.prefiller_port,
            args.decoder_host,
            args.decoder_port,
        )
    raise ValueError(f"不支持的拓扑实现: {impl!r}")


def main(argv: list[str] | None = None, env: Mapping[str, str] | None = None) -> None:
    _ensure_shim_path()
    args = parse_args(argv, env)
    mode = args.mode.strip().lower()
    if mode not in ("pd", "single"):
        raise SystemExit(f"STACK_MODE 只能是 pd 或 single: {mode!r}")

    from gateway import app as gateway_app

    cfg = build_config(args, env)

    if mode == "single":
        topology = create_topology(args, "single", cfg)
        gateway_app.main(topology, cfg)
        return

    try:
        impl = resolve_impl(mode, env)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if impl == "layerwise":
        os.execv(
            sys.executable,
            [sys.executable, LAYERWISE_PROXY, *layerwise_argv(args)],
        )
        return

    topology = create_topology(args, "pd", cfg)
    gateway_app.main(topology, cfg)


if __name__ == "__main__":
    main()
