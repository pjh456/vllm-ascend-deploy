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

SHIM = os.path.dirname(os.path.abspath(__file__))
if SHIM not in sys.path:
    sys.path.insert(0, SHIM)

LAYERWISE_PROXY = f"{SHIM}/load_balance_proxy_layerwise_server_example.py"

PD_ALIASES = {"", "pd", "pfirst", "p-first"}
LAYERWISE_ALIASES = {"layerwise", "d-first", "dfirst"}


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        sys.exit(f"环境变量 {name} 必须是整数: {raw!r}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_mode = (_env("ROUTER_MODE") or _env("STACK_MODE") or "pd").lower()
    default_bind = _env("BIND_IP", "0.0.0.0")
    parser = argparse.ArgumentParser(description="vLLM deployment gateway")
    parser.add_argument("--mode", default=default_mode, choices=["pd", "single"])
    parser.add_argument("--host", default=_env("GATEWAY_HOST") or default_bind)
    parser.add_argument("--port", type=int, default=_env_int("ROUTER_PORT", 8080))
    parser.add_argument("--prefiller-host", default=default_bind)
    parser.add_argument("--prefiller-port", type=int, default=_env_int("P_PORT", 8100))
    parser.add_argument("--decoder-host", default=default_bind)
    parser.add_argument("--decoder-port", type=int, default=_env_int("D_PORT", 8200))
    parser.add_argument("--single-host", default=default_bind)
    parser.add_argument("--single-port", type=int, default=_env_int("S_PORT", 8300))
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


def main() -> None:
    args = parse_args()
    mode = args.mode.strip().lower()

    from dataclasses import replace

    from gateway import app as gateway_app
    from gateway.config import load_settings

    cfg = replace(
        load_settings(),
        host=args.host,
        port=args.port,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
        prefill_retry_delay=args.prefill_retry_delay,
        backend_check_interval=args.backend_check_interval,
        log_level=args.log_level,
    )

    if mode == "single":
        from gateway.topologies.single import SingleTopology

        topology = SingleTopology(cfg, args.single_host, args.single_port)
        gateway_app.main(topology, cfg)
        return

    if mode != "pd":
        sys.exit(f"STACK_MODE 只能是 pd 或 single: {mode!r}")

    impl = _env("ROUTER_IMPL", "pd").lower()
    if impl in LAYERWISE_ALIASES:
        argv = [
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
        os.execv(sys.executable, [sys.executable, LAYERWISE_PROXY, *argv])
    if impl not in PD_ALIASES:
        sys.exit(f"ROUTER_IMPL 只能是 pd 或 layerwise: {impl!r}")

    from gateway.topologies.pd import PDTopology

    topology = PDTopology(
        cfg,
        args.prefiller_host,
        args.prefiller_port,
        args.decoder_host,
        args.decoder_port,
    )
    gateway_app.main(topology, cfg)


if __name__ == "__main__":
    main()
