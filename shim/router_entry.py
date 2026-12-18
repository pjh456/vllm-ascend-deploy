#!/usr/bin/env python3
"""Router 入口：按 ROUTER_IMPL 选择 gateway PD 拓扑或 layerwise proxy。"""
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
    default_bind = _env("BIND_IP", "0.0.0.0")
    parser = argparse.ArgumentParser(description="vLLM deployment gateway")
    parser.add_argument("--host", default=_env("GATEWAY_HOST") or default_bind)
    parser.add_argument("--port", type=int, default=_env_int("ROUTER_PORT", 8080))
    parser.add_argument("--prefiller-host", default=default_bind)
    parser.add_argument("--prefiller-port", type=int, default=_env_int("P_PORT", 8100))
    parser.add_argument("--decoder-host", default=default_bind)
    parser.add_argument("--decoder-port", type=int, default=_env_int("D_PORT", 8200))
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
    from gateway import app as gateway_app
    from gateway.config import GatewayConfig

    cfg = GatewayConfig(
        host=args.host,
        port=args.port,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
        prefill_retry_delay=args.prefill_retry_delay,
        backend_check_interval=args.backend_check_interval,
        log_level=args.log_level,
    )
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
