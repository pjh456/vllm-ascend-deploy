#!/usr/bin/env python3
"""Router 入口：按 ROUTER_IMPL 选择 PD proxy 实现。

  pd        自研 P-first proxy（默认）：P 先 prefill，返回 kv_transfer_params，
            D 再按参数去 P 拉 KV。
  layerwise 官方 D-first layerwise proxy：D 先分配 block，把目的快照 POST 到
            proxy 的 /v1/metaserver，proxy 再把参数转给 P，由 P 按层 push。

compose 只传统一的单数参数（--prefiller-host/--prefiller-port/...），
本脚本在 layerwise 模式下翻译成官方脚本要求的复数参数。
"""
from __future__ import annotations

import os
import sys

SHIM = os.path.dirname(os.path.abspath(__file__))
PD_PROXY = f"{SHIM}/pd_proxy.py"
LAYERWISE_PROXY = f"{SHIM}/load_balance_proxy_layerwise_server_example.py"

PD_ALIASES = {"", "pd", "pfirst", "p-first"}
LAYERWISE_ALIASES = {"layerwise", "d-first", "dfirst"}

SINGULAR_TO_PLURAL = {
    "--prefiller-host": "--prefiller-hosts",
    "--prefiller-port": "--prefiller-ports",
    "--decoder-host": "--decoder-hosts",
    "--decoder-port": "--decoder-ports",
}


def translate(argv: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in SINGULAR_TO_PLURAL:
            if i + 1 >= len(argv):
                sys.exit(f"{arg} 缺少参数值")
            out.extend((SINGULAR_TO_PLURAL[arg], argv[i + 1]))
            i += 2
        else:
            out.append(arg)
            i += 1
    return out


def main() -> None:
    impl = os.environ.get("ROUTER_IMPL", "pd").strip().lower()
    argv = sys.argv[1:]
    if impl in PD_ALIASES:
        target, args = PD_PROXY, argv
    elif impl in LAYERWISE_ALIASES:
        target, args = LAYERWISE_PROXY, translate(argv)
    else:
        sys.exit(f"ROUTER_IMPL 只能是 pd 或 layerwise: {impl!r}")
    os.execv(sys.executable, [sys.executable, target, *args])


if __name__ == "__main__":
    main()
