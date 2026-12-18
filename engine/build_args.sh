#!/usr/bin/env bash
# 兼容旧入口：参数生成规则已移到 engine/lib.sh（纯函数、可独立 source 测试）。
if [[ -z "${_ENGINE_LIB_LOADED:-}" ]]; then
  # shellcheck source=engine/lib.sh
  source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
fi
