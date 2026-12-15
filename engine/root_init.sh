#!/usr/bin/env bash
# 引擎/router 容器的 root 阶段初始化：镜像内 /vllm-workspace、/root、/workspace
# 都是 root 属主，降权前必须 chown 给 ENGINE_UID:ENGINE_GID，否则 git checkout
# 和缓存写入全部失败。随后 umask 002 + setpriv 降权运行真正的入口。
#
# ENGINE_UID  = 宿主机专用 vllm 服务账号（scripts/setup-vllm-user.sh 创建，默认 1500）
# ENGINE_GID  = 宿主机 HwHiAiUser 组（getent group HwHiAiUser）：NPU 设备
#               /dev/davinci* 是 HwHiAiUser 660，缓存产物也因此对部署用户
#               （都在 HwHiAiUser 组）组可写，rm -rf 不需要 sudo。
set -euo pipefail

: "${ENGINE_UID:?ENGINE_UID 未设置（hosts/<h>/.env）}"
: "${ENGINE_GID:?ENGINE_GID 未设置（hosts/<h>/.env，= 宿主机 HwHiAiUser 组）}"

if [[ "$(id -u)" == "0" ]]; then
  for d in /vllm-workspace /root /workspace; do
    [[ -d "$d" ]] && chown -R "${ENGINE_UID}:${ENGINE_GID}" "$d"
  done
fi
umask 002
export HOME="${ENGINE_HOME:-/root}"

if [[ "${1:-}" == *.sh ]]; then
  exec setpriv --reuid "$ENGINE_UID" --regid "$ENGINE_GID" --clear-groups bash "$@"
fi
exec setpriv --reuid "$ENGINE_UID" --regid "$ENGINE_GID" --clear-groups "$@"
