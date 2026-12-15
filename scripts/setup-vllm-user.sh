#!/usr/bin/env bash
# 宿主机一次性初始化：创建引擎容器专用的 vllm 服务账号（默认 uid/gid 1500）。
# 容器以 vllm:HwHiAiUser 运行（ENGINE_GID 取宿主机 HwHiAiUser 组），
# 部署用户需同时在 HwHiAiUser 组里才能直接清缓存。
set -euo pipefail

uid="${1:-1500}"

getent group vllm >/dev/null 2>&1 || sudo groupadd -g "$uid" vllm
id -u vllm >/dev/null 2>&1 || sudo useradd -r -u "$uid" -g "$uid" -M -s /usr/sbin/nologin vllm

echo "vllm 用户就绪 (uid=$uid)。"
echo "确认部署用户在 HwHiAiUser 组: id $(whoami) | grep HwHiAiUser"
echo "然后把 ENGINE_UID=$uid、ENGINE_GID=\$(getent group HwHiAiUser | cut -d: -f3) 写进 hosts/<h>/.env"
