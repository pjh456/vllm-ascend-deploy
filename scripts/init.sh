#!/usr/bin/env bash
# 为指定主机生成 hosts/<host>/ 下的真实配置（全部被 .gitignore 忽略）
set -euo pipefail

HOST="${1:?用法: init.sh <host> [pd|single]}"
MODE="${2:-pd}"
case "$MODE" in
  pd|single) ;;
  *) echo "MODE 只能是 pd 或 single: $MODE" >&2; exit 1 ;;
esac
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -f versions.env ]]; then
  cp versions.env.example versions.env
  echo "created versions.env（建议改为 digest 固定镜像）"
fi

DST="hosts/${HOST}"
if [[ -e "$DST" ]]; then
  echo "${DST} 已存在，拒绝覆盖" >&2
  exit 1
fi

mkdir -p "$DST"
cp hosts/.env.example "$DST/.env"
cp hosts/host.yaml.example "$DST/host.yaml"

for f in kv-p.json kv-d.json p-additional.json d-additional.json \
         attention-d.json s-additional.json xlite.json engram.json kv-single.json \
         mmc-local.conf mmc-meta.conf mooncake.json runtime.env; do
  cp "hosts/${f}.example" "$DST/${f}"
done

sed -i "s/__HOST__/${HOST}/g" "$DST/.env"
sed -i "s/^COMPOSE_PROJECT_NAME=.*/COMPOSE_PROJECT_NAME=vllm-${HOST//./-}/" "$DST/.env"
sed -i "s/^STACK_MODE=.*/STACK_MODE=${MODE}/" "$DST/.env"

# 引擎降权：GID 取宿主机 HwHiAiUser 组（NPU 设备权限组），并建好专用 vllm 账号。
hwgi_gid="$(getent group HwHiAiUser | cut -d: -f3 || true)"
if [[ -n "$hwgi_gid" ]]; then
  sed -i "s/^ENGINE_GID=.*/ENGINE_GID=${hwgi_gid}/" "$DST/.env"
else
  echo "WARN: 宿主机没有 HwHiAiUser 组，ENGINE_GID 保持 .env.example 默认值，自行确认" >&2
fi

# 引擎容器降权到 vllm 账号（非属主），/opt/vllm 挂载必须可读。优先收紧到
# HwHiAiUser 组可读（.env 等配置不 world-readable）；当前用户不在该组时兜底 a+rX。
if [[ -n "$hwgi_gid" ]] && chgrp -R HwHiAiUser "$DST" 2>/dev/null; then
  chmod -R g+rX,o-rwx "$DST"
else
  chmod -R a+rX "$DST"
fi

engine_uid="$(sed -n 's/^ENGINE_UID=\([0-9][0-9]*\).*/\1/p' "$DST/.env" | tail -1)"
engine_uid="${engine_uid:-1500}"
scripts/setup-vllm-user.sh "$engine_uid" || echo "WARN: vllm 账号未创建，稍后手动跑 scripts/setup-vllm-user.sh ${engine_uid}" >&2

echo "created ${DST} (mode=${MODE})"
echo "替换 ${DST}/.env 与同目录文件里的 __占位符__，然后执行: make check HOST=${HOST}"
