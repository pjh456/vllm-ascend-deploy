#!/usr/bin/env bash
# 幂等创建引擎容器专用的 vllm 服务账号（默认 uid 1500）。
# 已存在（按名字或按 uid）直接退出；缺失时 sudo 建组+建账号，sudo 会在
# 终端里要一次密码。init.sh 和 check.py 都会调用本脚本。
set -euo pipefail

uid="${1:-1500}"
name="${2:-vllm}"

if id -u "$name" >/dev/null 2>&1; then
  cur="$(id -u "$name")"
  [[ "$cur" == "$uid" ]] && exit 0
  echo "WARN: 用户 $name 已存在但 uid=$cur != $uid，不改动" >&2
  exit 0
fi
if getent passwd "$uid" >/dev/null 2>&1; then
  echo "WARN: uid $uid 已被 $(getent passwd "$uid" | cut -d: -f1) 占用，改用该账号跑引擎也行（ENGINE_UID=$uid）" >&2
  exit 0
fi

sudo groupadd -g "$uid" "$name"
sudo useradd -r -u "$uid" -g "$uid" -M -s /usr/sbin/nologin "$name"
echo "created $name (uid=$uid)"
