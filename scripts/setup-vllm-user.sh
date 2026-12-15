#!/usr/bin/env bash
# 幂等创建引擎容器专用的 vllm 服务账号（默认 uid 1500）。
# 已存在且 uid 一致直接退出；名字/uid 冲突时明确返回非零（不静默成功）；
# 缺失时 sudo 建组+建账号，sudo 会在终端里要一次密码。
# init.sh 和 check.py 都会调用本脚本。
set -euo pipefail

uid="${1:-1500}"
name="${2:-vllm}"

if ! [[ "$uid" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: uid 必须是非零数字，当前为 '$uid'" >&2
  exit 2
fi

if getent passwd "$name" >/dev/null 2>&1; then
  cur="$(id -u "$name")"
  if [[ "$cur" == "$uid" ]]; then
    exit 0
  fi
  echo "ERROR: 用户 $name 已存在但 uid=$cur != $uid；请统一 ENGINE_UID 或手动处理该账号" >&2
  exit 1
fi
if getent passwd "$uid" >/dev/null 2>&1; then
  occupant="$(getent passwd "$uid" | cut -d: -f1)"
  echo "ERROR: uid $uid 已被账号 $occupant 占用；专用 vllm 账号不能复用该 uid" >&2
  exit 1
fi

# 幂等：上次可能只建了组（例如 useradd 失败），组存在且 gid 一致就复用。
if getent group "$name" >/dev/null 2>&1; then
  curgid="$(getent group "$name" | cut -d: -f3)"
  if [[ "$curgid" != "$uid" ]]; then
    echo "ERROR: 组 $name 已存在但 gid=$curgid != $uid" >&2
    exit 1
  fi
elif getent group "$uid" >/dev/null 2>&1; then
  occupant="$(getent group "$uid" | cut -d: -f1)"
  echo "ERROR: gid $uid 已被组 $occupant 占用" >&2
  exit 1
else
  sudo groupadd -g "$uid" "$name"
fi

sudo useradd -r -u "$uid" -g "$uid" -M -s /usr/sbin/nologin "$name"
# 核对落盘结果，避免 useradd 参数/环境差异导致静默不一致。
got_uid="$(id -u "$name" 2>/dev/null || true)"
if [[ "$got_uid" != "$uid" ]]; then
  echo "ERROR: 创建后 id -u $name=${got_uid:-<none>} != $uid" >&2
  exit 1
fi
echo "created $name (uid=$uid)"
