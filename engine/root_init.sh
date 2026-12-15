#!/usr/bin/env bash
# 引擎/router 容器的 root 阶段初始化：
#   1. 给 ENGINE_UID 补 /etc/passwd/group 条目：HCCP 的 NetCommGetSelfHome()
#      用 getpwuid(getuid()) 取运行用户，查不到就直接返回 -EINVAL，HCCL 报
#      "ra init failed,return[19] devicePhyId_[0], nicPosition[0]"
#      （vllm-ascend#9490；镜像 /etc/passwd 里没有宿主机 uid）。
#   2. 镜像内 /vllm-workspace、/root、/workspace 都是 root 属主，降权前必须
#      chown 给 ENGINE_UID:ENGINE_GID，否则 git checkout 和缓存写入全部失败。
#   3. 放开 /usr/local/Ascend/cann*/opp/vendors 的读权限：QLI 等 vendor op 库
#      在 LD_LIBRARY_PATH 里，非 root 读不到（目录 750 root）会 EACCES。
#   4. 建 /ascend/log 并 chown：CANN 默认日志目录，非 root 无法在 / 下新建。
#   5. 准备容器内 /etc/hccn.conf（从只读挂载的 /etc/hccn.conf.host 复制，0644）：
#      宿主机文件是 root:root 640，Mooncake AdxlEngine / HIXL 的 GetDeviceIp
#      要读它，非 root 直接读宿主机挂载会报 "Failed to open file:/etc/hccn.conf"
#      -> status 503900。
#   6. 建 /home/vllm（CANN 日志 ~/ascend/log 的父目录，否则 [LOG_WARNING]）
#      和 /var/log/memfabric_hybrid（MemCache ptracer，否则 errno 13）。
# 之后 umask 002 + setpriv 降权运行真正的入口。
#
# ENGINE_UID  = 宿主机专用 vllm 服务账号（scripts/setup-vllm-user.sh 创建，默认 1500）
# ENGINE_GID  = 宿主机 HwHiAiUser 组（getent group HwHiAiUser）：NPU 设备
#               /dev/davinci* 是 HwHiAiUser 660，缓存产物也因此对部署用户
#               （都在 HwHiAiUser 组）组可写，rm -rf 不需要 sudo。
set -euo pipefail

: "${ENGINE_UID:?ENGINE_UID 未设置（hosts/<h>/.env）}"
: "${ENGINE_GID:?ENGINE_GID 未设置（hosts/<h>/.env，= 宿主机 HwHiAiUser 组）}"

if [[ "$(id -u)" == "0" ]]; then
  if ! getent passwd "$ENGINE_UID" >/dev/null 2>&1; then
    echo "vllm:x:${ENGINE_UID}:${ENGINE_GID}:vllm service:/home/vllm:/usr/sbin/nologin" >> /etc/passwd
  fi
  if ! getent group "$ENGINE_GID" >/dev/null 2>&1; then
    echo "vllm:x:${ENGINE_GID}:" >> /etc/group
  fi

  for d in /vllm-workspace /root /workspace; do
    if [[ -d "$d" ]]; then
      chown -R "${ENGINE_UID}:${ENGINE_GID}" "$d"
      # 镜像里 /root 是 550（dr-xr-x---），chown 不改 mode；不补 u+w 则建不了
      # /root/.config/vllm_ascend（profiling_config 报 Permission denied）。
      chmod u+rwx "$d"
    fi
  done
  # /root/.cache 和 /workspace/static_kernel_compile_outputs 是宿主机 bind mount。
  # 上面 chown -R 会把老 root 属主的编译缓存一并改成 vllm 所有，vllm 可直接
  # 复用；再补 group rwX（umask 002 之前创建的目录可能是 755/600），这样在
  # HwHiAiUser 组里的部署用户也能直接 rm/清理缓存，不需要借 root 容器。
  for d in /root/.cache /workspace/static_kernel_compile_outputs; do
    if [[ -d "$d" ]]; then
      chmod -R g+rwX "$d"
    fi
  done
  for d in /usr/local/Ascend/cann-*/opp/vendors; do
    if [[ -d "$d" ]]; then
      chmod -R a+rX "$d"
    fi
  done
  mkdir -p /ascend/log
  chown -R "${ENGINE_UID}:${ENGINE_GID}" /ascend
  # 账号 home 目录：CANN 日志按 passwd home 拼 ~/ascend/log，父目录不存在会报
  # [LOG_WARNING] can not create directory ... /home/vllm/ascend/log。
  mkdir -p /home/vllm/ascend/log
  chown -R "${ENGINE_UID}:${ENGINE_GID}" /home/vllm
  # MemCache/Memfabric ptracer 日志目录：非 root 无法在 /var/log 下新建。
  mkdir -p /var/log/memfabric_hybrid
  chown -R "${ENGINE_UID}:${ENGINE_GID}" /var/log/memfabric_hybrid
  # 宿主机 /etc/hccn.conf 是 bind mount 的同一 inode，直接 chmod 会改掉宿主机
  # 文件权限。compose 把它只读挂到 /etc/hccn.conf.host，这里复制成容器内 0644
  # 的 /etc/hccn.conf，宿主机文件保持原样。
  if [[ -f /etc/hccn.conf.host ]]; then
    cp /etc/hccn.conf.host /etc/hccn.conf
    chmod 0644 /etc/hccn.conf
  fi
fi
umask 002
export HOME="${ENGINE_HOME:-/root}"

if [[ "${1:-}" == *.sh ]]; then
  exec setpriv --reuid "$ENGINE_UID" --regid "$ENGINE_GID" --clear-groups bash "$@"
fi
exec setpriv --reuid "$ENGINE_UID" --regid "$ENGINE_GID" --clear-groups "$@"
