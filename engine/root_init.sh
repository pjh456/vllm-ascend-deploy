#!/usr/bin/env bash
# 引擎/router 容器的 root 阶段初始化：
#   1. 给 ENGINE_UID 补 /etc/passwd/group 条目：HCCP 的 NetCommGetSelfHome()
#      用 getpwuid(getuid()) 取运行用户，查不到就直接返回 -EINVAL，HCCL 报
#      "ra init failed,return[19] devicePhyId_[0], nicPosition[0]"
#      （vllm-ascend#9490；镜像 /etc/passwd 里没有宿主机 uid）。
#   2. 镜像内 /vllm-workspace、/root、/workspace 都是 root 属主，降权前把
#      目录属主改成 ENGINE_UID:ENGINE_GID（只改目录，避免 overlayfs 对 GB 级
#      镜像文件做 copy-up；文件覆盖由目录写权限 + git/python 原子替换完成）。
#   3. 放开 /usr/local/Ascend/cann*/opp/vendors 的读权限：QLI 等 vendor op 库
#      在 LD_LIBRARY_PATH 里，非 root 读不到（目录 750 root）会 EACCES。
#   4. 建 /ascend/log 并 chown：CANN 默认日志目录，非 root 无法在 / 下新建。
#   5. 准备容器内 /etc/hccn.conf（从只读挂载的 /etc/hccn.conf.host 复制，0644）：
#      宿主机文件是 root:root 640，Mooncake AdxlEngine / HIXL 的 GetDeviceIp
#      要读它，非 root 直接读宿主机挂载会报 "Failed to open file:/etc/hccn.conf"
#      -> status 503900。
#   6. 建 /home/vllm（CANN 日志 ~/ascend/log 的父目录，否则 [LOG_WARNING]）
#      和 /var/log/memfabric_hybrid、/var/log/memcache_hybrid（MemCache ptracer/日志，否则 errno 13）。
#   7. 宿主机 bind 的缓存/抓包目录：首次从 root 切换时改属主 + 补 group rwX，
#      之后只补 group rwX；这样旧 root 缓存可直接复用，部署用户也能清理。
#   8. 宿主机 bind 的 /dev/hugepages（2M hugetlbfs）权限兜底：宿主机可用
#      systemd mount drop-in 持久设置 uid/gid/mode，这里在降权前幂等 chown/chmod，
#      确保容器内 vllm 用户能创建/读写 memfabric_hybrid_* 大页文件。
# 之后 umask 002 + setpriv 降权运行真正的入口。
#
# ENGINE_UID  = 宿主机专用 vllm 服务账号（scripts/setup-vllm-user.sh 创建，默认 1500）
# ENGINE_GID  = 宿主机 HwHiAiUser 组（getent group HwHiAiUser）：NPU 设备
#               /dev/davinci* 是 HwHiAiUser 660，缓存产物也因此对部署用户
#               （都在 HwHiAiUser 组）组可写，rm -rf 不需要 sudo。
set -euo pipefail

: "${ENGINE_UID:?ENGINE_UID 未设置（hosts/<h>/.env）}"
: "${ENGINE_GID:?ENGINE_GID 未设置（hosts/<h>/.env，= 宿主机 HwHiAiUser 组）}"

if ! [[ "$ENGINE_UID" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: ENGINE_UID 必须是非零数字，当前为 '${ENGINE_UID}'" >&2
  exit 2
fi
if ! [[ "$ENGINE_GID" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: ENGINE_GID 必须是非零数字，当前为 '${ENGINE_GID}'" >&2
  exit 2
fi

is_mountpoint() {
  grep -qsF " $1 " /proc/self/mounts
}

# 宿主机 bind 缓存根：只处理引擎实际用到的子目录，避免递归扫整个 /data/cache
# （其中可能有几十 G 的 modelscope/huggingface/sglang/bak-*）。子目录顶层已归
# 引擎账号就跳过递归 chown，但始终补 group rwX，保证旧 root/0644 产物也可
# 复用且部署用户（HwHiAiUser 组）能清理。
fix_cache_root() {
  local root="$1"
  [[ -d "$root" ]] || return 0
  # 引擎要能在缓存根下新建 triton/vllm 等目录。
  chown "${ENGINE_UID}:${ENGINE_GID}" "$root"
  chmod g+rwx "$root"
  local d top name
  for name in triton vllm torch_extensions static-kernel vllm-logs \
              vllm-ascend vllm-profiles pd-capture tiktoken gateway-events; do
    d="${root}/${name}"
    [[ -d "$d" ]] || continue
    top="$(stat -c '%u:%g' "$d")"
    if [[ "$top" != "${ENGINE_UID}:${ENGINE_GID}" ]]; then
      chown -R "${ENGINE_UID}:${ENGINE_GID}" "$d"
    fi
    chmod -R g+rwX "$d"
  done
}

fix_static_dir() {
  local d="$1"
  [[ -d "$d" ]] || return 0
  local top
  top="$(stat -c '%u:%g' "$d")"
  if [[ "$top" != "${ENGINE_UID}:${ENGINE_GID}" ]]; then
    chown -R "${ENGINE_UID}:${ENGINE_GID}" "$d"
  fi
  chmod -R g+rwX "$d"
}

if [[ "$(id -u)" == "0" ]]; then
  if entry="$(getent passwd "$ENGINE_UID")"; then
    existing_name="${entry%%:*}"
    if [[ "$existing_name" != "vllm" ]]; then
      echo "ERROR: 容器内 uid ${ENGINE_UID} 已被账号 ${existing_name} 占用，拒绝继续" >&2
      exit 1
    fi
  else
    echo "vllm:x:${ENGINE_UID}:${ENGINE_GID}:vllm service:/home/vllm:/usr/sbin/nologin" >> /etc/passwd
  fi
  if ! getent group "$ENGINE_GID" >/dev/null 2>&1; then
    echo "vllm:x:${ENGINE_GID}:" >> /etc/group
  fi

  # 先把宿主机 bind 缓存处理好，再对镜像目录只改目录属主。
  if [[ -d /root/.cache ]] && is_mountpoint /root/.cache; then
    fix_cache_root /root/.cache
  fi
  if [[ -d /workspace/static_kernel_compile_outputs ]] \
     && is_mountpoint /workspace/static_kernel_compile_outputs; then
    fix_static_dir /workspace/static_kernel_compile_outputs
  fi
  # router 的 PD capture 目录（宿主机 /data/cache/pd-capture 绑定）；单独启动
  # router 时也要保证 uid 1500 可写、组可清理。
  for d in /tmp/pd_capture /tmp/gateway-events; do
    if [[ -d "$d" ]] && is_mountpoint "$d"; then
      chown -R "${ENGINE_UID}:${ENGINE_GID}" "$d"
      chmod -R g+rwX "$d"
      chmod 0775 "$d"
    fi
  done

  # 只 chown 目录（-xdev 不跨 bind mount），避免 overlayfs 对 /root 2.1G、
  # /vllm-workspace 2.4G 文件做 copy-up 导致容器启动数分钟。
  for d in /vllm-workspace /root /workspace; do
    if [[ -d "$d" ]]; then
      find "$d" -xdev -type d -exec chown "${ENGINE_UID}:${ENGINE_GID}" {} +
      chown "${ENGINE_UID}:${ENGINE_GID}" "$d"
      # 镜像里 /root 是 550/700；补 u+rwx 才能建 /root/.config/vllm_ascend。
      chmod u+rwx "$d"
    fi
  done
  # git fetch 会原地重写 .git/FETCH_HEAD（目录属主不够，必须也 chown 文件）；
  # 只对实际要 pin 的仓库改 .git（合计约 240M，远小于整个 working tree）。
  if [[ -n "${VLLM_ASCEND_BRANCH:-}" && -d /vllm-workspace/vllm-ascend/.git ]]; then
    chown -R "${ENGINE_UID}:${ENGINE_GID}" /vllm-workspace/vllm-ascend/.git
  fi
  if [[ -n "${VLLM_BRANCH:-}" && -d /vllm-workspace/vllm/.git ]]; then
    chown -R "${ENGINE_UID}:${ENGINE_GID}" /vllm-workspace/vllm/.git
  fi
  for d in /usr/local/Ascend/cann-*/opp/vendors; do
    if [[ -d "$d" ]]; then
      chmod -R a+rX "$d"
    fi
  done
  mkdir -p /ascend/log
  chown -R "${ENGINE_UID}:${ENGINE_GID}" /ascend
  # 账号 home 目录：CANN 日志按 passwd home 拼 ~/ascend/log。
  mkdir -p /home/vllm/ascend/log
  chown -R "${ENGINE_UID}:${ENGINE_GID}" /home/vllm
  # MemCache/Memfabric ptracer 与本地日志目录：非 root 无法在 /var/log 下新建。
  mkdir -p /var/log/memfabric_hybrid /var/log/memcache_hybrid/logs /var/log/memcache_hybrid/ptrace
  chown -R "${ENGINE_UID}:${ENGINE_GID}" /var/log/memfabric_hybrid /var/log/memcache_hybrid
  # MemCache host_shm 大页目录：宿主机可预配 uid/gid/mode；这里幂等兜底，
  # 失败不阻断启动（宿主机权限正确即可），真正不可写时由 MemFabric 报错。
  if [[ -d /dev/hugepages ]] && is_mountpoint /dev/hugepages; then
    chown "${ENGINE_UID}:${ENGINE_GID}" /dev/hugepages 2>/dev/null || true
    chmod 0770 /dev/hugepages 2>/dev/null || true
  fi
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
