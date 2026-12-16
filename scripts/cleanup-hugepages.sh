#!/usr/bin/env bash
# 清理宿主机 /dev/hugepages 下 MemFabric host_shm 残留文件
# （/dev/hugepages/memfabric_hybrid_*）。
#
# 由 Makefile 在完整 down 之后 / up 之前调用；单服务 up-service/restart-service
# 不调用，避免误删另一仍在运行实例的大页文件。
# 删除用一次性 VLLM_IMAGE 容器以 root 执行，不依赖部署用户对 hugetlbfs 的写
# 权限；文件删除后对应大页才真正归还 HugePages_Free。
set -euo pipefail

HOST="${1:?用法: cleanup-hugepages.sh <host>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

HUGEPAGES_DIR="${HUGEPAGES_DIR:-/dev/hugepages}"

if [[ ! -d "$HUGEPAGES_DIR" ]]; then
  exit 0
fi
if ! awk -v d="$HUGEPAGES_DIR" '$2 == d && $3 == "hugetlbfs" { found = 1 } END { exit !found }' /proc/self/mounts; then
  exit 0
fi

shopt -s nullglob
residual=("$HUGEPAGES_DIR"/memfabric_hybrid_*)
shopt -u nullglob
if (( ${#residual[@]} == 0 )); then
  exit 0
fi

# 有运行中的容器挂载了 /dev/hugepages 时绝不清理，防止误删其他实例的大页文件。
if command -v docker >/dev/null 2>&1; then
  running_ids="$(docker ps -q 2>/dev/null || true)"
  if [[ -n "$running_ids" ]]; then
    busy="$(
      # shellcheck disable=SC2086
      docker inspect --format '{{.Name}} {{range .Mounts}}{{.Destination}} {{end}}' $running_ids 2>/dev/null \
        | grep -E "(^| )${HUGEPAGES_DIR}( |$)" || true
    )"
    if [[ -n "$busy" ]]; then
      echo "hugepages cleanup: 跳过，存在运行中容器挂载 ${HUGEPAGES_DIR}:" >&2
      echo "$busy" >&2
      exit 0
    fi
  fi
fi

image="${VLLM_IMAGE:-}"
if [[ -z "$image" ]]; then
  image="$(sed -n 's/^VLLM_IMAGE=//p' versions.env 2>/dev/null | tail -n1)"
  host_image="$(sed -n 's/^VLLM_IMAGE=//p' "hosts/${HOST}/.env" 2>/dev/null | tail -n1)"
  [[ -n "$host_image" ]] && image="$host_image"
fi
if [[ -z "$image" ]]; then
  echo "ERROR: cleanup-hugepages: 无法确定 VLLM_IMAGE（hosts/${HOST}/.env 或 versions.env）" >&2
  exit 1
fi

echo "hugepages cleanup: 清理 ${#residual[@]} 个残留文件: ${residual[*]}"
docker run --rm --network none --entrypoint /bin/bash \
  -v "${HUGEPAGES_DIR}:/dev/hugepages:rw" "$image" -c '
set -euo pipefail
shopt -s nullglob
files=(/dev/hugepages/memfabric_hybrid_*)
if ((${#files[@]} == 0)); then
  exit 0
fi
rm -f -- "${files[@]}"
left=(/dev/hugepages/memfabric_hybrid_*)
if ((${#left[@]} != 0)); then
  echo "ERROR: hugepages cleanup failed, leftover: ${left[*]}" >&2
  exit 1
fi
'

shopt -s nullglob
left=("$HUGEPAGES_DIR"/memfabric_hybrid_*)
shopt -u nullglob
if (( ${#left[@]} != 0 )); then
  echo "ERROR: cleanup-hugepages: 清理后仍残留: ${left[*]}" >&2
  exit 1
fi
