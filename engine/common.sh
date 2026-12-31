#!/usr/bin/env bash
# 由 prefill.sh / decode.sh source。
# 这里只放逻辑与派生值；可调参数全部来自
#   env/common.env（通用）
#   hosts/<host>/runtime.env（加速器/镜像相关）
#   hosts/<host>/.env（主机与引擎参数）
set -euo pipefail
# shellcheck source=engine/lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

: "${HOST_ID:?HOST_ID 未设置}"
: "${BIND_IP:?BIND_IP 未设置}"
: "${NIC:?NIC 未设置}"
: "${MODEL:?MODEL 未设置}"

# 热启动缓存：默认落到已挂载的 /root/.cache（compose 把 ${CACHE_ROOT} 挂在那里，
# 容器重建后仍复用）。Triton 缓存来自 Qwen4 的线性注意力等自定义 kernel；
# tiktoken 缓存是 tokenizer 的 BPE 文件，默认会落在 /tmp/data-gym-cache。
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${HOME:-/root}/.cache/triton}"
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-${HOME:-/root}/.cache/tiktoken}"

# 由 BIND_IP / NIC 派生，避免在多处维护同一事实
export HCCL_IF_IP="$BIND_IP"
export GLOO_SOCKET_IFNAME="$NIC"
export TP_SOCKET_IFNAME="$NIC"
export HCCL_SOCKET_IFNAME="$NIC"

CONF_DIR="${CONF_DIR:-/opt/vllm/hosts/${HOST_ID}}"
export MOONCAKE_CONFIG_PATH="${CONF_DIR}/mooncake.json"
export MMC_META_CONFIG_PATH="${CONF_DIR}/mmc-meta.conf"
export MMC_LOCAL_CONFIG_PATH="${CONF_DIR}/mmc-local.conf"

# 可选：把镜像内的 vllm 固定到指定 fork 分支。
# 镜像是 editable install（镜像内的 __editable__.vllm-<version>+empty.pth 指向该目录，
# 具体版本号以镜像实际文件为准）；换源码即生效、无需 pip 重装；不设置
# VLLM_BRANCH 时使用镜像自带版本。
if [[ "${DRY_RUN:-0}" != "1" && -n "${VLLM_BRANCH:-}" ]]; then
  pin_git_source vllm "${VLLM_DIR:-/vllm-workspace/vllm}" \
    "${VLLM_REPO:?VLLM_REPO 未设置}" "$VLLM_BRANCH" "${VLLM_FETCH_PROXY:-}" \
    "${VLLM_PIN_REQUIRED:-0}" csrc vllm/vllm_flash_attn
fi

# 可选：把镜像内的 vllm-ascend 固定到指定 fork 分支（与旧部署脚本行为一致）
# 不设置 VLLM_ASCEND_BRANCH 时直接使用镜像自带版本
if [[ "${DRY_RUN:-0}" != "1" && -n "${VLLM_ASCEND_BRANCH:-}" ]]; then
  pin_git_source vllm-ascend "${VLLM_ASCEND_DIR:-/vllm-workspace/vllm-ascend}" \
    "${VLLM_ASCEND_REPO:?VLLM_ASCEND_REPO 未设置}" "$VLLM_ASCEND_BRANCH" "${VLLM_ASCEND_FETCH_PROXY:-}" \
    "${VLLM_ASCEND_PIN_REQUIRED:-0}"
fi

# 编译缓存过期探针：torch_aot/inductor/npugraph/triton 产物的键不含 vllm-ascend
# commit，跨 commit 复用会让 npugraph_ex 炸 "too many values to unpack"。
# make up 前 check.py 已在宿主机做过同一探针；这里是 up-service / 手动 restart
# 绕开 check 的容器内兜底。P/D 共享同一戳文件，写幂等；wipe 窗口在各自
# 「写戳 → 起 vllm」之间，不会误删对方正在用的缓存。
probe_compile_cache() {
  local va_dir="${VLLM_ASCEND_DIR:-/vllm-workspace/vllm-ascend}"
  local cache_home="${HOME:-/root}/.cache"
  local stamp_file="${cache_home}/.vllm-ascend-compile-sha"
  local va_sha="image-bundled"
  [[ -d "$va_dir/.git" ]] && va_sha="$(git -C "$va_dir" rev-parse HEAD)"
  local stamp="${VLLM_IMAGE:-unknown}|${va_sha}"
  if [[ -n "${VLLM_BRANCH:-}" && -d "${VLLM_DIR:-/vllm-workspace/vllm}/.git" ]]; then
    stamp="${stamp}|$(git -C "${VLLM_DIR:-/vllm-workspace/vllm}" rev-parse HEAD)"
  fi
  [[ -f "$stamp_file" && "$(cat "$stamp_file")" == "$stamp" ]] && return 0
  echo "[cache] compile stamp changed: $(cat "$stamp_file" 2>/dev/null || echo none) -> ${stamp}; wiping compile caches"
  rm -rf "${cache_home}/triton" "${cache_home}/vllm" "${cache_home}/torch_extensions"
  # static_kernel_compile_outputs 是 bind mount，只清内容不删目录本身。
  if [[ -d /workspace/static_kernel_compile_outputs ]]; then
    find /workspace/static_kernel_compile_outputs -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +
  fi
  echo "$stamp" > "$stamp_file"
}

if [[ "${DRY_RUN:-0}" != "1" ]]; then
  probe_compile_cache
fi

# 可选：补装镜像未自带的 Python 包（例如 xlite），避免为一个小包重建镜像。
# 变量按 build_args.sh 的约定解析：
#   <P|D|S>_EXTRA_PIP_PACKAGES > COMMON_EXTRA_PIP_PACKAGES > EXTRA_PIP_PACKAGES
# 安装到 /root/.cache（宿主机 ${CACHE_ROOT}）下按规格哈希命名的目录，再前置到 PYTHONPATH：
#   - 同一组规格只装一次，容器重建/重启直接复用；
#   - 默认 --no-deps，避免在完整 vLLM 环境里重复安装/升级 torch、numpy 等；
#   - EXTRA_PIP_ARGS 可替换默认 pip 参数；内网源用 PIP_INDEX_URL / PIP_TRUSTED_HOST。
EXTRA_PIP_ROOT="${EXTRA_PIP_ROOT:-${HOME:-/root}/.cache/vllm-ascend/pip}"

install_extra_pip_packages() {
  local prefix="${1:?P/D/S}" specs
  specs="$(effective "$prefix" EXTRA_PIP_PACKAGES)"
  [[ -n "$specs" ]] || return 0
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "[pip] DRY_RUN: would install: $specs" >&2
    return 0
  fi

  local key dir tmp
  key="$(printf '%s\n%s\n%s\n' \
    "$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')" \
    "${EXTRA_PIP_ARGS:---no-deps}" "$specs" | sha256sum | cut -c1-16)"
  dir="${EXTRA_PIP_ROOT}/${key}"

  # 没有 .complete 的目录是上次中断留下的半成品，可以安全清掉
  if [[ -e "$dir" && ! -f "$dir/.complete" ]]; then
    rm -rf "$dir"
  fi

  if [[ ! -f "$dir/.complete" ]]; then
    echo "[pip] installing extras: $specs"
    tmp="${dir}.tmp.$$"
    rm -rf "$tmp"
    mkdir -p "$tmp"

    local -a pip_args=(--disable-pip-version-check --no-input --no-cache-dir --target "$tmp")
    if [[ -n "${EXTRA_PIP_ARGS:-}" ]]; then
      local -a pip_extra=()
      read -r -a pip_extra <<< "$EXTRA_PIP_ARGS"
      pip_args+=("${pip_extra[@]}")
    else
      pip_args+=(--no-deps)
    fi

    # specs 允许用空格分隔多个包，故意不引用
    # shellcheck disable=SC2086
    if ! python3 -m pip install "${pip_args[@]}" $specs; then
      rm -rf "$tmp"
      echo "[pip] ERROR: 额外包安装失败: $specs" >&2
      exit 1
    fi

    touch "$tmp/.complete"
    if ! mv -T "$tmp" "$dir" 2>/dev/null; then
      rm -rf "$tmp"  # 另一个容器先完成了同一份安装
    fi
  fi

  case ":${PYTHONPATH:-}:" in
    *":$dir:"*) ;;
    *) export PYTHONPATH="$dir${PYTHONPATH:+:$PYTHONPATH}" ;;
  esac
}

# DRY_RUN 只拼参数，跳过所有重量级初始化
if [[ "${DRY_RUN:-0}" != "1" ]]; then
  # 分配器只预加载一个：优先 TCMalloc（vllm-ascend 推荐），否则回退到
  # 镜像里已有的 jemalloc。两个一起塞进 LD_PRELOAD 会因跨分配器 free 崩溃。
  _tcmalloc=""
  for _so in /usr/lib/aarch64-linux-gnu/libtcmalloc.so.4 /usr/lib64/libtcmalloc.so.4; do
    if [[ -f "$_so" ]]; then
      _tcmalloc="$_so"
      break
    fi
  done
  if [[ -n "$_tcmalloc" ]]; then
    export LD_PRELOAD="${_tcmalloc}${LD_PRELOAD:+:$LD_PRELOAD}"
  else
    # jemalloc：按镜像实际情况挑第一个存在的，避免写死路径后静默失效
    for _so in \
      /usr/lib64/libjemalloc.so.2 \
      "$(python3 -c 'import ray,os;print(os.path.join(os.path.dirname(ray.__file__),"core","libjemalloc.so"))' 2>/dev/null || true)"; do
      if [[ -n "$_so" && -f "$_so" ]]; then
        export LD_PRELOAD="${_so}${LD_PRELOAD:+:$LD_PRELOAD}"
        break
      fi
    done
  fi
  unset _tcmalloc

  # 动态库路径：从已安装的包里取，不写死 python 小版本
  _lib_paths="$(python3 - <<'PY'
import os
out = []
for mod, sub in (("mooncake", ""), ("memcache_hybrid", "lib")):
    try:
        m = __import__(mod)
        base = os.path.dirname(m.__file__)
        out.append(os.path.join(base, sub) if sub else base)
    except Exception:
        pass
print(":".join(p for p in out if p))
PY
)"
  # The compiled vllm_ascend_C extension links libvllm_ascend_kernels.so from
  # the vllm_ascend package directory. Some image builds emit a literal
  # "$$ORIGIN" RUNPATH, so add that directory explicitly before importing it.
  _va_pkg="${VLLM_ASCEND_DIR:-/vllm-workspace/vllm-ascend}/vllm_ascend"
  [[ -d "$_va_pkg" ]] || _va_pkg=""
  _lib_paths="${_lib_paths:+${_lib_paths}:}${_va_pkg}"
  export LD_LIBRARY_PATH="${_lib_paths}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
