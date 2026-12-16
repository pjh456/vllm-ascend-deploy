#!/usr/bin/env bash
# 由 prefill.sh / decode.sh source。
# 这里只放逻辑与派生值；可调参数全部来自
#   env/common.env（通用）
#   hosts/<host>/runtime.env（加速器/镜像相关）
#   hosts/<host>/.env（主机与引擎参数）
set -euo pipefail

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

# 把镜像内的 git 源码目录固定到指定 fork 分支（vllm / vllm-ascend 共用）。
# 用法：pin_git_source <label> <dir> <repo> <branch> <proxy> <required:0|1> [编译产物路径...]
# required=1 时 fetch 失败直接退出，避免静默跑回镜像自带版本。
# 镜像内是 shallow clone 时按 --depth=1 取，避免把整段历史拉进容器。
pin_git_source() {
  local label="$1" dir="$2" repo="$3" branch="$4" proxy="$5" required="$6"
  shift 6
  [[ -d "$dir/.git" ]] || return 0

  local base_sha
  base_sha="$(git -C "$dir" rev-parse --short HEAD 2>/dev/null || true)"

  local -a depth=()
  if [[ "$(git -C "$dir" rev-parse --is-shallow-repository 2>/dev/null)" == "true" ]]; then
    depth=(--depth=1)
  fi

  local ok=0 attempt
  local fetch_timeout="${GIT_FETCH_TIMEOUT_S:-60}"
  for attempt in 1 2 3 4 5; do
    echo "[$label] fetch attempt ${attempt}/5 (branch=${branch}, timeout=${fetch_timeout}s)"
    if GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
       https_proxy="$proxy" http_proxy="$proxy" \
       timeout --signal=TERM --kill-after=10 "$fetch_timeout" \
       git -C "$dir" fetch --no-tags "${depth[@]}" "$repo" "$branch"; then
      ok=1
      break
    fi
    echo "[$label] fetch attempt ${attempt}/5 failed, retry in 3s"
    sleep 3
  done
  if [[ "$ok" != "1" ]]; then
    if [[ "$required" == "1" ]]; then
      echo "[$label] ERROR: cannot fetch $branch from $repo (check $(tr 'a-z-' 'A-Z_' <<< "$label")_FETCH_PROXY / network);" \
           "refusing to start on the image's bundled revision" >&2
      exit 1
    fi
    echo "[$label] WARN: fetch failed, keep $(git -C "$dir" rev-parse --short HEAD)"
    return 0
  fi

  git -C "$dir" checkout -f -B "$branch" FETCH_HEAD
  echo "[$label] pinned to $branch @ $(git -C "$dir" rev-parse --short HEAD) (image: ${base_sha:-unknown})"

  # 编译产物（csrc/flash-attn 等）是镜像按 base_sha 预编译的：只替换 Python 源码没问题，
  # 分支若改了编译源码，运行时会 import 失败或 kernel 不匹配，需要重建镜像。
  if [[ -n "$base_sha" && "$#" -gt 0 ]] \
     && ! git -C "$dir" diff --quiet "$base_sha" HEAD -- "$@" 2>/dev/null; then
    echo "[$label] WARN: branch differs from the image build ($base_sha..HEAD) under: $*;" \
         "Python-only switch — rebuild the image if import or a kernel fails" >&2
  fi
}

# 可选：把镜像内的 vllm 固定到指定 fork 分支。
# 镜像是 editable install（__editable__.vllm-0.33.0+empty.pth 指向该目录），
# 换源码即生效、无需 pip 重装；不设置 VLLM_BRANCH 时使用镜像自带版本。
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
  export LD_LIBRARY_PATH="${_lib_paths}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# capture 尺寸必须为 (spec_tokens+1) 的整数倍
capture_sizes() {
  local seqs="${1:?max_num_seqs}" spec="${2:?spec_tokens}"
  python3 -c "s=$spec+1; print(','.join(str(s*i) for i in range(1,$seqs+1)))"
}

# prefill 图的 token 档位：P_PREFILL_CAPTURE_TOKENS（逗号分隔，支持中文逗号）。
# 缺省沿用 decode 风格的 (spec+1)*i 网格（旧行为）。纯 P 实例应显式给出与
# max_num_batched_tokens 对齐的档位，例如 4096,8192,16384；否则抓出来的
# 4..384 小图命中不了真实的 prefill chunk，等于白抓。
prefill_capture_sizes() {
  local seqs="${1:?max_num_seqs}" spec="${2:?spec_tokens}" configured="${3:-}"
  if [[ -z "$configured" ]]; then
    capture_sizes "$seqs" "$spec"
    return 0
  fi
  python3 - "$configured" <<'PY'
import sys

raw = sys.argv[1].replace("，", ",")
values = sorted({int(x) for x in raw.split(",") if x.strip()})
if not values or values[0] <= 0:
    raise SystemExit(f"P_PREFILL_CAPTURE_TOKENS 非法: {raw!r}")
print(",".join(map(str, values)))
PY
}

# 生成 V2 runner 的 compilation-config。
#   FULL_DECODE_ONLY：只按请求数建 decode 图（PD 的 decode 不做 prefill）
#   FULL / FULL_AND_PIECEWISE：prefill 按 token 数、decode 按请求数分别建图
#   PIECEWISE / NONE：统一按 token 数（旧行为）
# 第四个参数是可选的 prefill token 档位（P_PREFILL_CAPTURE_TOKENS）。
# 旧字段 cudagraph_capture_sizes 在 V2 runner 下已弃用。
compilation_config() {
  local mode="${1:?cudagraph_mode}" seqs="${2:?max_num_seqs}" spec="${3:?spec_tokens}"
  local configured="${4:-}"
  local tokens requests prefill
  tokens="$(capture_sizes "$seqs" "$spec")"
  prefill="$(prefill_capture_sizes "$seqs" "$spec" "$configured")"
  case "$mode" in
    FULL_DECODE_ONLY)
      requests="$(python3 -c "print(','.join(map(str, range(1,$seqs+1))))")"
      # 必须显式给空数组：省略该字段时 vLLM 会回退到 legacy shared_sizes，
      # 反而生成一套 prefill 网格。
      printf '{"cudagraph_mode":"%s","prefill_cudagraph_capture_token_sizes":[],"decode_cudagraph_capture_request_sizes":[%s]}' \
        "$mode" "$requests"
      ;;
    *FULL*)
      requests="$(python3 -c "print(','.join(map(str, range(1,$seqs+1))))")"
      printf '{"cudagraph_mode":"%s","prefill_cudagraph_capture_token_sizes":[%s],"decode_cudagraph_capture_request_sizes":[%s]}' \
        "$mode" "$prefill" "$requests"
      ;;
    *)
      printf '{"cudagraph_mode":"%s","prefill_cudagraph_capture_token_sizes":[%s]}' "$mode" "$prefill"
      ;;
  esac
}
