#!/usr/bin/env bash
# 无顶层副作用的引擎工具函数库：参数生成、capture 网格、git 源码 pin。
# 可被 engine/*.sh source，也可单独 source 做单元测试（不要求 HOST_ID/MODEL 等环境）。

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
    local retry_sleep="${GIT_RETRY_SLEEP_S:-3}"
    echo "[$label] fetch attempt ${attempt}/5 failed, retry in ${retry_sleep}s"
    sleep "$retry_sleep"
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

# 变量名推导不出正确 flag 的，在这里显式映射
declare -A ALIAS=(
  [SERVED_NAME]=served-model-name
  [TP]=tensor-parallel-size
  [PREFIX_RETENTION]=prefix-cache-retention-interval
  [TOOL_PARSER]=tool-call-parser
  [CHAT_TEMPLATE_KWARGS]=default-chat-template-kwargs
  [MODEL_LOADER_CONFIG]=model-loader-extra-config
  [ENABLE_EP]=enable-expert-parallel
)

# 去掉 P_/D_/S_ 前缀后命中这些后缀的变量不生成参数
#   NPUS / CAPTURE_MODE / COMPILATION_CONFIG：由脚本自行拼装
#   SPEC_*：给 prefill.sh / decode.sh / single.sh 拼装 speculative-config 用
#   EXTRA_PIP_PACKAGES：给 common.sh 补装镜像外的包用
SKIP_KEYS=" NPUS CAPTURE_MODE PREFILL_CAPTURE_TOKENS COMPILATION_CONFIG SPEC_TOKENS SPEC_METHOD SPEC_ENFORCE_EAGER SPEC_INDEX_SHARE EXTRA_PIP_PACKAGES "

ARGS=()

_flag_of() {
  local key=$1
  if [[ -n "${ALIAS[$key]:-}" ]]; then
    printf '%s' "${ALIAS[$key]}"
  else
    printf '%s' "$key" | tr '[:upper:]_' '[:lower:]-'
  fi
}

# 逗号分隔的多个 JSON 文件按顺序深层合并：对象递归合并，数组/标量后者覆盖前者。
# 只用于 additional-config 这类可以整体合并的 JSON 参数。
merge_json_files() {
  python3 - "$1" <<'PY'
import json
import sys

out = {}


def merge(dst, src):
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            merge(dst[key], value)
        else:
            dst[key] = value


for path in sys.argv[1].split(","):
    with open(path.removeprefix("@"), encoding="utf-8") as fh:
        merge(out, json.load(fh))
print(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
PY
}

_add() {
  local key=$1 val=$2 flag
  [[ -z "$val" ]] && return 0
  flag="$(_flag_of "$key")"
  case "$val" in
    true)  ARGS+=("--$flag"); return 0 ;;
    false) return 0 ;;
    @*)
      if [[ "$flag" == "additional-config" && "$val" == *,* ]]; then
        val="$(merge_json_files "${val#@}")"
      else
        val="$(cat "${val#@}")"
      fi
      ;;
  esac
  ARGS+=("--$flag" "$val")
}

build_args() {
  local prefix="${1:?P 或 D}" name suffix pkey
  ARGS=()

  # 1) COMMON_ 共享参数（被 <prefix>_ 同名覆盖时跳过）
  while IFS= read -r name; do
    [[ "$name" == COMMON_* ]] || continue
    suffix="${name#COMMON_}"
    case " $SKIP_KEYS " in *" $suffix "*) continue ;; esac
    pkey="${prefix}_${suffix}"
    [[ -n "${!pkey:-}" ]] && continue
    _add "$suffix" "${!name}"
  done < <(env | cut -d= -f1 | sort)

  # 2) 本实例前缀参数
  while IFS= read -r name; do
    [[ "$name" == "${prefix}_"* ]] || continue
    suffix="${name#${prefix}_}"
    case " $SKIP_KEYS " in *" $suffix "*) continue ;; esac
    _add "$suffix" "${!name}"
  done < <(env | cut -d= -f1 | sort)

  # vLLM #24945: image understanding breaks when device normalization runs.
  if [[ "${COMMON_MM_DEVICE_DO_NORMALIZE:-true}" == "false" ]]; then
    ARGS+=("--no-mm-device-do-normalize")
  fi
}

# 取派生值（如 capture 尺寸）：<prefix>_SUFFIX > COMMON_SUFFIX > SUFFIX
effective() {
  local prefix="${1:?P 或 D}" suffix="${2:?SUFFIX}" pkey ckey
  pkey="${prefix}_${suffix}"
  ckey="COMMON_${suffix}"
  if [[ -n "${!pkey+x}" ]]; then printf '%s' "${!pkey}"; return 0; fi
  if [[ -n "${!ckey+x}" ]]; then printf '%s' "${!ckey}"; return 0; fi
  if [[ -n "${!suffix+x}" ]]; then printf '%s' "${!suffix}"; fi
}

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

_ENGINE_LIB_LOADED=1
