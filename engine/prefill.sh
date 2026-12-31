#!/usr/bin/env bash
# Prefill 实例：参数全部由环境变量按约定生成，见 build_args.sh。
set -euo pipefail
source "$(dirname "$0")/common.sh"
source "$(dirname "$0")/build_args.sh"

: "${P_PORT:?P_PORT 未设置}"
: "${P_NPUS:?P_NPUS 未设置}"

export ASCEND_RT_VISIBLE_DEVICES="$P_NPUS"

MAX_SEQS="$(effective P MAX_NUM_SEQS)"
SPEC="$(effective P SPEC_TOKENS)"
CAPTURE_MODE="$(effective P CAPTURE_MODE)"
PREFILL_TOKENS="$(effective P PREFILL_CAPTURE_TOKENS)"
SPEC_METHOD="$(effective P SPEC_METHOD)"
SPEC_ENFORCE_EAGER="$(effective P SPEC_ENFORCE_EAGER)"
SPEC_INDEX_SHARE="$(effective P SPEC_INDEX_SHARE)"
: "${MAX_SEQS:?MAX_NUM_SEQS 未设置}" "${SPEC:?SPEC_TOKENS 未设置}" "${CAPTURE_MODE:?P_CAPTURE_MODE 未设置}"

build_args P
install_extra_pip_packages P

ARGS+=(
  --compilation-config
  "$(compilation_config "$CAPTURE_MODE" "$MAX_SEQS" "$SPEC" "$PREFILL_TOKENS")"
)

# 投机解码：
#   DRAFT 非空           -> 外部 draft 模型（dflash 等）
#   DRAFT 为空且 SPEC>0  -> 模型自带的 MTP 头（Qwen4 用 qwen3_5_mtp）
if [[ -n "${DRAFT:-}" ]]; then
  ARGS+=(
    --speculative-config
    "{\"method\":\"${SPEC_METHOD:-dflash}\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":$SPEC}"
  )
elif (( SPEC > 0 )); then
  SPEC_METHOD="${SPEC_METHOD:-qwen3_5_mtp}"
  if [[ "$SPEC_METHOD" == dflash* ]]; then
    echo "[prefill] SPEC_METHOD=${SPEC_METHOD} 需要 DRAFT，但 DRAFT 为空" >&2
    exit 1
  fi
  ARGS+=(
    --speculative-config
    "{\"method\":\"$SPEC_METHOD\",\"num_speculative_tokens\":$SPEC,\"enforce_eager\":${SPEC_ENFORCE_EAGER:-false},\"index_share_for_mtp_iteration\":${SPEC_INDEX_SHARE:-false}}"
  )
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' vllm serve "$MODEL" "${ARGS[@]}"
  echo
  exit 0
fi

export LOG_DEDUPE_TAG=prefill
exec python3 "$(dirname "$0")/log_dedupe.py" -- vllm serve "$MODEL" "${ARGS[@]}"
