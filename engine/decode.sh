#!/usr/bin/env bash
# Decode 实例：参数全部由环境变量按约定生成，见 build_args.sh。
set -euo pipefail
source "$(dirname "$0")/common.sh"
source "$(dirname "$0")/build_args.sh"

: "${D_PORT:?D_PORT 未设置}"
: "${D_NPUS:?D_NPUS 未设置}"

export ASCEND_RT_VISIBLE_DEVICES="$D_NPUS"

MAX_SEQS="$(effective D MAX_NUM_SEQS)"
SPEC="$(effective D SPEC_TOKENS)"
CAPTURE_MODE="$(effective D CAPTURE_MODE)"
: "${MAX_SEQS:?MAX_NUM_SEQS 未设置}" "${SPEC:?SPEC_TOKENS 未设置}" "${D_CAPTURE_MODE:?D_CAPTURE_MODE 未设置}"

build_args D
install_extra_pip_packages D

ARGS+=(
  --compilation-config
  "$(compilation_config "$CAPTURE_MODE" "$MAX_SEQS" "$SPEC")"
)

if [[ -n "${DRAFT:-}" ]]; then
  ARGS+=(
    --speculative-config
    "{\"method\":\"${SPEC_METHOD:-dflash}\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":$SPEC}"
  )
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' vllm serve "$MODEL" "${ARGS[@]}"
  echo
  exit 0
fi

export LOG_DEDUPE_TAG=decode
export LOG_DEDUPE_RANKS="$(effective D TP)"
exec python3 "$(dirname "$0")/log_dedupe.py" -- vllm serve "$MODEL" "${ARGS[@]}"
