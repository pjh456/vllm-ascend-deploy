#!/usr/bin/env bash
# Accuracy gate for the Qwen4 PD stack, built on evalscope.
#
# Usage (on 1.2):
#   bash scripts/quality/run_eval.sh <endpoint> <tag> [tier]
#
#   endpoint : http://100.69.1.2:8080/v1   (PD router, system under test)
#              http://127.0.0.1:8200/v1     (decode only, no PD transfer)
#   tag      : output dir name under runs/
#   tier     : 1 = gate (~15 min), 2 = extended, full = everything
#
# Env:
#   LIMIT_MULT  scale tier-1 limits (default 1)
#   BATCH       eval batch size / concurrency (default 8)
#   WORK_ROOT   default /home/ubuntu/quality/runs
#
# Dataset download path: HF_ENDPOINT (default hf-mirror.com); ModelScope is
# blocked on 1.2.
set -euo pipefail

ENDPOINT="${1:?usage: run_eval.sh <endpoint> <tag> [tier]}"
TAG="${2:?missing tag}"
TIER="${3:-1}"

source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
conda activate evalscope
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_ENABLE_HF_TRANSFER=0

BATCH="${BATCH:-8}"
LIMIT_MULT="${LIMIT_MULT:-1}"
WORK_ROOT="${WORK_ROOT:-/home/ubuntu/quality/runs}"
WORK="$WORK_ROOT/$TAG"
mkdir -p "$WORK"

# Greedy decoding keeps the two endpoints comparable sample-by-sample.
GEN='{"temperature":0,"max_tokens":2048}'

# Representative subsets keep MMLU/CMMLU cheap while covering STEM, humanities,
# social science and professional knowledge.
MMLU_SUBSETS='["abstract_algebra","college_mathematics","college_physics","high_school_biology","high_school_world_history","logical_fallacies","professional_law","professional_psychology","security_studies","virology"]'
# CMMLU is served by ModelScope only (evalscope/cmmlu is absent from HF), and
# ModelScope is unreachable from 1.2. Point CMMLU_ID at a local/HF parquet
# mirror before enabling it.
CMMLU_ID="${CMMLU_ID:-evalscope/cmmlu}"
CMMLU_SUBSETS='["college_physics","high_school_mathematics","high_school_chemistry","chinese_literature","computer_science","clinical_knowledge","college_programming","world_history"]'

run() {
    local datasets="$1" limit="$2" extra="${3:-}"
    # shellcheck disable=SC2086
    evalscope eval \
        --model qwen4 \
        --api-url "$ENDPOINT" \
        --eval-type openai_api \
        --dataset-hub huggingface \
        --eval-batch-size "$BATCH" \
        --generation-config "$GEN" \
        --seed 42 \
        --work-dir "$WORK" \
        --no-timestamp \
        --limit "$limit" \
        --datasets $datasets \
        ${extra:+--dataset-args "$extra"}
}

echo "[gate] endpoint=$ENDPOINT tag=$TAG tier=$TIER work=$WORK batch=$BATCH"

case "$TIER" in
    1)
        run gsm8k        $((200 * LIMIT_MULT))
        run math_500     $((150 * LIMIT_MULT))
        run mmlu         $((40  * LIMIT_MULT)) "{\"mmlu\":{\"subset_list\":$MMLU_SUBSETS}}"
        run arc          $((150 * LIMIT_MULT))
        run hellaswag    $((150 * LIMIT_MULT))
        ;;
    2)
        run gsm8k        400
        run math_500     300
        run mmlu         60 "{\"mmlu\":{\"subset_list\":$MMLU_SUBSETS}}"
        run arc          400
        run hellaswag    400
        run ifeval       200
        run cmmlu        30 "{\"cmmlu\":{\"dataset_id\":\"$CMMLU_ID\",\"subset_list\":$CMMLU_SUBSETS}}"
        ;;
    full)
        # 100000 = "no limit" (0 can mean zero samples in some adapters).
        run gsm8k        100000
        run math_500     100000
        run mmlu         100000
        run arc          100000
        run hellaswag    100000
        run gpqa_diamond 100000
        run ifeval       100000
        run humaneval    100000
        run cmmlu        100000 "{\"cmmlu\":{\"dataset_id\":\"$CMMLU_ID\"}}"
        ;;
    *)
        echo "unknown tier: $TIER" >&2
        exit 2
        ;;
esac

echo "[gate] done: $WORK"
find "$WORK/reports" -name '*.json' -maxdepth 3 -print 2>/dev/null | sort
