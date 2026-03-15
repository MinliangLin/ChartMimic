#!/bin/bash
# Run high-level (judge model) evaluation independently.
# Requires Step 1-3 to have been completed (generated PDFs must exist).
#
# Usage:
#   bash scripts/run_highlevel_eval.sh <judge_host:port> <judge_model> <test_model> [task] [num_processes]
#
# Examples:
#   bash scripts/run_highlevel_eval.sh 10.0.0.1:8000 Qwen2.5-VL-72B k2.5
#   bash scripts/run_highlevel_eval.sh 10.0.0.1:8000 gpt-4o k2.5 direct 4

set -e

eval "$(conda shell.bash hook)"
conda activate chartmimic

if [ $# -lt 3 ]; then
    echo "Usage: bash scripts/run_highlevel_eval.sh <judge_host:port> <judge_model> <test_model> [task] [num_processes]"
    exit 1
fi

JUDGE_HOST_PORT=$1
JUDGE_MODEL=$2
TEST_MODEL=$3
TASK=${4:-direct}
NUM_PROCESSES=${5:-1}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_PATH="$(cd "$SCRIPT_DIR/.." && pwd)"

export OPENAI_BASE_URL="http://${JUDGE_HOST_PORT}/v1"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"

echo "============================================"
echo "ChartMimic High-Level Evaluation"
echo "============================================"
echo "Judge endpoint: ${OPENAI_BASE_URL}"
echo "Judge model:    ${JUDGE_MODEL}"
echo "Test model:     ${TEST_MODEL}"
echo "Task:           ${TASK}"
echo "Num processes:  ${NUM_PROCESSES}"
echo "Project path:   ${PROJECT_PATH}"
echo "============================================"

# Detect dataset version
if [ -d "${PROJECT_PATH}/dataset/direct_600" ]; then
    DIRECT_DATASET_DIR="${PROJECT_PATH}/dataset/direct_600"
    CUSTOMIZED_DATASET_DIR="${PROJECT_PATH}/dataset/customized_600"
elif [ -d "${PROJECT_PATH}/dataset/direct_1800" ]; then
    DIRECT_DATASET_DIR="${PROJECT_PATH}/dataset/direct_1800"
    CUSTOMIZED_DATASET_DIR="${PROJECT_PATH}/dataset/customized_1800"
elif [ -d "${PROJECT_PATH}/dataset/ori_500" ]; then
    DIRECT_DATASET_DIR="${PROJECT_PATH}/dataset/ori_500"
    CUSTOMIZED_DATASET_DIR="${PROJECT_PATH}/dataset/customized_500"
else
    echo "[ERROR] No valid dataset directory found"
    exit 1
fi

run_highlevel_direct() {
    local result_dir="${PROJECT_PATH}/results/direct"
    local gen_dir="${result_dir}/chart2code_${TEST_MODEL}_DirectAgent_results/direct"

    if [ ! -d "$gen_dir" ]; then
        echo "[ERROR] Generated results not found: ${gen_dir}"
        echo "Please run the full benchmark first (Steps 1-3)."
        exit 1
    fi

    local n_pdfs=$(find "$gen_dir" -name "*.pdf" -not -name "*_log_*" | wc -l)
    echo "Found ${n_pdfs} generated PDFs in ${gen_dir}"

    local config="${PROJECT_PATH}/eval_configs/_bench_highlevel_direct_${TEST_MODEL}_${JUDGE_MODEL}.yaml"
    cat > "$config" <<YAML
agent:
  name: GPT4EvaluationAgent
  prompt_path: ${PROJECT_PATH}/chart2code/prompts/GPT4EvaluationAgent/gpt-4-vision-preview.json

llm:
  ${JUDGE_MODEL}:
    name: gpt
    engine: ${JUDGE_MODEL}
    context_length: 16384
    max_tokens: 16384
    temperature: 0.1
    top_p: 0.95
    retry_delays: 20
    max_retry_iters: 15
    stop: []

run:
  gpt4evaluation:
    name: gpt4evaluation
    original_dataset_dir: ${DIRECT_DATASET_DIR}
    generated_dataset_dir: ${result_dir}/chart2code_${TEST_MODEL}_DirectAgent_results
    template_type: direct
    num_processes: ${NUM_PROCESSES}
    result_dir: ${result_dir}
YAML

    echo ""
    echo ">>> Running high-level evaluation (judge: ${JUDGE_MODEL})..."
    cd "${PROJECT_PATH}"
    python chart2code/main.py \
        --cfg_path "$config" \
        --tasks gpt4evaluation \
        --model "${JUDGE_MODEL}" \
        --evaluation_dir "$gen_dir"

    echo ""
    echo "============================================"
    echo "High-level evaluation complete!"
    echo "Results dir: ${result_dir}"
    echo "============================================"
}

run_highlevel_customized() {
    local result_dir="${PROJECT_PATH}/results/customized"
    local gen_dir="${result_dir}/chartedit_${TEST_MODEL}_EditAgent_results/customized"

    if [ ! -d "$gen_dir" ]; then
        echo "[ERROR] Generated results not found: ${gen_dir}"
        echo "Please run the full benchmark first (Steps 1-3)."
        exit 1
    fi

    local n_pdfs=$(find "$gen_dir" -name "*.pdf" -not -name "*_log_*" | wc -l)
    echo "Found ${n_pdfs} generated PDFs in ${gen_dir}"

    local config="${PROJECT_PATH}/eval_configs/_bench_highlevel_customized_${TEST_MODEL}_${JUDGE_MODEL}.yaml"
    cat > "$config" <<YAML
agent:
  name: GPT4EvaluationAgent
  prompt_path: ${PROJECT_PATH}/chart2code/prompts/GPT4EvaluationAgent/gpt-4-vision-preview.json

llm:
  ${JUDGE_MODEL}:
    name: gpt
    engine: ${JUDGE_MODEL}
    context_length: 16384
    max_tokens: 16384
    temperature: 0.1
    top_p: 0.95
    retry_delays: 20
    max_retry_iters: 15
    stop: []

run:
  gpt4evaluation:
    name: gpt4evaluation
    original_dataset_dir: ${CUSTOMIZED_DATASET_DIR}
    generated_dataset_dir: ${result_dir}/chartedit_${TEST_MODEL}_EditAgent_results
    template_type: customized
    num_processes: ${NUM_PROCESSES}
    result_dir: ${result_dir}
YAML

    echo ""
    echo ">>> Running high-level evaluation (judge: ${JUDGE_MODEL})..."
    cd "${PROJECT_PATH}"
    python chart2code/main.py \
        --cfg_path "$config" \
        --tasks gpt4evaluation \
        --model "${JUDGE_MODEL}" \
        --evaluation_dir "$gen_dir"

    echo ""
    echo "============================================"
    echo "High-level evaluation complete!"
    echo "Results dir: ${result_dir}"
    echo "============================================"
}

case "$TASK" in
    direct)
        run_highlevel_direct
        ;;
    customized)
        run_highlevel_customized
        ;;
    all)
        run_highlevel_direct
        run_highlevel_customized
        ;;
    *)
        echo "[ERROR] Unknown task: ${TASK}. Use 'direct', 'customized', or 'all'."
        exit 1
        ;;
esac
