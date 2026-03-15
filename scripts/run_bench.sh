#!/bin/bash
# ChartMimic benchmark runner for OpenAI-compatible servers.
#
# Usage:
#   bash scripts/run_bench.sh <host:port> <model_name> [task] [num_processes] [judge_host:port] [judge_model]
#
# Examples:
#   # Direct Mimic only (low-level eval, no judge needed)
#   bash scripts/run_bench.sh 10.0.0.1:8000 Qwen2.5-VL-72B
#
#   # Direct Mimic with high-level eval (judge model on same server)
#   bash scripts/run_bench.sh 10.0.0.1:8000 Qwen2.5-VL-72B direct 1 10.0.0.1:8000 Qwen2.5-VL-72B
#
#   # Direct Mimic with high-level eval (judge model on different server)
#   bash scripts/run_bench.sh 10.0.0.1:8000 Qwen2.5-VL-72B direct 4 10.0.0.2:8001 gpt-4o
#
#   # All tasks, 4 workers, with judge
#   bash scripts/run_bench.sh 10.0.0.1:8000 Qwen2.5-VL-72B all 4 10.0.0.2:8001 gpt-4o
#
# Arguments:
#   host:port        - OpenAI-compatible API endpoint for the test model
#   model_name       - Model name for the API (e.g., Qwen2.5-VL-72B)
#   task             - "direct" (default), "customized", or "all"
#   num_processes    - Number of parallel workers (default: 1)
#   judge_host:port  - (Optional) OpenAI-compatible endpoint for the judge model (high-level eval)
#   judge_model      - (Optional) Judge model name. If not set, high-level eval is skipped.

set -e

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate chartmimic

if [ $# -lt 2 ]; then
    echo "Usage: bash scripts/run_bench.sh <host:port> <model_name> [task] [num_processes] [judge_host:port] [judge_model]"
    exit 1
fi

HOST_PORT=$1
MODEL_NAME=$2
TASK=${3:-direct}
NUM_PROCESSES=${4:-1}
JUDGE_HOST_PORT=${5:-}
JUDGE_MODEL=${6:-}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_PATH="$(cd "$SCRIPT_DIR/.." && pwd)"

# Set OpenAI-compatible API endpoint
export OPENAI_BASE_URL="http://${HOST_PORT}/v1"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"

echo "============================================"
echo "ChartMimic Benchmark"
echo "============================================"
echo "API endpoint:   ${OPENAI_BASE_URL}"
echo "Model:          ${MODEL_NAME}"
echo "Task:           ${TASK}"
echo "Num processes:  ${NUM_PROCESSES}"
if [ -n "$JUDGE_MODEL" ]; then
echo "Judge endpoint: http://${JUDGE_HOST_PORT}/v1"
echo "Judge model:    ${JUDGE_MODEL}"
else
echo "Judge model:    (not set, skip high-level eval)"
fi
echo "Project path:   ${PROJECT_PATH}"
echo "============================================"

# Check dataset exists
if [ ! -d "${PROJECT_PATH}/dataset" ]; then
    echo "[ERROR] Dataset not found at ${PROJECT_PATH}/dataset"
    echo "Please download it first:"
    echo "  cd ${PROJECT_PATH}"
    echo "  mkdir dataset"
    echo "  wget https://huggingface.co/datasets/ChartMimic/ChartMimic/resolve/main/dataset-iclr.tar.gz"
    echo "  tar -xzvf dataset-iclr.tar.gz -C dataset"
    exit 1
fi

# Detect dataset version (new: direct_600/direct_1800, old: ori_500)
if [ -d "${PROJECT_PATH}/dataset/direct_600" ]; then
    DIRECT_DATASET_DIR="${PROJECT_PATH}/dataset/direct_600"
    CUSTOMIZED_DATASET_DIR="${PROJECT_PATH}/dataset/customized_600"
    echo "Detected: ICLR dataset version (600)"
elif [ -d "${PROJECT_PATH}/dataset/direct_1800" ]; then
    DIRECT_DATASET_DIR="${PROJECT_PATH}/dataset/direct_1800"
    CUSTOMIZED_DATASET_DIR="${PROJECT_PATH}/dataset/customized_1800"
    echo "Detected: ICLR dataset version (1800)"
elif [ -d "${PROJECT_PATH}/dataset/ori_500" ]; then
    DIRECT_DATASET_DIR="${PROJECT_PATH}/dataset/ori_500"
    CUSTOMIZED_DATASET_DIR="${PROJECT_PATH}/dataset/customized_500"
    echo "Detected: legacy dataset version (500)"
else
    echo "[ERROR] No valid dataset directory found under ${PROJECT_PATH}/dataset/"
    ls "${PROJECT_PATH}/dataset/"
    exit 1
fi

run_direct() {
    local agent_type="DirectAgent"
    local prompt_path="${PROJECT_PATH}/chart2code/prompts/DirectAgent/gpt-4-vision-preview.json"
    local dataset_dir="${DIRECT_DATASET_DIR}"
    local result_dir="${PROJECT_PATH}/results/direct"

    # --- Step 1: Generate model responses ---
    local gen_config="${PROJECT_PATH}/eval_configs/_bench_direct_${MODEL_NAME}.yaml"
    cat > "$gen_config" <<YAML
agent:
  name: ${agent_type}
  prompt_path: ${prompt_path}

llm:
  ${MODEL_NAME}:
    name: gpt
    engine: ${MODEL_NAME}
    context_length: 16384
    max_tokens: 16384
    temperature: 0.0
    top_p: 1
    retry_delays: 10
    max_retry_iters: 15
    stop: []

run:
  chart2code:
    name: chart2code
    dataset_dir: ${dataset_dir}
    result_dir: ${result_dir}
    num_processes: ${NUM_PROCESSES}
YAML

    echo ""
    echo ">>> [Step 1/5] Generating model responses (Direct Mimic)..."
    cd "${PROJECT_PATH}"
    python chart2code/main.py \
        --cfg_path "$gen_config" \
        --tasks chart2code \
        --model "${MODEL_NAME}"

    local result_json="${result_dir}/chart2code_${MODEL_NAME}_${agent_type}_results.json"
    echo ">>> Results saved to: ${result_json}"

    # --- Step 2: code_checker ---
    echo ""
    echo ">>> [Step 2/5] Extracting and running code (code_checker)..."
    python chart2code/utils/post_process/code_checker.py \
        --input_file "${result_json}" \
        --template_type direct

    # --- Step 3: code_interpreter ---
    echo ""
    echo ">>> [Step 3/5] Running code (code_interpreter)..."
    python chart2code/utils/post_process/code_interpreter.py \
        --input_file "${result_json}" \
        --template_type direct

    # --- Step 4: Low-level evaluation ---
    echo ""
    echo ">>> [Step 4/5] Running low-level evaluation (code4evaluation)..."
    local eval_config="${PROJECT_PATH}/eval_configs/_bench_eval_direct_${MODEL_NAME}.yaml"
    cat > "$eval_config" <<YAML
agent:
  name: DirectAgent
  prompt_path: null

llm:
  ${MODEL_NAME}:
    name: gpt
    engine: ${MODEL_NAME}
    context_length: 16384
    max_tokens: 16384
    temperature: 0.1
    top_p: 0.95
    retry_delays: 20
    max_retry_iters: 15
    stop: []

run:
  code4evaluation:
    name: code4evaluation
    original_dataset_dir: ${dataset_dir}
    generated_dataset_dir: ${result_dir}
    template_type: direct
    num_processes: 20
    result_dir: ${result_dir}
YAML
    python chart2code/main.py \
        --cfg_path "$eval_config" \
        --tasks code4evaluation \
        --model "${MODEL_NAME}"

    # --- Step 5: High-level evaluation (optional, needs judge model) ---
    if [ -n "$JUDGE_MODEL" ]; then
        echo ""
        echo ">>> [Step 5/5] Running high-level evaluation (gpt4evaluation) with judge: ${JUDGE_MODEL}..."

        # Switch API endpoint to judge server
        export OPENAI_BASE_URL="http://${JUDGE_HOST_PORT}/v1"

        local highlevel_config="${PROJECT_PATH}/eval_configs/_bench_highlevel_direct_${MODEL_NAME}.yaml"
        cat > "$highlevel_config" <<YAML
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
    original_dataset_dir: ${dataset_dir}
    generated_dataset_dir: ${result_dir}/chart2code_${MODEL_NAME}_${agent_type}_results
    template_type: direct
    num_processes: ${NUM_PROCESSES}
    result_dir: ${result_dir}
YAML
        python chart2code/main.py \
            --cfg_path "$highlevel_config" \
            --tasks gpt4evaluation \
            --model "${JUDGE_MODEL}" \
            --evaluation_dir "${result_dir}/chart2code_${MODEL_NAME}_${agent_type}_results/direct"

        # Restore API endpoint back to test model
        export OPENAI_BASE_URL="http://${HOST_PORT}/v1"
    else
        echo ""
        echo ">>> [Step 5/5] Skipped high-level eval (no judge model specified)"
    fi

    echo ""
    echo "============================================"
    echo "Direct Mimic evaluation complete!"
    echo "Results: ${result_json}"
    echo "============================================"
}

run_customized() {
    local agent_type="EditAgent"
    local dataset_dir="${CUSTOMIZED_DATASET_DIR}"
    local result_dir="${PROJECT_PATH}/results/customized"

    # --- Step 1: Generate model responses ---
    local gen_config="${PROJECT_PATH}/eval_configs/_bench_customized_${MODEL_NAME}.yaml"
    cat > "$gen_config" <<YAML
agent:
  name: ${agent_type}
  prompt_path: null

llm:
  ${MODEL_NAME}:
    name: gpt
    engine: ${MODEL_NAME}
    context_length: 16384
    max_tokens: 16384
    temperature: 0.0
    top_p: 1
    retry_delays: 10
    max_retry_iters: 15
    stop: []

run:
  chartedit:
    name: chartedit
    dataset_dir: ${dataset_dir}
    result_dir: ${result_dir}
    num_processes: ${NUM_PROCESSES}
YAML

    echo ""
    echo ">>> [Step 1/5] Generating model responses (Customized Mimic)..."
    cd "${PROJECT_PATH}"
    python chart2code/main.py \
        --cfg_path "$gen_config" \
        --tasks chartedit \
        --model "${MODEL_NAME}"

    local result_json="${result_dir}/chartedit_${MODEL_NAME}_${agent_type}_results.json"
    echo ">>> Results saved to: ${result_json}"

    # --- Step 2: code_checker ---
    echo ""
    echo ">>> [Step 2/5] Extracting and running code (code_checker)..."
    python chart2code/utils/post_process/code_checker.py \
        --input_file "${result_json}" \
        --template_type customized

    # --- Step 3: code_interpreter ---
    echo ""
    echo ">>> [Step 3/5] Running code (code_interpreter)..."
    python chart2code/utils/post_process/code_interpreter.py \
        --input_file "${result_json}" \
        --template_type customized

    # --- Step 4: Low-level evaluation ---
    echo ""
    echo ">>> [Step 4/5] Running low-level evaluation (code4evaluation)..."
    local eval_config="${PROJECT_PATH}/eval_configs/_bench_eval_customized_${MODEL_NAME}.yaml"
    cat > "$eval_config" <<YAML
agent:
  name: EditAgent
  prompt_path: null

llm:
  ${MODEL_NAME}:
    name: gpt
    engine: ${MODEL_NAME}
    context_length: 16384
    max_tokens: 16384
    temperature: 0.1
    top_p: 0.95
    retry_delays: 20
    max_retry_iters: 15
    stop: []

run:
  code4evaluation:
    name: code4evaluation
    original_dataset_dir: ${dataset_dir}
    generated_dataset_dir: ${result_dir}
    template_type: customized
    num_processes: 20
    result_dir: ${result_dir}
YAML
    python chart2code/main.py \
        --cfg_path "$eval_config" \
        --tasks code4evaluation \
        --model "${MODEL_NAME}"

    # --- Step 5: High-level evaluation (optional, needs judge model) ---
    if [ -n "$JUDGE_MODEL" ]; then
        echo ""
        echo ">>> [Step 5/5] Running high-level evaluation (gpt4evaluation) with judge: ${JUDGE_MODEL}..."

        export OPENAI_BASE_URL="http://${JUDGE_HOST_PORT}/v1"

        local highlevel_config="${PROJECT_PATH}/eval_configs/_bench_highlevel_customized_${MODEL_NAME}.yaml"
        cat > "$highlevel_config" <<YAML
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
    original_dataset_dir: ${dataset_dir}
    generated_dataset_dir: ${result_dir}/chartedit_${MODEL_NAME}_${agent_type}_results
    template_type: customized
    num_processes: ${NUM_PROCESSES}
    result_dir: ${result_dir}
YAML
        python chart2code/main.py \
            --cfg_path "$highlevel_config" \
            --tasks gpt4evaluation \
            --model "${JUDGE_MODEL}" \
            --evaluation_dir "${result_dir}/chartedit_${MODEL_NAME}_${agent_type}_results/customized"

        export OPENAI_BASE_URL="http://${HOST_PORT}/v1"
    else
        echo ""
        echo ">>> [Step 5/5] Skipped high-level eval (no judge model specified)"
    fi

    echo ""
    echo "============================================"
    echo "Customized Mimic evaluation complete!"
    echo "Results: ${result_json}"
    echo "============================================"
}

case "$TASK" in
    direct)
        run_direct
        ;;
    customized)
        run_customized
        ;;
    all)
        run_direct
        run_customized
        ;;
    *)
        echo "[ERROR] Unknown task: ${TASK}. Use 'direct', 'customized', or 'all'."
        exit 1
        ;;
esac
