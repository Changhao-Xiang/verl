#!/usr/bin/env bash
# Launch DP=N independent tp=1 vLLM OpenAI servers for Qwen3.5-4B (one per GPU).
# Example:
#   SERVE_GPUS=6,7 BASE_PORT=18400 bash cluster_env/vero-multidomain/serve_qwen35_vllm.sh
set -euo pipefail

this_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$this_dir/activate.sh"

MODEL="${SERVE_MODEL:-/home/zfs02/model/Qwen3.5-4B}"
GPUS_CSV="${SERVE_GPUS:-${CUDA_VISIBLE_DEVICES:-6,7}}"
BASE_PORT="${BASE_PORT:-18400}"
LOG_DIR="${SERVE_LOG_DIR:-$VERL_OUTPUT_ROOT/vero_rs_qwen35_4b/vllm_logs}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-32768}"
SERVE_MIN_PIXELS="${SERVE_MIN_PIXELS:-65536}"
SERVE_MAX_PIXELS="${SERVE_MAX_PIXELS:-262144}"
if [[ -z "${LIMIT_MM_PER_PROMPT:-}" ]]; then
  LIMIT_MM_PER_PROMPT='{"image": 1, "video": 0}'
fi
ENFORCE_EAGER="${ENFORCE_EAGER:-false}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"

mkdir -p "$LOG_DIR"
IFS=, read -ra gpu_list <<< "$GPUS_CSV"

# Verify target GPUs are idle before claiming.
"$PYTHON_BIN" - "$GPUS_CSV" <<'CHECK'
import subprocess, sys
for line in subprocess.check_output(
    ["nvidia-smi", "-i", sys.argv[1], "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
    text=True,
).splitlines():
    idx, mem, util = map(int, line.split(","))
    assert mem < 1000 and util < 5, f"GPU {idx} is busy: {mem} MiB / {util}%"
print("Verified idle GPUs for vLLM:", sys.argv[1], flush=True)
CHECK

eager_flag=()
if [[ "$ENFORCE_EAGER" == "true" ]]; then
  eager_flag=(--enforce-eager)
fi

extra_flags=()
if [[ -n "$EXTRA_VLLM_ARGS" ]]; then
  # shellcheck disable=SC2206
  extra_flags=($EXTRA_VLLM_ARGS)
fi

pids=()
ports=()
for i in "${!gpu_list[@]}"; do
  gpu="${gpu_list[$i]}"
  port=$((BASE_PORT + i))
  log="$LOG_DIR/vllm_gpu${gpu}_port${port}.log"
  pidfile="$LOG_DIR/vllm_gpu${gpu}_port${port}.pid"
  echo "Launching vLLM on GPU $gpu -> http://127.0.0.1:$port (max_num_seqs=$MAX_NUM_SEQS, eager=$ENFORCE_EAGER, log: $log)"
  CUDA_VISIBLE_DEVICES="$gpu" nohup setsid "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --served-model-name qwen35-4b \
    --host 127.0.0.1 \
    --port "$port" \
    --tensor-parallel-size 1 \
    --dtype bfloat16 \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --enable-prefix-caching \
    --limit-mm-per-prompt "$LIMIT_MM_PER_PROMPT" \
    --mm-processor-kwargs "{\"size\": {\"shortest_edge\": ${SERVE_MIN_PIXELS}, \"longest_edge\": ${SERVE_MAX_PIXELS}}}" \
    "${eager_flag[@]}" \
    "${extra_flags[@]}" \
    > "$log" 2>&1 < /dev/null &
  pid=$!
  echo "$pid" > "$pidfile"
  pids+=("$pid")
  ports+=("$port")
done

echo "Launched PIDs: ${pids[*]} on ports: ${ports[*]}"
