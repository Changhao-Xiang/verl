#!/usr/bin/env bash
# Launch DP=N independent tp=1 vLLM OpenAI servers for Qwen3.5-4B (one per GPU).
# Example:
#   SERVE_GPUS=1,7 BASE_PORT=18400 bash serve_qwen35_vllm.sh
set -euo pipefail

this_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$this_dir/activate.sh"

MODEL="${SERVE_MODEL:-/home/zfs02/model/Qwen3.5-4B}"
GPUS_CSV="${SERVE_GPUS:-${CUDA_VISIBLE_DEVICES:-1,7}}"
BASE_PORT="${BASE_PORT:-18400}"
LOG_DIR="${SERVE_LOG_DIR:-$VERL_OUTPUT_ROOT/vero_rs_qwen35_4b/vllm_logs}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.88}"
ENFORCE_EAGER="${ENFORCE_EAGER:-auto}"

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
elif [[ "$ENFORCE_EAGER" == "auto" ]]; then
  cap="$("$PYTHON_BIN" -c "import torch; print(torch.cuda.get_device_capability(${gpu_list[0]})[0])" 2>/dev/null || echo 0)"
  if [[ "$cap" -ge 12 ]]; then
    eager_flag=(--enforce-eager)
  fi
fi

pids=()
ports=()
for i in "${!gpu_list[@]}"; do
  gpu="${gpu_list[$i]}"
  port=$((BASE_PORT + i))
  log="$LOG_DIR/vllm_gpu${gpu}_port${port}.log"
  pidfile="$LOG_DIR/vllm_gpu${gpu}_port${port}.pid"
  echo "Launching vLLM on GPU $gpu -> http://127.0.0.1:$port (log: $log)"
  CUDA_VISIBLE_DEVICES="$gpu" nohup setsid "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --served-model-name qwen35-4b \
    --host 127.0.0.1 \
    --port "$port" \
    --tensor-parallel-size 1 \
    --dtype bfloat16 \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-num-seqs 128 \
    --max-num-batched-tokens 16384 \
    --enable-prefix-caching \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' \
    --mm-processor-kwargs '{"size": {"shortest_edge": 65536, "longest_edge": 262144}}' \
    "${eager_flag[@]}" \
    > "$log" 2>&1 < /dev/null &
  pid=$!
  echo "$pid" > "$pidfile"
  pids+=("$pid")
  ports+=("$port")
done

echo "Launched PIDs: ${pids[*]} on ports: ${ports[*]}"
