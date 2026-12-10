#!/usr/bin/env bash
# End-to-end DP=N vLLM + Thinking-Mode Rejection Sampling job wrapper for nju-gpu-cluster.
# Automatically uses CUDA_VISIBLE_DEVICES injected by nju_gpu.py, launches one vLLM server
# per GPU, runs run_rejection_sampling.py, and cleanly terminates all vLLM servers on exit.
set -euo pipefail

this_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Keep Inductor/Triton compile caches on fast local disk rather than NFS.
export VERL_CACHE_ROOT="${VERL_CACHE_ROOT:-/tmp/verl-cu129-cache-${USER:-xiangch}}"
source "$this_dir/activate.sh"

GPUS_CSV="${SERVE_GPUS:-${CUDA_VISIBLE_DEVICES:?CUDA_VISIBLE_DEVICES must be set}}"
BASE_PORT="${BASE_PORT:-18400}"
RS_WORK_DIR="${RS_WORK_DIR:-$VERL_OUTPUT_ROOT/vero_rs_qwen35_4b}"
LOG_DIR="${SERVE_LOG_DIR:-$RS_WORK_DIR/vllm_logs}"

mkdir -p "$RS_WORK_DIR" "$LOG_DIR"
IFS=, read -ra gpu_list <<< "$GPUS_CSV"

# Pick a contiguous block of free localhost ports starting at BASE_PORT.
BASE_PORT="$("$PYTHON_BIN" - "$BASE_PORT" "${#gpu_list[@]}" <<'PY'
import socket, sys
start, count = int(sys.argv[1]), int(sys.argv[2])
for base in range(start, 28000, 10):
    ok = True
    socks = []
    for p in range(base, base + count):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind(("127.0.0.1", p))
            socks.append(s)
        except OSError:
            s.close()
            ok = False
            break
    for s in socks:
        s.close()
    if ok:
        print(base)
        raise SystemExit(0)
raise SystemExit("No free contiguous port block found")
PY
)"
export SERVE_GPUS="$GPUS_CSV"
export BASE_PORT
export SERVE_LOG_DIR="$LOG_DIR"

cleanup_vllm() {
  local rc=$?
  echo "[run_rs_job] Cleaning up vLLM servers (rc=$rc)..." >&2
  for i in "${!gpu_list[@]}"; do
    local gpu="${gpu_list[$i]}"
    local port=$((BASE_PORT + i))
    local pidfile="$LOG_DIR/vllm_gpu${gpu}_port${port}.pid"
    if [[ -f "$pidfile" ]]; then
      local pid
      pid="$(cat "$pidfile" 2>/dev/null || true)"
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
      fi
    fi
  done
  sleep 3
  for i in "${!gpu_list[@]}"; do
    local gpu="${gpu_list[$i]}"
    local port=$((BASE_PORT + i))
    local pidfile="$LOG_DIR/vllm_gpu${gpu}_port${port}.pid"
    if [[ -f "$pidfile" ]]; then
      local pid
      pid="$(cat "$pidfile" 2>/dev/null || true)"
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
      fi
    fi
  done
}
trap cleanup_vllm EXIT TERM INT

echo "[run_rs_job] Pre-warming vLLM Python imports into local page cache..."
"$PYTHON_BIN" -c "import torch, vllm, vllm.entrypoints.openai.api_server" || true

bash "$this_dir/serve_qwen35_vllm.sh"

endpoints=()
for i in "${!gpu_list[@]}"; do
  port=$((BASE_PORT + i))
  endpoints+=("http://127.0.0.1:${port}/v1")
done

echo "[run_rs_job] Starting run_rejection_sampling.py on ${#endpoints[@]} endpoints: ${endpoints[*]}"
"$PYTHON_BIN" "$this_dir/run_rejection_sampling.py" \
  --endpoints "${endpoints[@]}" \
  --work-dir "$RS_WORK_DIR" \
  "$@"
