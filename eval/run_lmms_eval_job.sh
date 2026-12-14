#!/usr/bin/env bash
# End-to-end DP=N vLLM (verl-cu129) + Thinking Proxy + lmms-eval (envs/lmms-eval) launcher
# for nju-gpu-cluster. Uses official Qwen3.5-4B Thinking Mode parameters with max_tokens=16384.
set -euo pipefail

this_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
code_root="$(cd "$this_dir/.." && pwd)"
vero_dir="$code_root/cluster_env/vero-multidomain"

# Keep Inductor/Triton compile caches on local disk only when /tmp has >= 20 GiB free.
if [[ -z "${VERL_CACHE_ROOT:-}" ]]; then
  _tmp_avail_gb="$(df -BG --output=avail /tmp 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo 0)"
  if [[ "${_tmp_avail_gb:-0}" -ge 20 ]]; then
    export VERL_CACHE_ROOT="/tmp/verl-cu129-cache-${USER:-xiangch}"
  fi
fi
source "$vero_dir/activate.sh"

LMMS_VENV="${LMMS_EVAL_VENV:-$ZFS_USER_ROOT/envs/lmms-eval}"
LMMS_PY="$LMMS_VENV/bin/python"
if [[ ! -x "$LMMS_PY" ]]; then
  echo "ERROR: lmms-eval python not found at $LMMS_PY" >&2
  exit 1
fi

GPUS_CSV="${SERVE_GPUS:-${CUDA_VISIBLE_DEVICES:?CUDA_VISIBLE_DEVICES must be set}}"
IFS=, read -ra gpu_list <<< "$GPUS_CSV"
NGPUS="${#gpu_list[@]}"

EVAL_NAME="${EVAL_NAME:-qwen35_4b_base_thinking16k}"
EVAL_OUT_DIR="${EVAL_OUT_DIR:-$VERL_OUTPUT_ROOT/eval/$EVAL_NAME}"
EVAL_TASKS="${EVAL_TASKS:-vero_mix_val,vero_countqa,vero_perceptionbench,vero_zoombench,vero_mathvision_testmini,vero_mathvista_testmini,vero_mmmu_pro_standard,vero_mmmu_pro_vision,vero_ifbench,vero_mm_ifeval}"
EVAL_MAX_TOKENS="${EVAL_MAX_TOKENS:-16384}"
EVAL_TEMP="${EVAL_TEMP:-1.0}"
EVAL_TOP_P="${EVAL_TOP_P:-0.95}"
EVAL_TOP_K="${EVAL_TOP_K:-20}"
EVAL_MIN_P="${EVAL_MIN_P:-0.0}"
EVAL_PRESENCE_PENALTY="${EVAL_PRESENCE_PENALTY:-1.5}"
EVAL_REPETITION_PENALTY="${EVAL_REPETITION_PENALTY:-1.0}"
EVAL_PER_GPU_CONCURRENCY="${EVAL_PER_GPU_CONCURRENCY:-16}"
EVAL_CONCURRENCY="${EVAL_CONCURRENCY:-$((NGPUS * EVAL_PER_GPU_CONCURRENCY))}"
EVAL_MIN_PIXELS="${EVAL_MIN_PIXELS:-65536}"
EVAL_MAX_PIXELS="${EVAL_MAX_PIXELS:-16777216}"
EVAL_RESUME="${EVAL_RESUME:-1}"
EVAL_PER_TASK_LOOP="${EVAL_PER_TASK_LOOP:-1}"
WAIT_READY_S="${WAIT_READY_S:-1800}"

# Ensure vLLM max_model_len comfortably holds multi-image prompt + 16k completion tokens.
export SERVE_MODEL="${SERVE_MODEL:-/home/zfs02/model/Qwen3.5-4B}"
export SERVE_MIN_PIXELS="$EVAL_MIN_PIXELS"
export SERVE_MAX_PIXELS="$EVAL_MAX_PIXELS"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-24576}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
if [[ -z "${LIMIT_MM_PER_PROMPT:-}" ]]; then
  LIMIT_MM_PER_PROMPT='{"image": 8, "video": 0}'
fi
export LIMIT_MM_PER_PROMPT
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"

LOG_DIR="${SERVE_LOG_DIR:-$EVAL_OUT_DIR/vllm_logs}"
mkdir -p "$EVAL_OUT_DIR" "$LOG_DIR"

# Find (NGPUS + 1) contiguous free localhost ports: first NGPUS for vLLM, last 1 for proxy.
BASE_PORT="$("$PYTHON_BIN" - "${BASE_PORT:-18500}" "$((NGPUS + 1))" <<'PY'
import socket, sys
start, count = int(sys.argv[1]), int(sys.argv[2])
for base in range(start, 29000, 10):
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
PROXY_PORT=$((BASE_PORT + NGPUS))

export SERVE_GPUS="$GPUS_CSV"
export BASE_PORT
export SERVE_LOG_DIR="$LOG_DIR"

PROXY_PID=""
cleanup_all() {
  local rc=$?
  echo "[run_lmms_eval_job] Cleaning up proxy and vLLM servers (rc=$rc)..." >&2
  if [[ -n "$PROXY_PID" ]] && kill -0 "$PROXY_PID" 2>/dev/null; then
    kill -TERM "$PROXY_PID" 2>/dev/null || true
  fi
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
  if [[ -n "$PROXY_PID" ]] && kill -0 "$PROXY_PID" 2>/dev/null; then
    kill -KILL "$PROXY_PID" 2>/dev/null || true
  fi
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
trap cleanup_all EXIT TERM INT

echo "[run_lmms_eval_job] Pre-warming vLLM Python imports into local page cache..."
"$PYTHON_BIN" -c "import torch, vllm, vllm.entrypoints.openai.api_server" || true

bash "$vero_dir/serve_qwen35_vllm.sh"

backends=()
for i in "${!gpu_list[@]}"; do
  port=$((BASE_PORT + i))
  backends+=("http://127.0.0.1:${port}/v1")
done

PROXY_LOG="$LOG_DIR/thinking_proxy_port${PROXY_PORT}.log"
echo "[run_lmms_eval_job] Starting vllm_thinking_proxy on port $PROXY_PORT -> ${backends[*]}"
"$LMMS_PY" "$this_dir/vllm_thinking_proxy.py" \
  --port "$PROXY_PORT" \
  --backends "${backends[@]}" \
  --max-tokens "$EVAL_MAX_TOKENS" \
  --temperature "$EVAL_TEMP" \
  --top-p "$EVAL_TOP_P" \
  --top-k "$EVAL_TOP_K" \
  --min-p "$EVAL_MIN_P" \
  --presence-penalty "$EVAL_PRESENCE_PENALTY" \
  --repetition-penalty "$EVAL_REPETITION_PENALTY" \
  --enable-thinking \
  --wait-ready-s "$WAIT_READY_S" \
  > "$PROXY_LOG" 2>&1 &
PROXY_PID=$!

# Wait until proxy /health responds 200 (implies all vLLM backends are ready).
# Also fail fast if the proxy or any launched vLLM server exits unexpectedly.
"$LMMS_PY" - "$PROXY_PORT" "$PROXY_PID" "$WAIT_READY_S" "$LOG_DIR" "$BASE_PORT" "$GPUS_CSV" <<'PY'
import os, sys, time, urllib.request
port, proxy_pid, timeout_s = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
log_dir, base_port, gpus_csv = sys.argv[4], int(sys.argv[5]), sys.argv[6]
vllm_pids = []
for i, gpu in enumerate(gpus_csv.split(",")):
    p = base_port + i
    pf = os.path.join(log_dir, f"vllm_gpu{gpu}_port{p}.pid")
    lf = os.path.join(log_dir, f"vllm_gpu{gpu}_port{p}.log")
    if os.path.exists(pf):
        vllm_pids.append((gpu, p, int(open(pf).read().strip()), lf))

deadline = time.time() + timeout_s
while True:
    try:
        os.kill(proxy_pid, 0)
    except OSError:
        raise SystemExit("ERROR: vllm_thinking_proxy exited unexpectedly before becoming ready")
    for gpu, p, vpid, lf in vllm_pids:
        try:
            os.kill(vpid, 0)
        except OSError:
            tail = ""
            if os.path.exists(lf):
                tail = "\n".join(open(lf, errors="replace").read().splitlines()[-20:])
            raise SystemExit(
                f"ERROR: vLLM on GPU {gpu} (port {p}, pid {vpid}) exited unexpectedly.\n"
                f"--- tail {lf} ---\n{tail}"
            )
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
            if resp.status == 200:
                print(f"[run_lmms_eval_job] Proxy + all vLLM backends READY on port {port}", flush=True)
                raise SystemExit(0)
    except Exception:
        pass
    if time.time() > deadline:
        raise SystemExit(f"ERROR: Proxy not ready after {timeout_s}s")
    time.sleep(5)
PY

echo "[run_lmms_eval_job] Running lmms-eval tasks=$EVAL_TASKS concurrency=$EVAL_CONCURRENCY out=$EVAL_OUT_DIR"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LMMS_IMAGE_ENCODE_FORMAT="${LMMS_IMAGE_ENCODE_FORMAT:-JPEG}"
export LMMS_IMAGE_JPEG_QUALITY="${LMMS_IMAGE_JPEG_QUALITY:-92}"
# Sync shared nltk_data (~35MB) into node-local $HOME/nltk_data with go-w permissions so
# NLTK 3.9+ does not reject NFS nobody:nogroup ownership.
if [[ -d "$ZFS_USER_ROOT/envs/verl-cu129/nltk_data" ]] && [[ ! -d "$HOME/nltk_data/taggers/averaged_perceptron_tagger_eng" ]]; then
  rm -rf "$HOME/nltk_data"
  cp -r "$ZFS_USER_ROOT/envs/verl-cu129/nltk_data" "$HOME/nltk_data"
  chmod -R go-w "$HOME/nltk_data"
fi
export NLTK_DATA="$HOME/nltk_data"
export NLTK_DATA_PATH="$HOME/nltk_data"
export OPENAI_API_KEY="EMPTY"
export OPENAI_API_BASE="http://127.0.0.1:${PROXY_PORT}/v1"
export PYTHONPATH="$vero_dir:$this_dir/lmms_tasks:$this_dir/third_party:$code_root"
# Keep HF datasets arrow cache & temp files on shared ZFS (avoids filling small / or /tmp on GPU nodes).
# NOTE: lmms-eval's _resolve_hf_datasets_cache_dir() redirects remote HF_DATASETS_CACHE to /tmp unless
# LMMS_EVAL_DATASETS_CACHE is explicitly set.
export HF_HOME="${HF_HOME:-$ZFS_USER_ROOT/.cache/hf-eval}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export LMMS_EVAL_DATASETS_CACHE="${LMMS_EVAL_DATASETS_CACHE:-$ZFS_USER_ROOT/.cache/lmms-eval-datasets}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZFS_USER_ROOT/.cache}"
export TMPDIR="${TMPDIR:-$ZFS_USER_ROOT/.cache/tmp}"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$LMMS_EVAL_DATASETS_CACHE" "$TMPDIR"

MODEL_ARGS="model=qwen35-4b,base_url=http://127.0.0.1:${PROXY_PORT}/v1,api_key=EMPTY,num_cpus=${EVAL_CONCURRENCY},timeout=1500,min_pixels=${EVAL_MIN_PIXELS},max_pixels=${EVAL_MAX_PIXELS},prefix_aware_queue=True"
SUMMARY_JSON="$EVAL_OUT_DIR/summary_results.json"

merge_task_summary() {
  local task_name="$1"
  local task_dir="$2"
  "$LMMS_PY" - "$SUMMARY_JSON" "$task_name" "$task_dir" <<'PY'
import glob, json, os, sys
summary_path, task_name, task_dir = sys.argv[1], sys.argv[2], sys.argv[3]
cands = sorted(
    glob.glob(os.path.join(task_dir, "**", "*_results.json"), recursive=True),
    key=os.path.getmtime,
    reverse=True,
)
if not cands:
    raise SystemExit(0)
with open(cands[0], encoding="utf-8") as f:
    data = json.load(f)
task_res = (data.get("results") or {}).get(task_name)
if not task_res:
    raise SystemExit(0)
summary = {}
if os.path.exists(summary_path):
    try:
        summary = json.load(open(summary_path, encoding="utf-8"))
    except Exception:
        summary = {}
summary.setdefault("results", {})[task_name] = task_res
summary.setdefault("result_files", {})[task_name] = cands[0]
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
compact = {k: round(v, 4) for k, v in task_res.items() if isinstance(v, (int, float)) and "stderr" not in k}
print(f"[run_lmms_eval_job] RESULT {task_name}: {compact}", flush=True)
PY
}

FAILED_TASKS=()
if [[ "$EVAL_PER_TASK_LOOP" == "1" ]]; then
  IFS=, read -ra task_list <<< "$EVAL_TASKS"
  total_tasks="${#task_list[@]}"
  echo "[run_lmms_eval_job] Per-task loop enabled ($total_tasks tasks, resume=$EVAL_RESUME) reusing persistent vLLM + proxy."
  for idx in "${!task_list[@]}"; do
    task="$(echo "${task_list[$idx]}" | xargs)"
    [[ -z "$task" ]] && continue
    task_out="$EVAL_OUT_DIR/by_task/$task"
    mkdir -p "$task_out"

    if [[ "$EVAL_RESUME" == "1" ]]; then
      existing_res="$(ls -t "$task_out"/*/*_results.json "$task_out"/*_results.json 2>/dev/null | head -n 1 || true)"
      if [[ -n "$existing_res" ]] && grep -q "\"$task\"" "$existing_res" 2>/dev/null; then
        echo "[run_lmms_eval_job] [$((idx + 1))/$total_tasks] SKIP $task (already completed: $existing_res)"
        merge_task_summary "$task" "$task_out" || true
        continue
      fi
    fi

    echo "[run_lmms_eval_job] [$((idx + 1))/$total_tasks] START task=$task out=$task_out"
    if "$LMMS_PY" -m lmms_eval \
      --model async_openai \
      --model_args "$MODEL_ARGS" \
      --include_path "$this_dir/lmms_tasks" \
      --tasks "$task" \
      --output_path "$task_out" \
      --log_samples \
      "$@"; then
      echo "[run_lmms_eval_job] [$((idx + 1))/$total_tasks] DONE task=$task"
      merge_task_summary "$task" "$task_out" || true
    else
      rc=$?
      echo "[run_lmms_eval_job] [$((idx + 1))/$total_tasks] FAILED task=$task (rc=$rc); continuing remaining tasks..." >&2
      FAILED_TASKS+=("$task")
    fi
  done
else
  "$LMMS_PY" -m lmms_eval \
    --model async_openai \
    --model_args "$MODEL_ARGS" \
    --include_path "$this_dir/lmms_tasks" \
    --tasks "$EVAL_TASKS" \
    --output_path "$EVAL_OUT_DIR" \
    --log_samples \
    "$@"
fi

# Automatically run Stage-2 LLM/VLM judges (default: official deepseek-flash API) if samples exist.
# Non-fatal when external API is unreachable on headless cluster nodes (can be run locally afterwards).
if [[ -f "$ZFS_USER_ROOT/.secrets/deepseek_judge.env" ]]; then
  # shellcheck disable=SC1091
  source "$ZFS_USER_ROOT/.secrets/deepseek_judge.env"
fi
MM_SAMPLES="$(ls -t \
  "$EVAL_OUT_DIR"/by_task/vero_mm_ifeval/*/*samples_vero_mm_ifeval*.jsonl \
  "$EVAL_OUT_DIR"/*/*samples_vero_mm_ifeval*.jsonl \
  "$EVAL_OUT_DIR"/*samples_vero_mm_ifeval*.jsonl \
  2>/dev/null | head -n 1 || true)"
if [[ -n "$MM_SAMPLES" ]] && [[ -n "${MM_IFEVAL_JUDGE_API_KEY:-}" ]]; then
  echo "[run_lmms_eval_job] Running MM-IFEval Stage-2 judge (${MM_IFEVAL_JUDGE_MODEL:-deepseek-flash}) on $MM_SAMPLES"
  "$LMMS_PY" "$this_dir/score_mm_ifeval_judge.py" \
    --samples-jsonl "$MM_SAMPLES" \
    --judge-base-url "${MM_IFEVAL_JUDGE_BASE_URL:-https://api.deepseek.com/v1}" \
    --judge-api-key "$MM_IFEVAL_JUDGE_API_KEY" \
    --judge-model "${MM_IFEVAL_JUDGE_MODEL:-deepseek-flash}" \
    --concurrency "${MM_IFEVAL_JUDGE_CONCURRENCY:-16}" \
    --output-dir "$(dirname "$MM_SAMPLES")/mm_ifeval_judge" \
    || echo "[run_lmms_eval_job] WARN: MM-IFEval Stage-2 judge failed (e.g., no outbound API on GPU node); samples saved at $MM_SAMPLES" >&2
fi

PB_SAMPLES="$(ls -t \
  "$EVAL_OUT_DIR"/by_task/vero_perceptionbench/*/*samples_vero_perceptionbench*.jsonl \
  "$EVAL_OUT_DIR"/*/*samples_vero_perceptionbench*.jsonl \
  "$EVAL_OUT_DIR"/*samples_vero_perceptionbench*.jsonl \
  2>/dev/null | head -n 1 || true)"
PB_API_KEY="${PERCEPTION_BENCH_JUDGE_API_KEY:-${MM_IFEVAL_JUDGE_API_KEY:-}}"
if [[ -n "$PB_SAMPLES" ]] && [[ -n "$PB_API_KEY" ]]; then
  PB_MODEL="${PERCEPTION_BENCH_JUDGE_MODEL:-${MM_IFEVAL_JUDGE_MODEL:-deepseek-flash}}"
  PB_BASE_URL="${PERCEPTION_BENCH_JUDGE_BASE_URL:-${MM_IFEVAL_JUDGE_BASE_URL:-https://api.deepseek.com/v1}}"
  PB_CONC="${PERCEPTION_BENCH_JUDGE_CONCURRENCY:-${MM_IFEVAL_JUDGE_CONCURRENCY:-16}}"
  echo "[run_lmms_eval_job] Running PerceptionBench Stage-2 judge ($PB_MODEL) on $PB_SAMPLES"
  "$LMMS_PY" "$this_dir/score_perceptionbench_judge.py" \
    --samples-jsonl "$PB_SAMPLES" \
    --judge-base-url "$PB_BASE_URL" \
    --judge-api-key "$PB_API_KEY" \
    --judge-model "$PB_MODEL" \
    --concurrency "$PB_CONC" \
    --output-dir "$(dirname "$PB_SAMPLES")/perceptionbench_judge" \
    || echo "[run_lmms_eval_job] WARN: PerceptionBench Stage-2 judge failed (e.g., no outbound API on GPU node); samples saved at $PB_SAMPLES" >&2
fi

if [[ "${#FAILED_TASKS[@]}" -gt 0 ]]; then
  echo "[run_lmms_eval_job] ERROR: The following tasks failed: ${FAILED_TASKS[*]}" >&2
  exit 1
fi
