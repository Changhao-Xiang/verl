#!/usr/bin/env bash
# Sequential 4-GPU pipeline on exact 1.0-epoch budget parity:
#   Stage 0: Resume Mixed RL from global_step_80 -> global_step_84 (4 steps, exact 1.0 epoch)
#   Stage 1: Single-Domain Expert — Perception (counting_grounding_search, 1 epoch)
#   Stage 2: Single-Domain Expert — Reasoning  (stem, 1 epoch)
#   Stage 3: Single-Domain Expert — IF         (captioning_IF, 1 epoch)
# All 4 runs share identical pure on-policy GRPO (bsz=64, mini=64, seq-mean-token-mean,
# k3+ KL=0.01, token TIS=2.0, official Qwen3.5 rollout/val params, 16M px).
set -euo pipefail

this_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$this_dir/activate.sh"

wait_gpus_idle() {
  local gpus="${CUDA_VISIBLE_DEVICES:?CUDA_VISIBLE_DEVICES must be set}"
  for attempt in $(seq 1 30); do
    local busy=0
    while IFS=, read -r idx mem util; do
      mem="${mem// /}"
      if [[ "${mem:-0}" -ge 1000 ]]; then
        busy=1
      fi
    done < <(nvidia-smi -i "$gpus" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)
    if [[ "$busy" -eq 0 ]]; then
      echo "[pipeline] GPUs ($gpus) clean and idle."
      return 0
    fi
    echo "[pipeline] Waiting for GPUs ($gpus) memory release (attempt $attempt/30)..."
    sleep 5
  done
  echo "[pipeline] ERROR: GPUs ($gpus) still busy after 150s." >&2
  return 1
}

STAGE_IDX=0

run_stage() {
  local label="$1"
  local exp_name="$2"
  local train_subdir="$3"
  local epochs="$4"
  local max_steps="$5"
  local save_freq="$6"
  local test_freq="$7"
  local done_marker="$8"
  local sid="s${STAGE_IDX}"
  STAGE_IDX=$((STAGE_IDX + 1))

  if [[ -n "$done_marker" && -d "$done_marker" ]]; then
    echo "[pipeline] [SKIP] $label already completed ($done_marker exists)."
    return 0
  fi

  wait_gpus_idle
  # Keep Ray temp dir name short (<=7 chars) so AF_UNIX plasma_store socket stays < 107 bytes.
  local tag="${sid}-$(printf '%04x' $((RANDOM)))"
  local ray_tmp="$ZFS_USER_ROOT/ray_tmp/$tag"
  local ray_spill="$ZFS_USER_ROOT/ray_tmp/sp-$tag"

  echo "================================================================================"
  echo "[pipeline] [$(date '+%F %T')] STARTING $label: exp=$exp_name subdir=$train_subdir epochs=$epochs steps=$max_steps"
  echo "================================================================================"

  SKIP_IDLE_CHECK=1 \
  VERO_EXPERIMENT_NAME="$exp_name" \
  VERO_TRAIN_SUBDIR="$train_subdir" \
  VERO_TOTAL_EPOCHS="$epochs" \
  VERO_TOTAL_STEPS="$max_steps" \
  VERO_SAVE_FREQ="$save_freq" \
  VERO_TEST_FREQ="$test_freq" \
  VERO_RESUME_MODE=auto \
  VERO_RAY_TMP_DIR="$ray_tmp" \
  VERO_RAY_SPILL_DIR="$ray_spill" \
  bash "$this_dir/train_mix_grpo_4gpu.sh"

  echo "[pipeline] [$(date '+%F %T')] FINISHED $label ($exp_name)."
  rm -rf "$ray_tmp" "$ray_spill" 2>/dev/null || true
  sleep 10
}

# Stage 0: Mixed RL exact 1.0 epoch (resume global_step_80 -> global_step_84; no inline val)
run_stage \
  "Stage 0: Mixed RL 1.0-epoch completion (step 80 -> 84)" \
  "mixed-rl-grpo-onpol-tis-k3p-qwen35-4b-n4-8k" \
  "mix_train" \
  "1" \
  "84" \
  "84" \
  "-1" \
  "$VERL_CKPT_ROOT/mixed-rl-grpo-onpol-tis-k3p-qwen35-4b-n4-8k/global_step_84"

# Stage 1: Single-Domain Expert — Perception (counting_grounding_search, 1 epoch; no inline val)
run_stage \
  "Stage 1: Single-Domain Expert — Perception (counting_grounding_search)" \
  "expert-perception-onpol-tis-k3p-qwen35-4b-n4-8k" \
  "counting_grounding_search" \
  "1" \
  "null" \
  "14" \
  "-1" \
  ""

# Stage 2: Single-Domain Expert — Reasoning (stem, 1 epoch; no inline val)
run_stage \
  "Stage 2: Single-Domain Expert — Reasoning (stem)" \
  "expert-reasoning-onpol-tis-k3p-qwen35-4b-n4-8k" \
  "stem" \
  "1" \
  "null" \
  "14" \
  "-1" \
  ""

# Stage 3: Single-Domain Expert — Instruction Following (captioning_IF, 1 epoch; no inline val)
run_stage \
  "Stage 3: Single-Domain Expert — Instruction Following (captioning_IF)" \
  "expert-if-onpol-tis-k3p-qwen35-4b-n4-8k" \
  "captioning_IF" \
  "1" \
  "null" \
  "14" \
  "-1" \
  ""

echo "================================================================================"
echo "[pipeline] [$(date '+%F %T')] ALL 4 STAGES COMPLETED SUCCESSFULLY!"
echo "================================================================================"
