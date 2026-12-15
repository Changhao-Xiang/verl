#!/usr/bin/env bash
# Merge a verl FSDP checkpoint (actor/) into HuggingFace safetensors format (idempotent),
# then launch the full 16M px / 16k Thinking Mode lmms-eval suite via eval/run_lmms_eval_job.sh.
#
# Required env vars:
#   CKPT_ACTOR_DIR : path to <exp>/global_step_<N>/actor
# Optional env vars:
#   HF_MODEL_DIR   : target HF model directory (default: <dirname(CKPT_ACTOR_DIR)>/hf_model)
#   EVAL_NAME      : output folder name under $VERL_OUTPUT_ROOT/eval/ (required or derived)
#   FORCE_REMERGE  : set to 1 to force re-merging even if HF_MODEL_DIR already exists (default: 0)
#   SKIP_EVAL      : set to 1 to only merge and exit (default: 0)
#   All eval/run_lmms_eval_job.sh env vars (EVAL_TASKS, EVAL_MAX_TOKENS, EVAL_PER_GPU_CONCURRENCY, etc.)
set -euo pipefail

this_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
code_root="$(cd "$this_dir/.." && pwd)"
vero_dir="$code_root/cluster_env/vero-multidomain"

source "$vero_dir/activate.sh"

CKPT_ACTOR_DIR="${CKPT_ACTOR_DIR:?CKPT_ACTOR_DIR must point to <ckpt>/actor}"
if [[ ! -d "$CKPT_ACTOR_DIR" ]]; then
  echo "ERROR: CKPT_ACTOR_DIR does not exist: $CKPT_ACTOR_DIR" >&2
  exit 1
fi

ckpt_step_dir="$(dirname "$CKPT_ACTOR_DIR")"
HF_MODEL_DIR="${HF_MODEL_DIR:-$ckpt_step_dir/hf_model}"
FORCE_REMERGE="${FORCE_REMERGE:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"

if [[ "$FORCE_REMERGE" == "1" ]] || [[ ! -f "$HF_MODEL_DIR/.merge_complete" ]]; then
  tmp_dir="${HF_MODEL_DIR}.tmp.$$"
  rm -rf "$tmp_dir"
  mkdir -p "$(dirname "$HF_MODEL_DIR")"

  echo "[merge_and_eval] Merging FSDP checkpoint:"
  echo "  local_dir : $CKPT_ACTOR_DIR"
  echo "  target_dir: $HF_MODEL_DIR"

  t0="$(date +%s)"
  PYTHONPATH="$code_root:${PYTHONPATH:-}" \
    "$PYTHON_BIN" -m verl.model_merger merge \
      --backend fsdp \
      --local_dir "$CKPT_ACTOR_DIR" \
      --target_dir "$tmp_dir"

  # Ensure chat_template.jinja is present (Qwen3.5 Thinking Mode requires it).
  if [[ ! -f "$tmp_dir/chat_template.jinja" ]]; then
    if [[ -f "$CKPT_ACTOR_DIR/huggingface/chat_template.jinja" ]]; then
      cp "$CKPT_ACTOR_DIR/huggingface/chat_template.jinja" "$tmp_dir/chat_template.jinja"
    elif [[ -f "/home/zfs02/model/Qwen3.5-4B/chat_template.jinja" ]]; then
      cp "/home/zfs02/model/Qwen3.5-4B/chat_template.jinja" "$tmp_dir/chat_template.jinja"
    fi
  fi

  # Verify essential artifacts exist before committing atomically.
  if [[ ! -f "$tmp_dir/config.json" ]] || ! ls "$tmp_dir"/*.safetensors >/dev/null 2>&1; then
    echo "ERROR: Merged HF directory is missing config.json or *.safetensors: $tmp_dir" >&2
    exit 1
  fi

  date -Iseconds > "$tmp_dir/.merge_complete"
  rm -rf "$HF_MODEL_DIR"
  mv "$tmp_dir" "$HF_MODEL_DIR"
  t1="$(date +%s)"
  echo "[merge_and_eval] Merge completed in $((t1 - t0))s -> $HF_MODEL_DIR"
  ls -lh "$HF_MODEL_DIR"
else
  echo "[merge_and_eval] Reusing existing merged HF model: $HF_MODEL_DIR"
fi

if [[ "$SKIP_EVAL" == "1" ]]; then
  echo "[merge_and_eval] SKIP_EVAL=1, exiting after merge."
  exit 0
fi

export SERVE_MODEL="$HF_MODEL_DIR"
exec bash "$this_dir/run_lmms_eval_job.sh" "$@"
