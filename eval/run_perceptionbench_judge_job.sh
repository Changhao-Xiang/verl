#!/usr/bin/env bash
# Score an lmms-eval samples_vero_perceptionbench*.jsonl file using the official PerceptionBench
# Judge via OpenRouter Decisions API (`google/gemini-decision-1`, 0 output tokens, no GPU needed),
# reading credentials from $ZFS_USER_ROOT/.env (`OPENROUTER_API_KEY`) or environment variables.
set -euo pipefail

this_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
code_root="$(cd "$this_dir/.." && pwd)"
vero_dir="$code_root/cluster_env/vero-multidomain"

source "$vero_dir/activate.sh"
LMMS_PY="${LMMS_EVAL_VENV:-$ZFS_USER_ROOT/envs/lmms-eval}/bin/python"

if [[ -f "$ZFS_USER_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ZFS_USER_ROOT/.env"
  set +a
fi

SAMPLES_JSONL="${SAMPLES_JSONL:?SAMPLES_JSONL must point to samples_vero_perceptionbench*.jsonl}"
OUT_DIR="${OUT_DIR:-$(dirname "$SAMPLES_JSONL")/perceptionbench_judge}"
JUDGE_BASE_URL="${OPENROUTER_DECISIONS_URL:-https://openrouter.ai/api/alpha/decisions}"
JUDGE_API_KEY="${OPENROUTER_API_KEY:?OPENROUTER_API_KEY must be set}"
JUDGE_MODEL="${OPENROUTER_JUDGE_MODEL:-google/gemini-decision-1}"
JUDGE_CONCURRENCY="${JUDGE_CONCURRENCY:-16}"

mkdir -p "$OUT_DIR"

echo "[perceptionbench_judge] Scoring $SAMPLES_JSONL with judge=$JUDGE_MODEL ($JUDGE_BASE_URL), concurrency=$JUDGE_CONCURRENCY"
"$LMMS_PY" "$this_dir/score_perceptionbench_judge.py" \
  --samples-jsonl "$SAMPLES_JSONL" \
  --judge-base-url "$JUDGE_BASE_URL" \
  --judge-api-key "$JUDGE_API_KEY" \
  --judge-model "$JUDGE_MODEL" \
  --concurrency "$JUDGE_CONCURRENCY" \
  --output-dir "$OUT_DIR"
