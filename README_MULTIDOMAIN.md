# verl — Multimodal Multi-Domain RL & Capability Merging

Codebase for academic multimodal multi-domain RLVR and capability merging (Mix RL, Cascade RL, Model Merging, and OPD/Refresh) built on `verl` (`0.8.0.dev`, commit `7aed6b23` + 11 Qwen3.5 GRPO/OPD/cu129 patches).

## Repository Layout

- `verl/`: Patched `verl` core package (Qwen3.5 FSDP2/vLLM/OPD/cu129 compatibility fixes).
- `cluster_env/`: Shared `cu129` environment lockfile (`pyproject.toml`, `uv.lock`), compatibility patch (`compat.patch`), and `activate.sh` / `setup.sh` / `run.sh`.
- `cluster_env/vero-multidomain/`: Multi-domain RL & capability merging pipeline:
  - `vero_system_prompt.txt`: Unified post-`</think>` system prompt (`<think>...</think>` followed directly by the final answer, using `\boxed{}` for concise answers and omitting it for open-ended/IF).
  - `vero_reward/`: Upstream Vero reward verifier package.
  - `reward_vero.py`, `reward_vero_worker.py`, `reward_vero_async.py`: Unified post-`</think>` reward (`0.8 * acc + 0.2 * format`, no `<answer>` wrapper required), supporting continuous scores and programmatic IF grading.
  - `build_mix_dataset.py`: Builds 3-domain Vero-prompted train/val parquet mixes (supports `--per-domain-train 0` for all 36,107 rows).
  - `serve_qwen35_vllm.sh`, `run_rejection_sampling.py`, `run_rs_job.sh`: End-to-end DP vLLM serving + N× Thinking-mode rejection sampling (with abort-response guard, per-category QA sample logging, local compile cache, and automatic vLLM cleanup) & image pre-resizing.
  - `train_mix_4gpu.sh`: Multi-GPU GRPO training launcher.
  - `activate.sh`: Portable `cu129` environment activation across Ubuntu 22.04/24.04 nodes (exports `NLTK_DATA` / `NLTK_DATA_PATH` from `$VERL_VENV_DIR/nltk_data` for `punkt_tab` IF verifiers).
- `dataset/`: Dataset preparation scripts (`prepare_vero_by_category.py`, `prepare_multimodal_eval.py`, `prepare_opd_data.py`) and manifests.
- `scripts/`: Upstream `verl` helper scripts.

## Three Capability Dimensions (`Vero-600k`)

1. **Visual Perception**: `counting_grounding_search-pixmo` (`counting`)
2. **Visual Reasoning**: `stem-wemath20_pro` + `stem-wemath20_standard` (`numeric` / `multiple_choice` / `string_match`)
3. **Instruction Following**: `captioning_IF-mmif_23k_4o` (empty `instructions` filtered; programmatic `instructions.py` grading)

## Server Storage Layout & Job Submission (`nju-gpu-cluster`)

Code lives locally on MacBook and in this GitHub repository, synced per-job as an isolated snapshot via `nju-gpu-cluster`. Server-side storage under `/home/zfs01/xiangch` is decoupled by role:

- **Environments (`uv`)**: `/home/zfs01/xiangch/envs/verl-cu129` (auto-detected by `activate.sh`, with fallback to legacy `.venv-opd-vqa-cu129`)
- **Base models**: `/home/zfs02/model/...` and `/home/zfs01/xiangch/models/...`
- **Datasets**: `/home/zfs01/xiangch/datasets/...`
- **Checkpoints (weights + optimizer states)**: `/home/zfs01/xiangch/checkpoints/verl/<exp_name>`
- **Outputs (logs, rollouts, eval reports)**: `/home/zfs01/xiangch/outputs/verl/<exp_name>`

Example submission via `nju-gpu-cluster`:

```bash
python3 ~/.gemini/config/skills/nju-gpu-cluster/scripts/nju_gpu.py submit \
  --name vero-mix3-4b \
  --repo /Users/lockon/Desktop/Projects/verl \
  --gpus 4 \
  --cmd "VERO_EXPERIMENT_NAME=vero-mix3-qwen35-4b bash cluster_env/vero-multidomain/train_mix_4gpu.sh"
```

> Note: Datasets, model checkpoints, virtualenvs, logs, and `.env*` secrets are excluded from version control.
