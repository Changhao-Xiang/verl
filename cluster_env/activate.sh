#!/usr/bin/env bash
# Source this file to use the shared CUDA 12.9 environment and verl v0.8 source.
_verl_cluster_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$_verl_cluster_root/.venv-opd-vqa-cu129/bin/activate"
export PATH="$_verl_cluster_root/.venvs/uv-tools:$PATH"
export PYTHONPATH="$_verl_cluster_root/.venvs/verl-vqa-v0.8.0"
export UV_PROJECT_ENVIRONMENT="$_verl_cluster_root/.venv-opd-vqa-cu129"
export UV_NO_SYNC=1
export VERL_USE_UV=0
export CUDA_HOME=/home/nfs04/cuda_tools/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CPATH="$_verl_cluster_root/.venvs/python-dev-cu129/extracted/usr/include:$_verl_cluster_root/.venvs/python-dev-cu129/extracted/usr/include/python3.12:${CPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,5,7}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1
export WANDB_MODE=disabled
export RAY_USAGE_STATS_ENABLED=0
export RAY_DEDUP_LOGS=0
export DO_NOT_TRACK=1
export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export NCCL_CUMEM_ENABLE=0
export NCCL_CUMEM_HOST_ENABLE=0
export TORCHINDUCTOR_CACHE_DIR="$_verl_cluster_root/.venvs/runtime-cache/cu129/inductor"
export TRITON_CACHE_DIR="$_verl_cluster_root/.venvs/runtime-cache/cu129/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
cd "$_verl_cluster_root/.venvs/verl-vqa-v0.8.0"
unset _verl_cluster_root
