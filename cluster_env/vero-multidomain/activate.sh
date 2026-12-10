#!/usr/bin/env bash
# Portable activation for verl cu129 across Ubuntu 24.04 nodes and Ubuntu 22.04 pro5000-1.
# Designed for isolated code snapshots synced from MacBook via nju-gpu-cluster,
# decoupling code (CODE_ROOT) from server-side venv, datasets, checkpoints, and outputs.

_this_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_code_root="$(cd "$_this_dir/../.." && pwd)"

export ZFS_USER_ROOT="${ZFS_USER_ROOT:-/home/zfs01/xiangch}"
export VERL_CODE_ROOT="$_code_root"
export VERL_DATA_ROOT="${VERL_DATA_ROOT:-$ZFS_USER_ROOT/datasets}"
export VERL_CKPT_ROOT="${VERL_CKPT_ROOT:-$ZFS_USER_ROOT/checkpoints/verl}"
export VERL_OUTPUT_ROOT="${VERL_OUTPUT_ROOT:-$ZFS_USER_ROOT/outputs/verl}"

# Prefer the standalone uv environment under $ZFS_USER_ROOT/envs/verl-cu129,
# falling back to the legacy location during transition.
if [[ -n "${VERL_VENV_DIR:-}" ]]; then
  _venv="$VERL_VENV_DIR"
elif [[ -d "$ZFS_USER_ROOT/envs/verl-cu129" ]]; then
  _venv="$ZFS_USER_ROOT/envs/verl-cu129"
else
  _venv="$ZFS_USER_ROOT/verl/.venv-opd-vqa-cu129"
fi
export VERL_VENV_DIR="$_venv"

# Always prepend snapshot code root ahead of site-packages so local/snapshot edits win.
if [[ -x "$_venv/bin/python" ]]; then
  source "$_venv/bin/activate"
  export PYTHON_BIN="$_venv/bin/python"
  export PYTHONPATH="$_this_dir:$_code_root${PYTHONPATH:+:$PYTHONPATH}"
else
  # Ubuntu 22.04 nodes (e.g. pro5000-1) lack /usr/bin/python3.12; use standalone uv Python 3.12.
  _shim="/tmp/verl-py312-shim-$USER"
  mkdir -p "$_shim"
  ln -sf /home/xiangch/.local/bin/python3.12 "$_shim/python"
  ln -sf /home/xiangch/.local/bin/python3.12 "$_shim/python3"
  ln -sf /home/xiangch/.local/bin/python3.12 "$_shim/python3.12"
  export PATH="$_shim:$_venv/bin:$PATH"
  export PYTHON_BIN="$_shim/python"
  export PYTHONPATH="$_this_dir:$_code_root:$_venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
fi

if [[ -d "$_venv/uv-tools" ]]; then
  export PATH="$_venv/uv-tools:$PATH"
elif [[ -d "$ZFS_USER_ROOT/verl/.venvs/uv-tools" ]]; then
  export PATH="$ZFS_USER_ROOT/verl/.venvs/uv-tools:$PATH"
fi
export UV_PROJECT_ENVIRONMENT="$_venv"
export UV_NO_SYNC=1
export VERL_USE_UV=0
if [[ -d "$_venv/nltk_data" ]]; then
  export NLTK_DATA="$_venv/nltk_data"
  export NLTK_DATA_PATH="$_venv/nltk_data"
fi

if [[ -d /home/nfs04/cuda_tools/cuda-12.9 ]]; then
  export CUDA_HOME=/home/nfs04/cuda_tools/cuda-12.9
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if [[ -d "$_venv/python-dev-cu129/extracted/usr/include" ]]; then
  export CPATH="$_venv/python-dev-cu129/extracted/usr/include:$_venv/python-dev-cu129/extracted/usr/include/python3.12:${CPATH:-}"
elif [[ -d "$ZFS_USER_ROOT/verl/.venvs/python-dev-cu129/extracted/usr/include" ]]; then
  export CPATH="$ZFS_USER_ROOT/verl/.venvs/python-dev-cu129/extracted/usr/include:$ZFS_USER_ROOT/verl/.venvs/python-dev-cu129/extracted/usr/include/python3.12:${CPATH:-}"
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Respect CUDA_VISIBLE_DEVICES already injected by nju-gpu-cluster unless VERO_GPUS is set.
export CUDA_VISIBLE_DEVICES="${VERO_GPUS:-${CUDA_VISIBLE_DEVICES:-4,5,6,7}}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled
export RAY_USAGE_STATS_ENABLED=0
export RAY_DEDUP_LOGS=0
export DO_NOT_TRACK=1
export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1

# Single-node safe NCCL flags (avoids host IB/plugin conflicts).
export NCCL_NET=Socket
export NCCL_NET_PLUGIN=none
export NCCL_IB_DISABLE=1
export NCCL_CUMEM_ENABLE=0
export NCCL_CUMEM_HOST_ENABLE=0

_host_tag="$(hostname -s 2>/dev/null || echo host)"
_cache_root="${VERL_CACHE_ROOT:-$ZFS_USER_ROOT/.cache/verl-cu129}"
export TORCHINDUCTOR_CACHE_DIR="$_cache_root/${_host_tag}-vero/inductor"
export TRITON_CACHE_DIR="$_cache_root/${_host_tag}-vero/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
