#!/usr/bin/env bash
# Portable activation for verl cu129 across Ubuntu 24.04 nodes and Ubuntu 22.04 pro5000-1.
root=/home/zfs01/xiangch/verl
venv="$root/.venv-opd-vqa-cu129"
verl_src="$root/.venvs/verl-vqa-v0.8.0"
this_dir="$root/cluster_env/vero-multidomain"

if [[ -x "$venv/bin/python" ]]; then
  source "$venv/bin/activate"
  export PYTHON_BIN="$venv/bin/python"
  export PYTHONPATH="$this_dir:$verl_src"
else
  # pro5000-1 (Ubuntu 22.04) lacks /usr/bin/python3.12; use standalone uv Python 3.12.
  shim="/tmp/verl-py312-shim-$USER"
  mkdir -p "$shim"
  ln -sf /home/xiangch/.local/bin/python3.12 "$shim/python"
  ln -sf /home/xiangch/.local/bin/python3.12 "$shim/python3"
  ln -sf /home/xiangch/.local/bin/python3.12 "$shim/python3.12"
  export PATH="$shim:$venv/bin:$PATH"
  export PYTHON_BIN="$shim/python"
  export PYTHONPATH="$this_dir:$verl_src:$venv/lib/python3.12/site-packages"
fi

export PATH="$root/.venvs/uv-tools:$PATH"
export UV_PROJECT_ENVIRONMENT="$venv"
export UV_NO_SYNC=1
export VERL_USE_UV=0

if [[ -d /home/nfs04/cuda_tools/cuda-12.9 ]]; then
  export CUDA_HOME=/home/nfs04/cuda_tools/cuda-12.9
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

export CPATH="$root/.venvs/python-dev-cu129/extracted/usr/include:$root/.venvs/python-dev-cu129/extracted/usr/include/python3.12:${CPATH:-}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${VERO_GPUS:-4,5,6,7}"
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

host_tag="$(hostname -s 2>/dev/null || echo host)"
export TORCHINDUCTOR_CACHE_DIR="$root/.venvs/runtime-cache/${host_tag}-vero/inductor"
export TRITON_CACHE_DIR="$root/.venvs/runtime-cache/${host_tag}-vero/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
