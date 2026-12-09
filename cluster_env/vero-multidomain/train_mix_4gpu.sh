#!/usr/bin/env bash
# 4-GPU 3-domain Mix GRPO smoke/formal run using unified Vero template reward.
set -euo pipefail
ulimit -c 0

this_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
code_root="$(cd "$this_dir/../.." && pwd)"

source "$this_dir/activate.sh"

IFS=, read -ra selected_gpus <<< "$CUDA_VISIBLE_DEVICES"
ngpus=${#selected_gpus[@]}

model="${VERO_MODEL:-/home/zfs02/model/Qwen3.5-4B}"
if [[ -n "${VERO_DATA_ROOT:-}" ]]; then
  data_root="$VERO_DATA_ROOT"
elif [[ -d "$VERL_DATA_ROOT/train/Vero-600k/verl_3domain_vero_filtered/mix_train" ]]; then
  data_root="$VERL_DATA_ROOT/train/Vero-600k/verl_3domain_vero_filtered"
else
  data_root="$VERL_DATA_ROOT/train/Vero-600k/verl_3domain_vero"
fi

exp_name="${VERO_EXPERIMENT_NAME:-vero-mix3-qwen35-4b}"
ckpt_dir="${VERO_CKPT_DIR:-$VERL_CKPT_ROOT/$exp_name}"
out_dir="${VERO_OUT_DIR:-$VERL_OUTPUT_ROOT/$exp_name}"
mkdir -p "$ckpt_dir" "$out_dir"

# Gather sharded parquet files as Hydra list strings.
train_files="$("$PYTHON_BIN" -c "import glob, json; print(json.dumps(sorted(glob.glob('$data_root/mix_train/train-*.parquet'))))")"
val_files="$("$PYTHON_BIN" -c "import glob, json; print(json.dumps(sorted(glob.glob('$data_root/mix_val/val-*.parquet'))))")"

# Verify target GPUs are idle before launch (skip if already verified by nju-gpu-cluster).
if [[ "${SKIP_IDLE_CHECK:-0}" != "1" ]]; then
  "$PYTHON_BIN" - "$CUDA_VISIBLE_DEVICES" <<'CHECK'
import subprocess, sys
for line in subprocess.check_output(
    ["nvidia-smi", "-i", sys.argv[1], "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
    text=True,
).splitlines():
    idx, mem, util = map(int, line.split(","))
    assert mem < 1000 and util < 5, f"GPU {idx} busy: {mem} MiB / {util}%"
print("Target GPUs verified idle:", sys.argv[1], flush=True)
CHECK
fi

cd "$code_root"
exec "$PYTHON_BIN" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  algorithm.norm_adv_by_std_in_grpo=True \
  data.train_files="$train_files" \
  data.val_files="$val_files" \
  data.train_batch_size=32 \
  data.val_batch_size=32 \
  data.max_prompt_length=4096 \
  data.max_response_length=4096 \
  data.filter_overlong_prompts=True \
  data.filter_overlong_prompts_workers=4 \
  data.truncation=error \
  +data.apply_chat_template_kwargs.enable_thinking=True \
  data.image_key=images \
  data.image_patch_size=16 \
  data.seed=42 \
  +data.mm_processor_kwargs.size.shortest_edge=65536 \
  +data.mm_processor_kwargs.size.longest_edge=262144 \
  actor_rollout_ref.model.path="$model" \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.actor.strategy=fsdp2 \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.optim.weight_decay=0.01 \
  actor_rollout_ref.actor.ppo_mini_batch_size=32 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=False \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.clip_ratio=0.2 \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
  actor_rollout_ref.actor.fsdp_config.fsdp_size="$ngpus" \
  actor_rollout_ref.actor.fsdp_config.entropy_from_logits_with_chunking=True \
  actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.fsdp_config.entropy_from_logits_with_chunking=True \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.75 \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=0.95 \
  actor_rollout_ref.rollout.top_k=20 \
  actor_rollout_ref.rollout.max_model_len=8192 \
  actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
  actor_rollout_ref.rollout.max_num_seqs=16 \
  actor_rollout_ref.rollout.agent.num_workers=8 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.calculate_log_probs=False \
  actor_rollout_ref.rollout.logprobs_mode=raw_logprobs \
  actor_rollout_ref.rollout.enable_prefix_caching=False \
  actor_rollout_ref.rollout.free_cache_engine=True \
  +actor_rollout_ref.rollout.limit_images=1 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_kwargs.size.shortest_edge=65536 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_kwargs.size.longest_edge=262144 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0 \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
  actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
  actor_rollout_ref.rollout.val_kwargs.top_k=20 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  reward.num_workers=4 \
  reward.custom_reward_function.path="$this_dir/reward_vero_async.py" \
  reward.custom_reward_function.name=compute_score_async \
  trainer.logger='[console]' \
  trainer.project_name=vero-multidomain \
  trainer.experiment_name="$exp_name" \
  trainer.n_gpus_per_node="$ngpus" \
  trainer.nnodes=1 \
  trainer.val_before_train=False \
  trainer.save_freq=20 \
  trainer.test_freq=10 \
  trainer.total_training_steps=20 \
  trainer.total_epochs=1 \
  trainer.resume_mode=disable \
  trainer.default_local_dir="$ckpt_dir" \
  trainer.rollout_data_dir="$out_dir/rollouts" \
  trainer.validation_data_dir="$out_dir/validation" \
  ray_kwargs.ray_init.num_cpus=32 \
  +ray_kwargs.ray_init.runtime_env.py_executable=null \
  +ray_kwargs.ray_init.address=local \
  +ray_kwargs.ray_init.include_dashboard=False \
  +ray_kwargs.ray_init.object_store_memory=4294967296 \
  +ray_kwargs.ray_init._temp_dir="/tmp/verl-vero-mix3-${BASHPID}" \
  +ray_kwargs.ray_init._node_ip_address=127.0.0.1 \
  "$@"
