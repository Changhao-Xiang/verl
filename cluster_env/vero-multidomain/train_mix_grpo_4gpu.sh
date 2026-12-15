#!/usr/bin/env bash
# 4-GPU Balanced 3-Domain Mixed RL: Pure On-Policy Standard GRPO (no dynamic sampling, seq-mean-token-mean, k3+ KL,
# Rollout TIS correction, official Qwen3.5 untruncated rollout without prefix caching),
# pure-keep 1:1:1 dataset (1,855 prompts/domain, 5,565 total), bsz=64, mini=64, n=4, max_resp=8192, 2 epochs.
# Logs to console + SwanLab; saves & validates every 20 steps on mix_val + OOD (ZoomBench, MathVision_testmini, MM-IFEval-500-lite).
set -euo pipefail
ulimit -c 0

this_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
code_root="$(cd "$this_dir/../.." && pwd)"

# Keep Triton/Inductor compile caches on local /tmp only when >= 20 GiB free (else fall back to ZFS).
if [[ -z "${VERL_CACHE_ROOT:-}" ]]; then
  _tmp_avail_gb="$(df -BG --output=avail /tmp 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo 0)"
  if [[ "${_tmp_avail_gb:-0}" -ge 20 ]]; then
    export VERL_CACHE_ROOT="/tmp/verl-cu129-cache-${USER:-xiangch}"
  fi
fi
# On shared multi-tenant nodes where other users hold 75-85% of host RAM, Ray's default
# node-wide 95% OOM monitor falsely SIGTERMs workers during 4-rank model init.
export RAY_memory_monitor_refresh_ms="${RAY_memory_monitor_refresh_ms:-0}"
source "$this_dir/activate.sh"

IFS=, read -ra selected_gpus <<< "$CUDA_VISIBLE_DEVICES"
ngpus=${#selected_gpus[@]}

model="${VERO_MODEL:-/home/zfs02/model/Qwen3.5-4B}"
data_root="${VERO_DATA_ROOT:-$VERL_DATA_ROOT/train/Vero-600k/verl_3domain_vero_balanced_keep}"
ood_val_dir="${VERO_OOD_VAL_DIR:-$VERL_DATA_ROOT/eval/verl_val_ood_3domain}"

exp_name="${VERO_EXPERIMENT_NAME:-mixed-rl-grpo-onpol-tis-k3p-qwen35-4b-n4-8k}"
train_subdir="${VERO_TRAIN_SUBDIR:-mix_train}"
use_kl_loss="${VERO_USE_KL_LOSS:-True}"
kl_loss_coef="${VERO_KL_COEF:-0.01}"
kl_loss_type="${VERO_KL_TYPE:-k3+}"
loss_agg_mode="${VERO_LOSS_AGG_MODE:-seq-mean-token-mean}"
ppo_mini_batch_size="${VERO_MINI_BATCH_SIZE:-64}"
rollout_is="${VERO_ROLLOUT_IS:-token}"
rollout_is_threshold="${VERO_ROLLOUT_IS_THRESHOLD:-2.0}"
total_epochs="${VERO_TOTAL_EPOCHS:-1}"
total_training_steps="${VERO_TOTAL_STEPS:-null}"
save_freq="${VERO_SAVE_FREQ:-20}"
test_freq="${VERO_TEST_FREQ:-20}"
resume_mode="${VERO_RESUME_MODE:-auto}"
offload_policy="${VERO_OFFLOAD_POLICY:-False}"
use_fused_kernels="${VERO_USE_FUSED_KERNELS:-True}"
fused_kernel_backend="${VERO_FUSED_KERNEL_BACKEND:-torch}"
ckpt_dir="${VERO_CKPT_DIR:-$VERL_CKPT_ROOT/$exp_name}"
out_dir="${VERO_OUT_DIR:-$VERL_OUTPUT_ROOT/$exp_name}"
ray_tmp_dir="${VERO_RAY_TMP_DIR:-$ZFS_USER_ROOT/ray_tmp/r-${BASHPID}}"
ray_spill_dir="${VERO_RAY_SPILL_DIR:-$ZFS_USER_ROOT/ray_tmp/spill-${BASHPID}}"
mkdir -p "$ckpt_dir" "$out_dir" "$ray_tmp_dir" "$ray_spill_dir"

# Store SwanLab local logs on shared ZFS rather than local /home.
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-$out_dir/swanlog}"
export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
mkdir -p "$SWANLAB_LOG_DIR"

train_files="$("$PYTHON_BIN" -c "import glob, json; fs=sorted(glob.glob('$data_root/$train_subdir/train-*.parquet')); assert fs, 'No train parquet in $data_root/$train_subdir'; print(json.dumps(fs))")"
val_files="$("$PYTHON_BIN" - "$data_root" "$ood_val_dir" <<'PY'
import glob, json, os, sys
data_root, ood_val_dir = sys.argv[1], sys.argv[2]
fs = sorted(glob.glob(os.path.join(data_root, "mix_val", "val-*.parquet")))
assert fs, f"No in-domain val parquet in {data_root}/mix_val"
if ood_val_dir:
    for name in ("val_zoombench.parquet", "val_mathvision_testmini.parquet", "val_mm_ifeval_lite.parquet"):
        p = os.path.join(ood_val_dir, name)
        assert os.path.isfile(p), f"Missing OOD val parquet: {p}"
        fs.append(p)
print(json.dumps(fs))
PY
)"

echo "[train_mix_grpo_4gpu] exp=$exp_name train_subdir=$train_subdir gpus=$CUDA_VISIBLE_DEVICES (n=$ngpus) mini=$ppo_mini_batch_size loss_agg=$loss_agg_mode kl=($use_kl_loss,$kl_loss_coef,$kl_loss_type) tis=($rollout_is,$rollout_is_threshold) offload=$offload_policy fused=($use_fused_kernels,$fused_kernel_backend) epochs=$total_epochs steps=$total_training_steps save=$save_freq test=$test_freq resume=$resume_mode"
echo "[train_mix_grpo_4gpu] data_root=$data_root ood_val_dir=$ood_val_dir"
echo "[train_mix_grpo_4gpu] ckpt_dir=$ckpt_dir out_dir=$out_dir swanlog=$SWANLAB_LOG_DIR"
echo "[train_mix_grpo_4gpu] ray_tmp_dir=$ray_tmp_dir ray_spill_dir=$ray_spill_dir"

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
  algorithm.rollout_correction.rollout_is="$rollout_is" \
  algorithm.rollout_correction.rollout_is_threshold="$rollout_is_threshold" \
  algorithm.rollout_correction.bypass_mode=False \
  data.train_files="$train_files" \
  data.val_files="$val_files" \
  data.train_batch_size=64 \
  data.val_batch_size=64 \
  data.max_prompt_length=8192 \
  data.max_response_length=8192 \
  data.filter_overlong_prompts=True \
  data.filter_overlong_prompts_workers=8 \
  data.dataloader_num_workers=0 \
  data.truncation=error \
  +data.apply_chat_template_kwargs.enable_thinking=True \
  data.image_key=images \
  data.image_patch_size=16 \
  data.seed=42 \
  +data.mm_processor_kwargs.size.shortest_edge=65536 \
  +data.mm_processor_kwargs.size.longest_edge=16777216 \
  actor_rollout_ref.model.path="$model" \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.model.use_fused_kernels="$use_fused_kernels" \
  actor_rollout_ref.model.fused_kernel_options.impl_backend="$fused_kernel_backend" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.actor.strategy=fsdp2 \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.optim.weight_decay=0.01 \
  actor_rollout_ref.actor.ppo_mini_batch_size="$ppo_mini_batch_size" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=False \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.clip_ratio=0.2 \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.2 \
  actor_rollout_ref.actor.loss_agg_mode="$loss_agg_mode" \
  actor_rollout_ref.actor.use_kl_loss="$use_kl_loss" \
  actor_rollout_ref.actor.kl_loss_coef="$kl_loss_coef" \
  actor_rollout_ref.actor.kl_loss_type="$kl_loss_type" \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
  actor_rollout_ref.actor.fsdp_config.fsdp_size="$ngpus" \
  actor_rollout_ref.actor.fsdp_config.offload_policy="$offload_policy" \
  actor_rollout_ref.actor.fsdp_config.entropy_from_logits_with_chunking=True \
  actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.checkpoint.save_contents='[model,optimizer,extra]' \
  actor_rollout_ref.actor.checkpoint.load_contents='[model,optimizer,extra]' \
  actor_rollout_ref.ref.use_torch_compile=False \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.fsdp_config.fsdp_size="$ngpus" \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.fsdp_config.entropy_from_logits_with_chunking=True \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.max_model_len=16384 \
  actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
  actor_rollout_ref.rollout.max_num_seqs=64 \
  actor_rollout_ref.rollout.agent.num_workers=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.calculate_log_probs=True \
  actor_rollout_ref.rollout.logprobs_mode=raw_logprobs \
  actor_rollout_ref.rollout.enable_prefix_caching=False \
  actor_rollout_ref.rollout.free_cache_engine=True \
  +actor_rollout_ref.rollout.limit_images=1 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_kwargs.size.shortest_edge=65536 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_kwargs.size.longest_edge=16777216 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0 \
  actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
  actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
  actor_rollout_ref.rollout.val_kwargs.top_k=20 \
  actor_rollout_ref.rollout.val_kwargs.min_p=0.0 \
  actor_rollout_ref.rollout.val_kwargs.presence_penalty=1.5 \
  actor_rollout_ref.rollout.val_kwargs.repetition_penalty=1.0 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  reward.num_workers=4 \
  reward.custom_reward_function.path="$this_dir/reward_vero_async.py" \
  reward.custom_reward_function.name=compute_score_async \
  trainer.logger='[console,swanlab]' \
  trainer.project_name=vero-multidomain \
  trainer.experiment_name="$exp_name" \
  trainer.n_gpus_per_node="$ngpus" \
  trainer.nnodes=1 \
  trainer.val_before_train=False \
  trainer.save_freq="$save_freq" \
  trainer.max_actor_ckpt_to_keep=null \
  trainer.test_freq="$test_freq" \
  trainer.total_training_steps="$total_training_steps" \
  trainer.total_epochs="$total_epochs" \
  trainer.resume_mode="$resume_mode" \
  trainer.default_local_dir="$ckpt_dir" \
  trainer.rollout_data_dir="$out_dir/rollouts" \
  trainer.validation_data_dir="$out_dir/validation" \
  ray_kwargs.ray_init.num_cpus=32 \
  +ray_kwargs.ray_init.runtime_env.py_executable=null \
  +ray_kwargs.ray_init.address=local \
  +ray_kwargs.ray_init.include_dashboard=False \
  +ray_kwargs.ray_init.object_store_memory=4294967296 \
  +ray_kwargs.ray_init._temp_dir="$ray_tmp_dir" \
  +ray_kwargs.ray_init.object_spilling_directory="$ray_spill_dir" \
  +ray_kwargs.ray_init._node_ip_address=127.0.0.1 \
  "$@"
