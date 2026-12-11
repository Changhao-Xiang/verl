# Agent Instructions — Multimodal Multi-Domain RL & Capability Merging

本仓库是基于 `verl`（`0.8.0.dev` + Qwen3.5 GRPO/OPD/cu129 补丁，`multidomain-rl` 分支）的**个人科研项目**，而非向 `verl-project/verl` 提交上游 PR。

## 1. 研究目标与单一事实源

- **核心任务**：以 `Qwen3.5-4B`（Thinking Mode）为基座，围绕 `Vero-600k` 三大能力维度——**Perception**（`counting_grounding_search-pixmo`）、**Reasoning**（`stem-wemath20_*`）、**Instruction Following**（`captioning_IF-mmif_23k_4o`），系统对比四种多域能力合并方案：
  1. **Mixed RL**（三域混合联合 GRPO）
  2. **Cascaded RL**（多域序贯/级联 GRPO）
  3. **Single-Domain Experts → MOPD**（多教师在线策略蒸馏）
  4. **Single-Domain Experts → Model Merging**（Task Arithmetic / TIES / DARE-TIES）
- **单一事实源**：所有实验设计、超参记录、评测结果与阶段进展均维护在 [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md)。新增实验、调整协议或产出结果后，需同步更新该文档。

## 2. 关键目录

- `cluster_env/vero-multidomain/`：三域 RL 主流程（`vero_system_prompt.txt`、`reward_vero.py`、数据集构建、RS 与训练脚本、`activate.sh`）。
- `eval/`：隔离的 `lmms-eval==0.7.4` 离线评测脚本（`run_lmms_eval_job.sh`、`vllm_thinking_proxy.py`、`score_mm_ifeval_judge.py`、`lmms_tasks/`）。
- `dataset/`：原始数据与评测集预处理脚本。
- `verl/`：已打补丁的 `verl` 核心代码（含 FSDP model merger、chunked top-k OPD、tail-aware top-k KL 等 backport）。

## 3. 实验关键约束（防踩坑）

- **图像分辨率口径**：RL 训练、在线验证与正式离线 `lmms-eval` 横向对比统一使用 `Qwen3.5-4B` 原生上限 **`max_pixels=16,777,216`**（`shortest_edge=65,536`；训练 `max_prompt_length=8192`、`max_response_length=8192`、`max_model_len=16384`）。切勿将 Phase 0 RS / 初版 Base 评测的 `262,144` 口径与 16M 口径混为一谈。
- **Thinking 模板与 Reward 契约**：统一开启 `enable_thinking=True`；使用 `vero_system_prompt.txt`（`</think>` 后直接输出答案，精确答案用 `\boxed{}`，开放/IF 省略 `\boxed{}`）与 `reward_vero.py`（`0.8 * acc + 0.2 * format`）。
- **IF 评测依赖 NLTK `punkt_tab`**：缺少 `punkt_tab` 会导致 `captioning_IF` 中 14 类分句/分词检查器静默归零。运行训练或验证前务必 `source cluster_env/vero-multidomain/activate.sh`（自动导出 `NLTK_DATA` / `NLTK_DATA_PATH` 指向共享 `envs/verl-cu129/nltk_data`）。
- **离线评测环境隔离与采样参数**：离线评测在独立环境 `envs/lmms-eval` 中通过 `eval/run_lmms_eval_job.sh` 运行，固定采用官方 Thinking 采样参数（`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `max_tokens=16384`, `max_model_len=24576`）。

## 4. 集群执行与存储约定

- **本地开发 + 集群提交**：本机（MacBook）负责代码编写与分析；GPU 训练、采样与评测通过 `nju-gpu-cluster` 技能同步隔离快照至 NJU GPU 服务器执行，不要在本机运行重型 GPU 任务。
- **共享 ZFS 存储（`/home/zfs01/xiangch/`）**与代码快照解耦：
  - 基座模型：`/home/zfs02/model/Qwen3.5-4B`
  - 环境：`envs/verl-cu129`（训练/vLLM）、`envs/lmms-eval`（离线评测）
  - 数据与评测集：`datasets/train/Vero-600k/...`、`datasets/eval/`
  - 产物：`checkpoints/verl/<exp_name>`、`outputs/verl/<exp_name>`
- **版本控制卫生**：禁止提交数据集、模型权重、虚拟环境、日志或 `.env*` 密钥；修改 `verl/` 核心代码时保持改动最小化，避免破坏已有 Qwen3.5 / OPD / cu129 补丁。
