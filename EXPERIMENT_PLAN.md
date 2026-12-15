# Multimodal Multi-Domain RL & Capability Merging — 实验计划与进展

本文档用于持续维护多模态多域 RL 能力合并实验的设计方案、关键训练超参、评测结果与阶段进展。

---

## 1. 统一实验设定（Shared Setup）

* **基座模型**：`Qwen3.5-4B`（`/home/zfs02/model/Qwen3.5-4B`，Thinking Mode `enable_thinking=True`）
* **三大能力维度（数据源：`Vero-600k`）**：
  1. **Perception（感知/计数）**：`counting_grounding_search-pixmo`（全量 12,700 train / 100 val，`reward_type=counting`）
  2. **Reasoning（视觉推理）**：`stem-wemath20_pro` + `stem-wemath20_standard`（全量 7,060 train / 174 val，`numeric` / `multiple_choice` / `string_match`）
  3. **Instruction Following（指令遵循）**：`captioning_IF-mmif_23k_4o`（全量 16,347 train / 164 val，`instruction_following_llm_judge`，程序化 `instructions.py` 校验）
* **统一模板与奖励**：
  * System Prompt：[vero_system_prompt.txt](./cluster_env/vero-multidomain/vero_system_prompt.txt)（`<think>...</think>` 后直接输出最终答案，精确答案用 `\boxed{}`，开放/IF 省略 `\boxed{}`）
  * Reward：[reward_vero.py](./cluster_env/vero-multidomain/reward_vero.py)（`0.8 * acc + 0.2 * format`，`NLTK_DATA` 指向共享 `verl-cu129/nltk_data` 以启用 `punkt_tab`）
* **存储约定（共享 ZFS `/home/zfs01/xiangch/`）**：
  * 环境：`envs/verl-cu129`（训练/vLLM）、`envs/lmms-eval`（隔离评测环境 `lmms-eval==0.7.4`）
  * 数据：`datasets/train/Vero-600k/verl_3domain_vero`（全量）/ `verl_3domain_vero_filtered`（RS 过滤后）
  * 评测集：`datasets/eval/`
  * Checkpoints：`checkpoints/verl/<exp_name>`
  * 输出与日志：`outputs/verl/<exp_name>`
* **图像分辨率口径说明（重要差异）**：
  * **Phase 0 拒绝采样（RS）**：使用 `max_pixels=262,144`（约 512×512），用于快速筛选三域难度与构建训练样本池。
  * **RL 训练与在线验证（`verl`）**：统一使用 `Qwen3.5-4B` 原生最大分辨率 `longest_edge=16,777,216`（`shortest_edge=65,536`，配合 `max_prompt_length=8192`、`max_response_length=8192`、`max_model_len=16384`）；对应均衡训练集 `verl_3domain_vero_balanced_ds` 与在线 OOD 验证集 `verl_val_ood_3domain` 均按 `max_pixels=16,777,216` 构建。
  * **离线评测（`lmms-eval`）**：初版 Base 评测沿用了 `EVAL_MAX_PIXELS=262,144`；后续正式横向对比（包括 Base 基线重测及各阶段 RL / Merge / MOPD checkpoint）已统一切换到 **`max_pixels=16,777,216`**（`run_lmms_eval_job.sh` 同步透传 `SERVE_MAX_PIXELS=16777216` 至 vLLM，`LIMIT_MM_PER_PROMPT='{"image": 8, "video": 0}'` 支持多图），避免与训练/在线验证口径不一致（尤其影响 `ZoomBench`、`CountQA`、`PerceptionBench` 等细粒度感知基准）。
* **统一评测协议（`lmms-eval` + Thinking Proxy，[run_lmms_eval_job.sh](./eval/run_lmms_eval_job.sh)）**：
  * 推理参数：官方 Thinking Mode 推荐参数（`enable_thinking=True`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`, `max_tokens=16384`, `max_model_len=24576`, `LIMIT_MM_PER_PROMPT='{"image": 8, "video": 0}'`）
  * **In-Domain**：`vero_mix_val`（438 条：`counting` 100 / `stem` 174 / `captioning_IF` 164）
  * **Visual Perception OOD**：`CountQA`（`vero_countqa`）、`PerceptionBench-3`（`vero_perceptionbench`，替换原 `HR-Bench-4K`，共 891 题 = `fine_grained_recognition_error` 290 + `hallucination` 271 + `visual_counting_error` 330，支持多图交错输入，Stage-2 默认采用 [score_perceptionbench_judge.py](./eval/score_perceptionbench_judge.py) + OpenRouter `google/gemini-decision-1` Decisions API 裁判）、`ZoomBench`（`vero_zoombench`）
  * **Visual Reasoning (STEM) OOD**：`MathVision-testmini`（`vero_mathvision_testmini`）、`MathVista-testmini`（`vero_mathvista_testmini`）、`MMMU-Pro`（`standard-10` + `vision`）
  * **Instruction Following OOD**：`IFBench`（`vero_ifbench`，300 题，58 类官方 OOD 程序化约束）、`MM-IFEval-500-lite`（`vero_mm_ifeval`，500 题 = 296 main [79 P-Level + 217 C-Level] + 204 aux_cmp_gpt；内置规则打分 + [score_mm_ifeval_judge.py](./eval/score_mm_ifeval_judge.py) OpenRouter `google/gemini-decision-1` Decisions API 裁判）

---

## 2. Phase 0：数据准备与 4× Thinking 拒绝采样（已完成 ✅）

* **目标**：对全量 36,107 条三域训练样本用 `Qwen3.5-4B` Thinking 模式各 rollout 4 次，过滤全对（4/4）与全错（0/4）样本，产出高质量过滤训练集及各域独立分片。
* **采样参数**：`n=4`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`, `max_tokens=12288`, `max_pixels=262144`（注：RS 阶段采用 262k 分辨率做初筛；后续 RL 训练、在线验证与正式离线重测统一使用 `16,777,216`）, `enable_thinking=True`
* **完成任务**：`vero-rs4x-qwen35-4b-v2-20261210-141229-9a7dfc2f`（`4090-1` GPU `[0,1,2,3]`，100% 完成，0 报错），导出至 `datasets/train/Vero-600k/verl_3domain_vero_filtered/`。
* **最终统计（36,107 / 36,107）**：

| Domain | 总量 | 全对（drop） | 全错（drop） | 保留（keep） | 保留率 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `counting_grounding_search` | 12,700 | 4,637 (36.5%) | 1,495 (11.8%) | **6,568** | 51.7% |
| `stem` | 7,060 | 3,522 (49.9%) | 1,683 (23.8%) | **1,855** | 26.3% |
| `captioning_IF` | 16,347 | 2,116 (12.9%) | 771 (4.7%) | **13,460** | 82.3% |
| **合计** | **36,107** | **10,275 (28.5%)** | **3,949 (10.9%)** | **21,883** | **60.6%** |

> 备注：训练前需确定各方案统一的训练数据配比（如 1:1:1 均衡或保留 `captioning_IF` 中 `std > 0` 的高方差子集），确保不同方案的数据预算与总步数公平可比。

---

## 3. 能力合并对比方案

### 方案 1：Mixed RL（三域混合联合 RL）

* **思路**：将三个领域过滤后的数据直接混合，单阶段执行 GRPO 训练；训练过程中 `reward_vero.py` 根据每条样本的 `extra_info.reward_type` 自动路由到对应领域的 verifier（counting / STEM math_verify / IF instructions）。
* **核心对比点**：端到端实现最简单，但需观察多域梯度冲突、响应长度不均衡（`counting` 短 vs `stem`/`IF` 长）以及不同域收敛速度差异。

#### 训练参数记录

| Exp Name | Init Model | Data Mix & Size | Algo / Loss | Batch / Mini / Rollout `n` | Max Prompt / Resp | LR / KL Coef / Clip | Steps / Epochs | Hardware & GPU-h | Checkpoint Path |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `mixed-rl-ds-qwen35-4b-n4-8k` *(stopped @ step 8, pilot)* | `Qwen3.5-4B` | 1:1:1 均衡 `verl_3domain_vero_balanced_ds`（10,614 = 7,389 `nz_var` + 3,225 `all_wrong`，`max_pixels=16777216`） | GRPO + DAPO `filter_groups` (`metric=accuracy`, `max_gen=10`, `token-mean`) | `bsz=64 / gen=128 / mini=32 / n=4` | `8192 / 8192` (`max_model_len=16384`, `max_pixels=16777216`) | `lr=1e-6 / KL=off / clip=[0.2,0.28]` | Stopped at step 8: 动态采样下连续 reward 的 IF 占实际梯度 ~53% 而 Math 仅 ~18–22%，且 Clip-Higher 导致熵快速抬升（`0.34→0.57`） | 4×4090 / ~11 | `checkpoints/verl/mixed-rl-ds-qwen35-4b-n4-8k` |
| `mixed-rl-grpo-qwen35-4b-n4-8k` *(stopped @ step 32, entropy collapse)* | `Qwen3.5-4B` | 纯 `keep` 1:1:1 均衡 `verl_3domain_vero_balanced_keep`（5,565 = 每域严格 1,855 `nz_var`，`max_pixels=16777216`） | 标准 GRPO（无动态采样、`token-mean`） | `bsz=64 / mini=32 / n=4` | `8192 / 8192` (`max_model_len=16384`, `max_pixels=16777216`) | `lr=1e-6 / KL=off / clip=[0.2,0.2]` | Step 20 达标（ZoomBench 50.12 / MathVision 46.71 / MM-IFEval P 60.76, C 74.82，已留存 `global_step_20`）；Step 32 无 KL 发生熵爆炸（`entropy=2.334`, `grad_norm=2.393`，抽检出现 LaTeX 乱码与多次 `</think>` 泄漏），已触发守护停训 | 4×4090 / ~24 | `checkpoints/verl/mixed-rl-grpo-qwen35-4b-n4-8k` |
| `mixed-rl-grpo-kl1e3-qwen35-4b-n4-8k` *(stopped @ step 25, root-cause identified)* | `Qwen3.5-4B` | 纯 `keep` 1:1:1 均衡 `verl_3domain_vero_balanced_keep`（5,565 = 每域严格 1,855 `nz_var`，`max_pixels=16777216`） | 标准 GRPO + 极弱 KL（`low_var_kl`, `token-mean`） | `bsz=64 / mini=32 / n=4` | `8192 / 8192` (`max_model_len=16384`, `max_pixels=16777216`) | `lr=1e-6 / KL=0.001 / clip=[0.2,0.2]` | Step 20 OOD 更优（ZoomBench 51.45 / MathVision 49.01 / MM-IFEval P 60.76，已留存 `global_step_20`）；但 Step 25 仍熵爆炸（`ent=2.399`, `gn=2.403`, `kl=0.374`）。定位到根因：`token-mean` 下错样本长度是正确样本的 **3.75×**，导致每步净 advantage 持续为负（`-0.06~-0.10`）充当正熵泵，且 `kl=0.001` 弱了 1–2 个数量级 | 4×A6000 / ~22 | `checkpoints/verl/mixed-rl-grpo-kl1e3-qwen35-4b-n4-8k` |
| `mixed-rl-grpo-seqmean-kl1e2-qwen35-4b-n4-8k` *(stopped @ step 88, strong peak @ step 60)* | `Qwen3.5-4B` | 纯 `keep` 1:1:1 均衡 `verl_3domain_vero_balanced_keep`（5,565 = 每域严格 1,855 `nz_var`，`max_pixels=16777216`） | 标准 GRPO + `seq-mean-token-mean` + KL（`low_var_kl`） | `bsz=64 / mini=32 / n=4` | `8192 / 8192` (`max_model_len=16384`, `max_pixels=16777216`) | `lr=1e-6 / KL=0.01 / clip=[0.2,0.2]` | Step 20→40→60 全线爬升至强峰值（`global_step_60` 已留存：`pixmo 91.20 / wemath_std 88.92 / wemath_pro 75.29 / mmif 68.62`；OOD：`ZoomBench 51.45 / MathVision 54.93 / MM-IFEval P 68.35, C_rule 76.94`）；Step 63 起再次熵爆炸（`ent 0.50→4.16`, `gn→44.2`, `ppo_kl` 暴增 60×），Step 80 崩坏，已于 Step 88 停训 | 4×A6000 / ~90 | `checkpoints/verl/mixed-rl-grpo-seqmean-kl1e2-qwen35-4b-n4-8k` |
| `mixed-rl-grpo-onpol-tis-k3p-qwen35-4b-n4-8k` *(done ✅, 1.00 epoch = step 84)* | `Qwen3.5-4B` | 纯 `keep` 1:1:1 均衡 `verl_3domain_vero_balanced_keep`（5,565 raw / 5,385 filtered = 84 steps/epoch，每域严格 1,855 `nz_var`，`max_pixels=16777216`） | 纯 On-Policy GRPO + `seq-mean-token-mean` + `k3+` KL + Token TIS (`threshold=2.0`, `bypass=False`) + `use_fused_kernels=True (torch)` + 官方 Qwen3.5 推理/验证对齐 | `bsz=64 / mini=64 / n=4` | `8192 / 8192` (`max_model_len=16384`, `max_pixels=16777216`) | `lr=1e-6 / KL=0.01 (k3+) / clip=[0.2,0.2]` | **全程 84 步绝对稳定，精确 1.00 epoch `global_step_84` 已完整保存**（S81–84 启用 `use_fused_kernels=True` 峰值显存仅 `28.4 / 49.1 GiB`、`13.3–14.1m/step`、`pdiff=0.0030–0.0035`）；在线验证 S60: `ZoomBench 53.15 / MathVision 45.39 / MM-IFEval C 78.40, P 64.56`，S80: `pixmo 90.40 / wemath_std 86.62 / wemath_pro 69.08 / mmif 67.17`。待转 HF 跑正式 16M/16k `lmms-eval` | 4×A6000 / ~88 | `checkpoints/verl/mixed-rl-grpo-onpol-tis-k3p-qwen35-4b-n4-8k/global_step_84` |

#### 评测结果记录

| Exp Name / Step | `val/counting` | `val/stem` | `val/IF` | `val/Avg` | `MathVision` | `MathVista` | `We-Math` | `MMMU` | `MMStar` | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `mixed-rl-v1` | — | — | — | — | — | — | — | — | — | Pending |

---

### 方案 2：Cascaded RL（多域序贯/级联 RL，参考 NVIDIA Cascade RL）

* **思路**：参考 NVIDIA Nemotron / Cascade RL 范式，将三个领域拆分阶段按顺序进行 GRPO 训练（`Stage 1 → Stage 2 → Stage 3`），后一阶段从前一阶段的最优 checkpoint 热启动，避免单步 batch 内多域梯度与长度分布冲突；结合 KL 约束或少量回放观察跨阶段遗忘（forgetting）与正向迁移（positive transfer）。
* **待确定项**：领域顺序（例如 `Perception → Reasoning → IF` 或 `Reasoning → Perception → IF`，后续可补充逆序消融）、每阶段步数/数据量预算（与 Mixed RL 总 rollout 预算对齐）。

#### 训练参数记录

| Exp / Stage | Domain Order | Init Checkpoint | Data Size | Algo / LR / KL | Batch / `n` / Max Resp | Steps | Hardware & GPU-h | Checkpoint Path |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `cascade-v1-s1` *(planned)* | Stage 1: TBD | `Qwen3.5-4B` | TBD | GRPO / `1e-6` / `0.01` | TBD | TBD | 4 GPU / TBD | `checkpoints/verl/cascade-v1-s1` |
| `cascade-v1-s2` *(planned)* | Stage 2: TBD | `cascade-v1-s1` | TBD | GRPO / `1e-6` / `0.01` | TBD | TBD | 4 GPU / TBD | `checkpoints/verl/cascade-v1-s2` |
| `cascade-v1-s3` *(planned)* | Stage 3: TBD | `cascade-v1-s2` | TBD | GRPO / `1e-6` / `0.01` | TBD | TBD | 4 GPU / TBD | `checkpoints/verl/cascade-v1-s3` |

#### 评测结果记录（含每阶段结束后的迁移与遗忘追踪）

| Stage / Checkpoint | `val/counting` | `val/stem` | `val/IF` | `val/Avg` | `MathVision` | `MathVista` | `We-Math` | `MMMU` | `MMStar` | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `cascade-v1-s1` | — | — | — | — | — | — | — | — | — | Pending |
| `cascade-v1-s2` | — | — | — | — | — | — | — | — | — | Pending |
| `cascade-v1-s3` | — | — | — | — | — | — | — | — | — | Pending |

---

### 方案 3：Single-Domain Experts → MOPD / Model Merge

分两步：先在各自单域数据上独立训练 3 个专家模型（同时作为单域能力上限参考），再分别通过 **3b. 多教师 OPD（MOPD）** 与 **3c. 任务向量参数合并（Model Merging）** 得到合版模型。

#### 3a. 单域专家模型（Shared Upstream Experts）

| Expert Name | Domain | Init Model | Data Size | Algo / LR / KL | Batch / `n` / Max Resp | Steps | Hardware & GPU-h | Checkpoint Path |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `expert-perception-onpol-tis-k3p-qwen35-4b-n4-8k` *(running)* | `counting_grounding_search` | `Qwen3.5-4B` | 1,855 (`verl_3domain_vero_balanced_keep/counting_grounding_search`) | 纯 On-Policy GRPO (`seq-mean`, `k3+`, `TIS=2.0`, `fused=torch`) / `1e-6` / `0.01` | `bsz=64 / mini=64 / n=4 / 8192` | 1 epoch (~27–28 steps, `save=14`, `test_freq=-1` 离线 16k 终评) | 4×A6000 / ~4.5–5h | `checkpoints/verl/expert-perception-onpol-tis-k3p-qwen35-4b-n4-8k` |
| `expert-reasoning-onpol-tis-k3p-qwen35-4b-n4-8k` *(queued)* | `stem` | `Qwen3.5-4B` | 1,855 (`verl_3domain_vero_balanced_keep/stem`) | 纯 On-Policy GRPO (`seq-mean`, `k3+`, `TIS=2.0`) / `1e-6` / `0.01` | `bsz=64 / mini=64 / n=4 / 8192` | 1 epoch (~27–28 steps, `save=14`, `test_freq=-1` 离线 16k 终评) | 4×A6000 / ~5.5h | `checkpoints/verl/expert-reasoning-onpol-tis-k3p-qwen35-4b-n4-8k` |
| `expert-if-onpol-tis-k3p-qwen35-4b-n4-8k` *(queued)* | `captioning_IF` | `Qwen3.5-4B` | 1,855 (`verl_3domain_vero_balanced_keep/captioning_IF`) | 纯 On-Policy GRPO (`seq-mean`, `k3+`, `TIS=2.0`) / `1e-6` / `0.01` | `bsz=64 / mini=64 / n=4 / 8192` | 1 epoch (~28 steps, `save=14`, `test_freq=-1` 离线 16k 终评) | 4×A6000 / ~5.5h | `checkpoints/verl/expert-if-onpol-tis-k3p-qwen35-4b-n4-8k` |

| Expert Checkpoint | `val/counting` | `val/stem` | `val/IF` | `val/Avg` | `MathVision` | `MathVista` | `We-Math` | `MMMU` | `MMStar` | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `expert-perception` | — | — | — | — | — | — | — | — | — | Pending |
| `expert-reasoning` | — | — | — | — | — | — | — | — | — | Pending |
| `expert-if` | — | — | — | — | — | — | — | — | — | Pending |

#### 3b. Multi-Teacher OPD（MOPD）

* **思路**：以 3 个单域专家为教师（按样本所属 domain 路由至对应专家教师计算 token-level top-k 蒸馏目标，复用已 backport 的 chunked top-k OPD `#6593` 与 tail-aware top-k KL `#7855`），对学生模型（可从 `Qwen3.5-4B` Base 或 3c Merge 模型初始化）进行多教师在线策略蒸馏；可进一步对比纯 MOPD 与 MOPD + RLVR 联合。

| Exp Name | Student Init | Teachers | OPD Mode & Top-k | KL / RLVR Weight | Data Mix & Steps | LR / Batch / `n` | Hardware & GPU-h | Checkpoint Path |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `mopd-from-base` *(planned)* | `Qwen3.5-4B` | 3 Domain Experts | Chunked / Tail-aware Top-k | TBD | TBD | TBD | TBD | `checkpoints/verl/mopd-from-base` |
| `mopd-from-merge` *(optional)* | Best Merged Model | 3 Domain Experts | Chunked / Tail-aware Top-k | TBD | TBD | TBD | TBD | `checkpoints/verl/mopd-from-merge` |

| Exp Name / Step | `val/counting` | `val/stem` | `val/IF` | `val/Avg` | `MathVision` | `MathVista` | `We-Math` | `MMMU` | `MMStar` | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `mopd-from-base` | — | — | — | — | — | — | — | — | — | Pending |

#### 3c. Task-Vector Model Merging（参数合并）

* **思路**：基于 3 个单域专家相对 Base 的任务向量 $\Delta\theta_i = \theta_i - \theta_{\text{base}}$，在零/极低训练成本下进行模型合并，对比常见合并算法（Linear Soup / Task Arithmetic / TIES-Merging / DARE-TIES），并记录是否做合并后轻量 Refresh RL。

| Exp Name | Base & Source Experts | Merge Method | Weights $(\lambda_{\text{perc}}, \lambda_{\text{reas}}, \lambda_{\text{if}})$ | Density / Prune / Extra Hyperparams | Post-Merge Refresh | Output Path |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `merge-ta` *(planned)* | Base + 3 Experts | Task Arithmetic | TBD (e.g. `1/3, 1/3, 1/3` or grid) | `—` | None | `checkpoints/verl/merge-ta` |
| `merge-ties` *(planned)* | Base + 3 Experts | TIES-Merging | TBD | `density=TBD` | None | `checkpoints/verl/merge-ties` |
| `merge-dare-ties` *(planned)* | Base + 3 Experts | DARE-TIES | TBD | `density=TBD, rescale=True` | None | `checkpoints/verl/merge-dare-ties` |

| Merge Checkpoint | `val/counting` | `val/stem` | `val/IF` | `val/Avg` | `MathVision` | `MathVista` | `We-Math` | `MMMU` | `MMStar` | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `merge-ta` | — | — | — | — | — | — | — | — | — | Pending |
| `merge-ties` | — | — | — | — | — | — | — | — | — | Pending |
| `merge-dare-ties` | — | — | — | — | — | — | — | — | — | Pending |

---

## 4. 总结果横向对比（Master Summary）

| Method | Model / Exp | `val/P` | `val/R` | `val/IF` | `CountQA` | `PerceptionBench-3` | `ZoomBench` | `MathVision` | `MathVista` | `MMMU-Pro (Std/Vis)` | `IFBench` | `MM-IFEval` | Total GPU-h |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base (262k px 参考)** | `Qwen3.5-4B` *(512px)* | 72.00 | 70.11 | 55.90 | 30.63 | 27.05 *(F:29.66/H:24.72/C:26.67)* | 37.51 | 49.01 | 80.20 | 57.92 / 42.54 | 60.00 | 72.76 *(P:50.63/C:80.81)* | 0 |
| **Base (16M px 正式)** | `Qwen3.5-4B` *(16M)* | 78.00 | 69.54 | 55.16 | 44.11 | 28.17 *(F:33.45/H:26.20/C:25.15)* | 51.12 | 49.67 | 80.20 | 59.94 / 58.27 | 60.00 | 78.98 *(P:73.42/C:81.00)* | 0 |
| **Expert (P)** | `expert-perception` | — | — | — | — | — | — | — | — | — | — | — | — |
| **Expert (R)** | `expert-reasoning` | — | — | — | — | — | — | — | — | — | — | — | — |
| **Expert (IF)** | `expert-if` | — | — | — | — | — | — | — | — | — | — | — | — |
| **1. Mixed RL** | `mixed-rl-v1` | — | — | — | — | — | — | — | — | — | — | — | — |
| **2. Cascaded RL** | `cascade-v1-s3` | — | — | — | — | — | — | — | — | — | — | — | — |
| **3b. MOPD** | `mopd-from-base` | — | — | — | — | — | — | — | — | — | — | — | — |
| **3c. Model Merge** | `merge-best` | — | — | — | — | — | — | — | — | — | — | — | — |

---

## 5. 进展日志（Progress Log）

* **2026-12-15**
  * **彻底攻克训练崩溃**：纯 On-Policy (`mini=64`) + `seq-mean-token-mean` + `k3+ (0.01)` + Token TIS (`2.0`) + 官方 Qwen3.5 推理对齐（`enable_prefix_caching=False, top_p=1.0, top_k=-1`）在 `mixed-rl-grpo-onpol-tis-k3p-qwen35-4b-n4-8k` 上跑过 **91 步完全无崩溃**（全程极值 `Max Ent=0.452`, `Max KL=0.0180`, `Max GradN=1.77`, `Max ProbDiff=0.00367`, `ESS≥0.9990`）。新官方验证参数（`temp=1.0, presence_penalty=1.5`）下 Step 40/60/80 稳健收敛：`ZoomBench 53.39% @ S40 / 53.15% @ S60`、`MM-IFEval C_rule 78.40% @ S60`、`MM-IFEval P 64.56% @ S60`、`MathVision 45.39% @ S60`、`mmif 67.17% @ S80`、`wemath_pro 69.08% @ S80`、`pixmo 90.40% @ S80`。
  * **全系列对齐 1.0 Epoch 严格预算**：提交串联脚本 `run_mix84_and_3experts_4gpu.sh`（`3266deef`，修复 FSDP `NO_PADDING` + `use_fused_kernels=True` 路径并切为 **`offload_policy=False + use_fused_kernels=True (torch)`**，规避 `offload_policy=True` 保存 checkpoint 时的 upstream `#5995` 设备冲突 bug，同时消除 15 GiB logits/grad_logits 峰值显存并提速）至 `a6000-6`（`mix84-and-3experts-fused-20261215-151421-7ec7d07c`，关闭在线验证 `test_freq=-1`，训练结束后统一转 HF 跑正式 16M/16k `lmms-eval`），先从 `global_step_80` 续训 4 步产出精确 1.00 epoch 的 `global_step_84`，随后依次用完全一致的超参训练 3 个 1-epoch 单域专家（`expert-perception` → `expert-reasoning` → `expert-if`）。
  * 16M 高分辨率 Base 离线评测任务（`a6000-3` 与 `l40s-1`）全部 `succeeded`，待汇总分数与补跑裁判。
  * **补测 262k px Base `PerceptionBench-3`**：`l40s-1` GPU 6,7（`eval-qwen35-4b-base-pb-262k-l40s-20261215-135203-83c501ab`，`EVAL_MAX_PIXELS=262144` / `min=65536`，其余官方 Thinking 采样参数与 16M 口径一致），输出 `outputs/verl/eval/qwen35_4b_base_thinking16k_262k_pb`，Stage-2 裁判 `google/gemini-decision-1`。已完成（2h02m 推理，0 报错，裁判 \$0.32）：Judge = **`27.05%`**（`FGR 29.66% / Hallu 24.72% / Count 26.67%`；规则匹配 `25.81%`），仅比 16M 的 `28.17%` 低 1.1pt，说明 PerceptionBench-3 对分辨率不敏感（与 ZoomBench/CountQA 的 +13pt 差异形成对比）；已填入总表 262k 行（原 HR4K 61.62 弃用）。
* **2026-12-14**
  * **离线裁判统一为 OpenRouter `google/gemini-decision-1`**（Decisions API，0 output tokens，移除 `deepseek-flash` 配置）：`16M Base` 上 `MM-IFEval` = **`78.98%`**（`P 73.42% / C 81.00%`，\$0.077 / 1.5 min），`PerceptionBench-3` = **`28.17%`**（`FGR 33.45% / Hallu 26.20% / Count 25.15%`，\$0.30 / 35s），已更新总表及 `eval/` 脚本。
  * **16M Base 全量基线 10 项出齐**（`l40s-1` 2×L40S，0 报错）：相比 262k px，高分辨率感知项显著提升（`ZoomBench 37.51%→51.12%`、`CountQA 30.63%→44.11%`、`MMMU-Pro vision 42.54%→58.27%`、`MM-IFEval 72.76%→78.98%`）。
  * **Mixed RL 稳定性加固并重启**：`seq-mean + kl=0.01` 在 Step 60 达迄今最强峰值（`ZoomBench 51.45%`、`MathVision 54.93%`、`MM-IFEval P 68.35% / C_rule 76.94%`，已存 `global_step_60`），但 Step 63 再次熵爆炸；定位并实施四项加固（`743d146d` + `39d4ceed`：纯 On-Policy `mini=64`、官方 Qwen3.5 推理对齐 `prefix_cache=False / top_p=1.0 / top_k=-1`、Token-Level Rollout TIS `threshold=2.0`、`k3+` Reverse KL、以及 `val_kwargs` 对齐官方 Thinking 参数），已在 `a6000-6` 启动 `mixed-rl-grpo-onpol-tis-k3p-qwen35-4b-n4-8k`。
* **2026-12-13**
  * **定位早期 GRPO 熵爆炸数学根因**：`token-mean` 下错样本长度是正确样本的 3.75×，导致净 advantage 持续为负充当正熵泵且 `kl=0.001` 过弱；切换为 `seq-mean-token-mean` + `kl=0.01` 启动训练。
* **2026-12-12**
  * **Mixed RL 正式配方定型**：放弃动态采样（连续 reward 的 IF 占梯度 52.7% 且 Clip-Higher 抬熵），构建 1:1:1 均衡 `keep` 集 `verl_3domain_vero_balanced_keep`（每域严格 1,855 条，共 5,565 条）并导出各单域分片；完成 262k px Base 参考基线全部 10 项评测。
* **2026-12-11**
  * **评测体系升级与分辨率统一**：用 `PerceptionBench-3`（891 题多图交错）替换 `HR-Bench-4K`；训练、在线验证与正式离线评测统一为 `Qwen3.5-4B` 原生上限 `max_pixels=16,777,216`；搭建隔离 `envs/lmms-eval` 评测套件。
  * **Phase 0 4× Thinking 拒绝采样完成**：全量 36,107 条 0 报错，导出过滤集 `verl_3domain_vero_filtered/`（保留 21,883 条，60.6%）。
* **2026-12-10**
  * 修复 `verl-cu129` 缺少 NLTK `punkt_tab` 导致 `captioning_IF` 14 类检查器静默归零的 Bug（IF 准确率 `0.456 → 0.556`），同步配置 `activate.sh`。
* **2026-12-09**
  * 完成 `verl` v0.8.0 Qwen3.5/OPD/cu129 基座补丁（FSDP merger `#7610`、chunked top-k OPD `#6593`、tail-aware top-k KL `#7855`）、代码与 ZFS 存储解耦，以及 post-`</think>` 全量三域数据集 `verl_3domain_vero` 构建。
