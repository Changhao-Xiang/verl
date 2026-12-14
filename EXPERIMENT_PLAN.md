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
  * **Visual Perception OOD**：`CountQA`（`vero_countqa`）、`PerceptionBench-3`（`vero_perceptionbench`，替换原 `HR-Bench-4K`，共 891 题 = `fine_grained_recognition_error` 290 + `hallucination` 271 + `visual_counting_error` 330，支持多图交错输入，Stage-2 采用 [score_perceptionbench_judge.py](./eval/score_perceptionbench_judge.py) + 官方 `judge_prompt.txt` 与 `deepseek-flash` API 裁判，`reasoning_effort="low"`、官方默认温度）、`ZoomBench`（`vero_zoombench`）
  * **Visual Reasoning (STEM) OOD**：`MathVision-testmini`（`vero_mathvision_testmini`）、`MathVista-testmini`（`vero_mathvista_testmini`）、`MMMU-Pro`（`standard-10` + `vision`）
  * **Instruction Following OOD**：`IFBench`（`vero_ifbench`，300 题，58 类官方 OOD 程序化约束）、`MM-IFEval-500-lite`（`vero_mm_ifeval`，500 题 = 296 main [79 P-Level + 217 C-Level] + 204 aux_cmp_gpt；内置规则打分 + [score_mm_ifeval_judge.py](./eval/score_mm_ifeval_judge.py) 官方 `deepseek-flash` API 裁判，`reasoning_effort="low"`、官方默认温度）
  * **通用辅助**：`MMStar`（`vero_mmstar`，1,500 题）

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
| `mixed-rl-grpo-onpol-tis-k3p-qwen35-4b-n4-8k` *(running)* | `Qwen3.5-4B` | 纯 `keep` 1:1:1 均衡 `verl_3domain_vero_balanced_keep`（5,565 = 每域严格 1,855 `nz_var`，`max_pixels=16777216`） | 纯 On-Policy GRPO + `seq-mean-token-mean` + `k3+` KL + Token TIS (`threshold=2.0`, `bypass=False`) + 官方 Qwen3.5 推理对齐 (`prefix_cache=False, top_p=1.0, top_k=-1`) | `bsz=64 / mini=64 / n=4` | `8192 / 8192` (`max_model_len=16384`, `max_pixels=16777216`) | `lr=1e-6 / KL=0.01 (k3+) / clip=[0.2,0.2]` | 2 epochs (168 steps; `test_freq=20` in-domain + OOD; `save_freq=20` full state; 消除 off-policy mini-batch、`k3` clamp 死区与 vLLM↔FSDP GatedDeltaNet 失配) | 4×A6000 / TBD | `checkpoints/verl/mixed-rl-grpo-onpol-tis-k3p-qwen35-4b-n4-8k` |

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
| `expert-perception` *(planned)* | `counting_grounding_search` | `Qwen3.5-4B` | TBD | GRPO / `1e-6` / `0.01` | TBD | TBD | 4 GPU / TBD | `checkpoints/verl/expert-perception` |
| `expert-reasoning` *(planned)* | `stem` | `Qwen3.5-4B` | TBD | GRPO / `1e-6` / `0.01` | TBD | TBD | 4 GPU / TBD | `checkpoints/verl/expert-reasoning` |
| `expert-if` *(planned)* | `captioning_IF` | `Qwen3.5-4B` | TBD | GRPO / `1e-6` / `0.01` | TBD | TBD | 4 GPU / TBD | `checkpoints/verl/expert-if` |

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
| **Base (262k px 参考)** | `Qwen3.5-4B` *(512px)* | 72.00 | 70.11 | 55.90 | 30.63 | *(HR4K: 61.62)* | 37.51 | 49.01 | 80.20 | 57.92 / 42.54 | 60.00 | 72.76 *(P:50.63/C:80.81)* | 0 |
| **Base (16M px 正式)** | `Qwen3.5-4B` *(16M)* | 78.00 | 69.54 | 55.16 | 44.11 | 28.96 *(F:33.79/H:28.04/C:25.45)* | 51.12 | 49.67 | 80.20 | 59.94 / 58.27 | 60.00 | 76.79 *(P:65.82/C:80.78)* | 0 |
| **Expert (P)** | `expert-perception` | — | — | — | — | — | — | — | — | — | — | — | — |
| **Expert (R)** | `expert-reasoning` | — | — | — | — | — | — | — | — | — | — | — | — |
| **Expert (IF)** | `expert-if` | — | — | — | — | — | — | — | — | — | — | — | — |
| **1. Mixed RL** | `mixed-rl-v1` | — | — | — | — | — | — | — | — | — | — | — | — |
| **2. Cascaded RL** | `cascade-v1-s3` | — | — | — | — | — | — | — | — | — | — | — | — |
| **3b. MOPD** | `mopd-from-base` | — | — | — | — | — | — | — | — | — | — | — | — |
| **3c. Model Merge** | `merge-best` | — | — | — | — | — | — | — | — | — | — | — | — |

---

## 5. 进展日志（Progress Log）

* **2026-12-14**
  * `mixed-rl-grpo-seqmean-kl1e2-qwen35-4b-n4-8k` 在 Step 20→40→60 持续稳健涨点并保存下迄今最强峰值 `global_step_60`（ID：`pixmo 91.20%`、`wemath_std 88.92%`、`wemath_pro 75.29%`、`mmif 68.62%`；OOD：**`ZoomBench 51.45%`**、**`MathVision 54.93%`**、**`MM-IFEval P 68.35% / C_rule 76.94%`**），但在 Step 63 再次突发熵爆炸（`ent 0.50→0.92→4.16`、`kl_loss→2.07`、`grad_norm→44.2`、`ppo_kl` 单步暴增 60×），Step 80 验证全线崩盘。
  * 定位深层诱因并完成四项协同加固（`743d146d` + `39d4ceed`）：① **纯 On-Policy**（`ppo_mini_batch_size=64` 对齐 `train_batch_size=64`）；② **对齐 `verl` 官方 Qwen3.5 推理配置**（`enable_prefix_caching=False` 避免 GatedDeltaNet mamba prefix cache 误差、`top_p=1.0, top_k=-1` 无截断采样）；③ **开启 `calculate_log_probs=True` + Decoupled Token-Level Rollout TIS**（`rollout_is=token, rollout_is_threshold=2.0, bypass_mode=False`）实时监控并截断 vLLM↔FSDP2 GatedDeltaNet 失配；④ **KL 切为 `k3+`**（前向保持无偏 `k3` 监控、反向直通精确 Reverse KL `k2` 梯度，消除 `k3` Forward KL 特性与 `+10` clamp 零梯度死区）；⑤ **在线验证参数 `val_kwargs` 对齐官方高分 Base 评测**（`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`）。已停止崩溃任务并从头在 `a6000-6` 启动 `mixed-rl-grpo-onpol-tis-k3p-qwen35-4b-n4-8k`（`mixed-rl-grpo-onpol-tis-k3p-20261214-121147-8221b364`）。
* **2026-12-13**
  * 定位出连续两版 GRPO（`KL=off` @ Step 32 与 `KL=0.001` @ Step 25）发生指数级熵爆炸（`ent: 0.32 → 2.40`, `gn → 2.40`）的**真正数学根因**：在 `loss_agg_mode=token-mean` 下，三域中错样本平均长度是正确样本的 **3.75×**（16.9k vs 4.5k chars），导致每步 token 加权净 advantage 持续为负（`adv_mean = -0.06 ~ -0.10`, `pg_loss = +0.06 ~ +0.11`），持续压低高概率 token 充当“正熵泵”，且 `kl=0.001` 约束过弱（同时 `token-mean` 还会让短回复的 `counting` 域梯度权重比 `stem`/`IF` 低 4.5×）。已在 `a6000-6` 停掉 `kl=0.001`（保留更优的 `global_step_20`：`ZoomBench 51.45%`, `MathVision 49.01%`, `MM-IFEval P 60.76%`），切为原版 GRPO 的 **`loss_agg_mode=seq-mean-token-mean` + `kl_loss_coef=0.01`** 启动正式训练 `mixed-rl-grpo-seqmean-kl1e2-qwen35-4b-n4-8k`。
  * 无 KL 标准 GRPO（`mixed-rl-grpo-qwen35-4b-n4-8k`）在 Step 20 完成首轮三域 OOD 验证并保存 `global_step_20`（`pixmo 90.40%`、`wemath_std 87.84%`、`wemath_pro 75.40%`、`mmif 63.55%`；OOD：`ZoomBench 50.12%`、`MathVision 46.71%`、`MM-IFEval P 60.76% / C_rule 74.82%`），但在 Step 32 出现明显熵爆炸崩溃（`actor/entropy` 从 `0.326` 单调暴涨至 `2.334`，`grad_norm=2.393`，抽检 `32.jsonl` 出现 LaTeX 乱码、词序崩坏与 12 条多次 `</think>` 泄漏）。按守护策略自动停训释放 4 卡，启用温和 KL（`use_kl_loss=True`, `kl_loss_coef=0.001`, `kl_loss_type=low_var_kl`, `ref.fsdp_config.param_offload=True`）重训新实验 `mixed-rl-grpo-kl1e3-qwen35-4b-n4-8k`。
* **2026-12-14**
  * 正式 **16M 原生分辨率**（`max_pixels=16,777,216`，官方 Thinking 16k 参数）全量 9 项多模态 Base 基线评测 `eval-qwen35-4b-base-hr16m-l40s-20261213-141200-46440260`（`l40s-1` 2×L40S，逐任务循环落盘）**100% 完成**（0 报错，全部 `samples_*.jsonl` 落盘）：对比 262k px，高分辨率感知项大幅提升——`ZoomBench` `37.51% → 51.12%`（+13.61%）、`CountQA` `30.63% → 44.11%`（+13.48%）、`MMMU-Pro vision` `42.54% → 58.27%`（+15.73%）、`mix_val/counting` `72.00% → 78.00%`（+6.00%）、`MM-IFEval P-Level rule` `65.82% → 75.95%`（+10.13%）。
  * Stage-2 `deepseek-flash` 裁判断点续跑全部完成（0 报错），正式 **16M Base 基线全部 10 项出齐**：`PerceptionBench-3` = **`28.96%`**（`FGR 33.79% / Hallu 28.04% / Count 25.45%`，891/891）、`MM-IFEval-500-lite` = **`76.79%`**（`P-Level 65.82%` [+15.19% vs 262k px] / `C-Level 80.78%`，296/296），全部明细已回传 ZFS 并更新总表。
* **2026-12-12**
  * Mixed RL 方案收敛为**标准 GRPO（无动态采样、无 KL、对称 clip `[0.2, 0.2]`）+ 纯 `keep` 1:1:1 数据集**（`verl_3domain_vero_balanced_keep`，每域严格 1,855 条 `nz_var` 样本、合计 5,565 条，同时导出各单域 parquet 供 Cascaded RL 与 Single-Domain Experts 严格对齐预算）：停止了跑至 Step 8 的动态采样探针实验（观察到连续 reward 的 IF 在动态采样下占实际梯度的 52.7% 导致三域失衡，且 Clip-Higher 导致熵在 7 步内从 `0.34→0.57`），改用 `train_mix_grpo_4gpu.sh` 在 `4090-1` 4 卡启动 2 epochs 正式训练（`save_freq=20`、`test_freq=20`）。
  * 初版低分辨率（`max_pixels=262,144`）`Qwen3.5-4B` Base 全量 10 项基线评测与 `MM-IFEval-500-lite` 官方 `deepseek-flash` 终评全部完成（`296/296`, 0 报错：`overall=72.76%`, `P-Level=50.63%`, `C-Level=80.81%`；`IFBench=60.00%`；`mix_val=72.00 / 70.11 / 55.90`；`CountQA=30.63%`, `HR-Bench-4K=61.62%`, `ZoomBench=37.51%`, `MathVision=49.01%`, `MathVista=80.20%`, `MMMU-Pro=57.92 / 42.54`），已按口径隔离录入总表。
  * 正式 **16M 原生分辨率**（`max_pixels=16,777,216`，含 891 题 `vero_perceptionbench`）全量 10 任务 Base 基线评测 `eval-qwen35-4b-base-hr16m-a6000-3-20261211-223928-5da17554` 已在 `a6000-3` GPU 3 满载运行（9,266 条请求，0 报错）。
* **2026-12-11**
  * 将离线感知评测中的 `HR-Bench-4K`（800 张 4K 图，均 ~15k visual tokens）替换为 `moonshotai/PerceptionBench` 三个核心原子感知子任务（`vero_perceptionbench`，891 题：`fine_grained_recognition_error` 290 + `hallucination` 271 + `visual_counting_error` 330，单/多图最多 6 图交错输入）；新增 Stage-2 裁判脚本 `eval/score_perceptionbench_judge.py` 与 `eval/run_perceptionbench_judge_job.sh`（复用官方 `judge_prompt.txt` 与 `deepseek-flash` API 配置）；同步将 `run_lmms_eval_job.sh` 默认分辨率统一为 `16,777,216` 并透传至 `serve_qwen35_vllm.sh`。
  * 明确分辨率口径区分：Phase 0 拒绝采样与初版 Base 离线评测使用 `max_pixels=262,144`；RL 训练、每 20 步在线验证（`mix_val` + `ZoomBench` + `MathVision_testmini` + `MM-IFEval-500-lite` 规则可评子集）及后续正式横向重测统一升级为 `Qwen3.5-4B` 原生上限 **`max_pixels=16,777,216`**（配合 `max_prompt_length=8192`、`max_model_len=16384`），并重建 16M 分辨率训练集与在线 OOD 验证集；Mixed RL 配置定型为 `bsz=64 / gen_bsz=128 / mini=32 / n=4`、关 KL、接入 SwanLab。
  * Phase 0 4× Thinking 拒绝采样全部完成（36,107 / 36,107，0 报错），导出过滤数据集 `verl_3domain_vero_filtered/`（保留 21,883 条：`counting` 6,568 / `stem` 1,855 / `captioning_IF` 13,460）。
  * 搭建隔离的 `lmms-eval==0.7.4` 评测环境（`envs/lmms-eval`）及 `eval/` 脚本（`vllm_thinking_proxy.py`、`run_lmms_eval_job.sh` + 9 个离线 ZFS 任务）；修复 `LIMIT_MM_PER_PROMPT` bash 花括号转义 bug 并增加 vLLM 进程早退检测，已提交 `Qwen3.5-4B` Base 基线评测（`max_tokens=16384`，官方 Thinking 参数）。
* **2026-12-10**
  * 发现并修复关键 Bug：`verl-cu129` 缺少 NLTK `punkt_tab` 导致 `captioning_IF` 中 14 类依赖分句/分词的检查器（9,010+ 约束）静默抛 `LookupError` 归零；已安装 `punkt_tab` 至共享 `envs/verl-cu129/nltk_data` 并在 `activate.sh` 导出 `NLTK_DATA` / `NLTK_DATA_PATH`（修复后 IF 准确率由 `0.456` 恢复至 `0.556`）。
  * 修复并提交 `8861de37`（post-`</think>` 模板与 reward、全量 36,107 数据构建、`abort` 脏样本拦截、4 卡 `run_rs_job.sh` 封装）；清理服务端旧/异常输出与失败任务快照。
  * 4× Thinking 拒绝采样任务 `vero-rs4x-qwen35-4b-v2-20261210-141229-9a7dfc2f` 在 `4090-1`（4×4090）稳定运行，截至 18:24 已完成 **9,133 / 36,107（25.3%）**，速率 ~7,740 tok/s，预计 12/11 上午完成。
* **2026-12-09**
  * 完成 `verl` v0.8.0 基座补丁（`f9876437`）、backport FSDP model merger `#7610` / chunked top-k OPD `#6593` / tail-aware top-k KL `#7855`（`e574bd30`）、以及代码快照与服务端 `envs/checkpoints/outputs` 解耦（`884581cc`）。
  * 使用新版 post-`</think>` `vero_system_prompt.txt` 重建全量三域数据集 `verl_3domain_vero`（36,107 train / 438 val）。
