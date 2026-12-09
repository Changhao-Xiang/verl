# OPD 实验数据

数据来源和固定版本见 `manifest.json`。原始文件保持上游内容；`Vero-600k/verl/` 为本地生成的格式转换结果。数据实际存放在 `/home/zfs01/xiangch/datasets/train/` 和 `/home/zfs01/xiangch/datasets/eval/`。数据准备脚本保留在当前目录。

## Rethinking-OPD

来自 [作者仓库](https://github.com/Thinking-Space/Rethinking-OPD)，固定提交 `ac26e38d6f1572eb027597b48a9f4e01f6915ef8`。

| 文件 | 样本数 | 用途 |
| --- | ---: | --- |
| `Rethinking-OPD/dapo-math-17k.parquet` | 17,917 | 仓库默认 OPD 脚本使用的 DAPO 版本，要求 `Answer:` 格式 |
| `Rethinking-OPD/dapo-math-17k-processed.parquet` | 17,917 | 处理版 DAPO，提示要求逐步推理及 `\boxed{}` 答案 |
| `Rethinking-OPD/OpenThoughts3_opd.parquet` | 30,000 | 作者发布的 OpenThoughts3 数学 OPD 提示集 |
| `Rethinking-OPD/DeepMath_deduped.parquet` | 14,116 | 作者发布的相对 DAPO 去重后的 DeepMath 提示集 |
| `Rethinking-OPD/OpenThought3-Qwen3-4B/data/train.jsonl` | 305,260 | 作者发布的 Qwen3-4B Non-thinking 冷启动 SFT 数据；每行 `messages` |

`Rethinking-OPD/test_data/` 包含作者独立评测脚本下的九个评测集：AIME24、AIME25、AMC23、BRUMO25、CMIMC25、HMMT25、MATH-500、Minerva、Olympiad-Bench。论文主要结果使用前三者，每题采样 16 次，报告 avg@16；其他集合用于扩展评测。

冷启动 SFT 数据来自 [Thinking-Space/OpenThought3-Qwen3-4B](https://huggingface.co/datasets/Thinking-Space/OpenThought3-Qwen3-4B)。这是当前公开发布的清洗数据；论文描述的冷启动实验使用 200K responses，不能把当前公开文件直接当成当时实验的精确 200K 子集。未另下载 OpenThoughts3 全量 1.2M 对话及原始 DeepMath-103K：上述作者处理的提示文件已覆盖对应 OPD 实验所需输入。

`Rethinking-OPD/upstream/` 保存相关 README、训练配置和预处理/评测源码作为来源参考，脚本中仍是上游的相对路径。OPD 使用学生现场生成的回答，不应把数据里的参考答案或 SFT 的教师回答拼进学生输入。选择 DAPO 版本时应与评测答案提取格式保持一致。

## VERO-600K 的 WeMath2.0 子集

来源：[zlab-princeton/Vero-600k](https://huggingface.co/datasets/zlab-princeton/Vero-600k)，固定提交 `a7ee5f0ecd80d91ef5fefebf7694ecc0d2c6c34a`。仅下载以下两个配置，图片字节已包含在 Parquet 内，无需再下载图片包。

| 配置 | 原始 train | clean train | val |
| --- | ---: | ---: | ---: |
| `stem-wemath20_standard` | 4,219 | 4,046 | 87 |
| `stem-wemath20_pro` | 2,841 | 2,659 | 87 |
| 合计 | 7,060 | 6,705 | 174 |

原始数据保存在两个同名目录。`verl/<配置>/train.parquet` 和 `val.parquet` 保留上游划分，`verl/train.parquet` 和 `verl/val.parquet` 合并两配置。转换将原始 `prompt` 的列式结构改为消息列表，将单个 `image` 改为 `images=[{"bytes": ..., "path": null}]`，保留标签、提示、答案格式及 reward routing 字段，并在 `extra_info.vero_config` 记录配置。

使用当前仓库的 RLHFDataset 时，设置 `data.prompt_key=prompt`、`data.image_key=images`，且需加载学生的视觉 processor。数据格式验证不等于完整 OPD 训练已经验证通过。不同学生/教师的视觉 processor 应分别正确处理同一图片；token-level KL/top-k overlap 比较还需要核对 tokenizer、词表及 token ID 映射。

这是合理的视觉数学 pilot 数据，能保留与原论文数学任务的联系，同时引入视觉条件；只测这个子集无法支持对所有多模态任务的结论。建议固定训练提示、预算和评测方法，比较：同家族不同规模教师、同基础模型经额外 RL 的教师、推理模式匹配/不匹配的教师，以及有/无 teacher SFT 冷启动。记录学生性能、教师性能、gap recovery、top-k overlap、overlap mass、overlap-token advantage、熵和回答长度。

两类数据的答案包含 `numeric`、`multiple_choice` 和 `string_match`，应按 `extra_info.reward_type` 路由评测；不能假定原论文纯数学的 boxed-answer grader 适用于所有题目。原始提示有的要求仅输出答案；本次下载保留这些提示。若后续统一为推理输出提示，应另存派生版本并对各实验组采用同一提示。

上游划分存在重叠：train 和 val 共享 100 个图片 SHA256、36 个空白规范化后的问题，其中 3 个问题与图片组合完全相同。此前已生成 `verl/train_clean.parquet`（以及每个配置内的同名文件），从训练集排除与任一验证配置有相同图片或相同规范化问题的行，保留原始 train/val。该文件保留用于历史对照；当前实验采用下述全部 WeMath 样本训练、MathVision 评测的设置，不再因 WeMath 的内部划分排除训练样本。

当前 `verl/train_all.parquet` 合并两个配置的 train 和 val，共 **7,234** 条（standard 4,306，pro 2,928）。每个配置下也有 `train_all.parquet`。保留全部行、原始标签和提示，包括同源子题及重复项；`extra_info.split` 保留上游来源划分，不代表本轮的训练/评测用途。这里的“全部”指已下载的 WeMath 子集，没有扩展下载 VERO 的全部 59 个配置。

校验了 4,507 张唯一图片，其中 37 张超过 Pillow 默认的 89,478,485 像素警告阈值；最大图片为 11,540 × 15,221（175,650,340 像素）。本次保持图片原始内容。训练前需确认 processor 的 resize/max_pixels 设置，避免直接按原始尺寸做视觉编码；全分辨率 RGB 解码也可能产生较大的 CPU 内存开销。

建议的 pilot 数据路径：

```text
data.train_files=/home/zfs01/xiangch/datasets/train/Vero-600k/verl/train_all.parquet
data.val_files=/home/zfs01/xiangch/datasets/eval/MathVision/verl/testmini.parquet
data.prompt_key=prompt
data.image_key=images
```

WeMath 的上游 val 现在属于训练数据，不再用于本轮性能评测。教师或学生可能已接触 WeMath 数据，训练史未知时不能仅凭 benchmark 分数判断教师带来了“新知识”。此前内部划分的校验及清洗行数仍见 `manifest.json` 的 `vero_validation`；当前用途和新增文件见 `multimodal_manifest.json`。

## MathVision 独立评测

来源：[MathLLMs/MathVision](https://huggingface.co/datasets/MathLLMs/MathVision)，固定提交 `2837ddb3f13abaf6b3997c12d80753e5470bd46a`。下载原始 Parquet、README 和 `eval.yaml`；图片嵌在 `decoded_image` 内，不需要额外的 `images.zip`。

| 用途 | 文件 | 题数 |
| --- | --- | ---: |
| 完整评测 | `MathVision/verl/test.parquet` | 3,040 |
| 快速监控 | `MathVision/verl/testmini.parquet` | 304 |

testmini 的 304 个 ID 全部包含在 test 中，因此二者不能视为互相独立的验证/测试集。可用 testmini 快速监控，最后报告完整 test；若需要不含监控题的测试结果，应另行排除这些 ID。

派生格式包含消息列表、`images` 列、参考答案，以及 subject、level、options、solution 等原始元数据。模型输入仅包含图片、题目和选项，不包含答案或 solution。按照数据仓库 `eval.yaml` 的指令要求逐步推理，末行输出 `ANSWER: <your final answer>`。原题的 `<image1>` 等编号标记已去除，并以一个 `<image>` 传入对应的合成图片；选项按 A、B、C 等标注。

MathVision 题目的 `data_source=MathVision`，现有 verl 默认 reward 分发未必支持它；启动内置验证前需要接入对应 scorer。数据仓库的 `eval.yaml` 使用末尾答案匹配，数学等价判定或论文原始评测脚本可能给出不同结果；应固定 grader 和推理设置，并记录它们。可在独立评测流程中直接读取原始数据完成最终评分。这里已准备输入，没有运行模型评测或添加 scorer。

对全部 7,234 条 WeMath 与 MathVision test/testmini 检查了嵌入图片字节 SHA256 和去除图片标记、规范化空白后的题目文本，两类精确重叠均为 0。没有做解码像素或语义近似去重；这个结果不代表教师/学生预训练数据无污染，也不覆盖未下载的其他 VERO 配置。VERO 作者本身也将 MathVision 列为 STEM 评测集，公开 VERO 配置名不含 MathVision 来源。

## 重现与校验

```bash
cd /home/zfs01/xiangch/verl
uv run --python 3.12 --with pyarrow --with pillow dataset/prepare_opd_data.py
uv run --python 3.12 --with pyarrow --with pillow dataset/prepare_multimodal_eval.py
```

脚本固定源版本，下载到 `.partial` 后再移动为正式文件；Hugging Face 大文件核对上游 SHA256；对全部 Parquet 做实际读取，对 SFT JSONL 逐行解析，并检查所有 WeMath 图片、占位符及参考答案。`manifest.json` 记录源地址、字节数、SHA256、行数、列名和生成文件校验值。重跑会复用已有下载并重建派生文件。

数据许可请查阅保留的上游数据卡及原始数据集许可。这里是本地实验资料，不包含任何仓库代码修改或 PR。
