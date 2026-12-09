# verl 共享 cu129 环境

2026-10-07 起只保留 `/home/zfs01/xiangch/verl/.venv-opd-vqa-cu129`，默认激活和重建入口统一使用这套环境。

固定依赖：Python 3.12、PyTorch 2.11.0+cu129、vLLM 0.20.0+cu129、Transformers 5.6.2、TensorDict 0.10.0。默认源码为 `.venvs/verl-vqa-v0.8.0`，CUDA Toolkit 为 `/home/nfs04/cuda_tools/cuda-12.9`。

## 使用

```bash
cd /home/zfs01/xiangch/verl
source cluster_env/activate.sh
python -c 'import torch, verl; print(torch.__version__, torch.version.cuda, verl.__file__)'
```

也可以从任意目录运行：

```bash
bash /home/zfs01/xiangch/verl/cluster_env/run.sh python -m verl.trainer.main_ppo --help
```

训练时显式设置 `CUDA_VISIBLE_DEVICES` 和配置里的 GPU 数量。`vero-multidomain/` 脚本默认使用 `VERO_GPUS`。

## 重建与检查

```bash
bash /home/zfs01/xiangch/verl/cluster_env/setup.sh
/home/zfs01/xiangch/verl/.venvs/uv-tools/uv pip check \
    --python /home/zfs01/xiangch/verl/.venv-opd-vqa-cu129/bin/python
```

`setup.sh` 直接使用本目录的 `pyproject.toml`、`uv.lock`（`--frozen`）和 `compat.patch` 完成环境重建与补丁校验。只在没有任务使用环境时重建。不要在项目根目录执行普通 `uv sync`：根目录的官方锁文件对应另一套 CUDA/PyTorch 依赖。日常使用激活后的 `python` 或 `run.sh`，避免自动同步。

`.venvs/` 保留运行需要的源码、Python 头文件和 uv 工具；它不是额外的 Python 虚拟环境。缓存会在后续运行时重新生成。当前实验脚本位于 `vero-multidomain/`。
