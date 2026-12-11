# verl 共享 cu129 环境

服务器端虚拟环境统一位于 `/home/zfs01/xiangch/envs/verl-cu129`（源码由本地 MacBook 维护，提交任务时通过 `nju-gpu-cluster` 自动同步代码快照）。

固定依赖：Python 3.12、PyTorch 2.11.0+cu129、vLLM 0.20.0+cu129、Transformers 5.6.2、TensorDict 0.10.0；CUDA Toolkit 为 `/home/nfs04/cuda_tools/cuda-12.9`。

## 使用

在代码快照或仓库根目录执行：

```bash
source cluster_env/activate.sh
python -c 'import torch, verl; print(torch.__version__, torch.version.cuda, verl.__file__)'
```

也可以通过封装脚本运行单条命令：

```bash
bash cluster_env/run.sh python -m verl.trainer.main_ppo --help
```

训练时显式设置 `CUDA_VISIBLE_DEVICES` 和配置里的 GPU 数量。`vero-multidomain/` 脚本默认读取 `VERO_GPUS` 或 `nju-gpu-cluster` 注入的 `CUDA_VISIBLE_DEVICES`。

## 重建与检查

```bash
bash cluster_env/setup.sh
/home/zfs01/xiangch/envs/verl-cu129/uv-tools/uv pip check \
    --python /home/zfs01/xiangch/envs/verl-cu129/bin/python
```

`setup.sh` 直接使用本目录的 `pyproject.toml` 和 `uv.lock`（`--frozen`）重建 `/home/zfs01/xiangch/envs/verl-cu129`。只在没有任务使用环境时重建。不要在项目根目录执行普通 `uv sync`：根目录的官方锁文件对应另一套 CUDA/PyTorch 依赖。日常使用激活后的 `python` 或 `run.sh`，避免自动同步。
