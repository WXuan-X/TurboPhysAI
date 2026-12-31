# LingBot-VA 单机八卡训练

以下步骤使用 LIBERO-Long 数据集。先按[安装指南](../../docs/zh/get_started/installation.md)在 VLA 配套镜像中安装 TurboPhysAI，再从 TurboPhysAI 仓库根目录执行。

## 1. 安装依赖

以下命令适用于 PyTorch 2.13.0。使用 PyTorch 2.10 时，将依赖文件换成 `requirements.txt`。

```bash
cd model_examples/LingBot-VA
python -m pip install --no-deps -r requirements-torch213.txt
python -m pip check
```

## 2. 准备模型和数据

```bash
export LINGBOT_VA_ROOT=/workspace/model/lingbot-va
git clone https://github.com/Robbyant/lingbot-va.git "$LINGBOT_VA_ROOT"
git -C "$LINGBOT_VA_ROOT" checkout --detach 7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb

hf download robbyant/lingbot-va-base --local-dir /workspace/models/lingbot-va-base
hf download --repo-type dataset robbyant/libero-long-lerobot --local-dir /workspace/datasets/libero-long-lerobot
```

已有权重和数据可跳过下载。按实际路径修改 `$LINGBOT_VA_ROOT/wan_va/configs/` 下的配置。

| 文件 | 配置项 | 示例值 |
|---|---|---|
| `va_libero_cfg.py` | `wan22_pretrained_model_name_or_path` | `"/workspace/models/lingbot-va-base"` |
| `va_libero_train_cfg.py` | `dataset_path` | `"/workspace/datasets/libero-long-lerobot"` |
| `va_libero_train_cfg.py` | `enable_wandb` | `False`（不使用 W&B 时） |

确认权重目录下的 `transformer/config.json` 中 `attn_mode` 为 `"flex"`，数据目录包含 `empty_emb.pt`、元数据、视频和 `latents/`。

## 3. 启动训练

```bash
export RUN_ROOT=/workspace/runs/lingbot-va
bash run_8card.sh
```

[启动脚本](run_8card.sh)根据 PyTorch 版本选择优化配置。使用 2.13.0 时，检查启动日志中是否显示 `model.lingbot_va.hcu.torch213` 和 `applied=8`。
