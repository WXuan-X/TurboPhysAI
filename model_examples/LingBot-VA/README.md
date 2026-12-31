# LingBot-VA 应用说明

本文说明如何在 VLA 配套镜像中，基于 LingBot-VA 官方仓库接入 TurboPhysAI 的 HCU 优化并启动训练。

## 1. 模型简介

[LingBot-VA](https://github.com/Robbyant/lingbot-va) 联合建模视频世界状态和机器人动作。本接入面向官方 LIBERO 后训练配置。

## 2. 优化接入基线

TurboPhysAI 的 LingBot-VA 优化基于官方仓库 commit `7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb` 接入。优化接入基线的使用建议见[模型支持清单](../../docs/zh/models/support_list.md)。

## 3. 构建训练环境

### 3.1 创建容器并安装 TurboPhysAI

请先按照[安装指南](../../docs/zh/get_started/installation.md#使用配套镜像)，使用 VLA 配套镜像创建容器并安装 TurboPhysAI。下文命令均在容器内执行。

### 3.2 安装 LingBot-VA 训练依赖

镜像已提供 HCU 版 PyTorch、Triton 和 FlashAttention。按镜像版本选择依赖文件。2.10 沿用 [requirements.txt](requirements.txt)，2.13.0 使用 [requirements-torch213.txt](requirements-torch213.txt)。将 `TURBO_PHYSAI_ROOT` 设置为容器内的 TurboPhysAI 仓库路径。

```bash
export TURBO_PHYSAI_ROOT=/path/to/TurboPhysAI
req=requirements.txt
if [[ "$(python3 -c 'from importlib.metadata import version; print(version("torch").split("+")[0])')" == 2.13.0 ]]; then
  req=requirements-torch213.txt
fi
python3 -m pip install --no-deps -r "$TURBO_PHYSAI_ROOT/model_examples/LingBot-VA/$req"
python3 -m pip check
```

使用 `--no-deps`，避免依赖解析替换镜像中的 HCU 基础包。

## 4. 准备模型源码

```bash
cd /workspace
mkdir -p model
git clone https://github.com/Robbyant/lingbot-va.git model/lingbot-va
cd model/lingbot-va
git checkout --detach 7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb
git status --short
```

## 5. 准备 LIBERO 数据

下载官方 LIBERO-Long LeRobot 数据集：

```bash
mkdir -p /workspace/datasets/libero-long-lerobot
huggingface-cli download --repo-type dataset robbyant/libero-long-lerobot --local-dir /workspace/datasets/libero-long-lerobot
```

配置训练数据路径并关闭 WandB：

```bash
export DATA_ROOT=/workspace/datasets/libero-long-lerobot
python3 - <<'PYCODE'
from pathlib import Path
p = Path('/workspace/model/lingbot-va/wan_va/configs/va_libero_train_cfg.py')
s = p.read_text()
s = s.replace("'/path/to/your/dataset'", repr('/workspace/datasets/libero-long-lerobot'))
s = s.replace('va_libero_train_cfg.enable_wandb = True', 'va_libero_train_cfg.enable_wandb = False')
p.write_text(s)
PYCODE
test -f "$DATA_ROOT/empty_emb.pt"
```

数据目录应包含 `empty_emb.pt`、LeRobot 元数据、视频及对应的 `latents/`。

## 6. 准备预训练权重

下载 LingBot-VA base 权重：

```bash
mkdir -p /workspace/models/lingbot-va-base
huggingface-cli download robbyant/lingbot-va-base --local-dir /workspace/models/lingbot-va-base
```

训练必须使用 `attn_mode=flex`。设置模型路径并更新模型配置：

```bash
export MODEL_ROOT=/workspace/models/lingbot-va-base
python3 - <<'PYCODE'
import json
from pathlib import Path
model = Path('/workspace/models/lingbot-va-base')
p = model / 'transformer/config.json'
config = json.loads(p.read_text())
config['attn_mode'] = 'flex'
p.write_text(json.dumps(config, indent=2) + chr(10))

p = Path('/workspace/model/lingbot-va/wan_va/configs/va_libero_cfg.py')
s = p.read_text().replace('"/path/to/pretrained/model"', repr(str(model)))
p.write_text(s)
PYCODE
test -f "$MODEL_ROOT/transformer/config.json"
```

## 7. 通过 turbo-physai run 启动训练

`turbo-physai run` 自动加载随包交付的 [OptimizationConfig](../../docs/zh/user_guide/optimization_config.md) 和 [RuntimeConfig](../../docs/zh/user_guide/runtime_config.md)，无需修改模型源码即可应用 LingBot-VA 优化。

### 7.1 单机八卡训练

`run_8card.sh` 基于官方 `script/run_va_posttrain.sh` 的单机八卡启动方式，使用 LIBERO 训练配置，通过 `turbo-physai run --model lingbot_va` 启动。

```bash
export LINGBOT_VA_ROOT=/workspace/model/lingbot-va
export RUN_ROOT=/workspace/runs/lingbot-va
bash "$TURBO_PHYSAI_ROOT/model_examples/LingBot-VA/run_8card.sh"
```

优化应用状态的确认方法见[快速开始：通过日志确认优化状态](../../docs/zh/get_started/quick_start.md#3-通过日志确认优化状态)。

### 7.2 PyTorch 2.13.0 的配置和回退

标准脚本在 PyTorch 2.13.0 环境自动选择 [optimization_213.yaml](../../turbo_physai/optimizations/models/lingbot_va/configs/optimization_213.yaml)。训练使用 Diffusers 0.43.0、Transformers 5.27.1。请核对日志中配置 ID 为 `model.lingbot_va.hcu.torch213` 且 `applied=8`。直接调用 CLI 时，需要在 `--model lingbot_va` 后传入 `--optimization-config` 指向该文件。原 2.10 配置及其模板版本检查保持不变。

| 优化组 | 配置与适用条件 |
|---|---|
| `attention_backend` | `native_flex` 将默认分块交给当前 Inductor，保留显式 kernel 参数。包含 [pytorch-das #66](https://github.com/HYGON-AI/pytorch-das/pull/66) 的构建可由组件调优，其他构建使用自身实现。 |
| `rotary_compile`、`pointwise_compile` | `paired_rope`、`fuse_cast_bias`、`inline_modulation` 分别控制成对旋转、类型转换与偏置相加、偏置与调制融合。输入不匹配时沿用原计算。 |
| `selective_checkpoint` | `adaptive_checkpoint` 可选 `off`、`standard`、`short`。按 30 层、3072 隐藏维度、至少 63 GiB 的 gfx936 设定显存预算。短序列允许保留更多激活。显存不足时先改为 `off`。 |
| `fsdp_residency` | 每次预取后续一层，ReduceScatter 使用两个输入缓冲区。对应 FSDP2 接口缺失时保留原调度。 |
| `train_sync` | 累积期间复用参数，最后一次反向恢复分片。启用持久 worker、长度均衡和跨卡掩码同步。仅在训练作用域暂停自动 GC，按模型的正数 `gc_interval` 手动回收。`step_timing` 与 `gc_timing` 默认关闭。 |

LIBERO 启动时，脚本在 torchrun 之前检查 gfx936 架构以及 hipBLASLt、Tensile 和调优表的 SHA-256。用户提供的调优文件优先，校验失败则保留库默认值。`LINGBOT_DTK_GEMM=0` 可关闭该表。只有验证通过且满足 8 卡、每卡 batch size 1、累积 10 次等条件时，才使用对应的 GEMM 和稀疏块成本模型。跨步重排仅用于从第 0 步开始的训练。采样和掩码同步会改变随机训练轨迹，逐步精度对照应关闭重排、掩码同步与持久 worker。

FFN 的 GELU_BIAS 实验默认关闭。可在源码安装中从 `turbo_physai/optimizations/models/lingbot_va/blas/ffn` 运行 `bash build.sh`，再设置 `LINGBOT_FFN_LT=1`。它还依赖校验成功的调优表和自适应重算。发布包不包含本机生成的共享库。

### 7.3 重新生成配置

在 TurboPhysAI 根目录执行。使用指定提交的干净模型副本生成，训练数据路径在另一个运行副本中设置。

```bash
D=turbo_physai/optimizations/models/lingbot_va/configs
export PYTHONPATH="$CLEAN_LINGBOT_ROOT/wan_va:$CLEAN_LINGBOT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
turbo-physai optimization generate --recipe "$D/recipe_213.yaml" \
  --repo "$CLEAN_LINGBOT_ROOT" --commit 7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb \
  --output "$D/optimization_213.yaml" --force
turbo-physai optimization check --generated-only "$D/optimization_213.yaml"
turbo-physai optimization check "$D/optimization_213.yaml" --repo "$CLEAN_LINGBOT_ROOT"
```
