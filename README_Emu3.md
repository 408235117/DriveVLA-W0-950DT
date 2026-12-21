# DriveVLA-W0 Emu3 for PyTorch

## 目录

- [简介](#简介)
  - [模型介绍](#模型介绍)
  - [支持任务列表](#支持任务列表)
- [准备训练环境](#准备训练环境)
  - [安装昇腾环境](#安装昇腾环境)
  - [安装模型环境](#安装模型环境)
- [准备数据集](#准备数据集)
  - [获取预训练权重](#获取预训练权重)
  - [数据集准备](#数据集准备)
- [快速开始](#快速开始)
- [训练结果展示](#训练结果展示)
- [变更](#变更)
- [FAQ](#faq)

---

## 简介

### 模型介绍

DriveVLA-W0 是一个基于世界模型的自动驾驶 VLA（Vision-Language-Action）训练范式，通过预测未来图像生成密集的自监督信号，使模型学习驾驶环境的底层动态，解决 VLA 模型的"监督不足"问题。模型基于 Emu3 架构，使用 navsim VAVA 数据进行微调。

- 参考实现：https://github.com/YingyanLi/DriveVLA-W0
- 权重来源：HuggingFace（BAAI/Emu3-Stage1、BAAI/Emu3-VisionTokenizer、physical-intelligence/fast，详见「获取预训练权重」）

### 支持任务列表

| 模型 | 任务 | 是否支持 | Released |
|---|---|---|---|
| DriveVLA-W0 Emu3 | SFT训练（单机） | √ | N |
| DriveVLA-W0 Emu3 | SFT训练（多机） | √ | N |

---

## 准备训练环境

### 安装昇腾环境

请参考昇腾社区中《PyTorch框架训练环境准备》文档搭建昇腾环境，本仓已支持以下软件版本。

**表 1** 昇腾软件版本支持表

| 软件类型 | 支持版本 |
|---|---|
| TorchNPU | 随基础镜像（见镜像 Tag，取最新版） |
| CANN | 9.2.0 |
| Triton（triton-ascend） | 3.6.0 |

> torch / torch_npu / torchvision 由基础镜像自带，版本以镜像为准，不要再 pip 安装覆盖。

从 [AscendHub](https://www.hiascend.com/developer/ascendhub/detail/1bb1e5d9c8c64f6ea8db0d0ec5061531) 拉取 torch-npu 镜像（建议取最新版本，注意 Tag 中需带 `a3`（910C）或 `950`（950DT）标记以匹配芯片型号）：

```bash
docker pull --platform=arm64 swr.cn-south-1.myhuaweicloud.com/ascendhub/torch-npu:<tag>
```

镜像自带 torch 2.14.0+cpu、torch_npu 2.14.0、Python 3.12、CANN 9.2.0。基于该镜像创建容器后，需挂载 NPU 设备和驱动文件，950DT 额外挂载 `/dev/ummu`、`/dev/uburma` 和 950 topo 文件。容器创建方式请参考昇腾社区文档。

### 安装模型环境

进入容器后，激活 CANN 环境并安装依赖。**torch / torch_npu / torchvision 由基础镜像自带，不要再 pip 安装**，以免覆盖镜像版本导致与 CANN 不匹配；仅按 `requirements_ascend.txt` 安装其余依赖。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 校验镜像自带的 torch / torch_npu
python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.is_available())"

# requirements_ascend.txt 中的核心依赖（不含 torch/torch_npu/torchvision）
pip install -r requirements_ascend.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# triton-ascend（华为云源缺 attrs 和 decorator 依赖，需先安装）
pip install attrs==24.2.0 decorator==5.1.1 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install triton-ascend==3.6.0 --no-deps -i https://mirrors.huaweicloud.com/ascend/repos/pypi

# msprobe（包名是 mindstudio-probe）
pip install mindstudio-probe -i https://pypi.tuna.tsinghua.edu.cn/simple

# 降级 numpy 和 pandas（mindstudio-probe 会升级，需降回）
pip install numpy==1.26.4 pandas==2.2.3 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 准备数据集

> 本章示例使用的变量（请按实际路径设置）：
> ```bash
> export CODE_DIR=/mnt/sfs_turbo/drivingsdk
> export WEIGHTS_DIR=/mnt/sfs_turbo/drivingsdk/weights
> ```

### 获取预训练权重

三个权重均从 HuggingFace（经 hf-mirror 镜像）下载：

```bash
pip install huggingface-hub
export HF_ENDPOINT=https://hf-mirror.com
```

| 权重 | HuggingFace repo | 说明 |
|---|---|---|
| Emu3-Stage1 | `BAAI/Emu3-Stage1` | Emu3 预训练权重（7B，7 个 safetensors shard，32GB） |
| Emu3-VisionTokenizer | `BAAI/Emu3-VisionTokenizer` | Emu3 视觉 tokenizer（1.1GB），用于 vq_codes 编码 |
| fast | `physical-intelligence/fast` | FAST action tokenizer |

```bash
hf download BAAI/Emu3-Stage1 --local-dir $WEIGHTS_DIR/Emu3-Stage1
hf download BAAI/Emu3-VisionTokenizer --local-dir $WEIGHTS_DIR/Emu3-VisionTokenizer
hf download physical-intelligence/fast --local-dir $WEIGHTS_DIR/fast
```

### 数据集准备

训练需要两类数据：

| 数据 | 说明 |
|---|---|
| 数据集元数据 pkl | 103288 条样本，含 text/action/image 路径 |
| vq_codes（视觉 token 预编码 npy） | 用 Emu3-VisionTokenizer 对原始相机图编码的产物，1192 个 log |

**vq_codes 生成：**

```bash
cd $CODE_DIR
export DEVICE=npu
export PYTHONPATH="$PWD/reference/Emu3:$PYTHONPATH"

# 修改 models/tokenizer/emu3_tokenizer_navsim.py 的 data_config:
#   VIDEO_ROOT    = "<原始相机图路径>/sensor_blobs/trainval"
#   VIDEO_CODES_SAVE = "<vq_codes 输出路径>/trainval_vq_codes_256_144"
#   MODEL_HUB/PATH  = "$WEIGHTS_DIR/Emu3-VisionTokenizer"
# 多卡并行生成（参数为 rank 0..7）：
for r in 0 1 2 3 4 5 6 7; do
  python models/tokenizer/emu3_tokenizer_navsim.py $r &
done; wait
```

**路径配置：** pkl 中 image 路径为写死的绝对路径，与实际环境可能不一致。需通过环境变量 `VLA_PATH_REPLACEMENTS` 将 pkl 中的路径前缀替换为实际 vq_codes 路径前缀，格式为 `旧前缀:新前缀`：

```bash
# 查看pkl中的路径前缀
python -c "import pickle; d=pickle.load(open('<pkl路径>','rb')); print(d[0]['image'][0])"
# 输出示例: /mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/trainval_vq_codes_256_144/...

# 配置路径替换（将pkl中路径前缀替换为实际vq_codes路径前缀）
export VLA_PATH_REPLACEMENTS="/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data:<实际vq_codes的父目录>"
```

> 该环境变量需在训练启动前设置，脚本会自动读取并在 `np.load` 前做前缀替换。

---

## 快速开始

所有训练超参与路径均可通过环境变量覆盖（默认值见 `scripts/scripts_train/train_base_ar_withou_moe.sh`）。首次部署需先按实际环境覆盖模型/数据路径。

> ⚠️ 路径覆盖：脚本默认路径写死在 `/mnt/nvme0n1p1/yingyan.li/...`，部署时必须通过环境变量指向实际位置：
> ```bash
> export MODEL_NAME_OR_PATH=<实际模型权重目录>
> export MODEL_CONFIG_PATH=<实际 moe_fast_video.json 路径>
> export ACTION_TOKENIZER_PATH=<实际 fast tokenizer 路径>
> export DATA_PATH=<实际训练 pkl 路径>
> ```
> 脚本启动时会预检这 5 个路径，不存在即报错退出。

- 单机 8 卡 Smoke 测试（快速验证，4 步，跳过 inference）：

```bash
cd $CODE_DIR
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export DEVICE=npu
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# smoke 不保存 checkpoint，用 RUN_INFERENCE=0 跳过推理
RUN_INFERENCE=0 MAX_STEPS=4 \
  bash scripts/scripts_train/train_base_ar_withou_moe.sh
```

- 单机 8 卡正式训练：

```bash
LR=8e-5 BATCH_SIZE=6 GC_SKIP_LAST_LAYERS=4 MAX_STEPS=4000 \
  bash scripts/scripts_train/train_base_ar_withou_moe.sh
```

- 双机 16 卡训练（每机 8 卡）：

```bash
# node0（主节点）
NNODES=2 RANK=0 MASTER_ADDR=<NODE0_IP> MASTER_PORT=23457 \
NGPUS=8 LR=8e-5 BATCH_SIZE=6 GC_SKIP_LAST_LAYERS=4 MAX_STEPS=4000 \
  bash scripts/scripts_train/train_base_ar_withou_moe.sh

# node1（从节点）
NNODES=2 RANK=1 MASTER_ADDR=<NODE0_IP> MASTER_PORT=23457 \
NGPUS=8 LR=8e-5 BATCH_SIZE=6 GC_SKIP_LAST_LAYERS=4 MAX_STEPS=4000 \
  bash scripts/scripts_train/train_base_ar_withou_moe.sh
```

> 多机需配置 HCCL 通信网卡：`export HCCL_IFNAME=<本机网卡名>`（用 `ip addr` 查，如 `enp39s0f3`/`eth0`/`bond0`），两节点网卡名可能不同，需分别设置。

- 切换 DeepSpeed 配置：

```bash
# zero2（无需补丁）
DEEPSPEED_CONFIG=scripts/sft/zero2.json MAX_STEPS=4 RUN_INFERENCE=0 \
  bash scripts/scripts_train/train_base_ar_withou_moe.sh

# zero2_noffload（无需补丁，推荐）
DEEPSPEED_CONFIG=scripts/sft/zero2_noffload.json MAX_STEPS=4 RUN_INFERENCE=0 \
  bash scripts/scripts_train/train_base_ar_withou_moe.sh

# zero3_offload（需先打 cpu_adam 补丁，见 FAQ）
DEEPSPEED_CONFIG=scripts/sft/zero3_offload.json MAX_STEPS=4 RUN_INFERENCE=0 \
  bash scripts/scripts_train/train_base_ar_withou_moe.sh
```

> ⚠️ 脚本默认 `DEEPSPEED_CONFIG=scripts/sft/zero3_offload.json`，首次运行前需先打 cpu_adam 补丁（见 [FAQ](#faq)），或改用 `zero2`/`zero2_noffload`。

**显存适配：** 若 NPU out of memory，可降低 `BATCH_SIZE`（如 4）或增大 `GC_SKIP_LAST_LAYERS`（如 8）：

```bash
BATCH_SIZE=4 GC_SKIP_LAST_LAYERS=8 MAX_STEPS=4 RUN_INFERENCE=0 \
  bash scripts/scripts_train/train_base_ar_withou_moe.sh
```

> ⚠️ 增大 `BATCH_SIZE` 后需同步降 LR（经验：batch 翻倍，LR 折半）。如 batch=6→LR 8e-5，batch=16→LR 2e-5。

---

## 训练结果展示

> 以下为特定调参后的参考结果，非脚本默认配置（默认 zero3_offload / batch=6 / GC_SKIP_LAST_LAYERS=4）。

**表 3** A3 训练结果（zero2_noffload, MBS=16, GC_SKIP_LAST_LAYERS=2, LR=2e-5, max_steps=50）

| 服务器数 | NPU数 | Iteration time(s) | TPS(tokens/s) |
|---|---|---|---|
| 1 | 8 | 6.65 | 26,947 |
| 2 | 16 | 6.78 | 52,861 |

> TPS = tokens_per_step / iteration_time, tokens_per_step = batch_size × seq_len × world_size

**表 4** A5 参考数据（8p, zero2_noffload, MBS=32, GC_SKIP_LAST_LAYERS=4）

| 服务器数 | NPU数 | Iteration time(s) | TPS(tokens/s) |
|---|---|---|---|
| 1 | 8 | 6.82 | 48,094 |
| 2 | 16 | 6.81 | 96,496 |
| 4 | 32 | 6.80 | 193,395 |

---

## 变更

- 2026.11.26: 在 A3、A5 完成 NPU 适配验证和多机训练。

---

## FAQ

- **`Error building extension 'cpu_adam'`**：DeepSpeed（zero3_offload）的 cpu_adam JIT 编译失败（`-std=c++17` 覆盖 `-std=c++20`，导致 torch 头文件编译报错）。打补丁或改用 zero2/zero2_noffload 配置：

```bash
F=/usr/local/python3.12.15/lib/python3.12/site-packages/deepspeed/ops/op_builder/npu/builder.py
cp -n "$F" "$F.bak"
sed -i "s/'-O3', '-std=c++17', '-g'/'-O3', '-g'/" "$F"
```

- **路径预检报错 `路径不存在`**：脚本启动时会校验 `MODEL_NAME_OR_PATH`/`MODEL_CONFIG_PATH`/`ACTION_TOKENIZER_PATH`/`DEEPSPEED_CONFIG`/`DATA_PATH` 5 个路径，不存在即退出。请通过环境变量覆盖为实际路径。

