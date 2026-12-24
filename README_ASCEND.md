# DriveVLA-W0 for PyTorch

> **Patch 基线**：本仓 Ascend 适配 patch 基于 upstream commit `a55766ce46ee55d9035b93816e57b8d933166482`（`Update README`），应用 patch 前请先检出该 commit。

## 目录

- [简介](#简介)
  - [模型介绍](#模型介绍)
  - [支持任务列表](#支持任务列表)
  - [代码实现](#代码实现)
- [DriveVLA-W0](#drivevla-w0)
  - [准备训练环境](#准备训练环境)
    - [安装环境](#安装环境)
    - [安装昇腾环境](#安装昇腾环境)
    - [准备数据集](#准备数据集)
    - [准备预训练权重](#准备预训练权重)
  - [快速开始](#快速开始)
    - [训练任务](#训练任务)
      - [开始训练](#开始训练)
      - [训练结果](#训练结果)
- [变更说明](#变更说明)
- [FAQ](#faq)

# 简介

## 模型介绍

DriveVLA-W0 是一个基于世界模型的自动驾驶 VLA（Vision-Language-Action）训练范式，通过预测未来图像生成密集的自监督信号，使模型学习驾驶环境的底层动态，解决 VLA 模型的“监督不足”问题。本仓提供 Emu3 与 Qwen3-VL 两条训练路径：

- Emu3 路径：基于 Emu3 架构，使用 navsim VAVA 数据进行微调。
- Qwen3-VL 路径：基于 Qwen3-VL 与 SD1.5 UNet/VAE 进行 NAVSIM SFT 训练，直接使用 NAVSIM（OpenScene v1.1 `trainval`）的日志和相机图，不需要 vq_codes，也不依赖 NuPlan 数据。

## 支持任务列表

本仓已经支持以下模型任务类型

| 模型 | 任务列表 | 是否支持 |
| :---: | :---: | :---: |
| DriveVLA-W0 Emu3 | SFT训练（单机） | ✔ |
| DriveVLA-W0 Emu3 | SFT训练（多机） | ✔ |
| DriveVLA-W0 Qwen3-VL | SFT训练（单机） | ✔ |

## 代码实现

- 参考实现：

  ```shell
  url=https://github.com/YingyanLi/DriveVLA-W0
  ```

# DriveVLA-W0

## 准备训练环境

### 安装环境

**表 1** 三方库版本支持表

| 三方库 | Emu3 路径 | Qwen3-VL 路径 |
| :---: | :---: | :---: |
| Python | 3.12 | 3.12 |
| PyTorch | 2.14.0+cpu（基础镜像自带） | 2.11.0+cpu |
| torchvision | 基础镜像自带 | 0.26.0+cpu |
| torchaudio | - | 2.11.0+cpu |

### 安装昇腾环境

请参考昇腾社区中《[PyTorch框架训练环境准备](https://www.hiascend.com/document/detail/zh/Pytorch/latest/installguide/swinstall/docs/zh/installation_guide)》文档搭建昇腾环境，本仓已支持表 2 中软件版本。

**表 2** 昇腾软件版本支持表

| 软件类型 | Emu3 路径 | Qwen3-VL 路径 |
| :---: | :---: | :---: |
| TorchNPU | 随基础镜像（见镜像 Tag，取最新版） | 2.11.0 |
| CANN | 9.2.0 | 9.1.0 |
| Triton（triton-ascend） | 3.6.0 | - |

#### Emu3 路径

从 [AscendHub](https://www.hiascend.com/developer/ascendhub/detail/1bb1e5d9c8c64f6ea8db0d0ec5061531) 拉取 torch-npu 镜像（建议取最新版本，注意 Tag 中需带 `a3`（910C）或 `950`（950DT）标记以匹配芯片型号）：

```shell
docker pull --platform=arm64 swr.cn-south-1.myhuaweicloud.com/ascendhub/torch-npu:<tag>
```

镜像自带 torch 2.14.0+cpu、torch_npu 2.14.0、Python 3.12、CANN 9.2.0。基于该镜像创建容器后，需挂载 NPU 设备和驱动文件，950DT 额外挂载 `/dev/ummu`、`/dev/uburma` 和 950 topo 文件。容器创建方式请参考昇腾社区文档。

> torch / torch_npu / torchvision 由基础镜像自带，版本以镜像为准，不要再 pip 安装覆盖。

进入容器后，激活 CANN 环境并安装依赖。**torch / torch_npu / torchvision 由基础镜像自带，不要再 pip 安装**，以免覆盖镜像版本导致与 CANN 不匹配；仅按 `requirements_ascend.txt` 安装其余依赖。

```shell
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

#### Qwen3-VL 路径

Qwen3-VL 路径使用 `requirements_qwen.txt`，固定 CANN 9.1.0 + torch_npu 2.11.0 组合，并安装 `transformers==4.57.6`（原生支持 Qwen3-VL）。NPU 算子补丁由 DrivingSDK 的 `mx_driving` 提供：训练/推理入口在导入 `transformers` 前自动执行 `Patcher().add(QWen3VLNPU).apply()`。

`mx_driving` 需按 DrivingSDK 安装说明单独安装（从 DrivingSDK 源码编译 wheel 或使用匹配的预编译 wheel），不通过 `requirements_qwen.txt` 从 PyPI 固定版本。

在宿主机拉取 CANN 9.1.0 基础镜像（openeuler 24.03 / Python 3.12 devel）：

```shell
# 910C
docker pull --platform=arm64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-a3-openeuler24.03-py3.12-devel

# 950DT
docker pull --platform=arm64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-950-openeuler24.03-py3.12-devel
```

进入容器后：

```shell
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd <DriveVLA-W0 代码目录>
pip install -r requirements_qwen.txt

# 校验
python -c "import torch, torch_npu, transformers; \
print(torch.__version__, torch_npu.__version__, torch.npu.is_available(), transformers.__version__)"
# 期望：2.11.0+cpu 2.11.0 True 4.57.6
```

`requirements_qwen.txt` 已固定 torch 2.11.0+cpu / torchvision 0.26.0+cpu / torchaudio 2.11.0+cpu / torch_npu 2.11.0 / transformers 4.57.6，对应 CANN 9.1.0；不要混用 CANN 9.2 / torch 2.14 镜像。`transformers==4.44.0` 无法加载 Qwen3-VL。

### 准备数据集

> 本章示例使用的变量（请按实际路径设置）：
> ```shell
> export CODE_DIR=/mnt/sfs_turbo/drivingsdk
> export WEIGHTS_DIR=/mnt/sfs_turbo/drivingsdk/weights
> ```

#### Emu3 路径

训练需要两类数据：

| 数据 | 说明 |
| :---: | :---: |
| 数据集元数据 pkl | 103288 条样本，含 text/action/image 路径 |
| vq_codes（视觉 token 预编码 npy） | 用 Emu3-VisionTokenizer 对原始相机图编码的产物，1192 个 log |

**vq_codes 生成**（需先准备 Emu3-VisionTokenizer 权重，见「准备预训练权重」）：

```shell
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

```shell
# 查看pkl中的路径前缀
python -c "import pickle; d=pickle.load(open('<pkl路径>','rb')); print(d[0]['image'][0])"
# 输出示例: /mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/trainval_vq_codes_256_144/...

# 配置路径替换（将pkl中路径前缀替换为实际vq_codes路径前缀）
export VLA_PATH_REPLACEMENTS="/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data:<实际vq_codes的父目录>"
```

> 该环境变量需在训练启动前设置，脚本会自动读取并在 `np.load` 前做前缀替换。

#### Qwen3-VL 路径

Qwen3-VL 路径直接使用 NAVSIM（OpenScene v1.1 `trainval`）的日志和相机图，不需要 vq_codes，也不依赖 NuPlan 数据。

```shell
export HF_ENDPOINT=https://hf-mirror.com
export DATA_DIR=<NAVSIM 数据根目录>

# 1) 相机图：下载 200 个 trainval shard 并解压到 $DATA_DIR/openscene-v1.1/sensor_blobs/trainval
bash tools/pickle_gen/download_openscene_camera.sh --out $DATA_DIR

# 2) 场景日志元数据：解压得到 navsim_logs/trainval/*.pkl
wget -c "$HF_ENDPOINT/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_trainval.tgz" \
  -O $DATA_DIR/openscene_metadata_trainval.tgz
tar -xzf $DATA_DIR/openscene_metadata_trainval.tgz -C $DATA_DIR

# 3) 直接由 NAVSIM 日志生成训练 pickle（含 action 归一化）
python tools/pickle_gen/pickle_generation_navsim_mini.py \
  --logs_dir <解压后的 navsim_logs/trainval> \
  --scene_filter navtrain \
  --split trainval \
  --output_dir $DATA_DIR \
  --output_name navsim_trainval.pkl
```

输出：

- 训练 pickle：`$DATA_DIR/navsim_trainval.pkl`
- 归一化统计：`$DATA_DIR/normalizer_navsim_trainval/stat.pkl`
- 相机图：`$DATA_DIR/openscene-v1.1/sensor_blobs/trainval/<log>/CAM_F0/<frame>.jpg`

`--data_root` 传 `.../sensor_blobs/trainval`（不要传 `.../sensor_blobs`）。

### 准备预训练权重

#### Emu3 路径

三个权重均从 HuggingFace（经 hf-mirror 镜像）下载：

```shell
pip install huggingface-hub
export HF_ENDPOINT=https://hf-mirror.com
```

| 权重 | HuggingFace repo | 说明 |
| :---: | :---: | :---: |
| Emu3-Stage1 | `BAAI/Emu3-Stage1` | Emu3 预训练权重（7B，7 个 safetensors shard，32GB） |
| Emu3-VisionTokenizer | `BAAI/Emu3-VisionTokenizer` | Emu3 视觉 tokenizer（1.1GB），用于 vq_codes 编码 |
| fast | `physical-intelligence/fast` | FAST action tokenizer |

```shell
hf download BAAI/Emu3-Stage1 --local-dir $WEIGHTS_DIR/Emu3-Stage1
hf download BAAI/Emu3-VisionTokenizer --local-dir $WEIGHTS_DIR/Emu3-VisionTokenizer
hf download physical-intelligence/fast --local-dir $WEIGHTS_DIR/fast
```

#### Qwen3-VL 路径

- Qwen3-VL-8B：`$WEIGHTS_DIR/Qwen3-VL-8B-Instruct`，`config.json` 中 `model_type` 须为 `qwen3_vl`。
- SD1.5：`$WEIGHTS_DIR/stable-diffusion-v1-5`，需包含 `unet/`、`vae/`、`scheduler/`。
- FAST action tokenizer：默认使用仓库内 `configs/fast`。

## 快速开始

### 训练任务

本任务主要提供 Emu3 与 Qwen3-VL 两条路径的训练脚本。Emu3 路径支持单机 8 卡和多机多卡训练，Qwen3-VL 路径支持单机 8 卡训练。

#### 开始训练

##### Emu3 路径

所有训练超参与路径均可通过环境变量覆盖（默认值见 `scripts/scripts_train/train_base_ar_withou_moe.sh`）。首次部署需先按实际环境覆盖模型/数据路径。

> ⚠️ 路径覆盖：脚本默认路径写死在 `/mnt/nvme0n1p1/yingyan.li/...`，部署时必须通过环境变量指向实际位置：
> ```shell
> export MODEL_NAME_OR_PATH=<实际模型权重目录>
> export MODEL_CONFIG_PATH=<实际 moe_fast_video.json 路径>
> export ACTION_TOKENIZER_PATH=<实际 fast tokenizer 路径>
> export DATA_PATH=<实际训练 pkl 路径>
> ```
> 脚本启动时会预检这 5 个路径，不存在即报错退出。

1. 单机 8 卡 Smoke 测试（快速验证，4 步，跳过 inference）：

   ```shell
   cd $CODE_DIR
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   export DEVICE=npu
   export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

   # smoke 不保存 checkpoint，用 RUN_INFERENCE=0 跳过推理
   RUN_INFERENCE=0 MAX_STEPS=4 \
     bash scripts/scripts_train/train_base_ar_withou_moe.sh
   ```

2. 单机 8 卡正式训练：

   ```shell
   LR=8e-5 BATCH_SIZE=6 GC_SKIP_LAST_LAYERS=4 MAX_STEPS=4000 \
     bash scripts/scripts_train/train_base_ar_withou_moe.sh
   ```

3. 双机 16 卡训练（每机 8 卡）：

   ```shell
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

4. 切换 DeepSpeed 配置：

   ```shell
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

5. 显存适配：若 NPU out of memory，可降低 `BATCH_SIZE`（如 4）或增大 `GC_SKIP_LAST_LAYERS`（如 8）：

   ```shell
   BATCH_SIZE=4 GC_SKIP_LAST_LAYERS=8 MAX_STEPS=4 RUN_INFERENCE=0 \
     bash scripts/scripts_train/train_base_ar_withou_moe.sh
   ```

   > ⚠️ 增大 `BATCH_SIZE` 后需同步降 LR（经验：batch 翻倍，LR 折半）。如 batch=6→LR 8e-5，batch=16→LR 2e-5。

##### Qwen3-VL 路径

先设置路径变量：

```shell
export CODE_DIR=<DriveVLA-W0 代码目录>
export WEIGHTS_DIR=<权重根目录>
export DATA_DIR=<NAVSIM 数据根目录>
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export DEVICE=npu
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
```

权重准备见「[准备预训练权重](#准备预训练权重)」。

1. 单机 8 卡正式 SFT：

   ```shell
   cd $CODE_DIR

   bash scripts/scripts_train/train_qwen_vla_navsim.sh \
     --model_name_or_path $WEIGHTS_DIR/Qwen3-VL-8B-Instruct \
     --sd_model_path $WEIGHTS_DIR/stable-diffusion-v1-5 \
     --data_path $DATA_DIR/navsim_trainval.pkl \
     --data_root $DATA_DIR/openscene-v1.1/sensor_blobs/trainval \
     --device npu --ngpus 8 \
     --batch_size 24 --max_pixels 903168 \
     --max_steps 4000 --learning_rate 5e-5 --warmup_steps 50 \
     --logging_steps 10 \
     --save_model true --save_steps 2000 --save_total_limit 2 \
     --output_dir $CODE_DIR/logs/qwen3vl8b_navsim_sft --exp_name run1
   ```

关键参数：

| 参数 | 说明 |
| :---: | :--- |
| `--batch_size` | 单卡 batch。950DT 上 `24` 峰值约 75 GB，`27` 约 79 GB，`28` OOM；HBM 较小时降到 `16` 或 `20` |
| `--max_pixels` | 最佳点 `903168`（L≈1774）；默认 `150528` 仅用于省显存 |
| `--max_steps` / `--learning_rate` / `--warmup_steps` | 默认 `4000` / `5e-5` / `50` |
| `--zero_stage` | 默认 `2`（`scripts/sft/zero2.json`，无 CPU offload）；可选 `3` |
| `--attn_type` | 默认 `fa2`（NPU 使用 transformers FA2 路径）；`sdpa` 可选 |
| `--fp` | 默认 `bf16` |
| `--cur_frame_idx` / `--future_nums` | 默认 `3` / `8`，对应 NAVSIM pickle 的 `-3..+8` 窗口 |
| `--use_previous_actions` | 保持 `false`（ROSS 头断言恰好 2 个动作段） |
| `--save_model` | 默认 `false`；正式训练必须显式设 `true` 才会保存最终模型和 checkpoint |
| `--action_tokenizer_path` | 默认仓库内 `configs/fast` |

启动脚本自动设置以下 NPU 运行环境：

```shell
export CPU_AFFINITY_CONF=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
ulimit -l unlimited
export INF_NAN_MODE_ENABLE=1
export HCCL_DETERMINISTIC=TRUE
export ASCEND_LAUNCH_BLOCKING=0
export ROSS_VALID_CE=1
export ROSS_STEP_TIMING=1
```

`QWen3VLNPU` 会在 NPU 上为 Qwen3-VL 应用 RMSNorm / vision RoPE / 占位掩码 / 性能补丁；`ROSS_VALID_CE` 由本仓 `drivevla_ross` 实现 valid-token CE。

输出目录为 `--output_dir/--exp_name`，启动命令记录在 `startup_command.txt`；使用相同 `--output_dir` 和 `--exp_name` 重跑时自动从 `checkpoint-*` 恢复。当前启动脚本仅支持单机（`torchrun --nnodes=1`）。

#### 训练结果

##### Emu3 路径

> 以下为特定调参后的参考结果，非脚本默认配置（默认 zero3_offload / batch=6 / GC_SKIP_LAST_LAYERS=4）。

**表 3** A3 训练结果（zero2_noffload, MBS=16, GC_SKIP_LAST_LAYERS=2, LR=2e-5, max_steps=50）

| 服务器数 | NPU数 | Iteration time(s) | TPS(tokens/s) |
| :---: | :---: | :---: | :---: |
| 1 | 8 | 6.65 | 26,947 |
| 2 | 16 | 6.78 | 52,861 |

> TPS = tokens_per_step / iteration_time, tokens_per_step = batch_size × seq_len × world_size

**表 4** A5 参考数据（8p, zero2_noffload, MBS=32, GC_SKIP_LAST_LAYERS=4）

| 服务器数 | NPU数 | Iteration time(s) | TPS(tokens/s) |
| :---: | :---: | :---: | :---: |
| 1 | 8 | 6.82 | 48,094 |
| 2 | 16 | 6.81 | 96,496 |
| 4 | 32 | 6.80 | 193,395 |

##### Qwen3-VL 路径

**FP32 确定性训练对比（V100 vs Ascend A5）**

配置：Qwen3-VL-2B，FP32（`--fp16 False --bf16 False --tf32 False`），`--deterministic True`，`seed=42`/`data_seed=42`，8 卡，MBS 1 / GA 1（global batch 8），`max_steps=1000`，warmup 10，lr `8e-5`。两个平台使用同一份 NAVSIM trainval pickle（103,288 条样本），均使用更新后的代码（`ec1f0ae`：`transformers==4.57.6` + `drivevla_ross`）。

按 `trainer_state.json` 中的 1000 步训练轨迹对比（A5 `fp32_det_2b_a53_1000_ec1f0ae` vs V100 `navsim_1000step_fp32_det_transformers_ec1f0ae`），相对误差定义为 `(L_a5 - L_v100) / L_v100`：

| metric | mean signed | mean abs | median abs | p95 abs | p99 abs | max abs (step) | final A5 / V100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `action_loss` | +0.121% | 2.627% | 2.002% | 7.027% | 11.585% | 20.492% (351) | 2.051105 / 2.015950 (+1.744%) |
| `ross_loss` | +0.036% | 0.279% | 0.160% | 0.972% | 1.646% | 4.391% (653) | 0.052830 / 0.052558 (+0.516%) |
| logged `loss` | +0.146% | 1.032% | 0.773% | 2.892% | 4.225% | 8.046% (95) | 2.5014 / 2.4639 (+1.522%) |
| `grad_norm` | -0.711% | 4.678% | 2.830% | 14.950% | 32.962% | 83.879% (345) | 8.3289 / 8.3463 (-0.209%) |

- 最终 `train_loss`：A5 `3.146580` vs V100 `3.142462`（+0.131%）；学习率调度完全一致。
- 第 1 步几乎一致：`action_loss` 21.705433 / 21.705442，`ross_loss` 0.6699261 / 0.6699244。
- 分段 `action_loss` 平均绝对相对差：1–100 步 1.50%，101–500 步 3.11%，501–1000 步 2.47%；logged `loss`：0.64% / 1.23% / 0.95%；`ross_loss`：0.006% / 0.291% / 0.325%。差异来自硬件/算子 FP32 累加舍入，整体无系统偏差，训练轨迹一致。
- 运行时间：A5 `2176.6s` vs V100 `3267.8s`（A5 约快 1.50×）。

# 变更说明

- 2026.11.26：在 A3、A5 完成 NPU 适配验证和多机训练。

# FAQ

1. **`Error building extension 'cpu_adam'`**（Emu3 路径）：DeepSpeed（zero3_offload）的 cpu_adam JIT 编译失败（`-std=c++17` 覆盖 `-std=c++20`，导致 torch 头文件编译报错）。打补丁或改用 zero2/zero2_noffload 配置：

   ```shell
   F=/usr/local/python3.12.15/lib/python3.12/site-packages/deepspeed/ops/op_builder/npu/builder.py
   cp -n "$F" "$F.bak"
   sed -i "s/'-O3', '-std=c++17', '-g'/'-O3', '-g'/" "$F"
   ```

2. **路径预检报错 `路径不存在`**（Emu3 路径）：脚本启动时会校验 `MODEL_NAME_OR_PATH`/`MODEL_CONFIG_PATH`/`ACTION_TOKENIZER_PATH`/`DEEPSPEED_CONFIG`/`DATA_PATH` 5 个路径，不存在即退出。请通过环境变量覆盖为实际路径。
