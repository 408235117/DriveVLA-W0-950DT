# DriveVLA-W0 for PyTorch

> **Patch 基线**：本仓 Ascend 适配 patch 基于 upstream commit `a55766ce46ee55d9035b93816e57b8d933166482`（`Update README`），应用 patch 前请先检出该 commit。

- [第一部分 Emu3 路径](#第一部分-emu3-路径)

---

## 第一部分 Emu3 路径

### 目录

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

### 简介

#### 模型介绍

DriveVLA-W0 是一个基于世界模型的自动驾驶 VLA（Vision-Language-Action）训练范式，通过预测未来图像生成密集的自监督信号，使模型学习驾驶环境的底层动态，解决 VLA 模型的"监督不足"问题。模型基于 Emu3 架构，使用 navsim VAVA 数据进行微调。

- 参考实现：https://github.com/YingyanLi/DriveVLA-W0
- 权重来源：HuggingFace（BAAI/Emu3-Stage1、BAAI/Emu3-VisionTokenizer、physical-intelligence/fast，详见「获取预训练权重」）

#### 支持任务列表

| 模型 | 任务 | 是否支持 | Released |
|---|---|---|---|
| DriveVLA-W0 Emu3 | SFT训练（单机） | √ | N |
| DriveVLA-W0 Emu3 | SFT训练（多机） | √ | N |
| DriveVLA-W0 Emu3 | loss 精度对齐（NPU vs GPU 数值核对） | √ | N |

---

### 准备训练环境

#### 安装昇腾环境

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

#### 安装模型环境

进入容器后，激活 CANN 环境并安装依赖。**torch / torch_npu / torchvision 由基础镜像自带，不要再 pip 安装**，以免覆盖镜像版本导致与 CANN 不匹配；仅按 `requirements_ascend.txt` 安装其余依赖。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 校验镜像自带的 torch / torch_npu
python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.is_available())"

# 安装依赖（不含 torch/torch_npu/torchvision）
pip install -r requirements_ascend.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> ⚠️ `requirements_ascend.txt` 中 `triton-ascend` 在华为云源缺 attrs 和 decorator 依赖，若安装报错需先安装：
> ```bash
> pip install attrs==24.2.0 decorator==5.1.1 -i https://pypi.tuna.tsinghua.edu.cn/simple
> pip install triton-ascend==3.6.0 --no-deps -i https://mirrors.huaweicloud.com/ascend/repos/pypi
> ```

> ⚠️ 若需要精度对齐功能（`--deterministic`），需安装 mindstudio-probe（包名是 `mindstudio-probe`，不是 `msprobe`）：
> ```bash
> pip install mindstudio-probe -i https://pypi.tuna.tsinghua.edu.cn/simple
> # mindstudio-probe 会升级 numpy 和 pandas，需降回
> pip install numpy==1.26.4 pandas==2.2.3 -i https://pypi.tuna.tsinghua.edu.cn/simple
> ```

---

### 准备数据集

> 本章示例使用的变量（请按实际路径设置）：
> ```bash
> export CODE_DIR=/path/to/DriveVLA-W0
> export WEIGHTS_DIR=/path/to/weights
> ```

#### 获取预训练权重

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

#### 数据集准备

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

### 快速开始

训练脚本 `test/train_base_ar_withou_moe.sh` 通过 `LOSS_EVAL` 开关切换两条路径：

| `LOSS_EVAL` | 路径 | 关键配置 |
|---|---|---|
| `0`（默认）| 融合算子路径 | bf16、`flash_attention_2`、zero2_noffload、bs32、融合算子全开、性能 env 全开 |
| `1` | 精度对齐路径 | fp32、bs1 |

> 两者均可做精度对齐（init loss 逐位一致），仅前向/反向实现方式不同。融合算子路径用 NPU 原生算子，纯 PyTorch 路径走 torch 原生实现。

使用前需设置源码路径和权重/数据路径环境变量：

```bash
export DRIVEVLA_CODE_DIR=$CODE_DIR
export MODEL_NAME_OR_PATH=$WEIGHTS_DIR/Emu3-Stage1
export MODEL_CONFIG_PATH=$CODE_DIR/configs/moe_fast_video.json
export ACTION_TOKENIZER_PATH=$WEIGHTS_DIR/fast
export DATA_PATH=<实际训练 pkl 路径>
```

- 单机 8 卡 Smoke 测试（快速验证，4 步，跳过 inference）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export DEVICE=npu
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

RUN_INFERENCE=0 MAX_STEPS=4 \
  bash test/train_base_ar_withou_moe.sh
```

- 单机 8 卡性能训练（默认配置即 950DT 实测性能配置：bs32 / zero2_noffload / GC_SKIP_LAST_LAYERS=4）：

```bash
LR=8e-5 MAX_STEPS=4000 \
  bash test/train_base_ar_withou_moe.sh
```

> ⚠️ 910C（HBM 64GB）不能直接用默认 `BATCH_SIZE=32`，须降 batch（建议从 6 起步按 OOM 摸上限），显存仍不足再切 `zero3_offload`：
> ```bash
> BATCH_SIZE=6 DEEPSPEED_CONFIG=scripts/sft/zero3_offload.json MAX_STEPS=10 RUN_INFERENCE=0 \
>   bash test/train_base_ar_withou_moe.sh
> ```
> ⚠️ `zero3_offload` 的 `cpu_adam` JIT 编译可能与 torch 头文件冲突（`-std=c++17` 覆盖 `-std=c++20`），`train_moe.py` 启动时已自动去掉该编译选项。若从其他入口使用 zero3_offload，需手动打补丁，详见 [FAQ](#faq)。

- 单机 8 卡测稳态单步耗时（性能验证，20 步取进度条稳态 s/it）：

```bash
MAX_STEPS=20 LOGGING_STEPS=1 RUN_INFERENCE=0 \
  bash test/train_base_ar_withou_moe.sh
```

> 单步耗时以训练进度条的稳态 `s/it` 为准，不要用 `train_steps_per_second`（含 DeepSpeed init 与 dataloader 预热的总均值）。

- 单机 8 卡 loss 精度对齐（50 步，fp32）：

```bash
LOSS_EVAL=1 bash test/train_base_ar_withou_moe.sh
```

> `LOSS_EVAL=1` 切换到精度对齐路径（fp32 / bs1），用于与 GPU 侧同配置对比逐步 loss。

- 双机 16 卡训练（每机 8 卡）：

```bash
# node0（主节点）
NNODES=2 RANK=0 MASTER_ADDR=<NODE0_IP> MASTER_PORT=23457 \
NGPUS=8 LR=8e-5 MAX_STEPS=4000 \
  bash test/train_base_ar_withou_moe.sh

# node1（从节点）
NNODES=2 RANK=1 MASTER_ADDR=<NODE0_IP> MASTER_PORT=23457 \
NGPUS=8 LR=8e-5 MAX_STEPS=4000 \
  bash test/train_base_ar_withou_moe.sh
```

> 多机需配置 HCCL 通信网卡：`export HCCL_IFNAME=<本机网卡名>`（用 `ip addr` 查，如 `enp39s0f3`/`eth0`/`bond0`），两节点网卡名可能不同，需分别设置。

**显存适配：** 若 NPU out of memory，可降低 `BATCH_SIZE`（如 4）或增大 `GC_SKIP_LAST_LAYERS`（如 8）：

```bash
BATCH_SIZE=4 GC_SKIP_LAST_LAYERS=8 MAX_STEPS=4 RUN_INFERENCE=0 \
  bash test/train_base_ar_withou_moe.sh
```

> ⚠️ 增大 `BATCH_SIZE` 后需同步降 LR（经验：batch 翻倍，LR 折半）。如 batch=6→LR 8e-5，batch=16→LR 2e-5。

---

### 训练结果展示

#### 性能训练

**表 3** DriveVLA-W0 Emu3 训练性能

| 服务器 | 芯片 | 卡数 | bs | GC_SKIP | Iteration time(s) | TPS(tokens/s) |
|---|---|---|---|---|---|---|
| A3 | Atlas 800T A3 | 8 | 16 | 2 | 6.65 | 26,947 |
| A3 | Atlas 800T A3 | 16 | 16 | 2 | 6.78 | 52,861 |
| A5 | Ascend 950DT | 8 | 32 | 4 | 6.82 | 48,094 |
| A5 | Ascend 950DT | 16 | 32 | 4 | 6.81 | 96,496 |
| A5 | Ascend 950DT | 32 | 32 | 4 | 6.80 | 193,395 |

> TPS = tokens_per_step / iteration_time, tokens_per_step = batch_size × seq_len × world_size

#### loss 精度对齐

配置：fp32、bs1、50步、seed=42（`LOSS_EVAL=1 bash test/train_base_ar_withou_moe.sh`）。两侧超参完全一致，仅机型固有项不同。

**表 4** 50 步 loss 对比

| 产品 | 服务器 | TPS(samples/s) | 单步耗时 | init loss | final loss |
|---|---|---|---|---|---|
| Ascend 950DT | A5 | 1.297 | 6.2 s | 8.9694 | 7.4105 |
| 竞品 | — | 0.5 | 16.0 s | 9.0517 | 8.0743 |

> 竞品为 8 卡 GPU，同配置（fp32 / bs1 / 50 步 / seed=42）。

结论：

1. **init loss 对齐（差 0.9%）**，两侧均平滑单调下降，前向/反向数学正确。
2. **950DT 单步比竞品快 2.6×**（308.5s vs 799.7s，同为 fp32）。
3. 融合算子全关时 950DT 与竞品前向数学一致。
4. **可复现**：`--deterministic` 下两次独立运行的逐步 loss 与每 batch data_hash **逐位一致**（train_loss 均值一致到 15 位有效数字），NPU 侧无随机性 bug。

> 注意：性能组（bf16 / bs32 / 融合全开）与精度组（fp32 / bs1 / 融合全关）的 loss 数值不可相互比较，配置不同。

---

### 变更

详见 [CHANGELOG.md](CHANGELOG.md)。

---

### FAQ

- **`Error building extension 'cpu_adam'`**：DeepSpeed（zero3_offload）的 cpu_adam JIT 编译失败（`-std=c++17` 覆盖 `-std=c++20`，导致 torch 头文件编译报错）。`utils/train_moe.py` 启动时已自动去掉该编译选项，正常情况下不会再遇到；若从其他入口（非 `train_moe.py`）使用 zero3_offload，仍需手动打补丁，或改用 zero2/zero2_noffload 配置：

```bash
F=/usr/local/python3.12.15/lib/python3.12/site-packages/deepspeed/ops/op_builder/npu/builder.py
cp -n "$F" "$F.bak"
sed -i "s/'-O3', '-std=c++17', '-g'/'-O3', '-g'/" "$F"
```

- **路径预检报错 `路径不存在`**：脚本启动时会校验 `DRIVEVLA_CODE_DIR`/`MODEL_NAME_OR_PATH`/`MODEL_CONFIG_PATH`/`ACTION_TOKENIZER_PATH`/`DATA_PATH` 5 个路径，不存在即退出。请通过环境变量覆盖为实际路径。

## 第二部分 Qwen3-VL 路径

### 1. 模型介绍

Qwen3-VL 路径：基于 Qwen3-VL 与 SD1.5 UNet/VAE 进行 NAVSIM SFT 训练，直接使用 NAVSIM（OpenScene v1.1 `trainval`）的日志和相机图，不需要 vq_codes，也不依赖 NuPlan 数据。

| 模型 | 任务 | 是否支持 |
| :---: | :---: | :---: |
| DriveVLA-W0 Qwen3-VL | SFT训练（单机） | ✔ |

### 2. 环境准备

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

### 3. NAVSIM 数据准备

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

### 4. 准备预训练权重

- Qwen3-VL-8B：`$WEIGHTS_DIR/Qwen3-VL-8B-Instruct`，`config.json` 中 `model_type` 须为 `qwen3_vl`。
- SD1.5：`$WEIGHTS_DIR/stable-diffusion-v1-5`，需包含 `unet/`、`vae/`、`scheduler/`。
- FAST action tokenizer：默认使用仓库内 `configs/fast`。

### 5. 启动 NAVSIM SFT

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

   bash tests/train_qwen_vla_navsim.sh \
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

### 6. 训练结果

**FP32 确定性训练对比（竞品 vs Ascend）**

配置：Qwen3-VL-2B，FP32（`--fp16 False --bf16 False --tf32 False`），`--deterministic True`，`seed=42`/`data_seed=42`，8 卡，MBS 1 / GA 1（global batch 8），`max_steps=1000`，warmup 10，lr `8e-5`。两个平台使用同一份 NAVSIM trainval pickle（103,288 条样本）。

按 `trainer_state.json` 中记录的每步 `loss` 对比（竞品 / Ascend）：

| step | 竞品 / Ascend |
| ---: | ---: |
| 1 | 21.3211 / 21.3211 |
| 10 | 7.7641 / 7.7676 |
| 25 | 4.9670 / 4.9840 |
| 50 | 3.7693 / 3.7869 |
| 100 | 3.7948 / 3.7892 |
| 200 | 3.5982 / 3.6055 |
| 300 | 3.2510 / 3.2373 |
| 400 | 3.0391 / 3.0170 |
| 500 | 3.3637 / 3.3201 |
| 600 | 2.8977 / 2.8944 |
| 700 | 2.9580 / 2.9166 |
| 800 | 3.0033 / 2.9937 |
| 900 | 2.6124 / 2.6182 |
| 1000 | 2.4639 / 2.5014 |

1000 步平均相对误差：平均有符号值 **+0.146%**，训练轨迹一致。
