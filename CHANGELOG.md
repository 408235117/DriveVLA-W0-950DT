# Changelog

## Emu3 Ascend NPU 融合优化合入 (2026-12)

将 emu3 训练路径(`utils/train_moe.py`)的 Ascend NPU 融合优化合入 drivingsdk-port 分支。以 clean 实际启用的配置为准,已验证融合去开关默认开;未启用/未验证的不合入也不保留。

### 新增

**融合算子** (`reference/Emu3/emu3/mllm/`)
- `npu_fused_ops.py` — RMSNorm / SwiGLU / RoPE / Add+RMSNorm 融合;NPU 不可用或输入张量不在 NPU 上自动 fallback;去 env 开关默认开
- `npu_flash_attention.py` — NPU Flash Attention,BSH 布局
- `fused_chunked_ce.py` — 分块交叉熵:1-pass logsumexp + Liger backward,chunk_size=8192
- `modeling_emu3.py` — Fused GateUp MLP(单 MatMul + npu_swiglu);`_FUSED_CE`/`_FUSED_GATEUP` 默认开

**训练入口** (`utils/train_moe.py`)
- `create_optimizer` — NPU 上自动替换为 `NpuFusedAdamW`
- `load_model` — attention 走 sdpa 加载 + monkey-patch 接管为 NPU Flash Attention BSH 路径
- `_strip_non_model_keys` / `compute_loss` — 剥离 VAVA 非模型 key
- 精度对齐:`msprobe.pytorch.seed_all`(guarded)+ `--deterministic` / `--log_data_hash` 可复现性选项
- `device_synchronize` / `device_empty_cache` — device-agnostic 工具(NPU/CPU 兼容),替换 `torch.cuda.*`
- 训练前显存碎片整理(empty_cache+gc,防首步 OOM)+ HCCL communicator 预热(dummy all_gather,防 step1 OOM)
- `WeightedSamplerTrainer` sample_weights `torch.double`→`torch.float32`(NPU 不支持 float64)

**配置与依赖**
- `scripts/sft/zero2_noffload.json` — ZeRO-2 不 offload 优化器状态
- `requirements_ascend.txt` — NPU 环境依赖
- `requirements.txt` — 应用 emu3 改动(transformers 4.44.0、flash-attn CUDA-only 注释)

**测试** (`reference/Emu3/tests/`)
- `test_npu_fused_ops.py` — 融合算子数值正确性 + fallback 验证(9 项测试)

### 验证 (8×Ascend950DT NPU)

- **训练冒烟**:2 step 正常完成,loss 4.57→4.36,融合算子全部生效
  (`NpuFusedAdamW` / BSH flash-attn / fused CE / fused RMSNorm·SwiGLU·RoPE)
- **数值对齐**:融合算子 vs 原生算子相对误差 ≤2e-7;分块交叉熵 vs `F.cross_entropy` bit-faithful,backward 梯度 rel 0
- **路径隔离**:emu3 融合仅落在 emu3 命名文件 + `train_moe.py`,qwen 训练路径(`train_qwen_vla.py`)零影响
- **单元测试**:`test_npu_fused_ops.py` 9 项全部通过(CPU fallback + NPU 数值正确性 + backward)

### 变更统计
`11 files changed, +1995 / -133`
