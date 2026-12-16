# Changelog

## Emu3 Ascend NPU 融合优化合入 (2026-12)

将 emu3 训练路径(`utils/train_moe.py`)的 Ascend NPU 融合优化合入 drivingsdk-port 分支。以 clean 实际启用的配置为准,已验证融合去开关默认开;未启用/未验证的不合入也不保留。

### 新增

**融合算子** (`reference/Emu3/emu3/mllm/`)
- `npu_fused_ops.py` — RMSNorm / SwiGLU / RoPE / Add+RMSNorm 融合(NPU 不可用自动 fallback)
- `npu_flash_attention.py` — NPU Flash Attention,BSH 布局
- `fused_chunked_ce.py` — 分块交叉熵:1-pass logsumexp + Liger backward,chunk_size=8192
- `modeling_emu3.py` — Fused GateUp MLP(单 MatMul + npu_swiglu)

**训练入口** (`utils/train_moe.py`)
- `create_optimizer` — NPU 上自动替换为 `NpuFusedAdamW`
- `load_model` — attention monkey-patch 为 BSH 路径
- `_strip_non_model_keys` / `compute_loss` — 剥离 VAVA 非模型 key
- 精度对齐:`msprobe.pytorch.seed_all`(guarded)+ `--deterministic` / `--log_data_hash` 可复现性选项
- `device_synchronize` / `device_empty_cache` — device-agnostic 工具(NPU/CPU 兼容)

**配置与依赖**
- `scripts/sft/zero2_noffload.json` — ZeRO-2 不 offload 优化器状态
- `requirements_ascend.txt` — NPU 环境依赖
- `requirements.txt` — 应用 emu3 改动(transformers 4.44.0、flash-attn CUDA-only 注释)

**文档**
- `README.md` — Emu3 NPU 部署指导(融合算子、DeepSpeed 配置、精度对齐、依赖安装)

### 验证 (8×Ascend950DT NPU)

- **训练冒烟**:2 step 正常完成,loss 4.57→4.36,融合算子全部生效
  (`NpuFusedAdamW` / BSH flash-attn / fused CE / fused RMSNorm·SwiGLU·RoPE)
- **数值对齐**:融合算子 vs 原生算子相对误差 1e-8;分块交叉熵 vs `F.cross_entropy` bit-faithful,backward 梯度 rel 1e-6
- **路径隔离**:emu3 融合仅落在 emu3 命名文件 + `train_moe.py`,qwen 训练路径(`train_qwen_vla.py`)零影响

### 变更统计
`11 files changed, +1939 / -133`
