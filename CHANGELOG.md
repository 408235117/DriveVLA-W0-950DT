# Changelog

## Emu3 NPU 原生路由 + 算子内联 (2026-12-24)

在上一节融合优化的基础上, 把 Emu3 NPU 使能路径从「手写 NPU 算子 + 自定义 attention 类」改为
「transformers 原生路由 + 调用点内联 torch_npu」。改动隔离在 emu3 命名文件 +
`utils/train_moe.py` + 启动脚本, qwen 训练路径(`utils/train_qwen_vla.py`)零影响。

### 注意力迁移

- `attn_implementation` 改用原生 `flash_attention_2`; NPU 上由
  `transformers.integrations.npu_flash_attention` 路由到 `npu_fusion_attention`
  (BSND 布局 + 内置因果掩码缓存)。
- 删除自定义 `npu_fusion` key、`Emu3NpuFusionAttention` 类、手写
  `reference/Emu3/emu3/mllm/npu_flash_attention.py`, 以及 `train_moe.py` 里的
  BSH monkey-patch。原因: 4.57 起 `PreTrainedModel` 校验
  `_attn_implementation ∈ ["eager"] + ALL_ATTENTION_FUNCTIONS.valid_keys()`, 自定义 key 被拒。

### 算子精简

- RMSNorm / RoPE / SwiGLU 在 `modeling_emu3.py` 调用点直接调 `torch_npu`
  (`npu_rms_norm` / `npu_rotary_mul` / `npu_swiglu`), 删除三个「条件不满足返回 None」的薄 wrapper。
- `npu_fused_ops.py` 只保留需要自定义 autograd 的 `fused_add_rms_norm`。
- NPU 不可用或张量不在 NPU 上时自动回落纯 torch。

### 修复

1. **加权交叉熵分母**(`modeling_emu3.py` ×2 + `fused_chunked_ce.py` 前向/反向):
   分母由 token 数 `count(mask)` 改为 `sum(w[mask])`(加权)/ `count(mask)`(无权),
   与 `CrossEntropyLoss(weight=w, reduction='mean')` 的语义一致。修复前 loss 被低估约 2×
   (950DT 初始 loss 4.54 vs 竞品 9.05); 修复后两侧差 0.9%。
2. **4.57 Trainer 子类签名**(`train_moe.py`): `training_step` / `compute_loss` 接受并透传
   `num_items_in_batch`; `lr_scheduler_kwargs` 默认值由 `{}` 变 `None`, 赋值前初始化。
3. **`from_scratch` 路径 attention 实现**(`train_moe.py`): 4.57.6 下
   `config.attn_implementation` 只读, 改设 `_attn_implementation`, 否则静默退化为 sdpa。
4. **NPU attention_mask**(`modeling_emu3.py`): NPU 路径丢弃全 1 的 4D mask 走 causal。
   原生 `npu_fusion_attention` 不支持 varlen padding, 而原分支依赖 flash_attn 包的
   `index_first_axis`(NPU 无该包 → NameError)。CUDA 的 eager/sdpa padding 路径不变。
5. **cpu_adam 补丁内置**(`train_moe.py`): 启动时去掉 DeepSpeed `NPUOpBuilder.cxx_args`
   里的 `-std=c++17`(与 torch 2.14 的 c++20 头冲突), 无需再手改 site-packages。

### 训练脚本

- `train_base_ar_withou_moe.sh`(性能训练): 默认值改为 950DT 实测配置
  (zero2_noffload / bs32 / GC_SKIP_LAST_LAYERS=4 / max_position_embeddings=1280),
  显式导出融合算子与性能 env 开关, 新增 `BF16`/`FP16`/`DETERMINISTIC`/`LOG_DATA_HASH`/
  `LOGGING_STEPS`/`SAVE_STRATEGY`/`REPORT_TO`/`EMPTY_CACHE_STEPS` 等可覆盖项;
  `PYTORCH_NPU_ALLOC_CONF` 改用 `${VAR-默认}`, 使「空值=关闭 expandable_segments」生效。
- `train_base_ar_withou_moe.sh` 新增 `LOSS_EVAL` 开关: 0=融合算子路径(bf16/fa2/融合全开, 默认),
  1=纯 PyTorch 路径(fp32/sdpa/zero3_offload/bs1/融合全关/确定性 env)。两者均可做精度对齐,
  仅前向/反向实现方式不同。原 `train_emu3_align_fp32.sh` 已合并删除。

### 验证 (8×Ascend 950DT, 96GB/卡, CANN 9.2.0, torch_npu 2.14.0)

- **性能**(默认配置, 20 步): 稳态 **≈6.9 s/step**(扣除首步编译后 19 步平均 6.90 s/step,
  进度条平滑值 6.86 s/it), 34.6 samples/s。与改用原生路由之前的 BSH 直调基线 6.82 s 基本持平(+1.2%)。
- **精度**(fp32 / sdpa / 融合全关, 50 步): 950DT init loss 8.9694 vs 竞品 9.0517(差 0.9%),
  final loss 7.4105 vs 8.0743; 单步 6.2s vs 16.0s(快 2.6×), TPS 1.297 vs 0.5 samples/s。
- **可复现**: `--deterministic` 下两次独立运行逐步 loss 与每 batch data_hash 逐位一致。
- **数值**: 融合算子 vs 原生算子 rel ≤ 2.3e-7; `npu_flash_attn` vs SDPA 参考 rel_err = 0。
- **路径隔离**: qwen 训练路径对 Emu3 已删符号引用数为 0。

---

## Emu3 Ascend NPU 融合优化合入 (2026-12, 原生路由之前的基线)

将 emu3 训练路径(`utils/train_moe.py`)的 Ascend NPU 融合优化合入 drivingsdk-port 分支。
以下为改用原生路由之前的实现记录, 其中 `npu_flash_attention.py`、
`Emu3NpuFusionAttention` 与 BSH monkey-patch 已在上一节中被原生路由取代。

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
- `requirements.txt` — 应用 emu3 改动(flash-attn CUDA-only 注释)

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
