# Emu3 NPU 融合算子合入 drivingsdk-port 合并方案

> 分支: `drivingsdk-emu3-fusion`(基于 `origin/drivingsdk-port` @ `1e7200e`)
> 源分支: `origin/emu3-npu-port`(emu3 clean, @ `cc8e95e`)
> 合并基座: `origin/drivingsdk-port`
> 原则: 以 clean(emu3-npu-port)**实际启用的配置**为准;未启用/未验证的不合入也不保留;已验证融合去开关默认开;隔离岛文件直接取,共享文件以 drivingsdk 为准。

## 1. 谱系与隔离前提

```
main (a55766c "Update README") —— 共同祖先
  ├── drivingsdk-port (+21)  ← 合并目标(自带 qwen3-vl 栈)
  └── emu3-npu-port  (+21)  ← emu3 clean 源(emu3 融合 + 监控/多机/profiling)
```

两分支从同一 main 各自独立演进 21 提交,互非祖先(兄弟分支)。

**文件级隔离已验证**:
- emu3 的 A 类融合工作 100% 落在 emu3 命名/路径文件 + `utils/train_moe.py`(emu3 入口)
- drivingsdk 从未动过 emu3 栈(`reference/Emu3/*` + `utils/train_moe.py` 相对 merge-base 零改动)
- emu3 从未动过 qwen 栈(9 个共享 qwen 文件相对 merge-base 零改动)
- 两侧唯一真正重叠改动的共享文件: `utils/train_qwen_vla.py`(处置: 完全以 drivingsdk 为准,不取 emu3 改动)

## 2. clean 实际启用的配置(去开关依据)

来源: `emu3-npu-port` 启动脚本 `scripts/scripts_train/train_base_ar_withou_moe.sh` 与 `multi-node/start_multi_node.sh` 的 export 默认值。

### 实际启用(=1,已验证)→ 去开关默认开
| 开关 | 作用点 | 处置 |
|---|---|---|
| `EMU3_NPU_RMSNORM=1` | `npu_fused_ops.py` | 去开关默认开 |
| `EMU3_NPU_SWIGLU=1` | `npu_fused_ops.py` | 去开关默认开 |
| `EMU3_NPU_ROPE=1` | `npu_fused_ops.py` | 去开关默认开 |
| `EMU3_NPU_ADD_RMSNORM=1` | `npu_fused_ops.py` | 去开关默认开 |
| `EMU3_NPU_FUSED_ADAMW=1` | `train_moe.py:create_optimizer` | 去开关默认开 |
| `EMU3_FUSED_CE=1` | `fused_chunked_ce.py`(baseline 路径) | 去开关默认开 |
| `EMU3_FUSED_GATEUP=1` | `modeling_emu3.py` | 去开关默认开 |
| `EMU3_ATTN_BSH=1` | `train_moe.py:load_model`(BSH 路径) | 去 `EMU3_ATTN_BSH`,固定 BSH |
| `GC_SKIP_LAST_LAYERS=4` | selective checkpoint | 保留(默认 4) |
| `CPU_AFFINITY_CONF=1` | 启动脚本层 | 批5 README 说明 |
| `DRIVEVLA_SKIP_INDICES_GATHER=1` | `train_moe.py:training_step` | B 类诊断,不挑 |

### 未启用(默认 0,未验证)→ 不合入也不保留
| 开关 | 默认 | 处置 |
|---|---|---|
| `EMU3_CE_ONLINE=0` | 关 | online 融合CE 路径**删掉**,baseline 在用 |
| `EMU3_NPU_TENSOR_INDEX` | 默认 0 | 不挑(含 `allow_internal_format`) |
| `EMU3_TORCH_COMPILE` | 默认 0 | 不挑(从未真正使能,计算占比高) |
| `EMU3_FUSED_QKV=0` | 关 | 不挑 |
| `EMU3_FUSED_RESIDUAL_CHAIN` | 默认 OFF | 不挑 |

## 3. 合入内容分批

### 批1: emu3 栈融合算子文件(隔离岛,直接取)
| 文件 | 来源 | 处置 |
|---|---|---|
| `reference/Emu3/emu3/mllm/npu_fused_ops.py` | emu3 新增 | 取 + 去开关(`EMU3_NPU_RMSNORM/SWIGLU/ROPE/ADD_RMSNORM` 默认开) |
| `reference/Emu3/emu3/mllm/npu_flash_attention.py` | emu3 新增 | 取(无开关) |
| `reference/Emu3/emu3/mllm/modeling_emu3.py` | emu3 改(+837/-111) | 直接覆盖(drivingsdk 未动过) + 去 `EMU3_FUSED_GATEUP` 开关默认开 |
| `reference/Emu3/emu3/mllm/fused_chunked_ce.py` | emu3 新增 | 见批2 |

依赖: `modeling_emu3.py` 用相对 import(`from .npu_fused_ops import ...`)依赖同目录文件,自洽;`__init__.py` 不需改。

### 批2: 分块交叉熵(fused_chunked_ce.py)
- 取入 `fused_chunked_ce.py`
- **保留 baseline 路径**(`EMU3_FUSED_CE=1`,clean 实际在用),去 `EMU3_FUSED_CE` 开关默认开
- **删 online 路径**(`EMU3_CE_ONLINE`,未启用,删 `OnlineChunkedLinearCrossEntropy` + 相关 env 读取 `EMU3_CE_CHUNK_SIZE`/`EMU3_FUSED_CE_SAVELOGITS`)
- `EMU3_CE_CHUNK_SIZE` 固定默认 8192

### 批3: train_moe.py A 类融合(drivingsdk 312 行版 + 挑 A 类)
drivingsdk `train_moe.py`(312 行)保留 emu3 训练路径(`from datasets import Emu3*`、`LoggingTrainer`、`load_model` 用 `Emu3MoE`、`get_dataset_split` 用 VAVA/Nuplan6VA),挑入:

| 问题 | 挑的段 | 去开关 | 落地 |
|---|---|---|---|
| ①NpuFusedAdamW | `create_optimizer` | `EMU3_NPU_FUSED_ADAMW`→默认开 | LoggingTrainer 新增方法 |
| ②attn monkey-patch | `load_model` attn 段(BSH) | `EMU3_ATTN_BSH`→固定 BSH | 替换 drivingsdk `load_model` |
| ③VAVA key 剥离 | `_VAVA_EXTRA_KEYS`+`_strip_non_model_keys`+`compute_loss`(精简)+`training_step` 一行 | 无开关 | LoggingTrainer 新增 |

**不挑(B 类性能/监控,剔除)**: `monitor`/`build_monitor`、`_DT`/`_DP`/`_DQ`/GC_DIAG、`NpuProfilerCallback`、`__init__` 的 `_flops`/`_submodule_logfile`/`log_submodule_time`、`log()` 的 MFU/HFU/HBM、`_get_train_sampler`、`get_train_dataloader` 的 `DRIVEVLA_DET_FIXED_RANGE`、`training_step` 的 `_DP()`/`_hbm`/`DRIVEVLA_SKIP_INDICES_GATHER`、`compute_loss` 的 `_DP()`/`_flops`/`DRIVEVLA_FLOP_CALIBRATE`、grad_clip hook、torch.compile、TensorIndex。

**保留(精度对齐/确定性,非性能采集)**: `msprobe.pytorch.seed_all`(顶层 guarded)、`device_manual_seed_all`、`set_reproducibility`、`disable_model_dropout`、`compute_batch_hash`、`--deterministic`/`--log_data_hash` 字段及调用、`_hash_logfile` setup。这些用于 NPU vs GPU 跨平台精度对比,与性能采集无关;clean 里 `seed_all` 无条件执行(set_reproducibility/disable_model_dropout/compute_batch_hash 由 `--deterministic`/`--log_data_hash` opt-in)。

**保持**: `from datasets import`(不改名,`datasets.py` 不改名);import 保持 drivingsdk 现状。

### 批4: 配置文件
| 文件 | 处置 |
|---|---|
| `scripts/sft/zero2_noffload.json` | 取(drivingsdk 无,无冲突) |
| `requirements.txt` | 应用 emu3 改动(`transformers[torch]`、flash-attn NPU 注释、`--no-build-isolation`) |
| `requirements_ascend.txt` | 取(drivingsdk 无) |
| `requirements_qwen.txt` | 不动(drivingsdk 独有) |

### 批5: README 部署指导
新增 emu3 部署指导:
- emu3 训练入口与融合算子(已去开关默认开)说明
- `zero2_noffload.json` 配置说明
- `CPU_AFFINITY_CONF` CPU 亲和性说明
- 未启用开关(`EMU3_CE_ONLINE`/`torch.compile` 等)已不保留

## 4. 测试用例设计

### 4.1 单元测试(每批挑入后)

#### UT-1: npu_fused_ops 数值正确性(批1)
- `fused_rms_norm`: 与 `torch.rsqrt` 手写 RMSNorm 数值对比(相对误差 < 1e-4)
- `fused_swiglu`: 与 `silu(gate)*up` 对比
- `fused_rotary_mul`: 与 `x*cos + rotate_half(x)*sin` 对比
- `fused_add_rms_norm`: forward `(out, x_back)` 与 `RMSNorm(residual+x)` 对比;backward `dw`/`dx` 与标准 RMSNorm backward 对比(注释声明 dw rel 0.0%, dx_back rel 0.2%)
- 前置: `torch_npu` 可用且 op ready;否则 skip(CI 无 NPU 时 skip)

#### UT-2: npu_flash_attn 正确性(批1)
- `npu_flash_attn_func`: 与 SDPA `causal=True` 输出对比(相对误差 < 1e-3)
- `get_attn_mask_npu`: mask 形状/数值正确

#### UT-3: fused_chunked_ce 数值正确性(批2)
- baseline `FusedChunkedLinearCrossEntropy` 与 `F.cross_entropy` bit-faithful(loss 完全一致)
- `chunk_size=8192` 与 `chunk_size=4096` 数值一致(纯分块,数值不变)
- 删除 online 路径后,`EMU3_CE_ONLINE` 不再生效(默认走 baseline)

#### UT-4: train_moe A 类段(批3)
- `create_optimizer`: NPU 环境返回 `NpuFusedAdamW`,非 NPU 返回 super()(去开关后默认开)
- `_strip_non_model_keys`: 构造含 `pre_action`/`vlm_input_ids`/`cmd`/`index` 的 inputs,调用后这些 key 被剥离,标准 key 保留
- `compute_loss`: 精简版只含 `_strip_non_model_keys` + `super().compute_loss`,不含 `_flops`/`_DP`
- attn monkey-patch: `load_model` 后 `model.model.layers[i].self_attn.forward` 是 BSH 版(类型检查/属性检查)

### 4.2 集成测试

#### IT-1: emu3 训练路径冒烟(批1+批3 完成后)
- 单机 NPU,`train_moe.py` + 小数据集,1-2 step 训练
- 验证: 不 crash;融合算子生效(日志 `[NPU] Fused ops enabled`);VAVA 数据集 forward 不报 `unexpected keyword argument`
- 命令: `python utils/train_moe.py ... --max_steps 2`(具体参数见启动脚本)

#### IT-2: NPU FA2 路径不受影响(批3 完成后)
- `train_qwen_vla.py` qwen 路径仍正常(因 drivingsdk 侧 `train_qwen_vla.py` 不动,emu3 挑入不影响)
- 验证: qwen 训练 1-2 step,NPU FA2 仍生效(`[device] Qwen3-VL NPU FA2: enabled`)

#### IT-3: 两路径共存(批1-3 完成后)
- 同一 worktree,emu3 入口(`train_moe.py`)与 qwen 入口(`train_qwen_vla.py`)均能 import、均能起 1 step
- 验证: 无 import 冲突(emu3 栈与 qwen 栈命名/路径分离)

#### IT-4: 配置文件(批4)
- `zero2_noffload.json` 能被 DeepSpeed 加载(无 JSON 语法错误,字段合法)
- `requirements_ascend.txt` 能 `pip install` 解析(无版本冲突)

#### IT-5: 数值对齐(批2,关键)
- 融合 CE loss vs 原始 `F.cross_entropy` 在相同输入下 loss 一致(bit-faithful)
- 融合 RMSNorm/SwiGLU/RoPE vs 原始算子,在训练前向 loss 一致(相对误差 < 1e-3)

### 4.3 回归测试
- drivingsdk 原有功能不退化: qwen3-vl 训练路径行为不变(`train_qwen_vla.py` 未动)
- emu3 训练路径在 drivingsdk 上从"旧版无融合"升级到"融合默认开"

## 5. 执行计划与验证节点

| 步骤 | 内容 | 验证 | 提交 |
|---|---|---|---|
| 1 | 批1 取 4 隔离岛文件 + npu_fused_ops 去开关 + modeling_emu3 去 GATEUP 开关 | UT-1,UT-2 | commit 1 |
| 2 | 批2 fused_chunked_ce 取入 + 删 online + 去 FUSED_CE 开关 + chunk_size 固定 | UT-3 | commit 2 |
| 3 | 批3 train_moe 挑 A 类(NpuFusedAdamW/BSH attn/VAVA key 剥离)+ 去开关 + 保持 datasets.py 不改名 | UT-4 | commit 3 |
| 4 | IT-1,IT-2,IT-3 集成冒烟 | 集成 | (修复合并到 commit 3) |
| 5 | 批4 配置文件 | IT-4 | commit 4 |
| 6 | 批5 README 部署指导 | 审阅 | commit 5 |
| 7 | IT-5 数值对齐(关键) | 集成 | (验证,不额外提交) |

每步独立提交,本地完成,不 push。

## 6. 不合入清单(明确剔除)

| 类 | 内容 |
|---|---|
| B 监控/profiling | `utils/monitor.py`、`utils/npu_metrics_callback.py`、`NpuProfilerCallback`、`build_monitor`/MFU/HFU/HBM、`NpuMetricsCallback` |
| B 诊断(性能/监控) | GC_DIAG(`_DT`/`_DP`/`_DQ`)、`DRIVEVLA_SKIP_INDICES_GATHER`、`DRIVEVLA_FLOP_CALIBRATE`、grad_clip hook、`log_submodule_time`/`_submodule_logfile`、`DRIVEVLA_DET_FIXED_RANGE` 确定性数据、torch.compile、TensorIndex |
| **保留(精度对齐/确定性)** | `msprobe seed_all`、`set_reproducibility`、`disable_model_dropout`、`compute_batch_hash`、`device_manual_seed_all`、`--deterministic`/`--log_data_hash` |
| C 多机/部署 | `multi-node/`、`scripts/scripts_train/start_multi_node.sh`、`train_base_ar_nogc.sh`、`MFU_HFU*.md` |
| 未启用 | `EMU3_CE_ONLINE`(online CE)、`EMU3_NPU_TENSOR_INDEX`、`EMU3_TORCH_COMPILE`、`EMU3_FUSED_QKV`、`EMU3_FUSED_RESIDUAL_CHAIN` |
| 共享 | `train_qwen_vla.py`(完全以 drivingsdk 为准,不取 emu3 改动) |
| 改名 | `datasets.py`→`drivevla_datasets.py` 不改名(保持 drivingsdk 现状) |

## 7. 复用与功能确认要点

- emu3 融合算子(`npu_fused_ops.py`)与 qwen 栈融合算子(`reference/transformers/.../qwen2_5_vl/npu_fused_ops.py`)命名/路径分离,各自服务其模型栈,**无函数级共享需求**,各保留一份(文件级隔离)。
- `modeling_emu3.py` 用相对 import 依赖同目录融合文件,自洽;drivingsdk 未动过 emu3 模型,直接覆盖无冲突。
- `train_moe.py` 挑入段保持 `from datasets import`(drivingsdk 现状),不改名,避免牵连 `train_qwen_vla.py` 等多处 import。
- attn monkey-patch 依赖批1 的 `npu_flash_attention.py` + `modeling_emu3.py`(`apply_rotary_pos_emb`),批1 须先于批3。
- `_VAVA_EXTRA_KEYS` 仅在 emu3 训练路径(`LoggingTrainer`)生效,qwen 路径(`RossTrainer`)不实例化,零影响。
