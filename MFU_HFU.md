# DriveVLA-W0 MFU / HFU 计算口径文档

> 基于 `utils/monitor.py`（ZeRO-2 路径，hook 统计 + 解析补偿）
> 模型：Emu3（L=32 层，hidden_size=4096，intermediate_size=14336，vocab_size=184622）

---

## 0. 核心口径原则：分母分子都针对 Cube（矩阵乘）单元

本监控统计的 **每一项 FLOPs 都是矩阵乘（matmul）**，matmul 在 NPU 上由 **Cube 单元** 执行。
为口径自洽，分母单卡峰值必须用 **Cube 单元峰值 = 432 TFLOPS（BF16）**，
而不是 Cube+Vector 混合峰值 486.354 TFLOPS。

| 项 | 单元 | 是否计入 |
|---|---|---|
| 投影 matmul（Q/K/V/O/gate/up/down/lm_head） | Cube | ✅ 计入 |
| attention score matmul（Q·Kᵀ、Attn·V） | Cube | ❌ 按业界 MFU 口径不计 |
| 逐元素操作（RMSNorm、SwiGLU、softmax、RoPE、residual、CE） | Vector | ❌ 不计 |

**约定**：分子只统计"带权重的投影 matmul"（Cube），分母用 Cube 峰值 432 TFLOPS。
score matmul 与逐元素操作按业界 MFU/HFU 口径一致地不计入。

---

## 1. 分子：前向 FLOPs 统计（全部是 matmul / Cube）

### 1.1 hook 统计的 nn.Linear（Cube）

`_linear_hook` 对每个 `nn.Linear` 的 forward 计数：

```
flops = 2 × rows × in_features × out_features
```

- 一个 matmul 的 MAC 数 × 2 = FLOPs。
- 梯度检查点去重：同一 `nn.Linear` 在同一 step 内只计一次 forward（`_seen_modules` 按 `id(module)` 去重）。

覆盖的层内投影：
- `q_proj / k_proj / v_proj`（未融合时）→ Q/K/V 投影 matmul
- `o_proj` → O 投影 matmul
- `gate_proj / up_proj / down_proj`（未融合时）→ MLP 投影 matmul

> 注：O 投影、down 投影未融合，仍走 nn.Linear → 被 hook 抓到。

### 1.2 extra 解析补偿（Cube，补偿"融合绕过 hook"的 matmul）

`add_extra_flops` 补的是 **本该被 hook 抓到、但因算子融合绕过 nn.Linear 的投影 matmul**，
与 hook 抓的是同一类东西（带权重的投影 matmul）。拆分如下：

| extra 项 | 计算式 | 补偿对象 | 是否层内（参与 GC 重算） |
|---|---|---|---|
| `layer_extra`（fused gateup） | `2 × rows × H × (2I) × L` | gate+up 融合成单 matmul | ✅ 层内 |
| `layer_extra`（fused qkv） | `2 × rows × H × (q+2kv) × L` | Q/K/V 融合成单 matmul | ✅ 层内 |
| `lmhead_extra`（lm_head） | `2 × rows_ce × H × V` | lm_head 投影（走 fused CE，不被 hook） | ❌ 层外，不重算 |

> **为何拆层内/层外**：梯度检查点只重算层内前向；lm_head 在最后一层之后单算，不在任何 checkpoint 层内，不参与重算。HFU 的重算只施加在层内前向上（见 §3）。

### 1.3 hook + extra 合起来 = 全部投影 matmul

| 投影 matmul | 来源 |
|---|---|
| Q / K / V | fused → `layer_extra`；未融合 → hook |
| O | hook |
| gate / up | fused → `layer_extra`；未融合 → hook |
| down | hook |
| lm_head | `lmhead_extra` |

→ 覆盖**全部带权重的投影 matmul**，与业界按参数量 `2 × P × tokens` 算 flops 的口径一致。

---

## 2. MFU（Model FLOPs Utilization）

### 2.1 model_training_flops

```
model_flops = 3 × (hook_flops + extra_flops) + 1 × frozen_flops
```

- `hook_flops + extra_flops` = 一次前向所有投影 matmul（trainable）。
- `× 3` = 前向 1 + 反向 2（反向对权重的梯度是两个 matmul）。
- `frozen_flops × 1` = 冻结参数只算前向。

### 2.2 MFU 公式

```
peak = 432 × 1e12   # 单卡 Cube BF16 峰值（FLOPS/s）
achieved_tflops = model_flops / (step_time_sec × 1e12)
MFU = model_flops / (step_time_sec × peak) × 100%
```

- 分子：投影 matmul 的 model FLOPs（Cube）。
- 分母：Cube 单元峰值 × 单步耗时。

---

## 3. HFU（Hardware FLOPs Utilization，含 GC 重算）

### 3.1 重算原理

开启梯度检查点后，被 checkpoint 的层在反向阶段**重算一次前向**，多出：
```
recompute_flops = rec_frac × (层内一次前向)
rec_frac = (L - gc_skip) / L       # GC 关闭时 rec_frac = 0
```

- **层内一次前向** = `hook_flops + layer_extra`（层内投影 matmul，Cube）。
- lm_head 不在 checkpoint 层内，**不参与重算**。

### 3.2 HFU 公式

```
layer_fwd_once = hook_flops + layer_extra          # 层内一次前向（Cube）
hfu_flops = model_flops + rec_frac × layer_fwd_once
HFU = hfu_flops / (step_time_sec × peak) × 100%
```

- 分子：model FLOPs + 梯度检查点重算的层内 matmul（全是 Cube）。
- 分母：Cube 单元峰值 × 单步耗时。
- GC 关闭（`rec_frac=0`）→ HFU = MFU。

### 3.3 关键：重算只施加在层内前向

旧版错误：`HFU = MFU × recompute_ratio`，ratio 无差别施加在整份 MFU 上，
把不参与重算的 lm_head 也多算了一次重算 → HFU 高估约 1.6 个百分点。

修正版：重算仅施加在 `hook_flops + layer_extra`（层内），lm_head 排除在外 → 精确。

---

## 4. 实测数值（432 TFLOPS Cube 口径）

> 数据来自 `train.log`，配置：L=32, gc_skip=4, GC=ON, 8 卡
> `hook=2.639e14, layer_extra=3.079e14, lmhead_extra=6.190e+13`

### 4.1 计算

```
extra = layer_extra + lmhead_extra = 3.079e14 + 6.190e13 = 3.698e14
rec_frac = (32 - 4) / 32 = 0.875
layer_fwd_once = hook + layer_extra = 2.639e14 + 3.079e14 = 5.718e14
model_flops = 3 × (2.639e14 + 3.698e14) = 1.901e15
hfu_flops = 1.901e15 + 0.875 × 5.718e14 = 2.401e15
```

### 4.2 利用率（Cube 峰值 432 TFLOPS）

| 指标 | 486.354（旧混合口径） | **432（Cube 口径）** |
|---|---|---|
| MFU | 56.15% | **56.15% × 486.354/432 ≈ 63.2%** |
| HFU | 70.93% | **70.93% × 486.354/432 ≈ 79.8%** |

> 说明：分母从混合峰值 486.354 改为 Cube 峰值 432 后，分子（全是 Cube matmul）对应的利用率升高，
> 反映的是 **Cube 单元的真实占用率**，而非 Cube+Vector 混合占用率。这才是与"只统计 matmul"口径匹配的正确分母。

### 4.3 与旧版差异对照

| 版本 | 峰值 | MFU | HFU | 备注 |
|---|---|---|---|---|
| 初始版（HFU=MFU×ratio） | 486.354 | 56.16% | 72.54% | lm_head 被错误重算 |
| 修正版（层内重算） | 486.354 | 56.15% | 70.93% | 重算精确到层内 |
| **Cube 口径版（当前）** | **432** | **~63.2%** | **~79.8%** | 分子分母同口径（Cube） |

---

## 5. 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `DRIVEVLA_MONITOR_HBM` | 0 | 启用 HBM 显存采集 |
| `DRIVEVLA_MFU_FLAG` | 0 | 启用 MFU/HFU 计算 |
| `DRIVEVLA_PEAK_TFLOPS` | **432** | 单卡 Cube BF16 峰值（TFLOPS） |
| `DRIVEVLA_GC_ON` | 未设=开 | 手动覆盖 GC 开关（`1`=开, `0`=关） |
| `GC_SKIP_LAST_LAYERS` | 0 | 最后 N 层不重计算 |
| `EMU3_FUSED_GATEUP` | 0 | gate+up 融合（补偿 layer_extra） |
| `EMU3_FUSED_QKV` | 0 | Q/K/V 融合（补偿 layer_extra） |
| `EMU3_LMHEAD_HOOKED` | 0 | lm_head 是否被 hook（0=未 hook→补 lmhead_extra） |
| `DRIVEVLA_FLOP_DEBUG` | 0 | 打印 layer_extra/lmhead_extra 明细 |

---

## 6. 口径自洽性核对清单

- [x] 分子每一项都是 matmul（Cube 单元执行）
  - hook：nn.Linear matmul ✅
  - layer_extra：fused gateup/qkv matmul ✅
  - lmhead_extra：lm_head matmul ✅
- [x] 分子不含 Vector 单元操作（RMSNorm/SwiGLU/softmax/RoPE/residual/CE）
- [x] 分子不含 attention score matmul（按业界口径不计）
- [x] 分母 = Cube 单元峰值 432 TFLOPS（与分子同口径）
- [x] HFU 重算只施加在层内前向，lm_head 不重算
- [x] GC 关闭时 rec_frac=0 → HFU=MFU
