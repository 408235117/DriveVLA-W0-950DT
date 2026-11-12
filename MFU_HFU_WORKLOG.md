# DriveVLA-W0 MFU/HFU 监控改造工作记录

> 归档时间:2026-11-11
> 更新时间:2026-11-12（ZeRO-3 路径修复 + 多机/单机脚本职责整理）
> 涉及目录:`test/DriveVLA-W0-950DT/`、`multi-node/`、`test/`

---

## 一、背景与目标

DriveVLA-W0 训练(Emu3 模型,32 层,基于 ZeRO-2 + NPU)需要精确的 MFU/HFU 性能监控。
原 `utils/monitor.py` 已有 MFU 计算和 HFU 雏形,但存在口径错误,需在此基础上加入正确的重计算(HFU),并保证分子分母口径自洽。

## 二、HFU 计算修正(`utils/monitor.py`)

### 问题 1:无条件放大 HFU
原代码在 `__init__` 里无条件计算 `recompute_ratio`:
```python
self._recompute_ratio = 1.0 + (_L - _gc_skip) / _L / 3.0   # 永远生效
```
`GC_SKIP_LAST_LAYERS=0` 时 ratio=1.333,即使没开梯度检查点,HFU 也被凭空放大 33%。

**修正**:默认 GC 全开(`_gc_on=True`),`DRIVEVLA_GC_ON=0` 才覆盖为关;GC 关闭时 `recompute_ratio=1.0` → HFU=MFU。

### 问题 2:lm_head 被错误重算
旧版 `HFU = MFU × recompute_ratio`,ratio 无差别施加在整份 MFU 上,把不参与层重算的 lm_head 也多算了一次重算 → HFU 高估约 1.6 个百分点。

**修正(精确版)**:
- `add_extra_flops` 拆分:
  - `layer_extra`(层内 fused gateup/qkv,会随 checkpoint 层重算)
  - `lmhead_extra`(lm_head,层外,不重算)
- `compute_mfu` 用精确式:
  ```
  rec_frac = (L - gc_skip) / L       # GC 关时为 0
  layer_fwd_once = hook + layer_extra  # 层内一次前向
  hfu_flops = model_flops + rec_frac × layer_fwd_once
  ```
  lm_head 排除在重算之外。

### 问题 3:分母口径不自洽
分子每一项都是 matmul(Cube 单元执行),分母却用 Cube+Vector 混合峰值 486.354 TFLOPS。

**修正**:分母改为 **Cube 单元峰值 432 TFLOPS**,分子分母同口径。

### 修正前后对比(实测,8 卡,L=32,gc_skip=4)

| 版本 | 峰值 | MFU | HFU | 说明 |
|---|---|---|---|---|
| 初始版(错误) | 486.354 | 56.16% | 72.54% | lm_head 被错误重算 |
| 精确版 | 486.354 | 56.15% | 70.93% | 重算精确到层内 |
| **Cube 口径(当前)** | **432** | **~63.2%** | **~79.8%** | 分子分母同口径(Cube) |

## 三、口径文档(`MFU_HFU.md`,新建)

归档在 `test/DriveVLA-W0-950DT/MFU_HFU.md`,核心结论:
- **分子**:hook(nn.Linear matmul)+ extra(融合绕过 hook 的投影 matmul)= 全部带权重的投影 matmul(Cube 单元)
- **不计入**:attention score matmul(业界 MFU 口径)、逐元素操作(Vector 单元:RMSNorm/SwiGLU/softmax/RoPE/residual/CE)
- **分母**:Cube 峰值 432 TFLOPS,与分子同口径
- **HFU 重算**:只施加在层内前向(`hook + layer_extra`),lm_head 排除
- 含算术核验、环境变量说明、口径自洽核对清单

## 四、脚本启动峰值修复(`train_base_ar_withou_moe.sh`)

发现启动脚本峰值写成 438(非 432),且有一处 `"432"` 被截断成 `"4"` 的破损 export 块。清理为统一 432。

## 五、多机脚本职责分层(`start_multi_node.sh` + `train_base_ar_withou_moe.sh`)

按"职责单一"原则重构:

| 脚本 | 职责 |
|---|---|
| `start_multi_node.sh` | 只管多机编排:通信、节点、任务目录、主从日志统一、调起 base |
| `train_base_ar_withou_moe.sh` | 算子默认值 + 性能采集:GC/EMU3_* 默认值 + `--perf_monitor` 开关 |

### 具体改动

**`start_multi_node.sh`**:
- 剔除 15 行算子/性能 export(EMU3_*/GC_SKIP/TASK_QUEUE/CPU_AFFINITY/DRIVEVLA_*),顺带消灭残留旧峰值 486.354
- 仅保留多机通信相关(NNODES/MASTER_ADDR/HCCL_*/ASCEND_LOCAL_COMM_RES)
- 调起 base 时两个分支(profiling/非 profiling)都带 `--perf_monitor`
- 配置打印删除 `GC_SKIP` 行(已不在本脚本职责),改为提示性能采集由 base 负责

**`train_base_ar_withou_moe.sh`**:
- 算子默认值合并:GC_SKIP 6→4、FUSED_QKV 1→0、补 FUSED_ADAMW=1
- 新增 `--perf_monitor` 开关:默认 `PERF_MONITOR=false` 不采集;带开关才 export `DRIVEVLA_MFU_FLAG/MONITOR_HBM/PEAK_TFLOPS=432/FLOP_DEBUG`
- 峰值默认 432

## 六、改动文件清单

| 文件 | 类型 | 内容 |
|---|---|---|
| `test/DriveVLA-W0-950DT/utils/monitor.py` | 修改 | HFU 精确重算 + Cube 峰值 432 |
| `test/DriveVLA-W0-950DT/utils/monitor_zero3.py` | 重写 | ZeRO-3 解析式 MFU + 口径对齐 + 剥离 zero2 残留（见第九节） |
| `test/DriveVLA-W0-950DT/utils/train_moe.py` | 未改 | import 路由按 ZERO_STAGE 切两路 monitor，接口一致零分支 |
| `test/DriveVLA-W0-950DT/MFU_HFU.md` | 新建 | 口径文档 |
| `test/DriveVLA-W0-950DT/MFU_HFU_WORKLOG.md` | 新建 | 本工作记录 |
| `test/DriveVLA-W0-950DT/scripts/scripts_train/train_base_ar_withou_moe.sh` | 修改 | 算子默认合并 + `--perf_monitor`/`--profiling` 开关 + 峰值 432 + `export ZERO_STAGE` + 默认 zero2_noffload |
| `multi-node/start_multi_node.sh` | 修改 | 剔除算子/性能 export,带 `--perf_monitor` 调起（落地版；测试副本见 `test/start_multi_node_test.sh`） |
| `test/start_multi_node_test.sh` | 新建 | 外层多机脚本整理版（职责：多机串联 + 任务目录 + 语义开关透传） |
| `test/start_server.sh` | 修改 | 单机直跑：算子/采集归内层，`--max_steps` 从外部获取（默认 4000）+ 语义开关 + 路径覆盖 |

## 七、遗留项(待确认)

1. ~~**`monitor_zero3.py`**(ZeRO-3 路径)峰值仍是 486.354,且其 `hardware_flops = 3 × all_forward` 有"重算也乘了 3"的口径问题。是否同步修正?~~ → **已修复,见第九节**。
2. 单机直接跑 `train_base_ar` 现在需带 `--perf_monitor` 才输出 MFU/HFU(之前无条件输出),这是按需开启的预期行为。

## 八、关键环境变量

| 变量 | 默认 | 说明 | 归属脚本 |
|---|---|---|---|
| `DRIVEVLA_PEAK_TFLOPS` | 432 | Cube BF16 峰值 | train_base_ar(--perf_monitor) |
| `DRIVEVLA_MFU_FLAG` | 1 | 启用 MFU/HFU | train_base_ar(--perf_monitor) |
| `DRIVEVLA_MONITOR_HBM` | 1 | 启用 HBM 采集 | train_base_ar(--perf_monitor) |
| `DRIVEVLA_FLOP_DEBUG` | 1 | 打印 layer/lmhead 明细 | train_base_ar(--perf_monitor) |
| `DRIVEVLA_GC_ON` | 未设=开 | 手动覆盖 GC 开关 | monitor.py |
| `GC_SKIP_LAST_LAYERS` | 4 | 最后 N 层不重算 | train_base_ar |
| `EMU3_FUSED_QKV` | 0 | Q/K/V 融合 | train_base_ar |
| `EMU3_NPU_FUSED_ADAMW` | 1 | 融合 AdamW | train_base_ar |
| `ZERO_STAGE` | 2 | ZeRO 阶段(决定 import 哪个 monitor) | train_base_ar(export) |

## 九、ZeRO-3 路径修复(`utils/monitor_zero3.py`,重写)

### 9.1 背景:旧 ZeRO-3 路径的三个层次问题

1. **开关断路**:`train_base_ar_withou_moe.sh` 算了 `ZERO_STAGE` 但从未 `export` → Python 子进程 `train_moe.py:140` 永远读到默认 "2" → 永远走 `monitor.py`,ZeRO-3 切不过去。
2. **计算路径退化**:即便切到 `monitor_zero3.py`,实际调用的是 hook 式 `compute_mfu`(经 `model_training_flops`),但 ZeRO-3 在 `attach()` 里跳过了 hook 注册 → `forward_flops_trainable=0` → 走退化分支只算 fused extra,主 Linear 全丢。正确的 `compute_mfu_analytical`(6P 解析式)从未被调用。
3. **口径错误**:峰值 486.354(应 432);`hardware_flops = 3 × all_forward` 把重算也 ×3(应只补一次)。

### 9.2 修复方案:接口一致 + 各自实现

设计原则:**两文件对外接口完全一致**,`train_moe.py` 仅按 `ZERO_STAGE` import 不同文件,调用代码零分支。

对外接口(两文件同名,核对一致):
`build_monitor()` / `FlopsCounter.{attach,detach,reset,add_extra_flops,model_training_flops,compute_mfu}` / `HbmMonitor`

### 9.3 monitor_zero3.py 具体修复

| 项 | 旧 | 新 |
|---|---|---|
| 采集方式 | hook 式(但 ZeRO-3 跳过 hook → 退化) | 解析式 6P(all-gather 不打乱) |
| 分子口径 | `6P + 12·H·seq·L`(混 attention Vector) | `6P + lm_head`,纯 Cube(不计 attention score,与 zero2 一致) |
| 峰值 | 486.354 | 432(与 zero2 同口径) |
| HFU 重算 | `MFU × recompute_ratio` + `3×all_forward`(重算×3) | `MFU + rec_frac × 层内前向`,lm_head 不重算(与 zero2 同式) |
| GC 开关 | 无,`recompute_ratio` 永远生效 | 读 `DRIVEVLA_GC_ON`,关时 HFU=MFU |
| 实际入口 | 退化 `compute_mfu`(hook=0) | `compute_mfu` 走解析式 `model_training_flops`(6P) |

### 9.4 zero2 残留剥离(死代码/缓存泄漏修复)

从 `monitor_zero3.py` 删除的 zero2 专属代码:
- `_linear_hook` / `_seen_modules` / `_hook_call_count` / `_dedup_hit_count` / `_phase` / `_hook_fwd_flops` / `_hook_bwd_flops` 等 hook 机制(ZeRO-3 不挂 hook,恒 0 死代码)
- `model_training_flops` 的 zero3-退化修正分支、`hardware_flops`(重算×3)
- `compute_mfu_offline`(zero2 离线工具,默认 486.354)
- `add_extra_flops` 的死写入(`_extra_flops_trainable` 从未被解析式读取)

缓存/引用泄漏修复:
- **hook 句柄 + 自引用循环**:旧代码 hook 闭包捕获 `self`、挂 model 上,`detach()` 全程不调 → 循环引用不释放。ZeRO-3 不挂 hook,`detach()` 空操作,根除。
- **`add_extra_flops` 死写入**:旧每步算 extra 写入从未被读的状态。新改为只缓存 tokens(解析式真正需要)。
- **`_global_step` 隐式累加**:随 `compute_mfu_offline` 一并删除,不破坏 `reset()` 步级清零语义。

### 9.5 开关导通修复(`train_base_ar_withou_moe.sh`)

在选定 deepspeed config 后新增 `export ZERO_STAGE`(L270),Python 子进程才能读到 → ZeRO-3 路径真正切得过去。此前为回归 bug(ZERO_STAGE 未 export,永远走 zero2)。

## 十、脚本职责整理(外层/内层分层 + 单机直跑)

### 10.1 职责划分

| 脚本 | 职责 |
|---|---|
| `start_multi_node_test.sh`(外层,多机) | 多机通信串联 + 任务目录/TASK_ID 统一管理(flock 保护主节点写)+ 语义开关透传(`--profiling`/`--perf_monitor`) |
| `start_server.sh`(外层,单机直跑) | 单机直跑 + `--max_steps` 从外部获取(默认 4000)+ 语义开关 + 路径覆盖(指向 `code/`) |
| `train_base_ar_withou_moe.sh`(内层) | 算子默认值(EMU3_*/GC_SKIP/CPU_AFFINITY/TASK_QUEUE)+ 采集参数拼接(`--profiling true`→`--npu_profiling --npu_profiler_level 2`)+ 性能采集 env export(`--perf_monitor`→`DRIVEVLA_*/432`)+ 训练逻辑 + 默认 `zero2_noffload` |

### 10.2 核心修正:口径覆盖消除

旧 `start_multi_node.sh` 在外层 export 算子/性能变量(含旧峰值 `486.354`),覆盖内层 432 口径。整理后外层不再 export 这批变量 → 内层 `--perf_monitor` 时 export `432` 真正生效,多机路径 Cube 口径自洽。

### 10.3 采集开关设计

- `--profiling true/false`:语义开关,内层收到后拼接 `--npu_profiling --npu_profiler_level 2`(NPU trace)。外层不硬编码采集参数。
- `--perf_monitor true/false`:语义开关,内层收到后 export `DRIVEVLA_MFU_FLAG/MONITOR_HBM/PEAK_TFLOPS=432/FLOP_DEBUG`(MFU/HFU)。
- 两者独立、组合使用:`--profiling true --perf_monitor true` 同时开 NPU trace + MFU/HFU。

### 10.4 参数对齐

外层 `start_multi_node_test.sh` 只保留:`NNODES/NODE_RANK/MASTER_ADDR/MASTER_PORT/HCCL_IFNAME/MAX_STEPS/PROFILING`(+`PERF_MONITOR`)。`BATCH_SIZE/LOGGING_STEPS/SAVE_STEPS/DEEPSPEED_CONFIG` 删除,用内层默认(默认 `zero2_noffload`)。`start_server.sh` 的 `--max_steps` 从外部获取(默认 4000),`50` 为多机 warmup 采集步数。

### 10.5 验证

- 两 Python 文件语法通过;接口一致性核对全 ✓
- `monitor_zero3.py` 不再含 zero2 残留(`_linear_hook`/`_seen_modules`/`_hook_call_count`/`compute_mfu_offline`/`486.354` 均为 0,仅 docstring 引用)
- `bash -n` 全部通过;mock dry-run 确认 `--profiling`/`--perf_monitor` 语义开关正确透传,外层不泄漏 `486.354`
