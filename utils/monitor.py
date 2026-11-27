"""
DriveVLA-W0 训练监控增强模块

功能：
1. HBM显存占用采集（torch_npu接口）
2. MFU精确计算（forward hook统计FLOPs）
3. 通过环境变量控制开关，不影响现有训练

环境变量：
    DRIVEVLA_MONITOR_HBM=1     启用HBM显存采集 (受 --perf_monitor 控制)
    DRIVEVLA_MFU_FLAG=1        启用MFU精确计算（forward hook统计FLOPs）
    DRIVEVLA_PEAK_TFLOPS=432      单卡Cube(矩阵乘)单元BF16峰值算力（TFLOPS）
                                 口径自洽：分子只统计matmul（Cube单元执行），分母用Cube峰值，不用Cube+Vector混合值486.354
    DRIVEVLA_GC_ON=1/0         手动覆盖梯度检查点开关（不设则自动扫描model.gradient_checkpointing）
    GC_SKIP_LAST_LAYERS=N      最后N层不重计算（默认0，即全部层重计算）

    HBM 轨迹 (hbm_trace, 同受 DRIVEVLA_MONITOR_HBM/--perf_monitor 控制):
    hbm_trace(tag, summary) 在 train_moe.py 训练前关键节点采样三路 HBM (allocated/reserved/npu-smi),
    记录哪一步临时申请缓存/增加 OOM 风险。独立于 trainer (trainer 构造前可用)。
    三路口径解释外侧 npu-smi ~93GB vs 内部 hbm_peak ~80GB 盲区:
      reserved-allocated = 碎片库存 (empty_cache 可回收)
      npu_smi-reserved   = 框架外占用 (不可回收, 含 CANN/HCCL/profiler/驱动)

HFU口径（硬件实际FLOPs，含梯度检查点重算）：
    开启梯度检查点时，被检查点化的层在反向阶段重算一次前向，多出
        rec_frac × (层内一次前向)，其中 rec_frac = (L - gc_skip) / L。
    层内前向 = hook 统计的 nn.Linear + 层内 fused (gateup/qkv)；lm_head 不在
    checkpoint 层内，不参与重算。
    HFU_flops = MFU_flops + rec_frac × 层内一次前向
    HFU = HFU_flops / (单步耗时 × 卡数 × 单卡峰值)
    未开启梯度检查点时 rec_frac = 0，即 HFU = MFU。

使用方式：
    在train_moe.py的LoggingTrainer中初始化
"""

import os
import re
import subprocess
import torch
import torch_npu

try:
    import torch_npu
except ImportError:
    torch_npu = None


# ============================================================
# 0. 训练前显存轨迹 (perf_monitor 控制, 独立于 trainer)
# ============================================================
# 在 train_moe.py 训练前关键节点采样三路 HBM, 记录哪一步临时申请缓存/增加 OOM 风险。
# 不依赖 trainer._hbm (trainer 构造前可用), 与 HbmMonitor 同源门控(DRIVEVLA_MONITOR_HBM,
# 即 --perf_monitor), 无需额外 env。
#
# 三路口径 (解决外侧 npu-smi ~93GB vs 内部 hbm_peak ~80GB 盲区):
#   allocated   = torch.npu.memory_allocated()   活 tensor 字节 (内部 hbm_peak 同口径)
#   reserved    = torch.npu.memory_reserved()    caching allocator 池 (含已释放未归还的碎片块)
#   npu_smi     = npu-smi HBM-Usage              NPU 物理显存总占用 (含 CANN/HCCL/profiler/驱动)
# 差值定位 OOM 风险:
#   reserved - allocated = 碎片库存 (empty_cache 可回收)
#   npu_smi  - reserved  = 框架外占用 (不可回收, 含 CANN runtime/HCCL buffer/profiler)

_TRACE_ENABLED = os.getenv("DRIVEVLA_MONITOR_HBM") == "1"
_TRACE_RECORDS: list[dict] = []


def _npu_smi_hbm_mb() -> int:
    """解析 npu-smi info 取当前 rank 对应 NPU 的 HBM-Usage(已用MB)。

    npu-smi 每 NPU 占两行:
      行1: | 0  | Ascend950DT | OK | ... 0 / 0 |          (Hugepages)
      行2: |    |             | NA | ... 0 / 0   4736 / 98304 |   (Memory-Usage, HBM-Usage)
    HBM-Usage 是行2最后一个 "N / N" 对的前一个数(已用)。
    """
    try:
        import torch.distributed as dist
        local_rank = dist.get_rank() % 8 if dist.is_initialized() else 0
        out = subprocess.check_output(
            ["npu-smi", "info"], stderr=subprocess.DEVNULL, timeout=10
        ).decode(errors="ignore")
        lines = out.splitlines()
        idx = None
        for i, l in enumerate(lines):
            if l.lstrip().startswith(f"| {local_rank} "):
                idx = i
                break
        if idx is None or idx + 1 >= len(lines):
            return -1
        target = lines[idx + 1]
        pairs = re.findall(r"(\d+)\s*/\s*(\d+)", target)
        if not pairs:
            return -1
        used, _total = pairs[-1]
        return int(used)
    except Exception:
        return -1


def hbm_trace(tag: str = "", summary: bool = False) -> dict | None:
    """训练前关键节点采样三路 HBM 显存, 记录临时申请轨迹。

    tag       阶段标签 (如 "after_load_model", "after_trainer_init", "before_train")
    summary=True 时打印全部记录表格 + 峰值阶段定位 (rank0 only)

    受 --perf_monitor 控制 (→ DRIVEVLA_MONITOR_HBM=1), 默认关零开销。
    """
    if not _TRACE_ENABLED:
        return None
    if torch_npu is None or not torch.npu.is_available():
        return None
    try:
        import torch.distributed as dist
        rank = dist.get_rank() if dist.is_initialized() else 0
    except Exception:
        rank = 0
    dev = torch.device("npu", torch.npu.current_device())
    torch.npu.synchronize()
    allocated = torch.npu.memory_allocated(dev) / 1e9
    reserved = torch.npu.memory_reserved(dev) / 1e9
    peak = torch.npu.max_memory_allocated(dev) / 1e9
    smi = _npu_smi_hbm_mb() / 1e3  # MB→GB
    frac = reserved - allocated          # 碎片库存 (empty_cache 可回收)
    ext = smi - reserved if smi > 0 else -1  # 框架外 (不可回收)
    rec = {
        "tag": tag,
        "rank": rank,
        "allocated_gb": round(allocated, 3),
        "reserved_gb": round(reserved, 3),
        "peak_allocated_gb": round(peak, 3),
        "npu_smi_gb": round(smi, 3),
        "frac_stock_gb": round(frac, 3),
        "external_gb": round(ext, 3),
    }
    _TRACE_RECORDS.append(rec)
    if rank == 0:
        print(
            f"[HBM_TRACE] {tag:22s} alloc={allocated:6.2f}GB "
            f"reserved={reserved:6.2f}GB peak={peak:6.2f}GB "
            f"smi={smi:6.2f}GB | 碎片={frac:5.2f}GB 框架外={ext:5.2f}GB",
            flush=True,
        )
    if summary and rank == 0:
        print("\n[HBM_TRACE] ====== 训练前显存轨迹汇总 ======")
        print(f"{'阶段':24s} {'alloc':>7s} {'reserved':>9s} {'peak':>7s} {'smi':>7s} {'碎片':>6s} {'外占':>6s}")
        for r in _TRACE_RECORDS:
            print(f"{r['tag']:24s} {r['allocated_gb']:7.2f} {r['reserved_gb']:9.2f} "
                  f"{r['peak_allocated_gb']:7.2f} {r['npu_smi_gb']:7.2f} "
                  f"{r['frac_stock_gb']:6.2f} {r['external_gb']:6.2f}")
        if _TRACE_RECORDS:
            peak_smi = max(_TRACE_RECORDS, key=lambda r: r["npu_smi_gb"])
            peak_alloc = max(_TRACE_RECORDS, key=lambda r: r["peak_allocated_gb"])
            print(f"\n  ⚠ 物理峰值(smi): {peak_smi['tag']} = {peak_smi['npu_smi_gb']}GB")
            print(f"  ⚠ tensor峰值(alloc): {peak_alloc['tag']} = {peak_alloc['peak_allocated_gb']}GB")
            print(f"  ⚠ 最大碎片: {max(r['frac_stock_gb'] for r in _TRACE_RECORDS):.2f}GB "
                  f"(empty_cache可回收)")
            print(f"  ⚠ 最大框架外占: {max(r['external_gb'] for r in _TRACE_RECORDS):.2f}GB "
                  f"(不可回收, 含CANN/HCCL/profiler)\n")
    return rec





# ============================================================
# 1. HBM显存监控
# ============================================================

class HbmMonitor:
    """通过torch.npu接口采集HBM显存占用"""

    def __init__(self):
        self.enabled = os.getenv("DRIVEVLA_MONITOR_HBM") == "1"
        self._records = []

    def snapshot(self, tag=""):
        """采集当前HBM显存快照"""
        if not self.enabled:
            return None
        if torch_npu is None or not torch.npu.is_available():
            return None
        device = torch.device("npu", torch.npu.current_device())
        allocated = torch.npu.memory_allocated(device) / 1e9  # GB
        reserved = torch.npu.memory_reserved(device) / 1e9
        max_allocated = torch.npu.max_memory_allocated(device) / 1e9
        record = {
            "tag": tag,
            "allocated_gb": round(allocated, 3),
            "reserved_gb": round(reserved, 3),
            "max_allocated_gb": round(max_allocated, 3),
        }
        self._records.append(record)
        return record

    def reset_peak(self):
        """重置峰值统计"""
        if self.enabled and torch_npu is not None and torch.npu.is_available():
            torch.npu.reset_peak_memory_stats(torch.npu.current_device())

    def get_records(self):
        return self._records

    def print_summary(self):
        if not self._records:
            return
        print(f"[HBM] {len(self._records)} snapshots:")
        for r in self._records:
            print(f"  {r['tag']}: alloc={r['allocated_gb']}GB, "
                  f"reserved={r['reserved_gb']}GB, peak={r['max_allocated_gb']}GB")

    # ── 步级监控: 封装 train_moe.py training_step 中的 HBM 采样, 避免训练入口堆叠监控代码 ──
    def step_begin(self, step: int):
        """训练步开始: 重置峰值 + 起点快照 (受 perf_monitor 控制, 关闭则 no-op)。"""
        if not self.enabled:
            return
        self.reset_peak()
        self.snapshot(f"step{step}_start")

    def step_end(self, step: int):
        """训练步结束: 终点快照 + 池块尺寸 (step1 详打确立池结构, step2 验稳态, 其余不采)。"""
        if not self.enabled:
            return
        self.snapshot(f"step{step}_end")
        if step == 1:
            hbm_pool_snapshot(f"step{step}_end", detail=True)
        elif step == 2:
            hbm_pool_snapshot(f"step{step}_end", detail=False)

    def peak_gb(self):
        """最近一次快照的峰值显存 (GB); 无记录返回 None。"""
        if self._records:
            return self._records[-1]["max_allocated_gb"]
        return None


def hbm_pool_snapshot(tag: str = "", detail: bool = False) -> dict | None:
    """Dump caching allocator 池尺寸 (分析 cache 存了什么尺寸的块/碎片库存)。

    受 --perf_monitor 控制 (DRIVEVLA_MONITOR_HBM=1)。
    - 默认只打一行汇总: segments/reserved/active/free(可回收)
    - detail=True 时额外打 block 尺寸直方图 (size_MB, state)
    free = 池内 inactive 块之和 = empty_cache 可回收的碎片库存
    active_allocated = 活 tensor; inactive = 池内空闲 (可复用/可回收, 不占新显存)
    """
    if not _TRACE_ENABLED:
        return None
    if torch_npu is None or not torch.npu.is_available():
        return None
    try:
        snap = torch.npu.memory_snapshot()
    except Exception as e:
        print(f"[HBM_POOL] snapshot failed: {e}")
        return None
    if not snap:
        return None
    from collections import Counter
    reserved = active = free = 0
    blk = Counter()
    for seg in snap:
        reserved += seg.get("allocated_size", 0)
        for b in seg.get("blocks", []):
            sz = b.get("size", 0)
            st = b.get("state", "?")
            if isinstance(sz, (list, tuple)):
                sz = int(sz[0]) if sz else 0
            try:
                sz = int(sz)
            except Exception:
                continue
            blk[(sz, st)] += 1
            if st == "active_allocated":
                active += sz
            else:
                free += sz
    try:
        import torch.distributed as dist
        rank = dist.get_rank() if dist.is_initialized() else 0
    except Exception:
        rank = 0
    rec = {
        "tag": tag, "rank": rank, "segments": len(snap),
        "reserved_mb": round(reserved / 1e6, 0),
        "active_mb": round(active / 1e6, 0),
        "free_mb": round(free / 1e6, 0),  # 池内碎片库存 (empty_cache 可回收)
    }
    if rank == 0:
        print(f"[HBM_POOL] {tag:20s} segs={rec['segments']} reserved={rec['reserved_mb']:.0f}MB "
              f"active={rec['active_mb']:.0f}MB free(可回收)={rec['free_mb']:.0f}MB", flush=True)
        if detail:
            print(f"  block 直方图 (size_MB, state):", flush=True)
            for (sz, st), n in sorted(blk.items(), key=lambda x: -x[0][0])[:15]:
                print(f"    {sz/1e6:9.2f}MB  {st:18s} x{n}", flush=True)
    return rec




# ============================================================
# 训练前 HBM 轨迹记录器 (封装 hbm_trace/hbm_pool_snapshot, 受 perf_monitor 控制)
# ============================================================

class PreTrainHbmTracer:
    """训练前关键节点 HBM 轨迹记录器 (受 --perf_monitor / DRIVEVLA_MONITOR_HBM 控制)。

    封装 hbm_trace / hbm_pool_snapshot, 供 train_moe.py 训练入口在关键节点调用,
    避免训练入口直接堆叠监控调用。关闭时 mark/summary/pool 均为 no-op, 零开销。
    """

    def __init__(self):
        self.enabled = _TRACE_ENABLED

    def mark(self, tag: str):
        """在训练前关键节点 (load_model/trainer_init/mem_cleanup/hccl_preheat) 采样三路 HBM。"""
        if self.enabled:
            hbm_trace(tag)

    def pool(self, tag: str, detail: bool = False):
        """单独打一次池块尺寸快照 (默认汇总行, detail=True 加 block 直方图)。"""
        if self.enabled:
            hbm_pool_snapshot(tag, detail=detail)

    def summary(self, tag: str = "before_train"):
        """训练前轨迹收尾: 打印汇总表 + 池块尺寸快照。"""
        if self.enabled:
            hbm_trace(tag, summary=True)
            hbm_pool_snapshot(tag)




# ============================================================
# 2. MFU精确计算（forward hook统计FLOPs）
# ============================================================

class FlopsCounter:
    """通过forward hook统计nn.Linear的FLOPs

    口径参考openwam:
      model_FLOPs = 3 × forward(可训练) + 1 × forward(冻结)
      MFU = model_FLOPs / (单步耗时 × 卡数 × 单卡峰值)

    不计入attention score matmul（只统计nn.Linear）
    gradient_checkpointing去重：同一module在同一step内只统计1次forward
    """

    def __init__(self):
        self.enabled = os.getenv("DRIVEVLA_MFU_FLAG") == "1"
        self._hooks = []
        self.forward_flops_trainable = 0
        self.forward_flops_frozen = 0
        self._extra_flops_trainable = 0
        self._peak_tflops = float(os.getenv("DRIVEVLA_PEAK_TFLOPS", "432"))  # Cube单元峰值(分子全是matmul)
        self._seen_modules = set()
        self._dbg_step = 0
        # HFU: gradient checkpointing recompute ratio
        # Emu3 decoder 固定 32 层；GC_SKIP_LAST_LAYERS=N 表示最后 N 层不重计算
        _L = 32
        self._num_layers = _L
        self._gc_skip = int(os.getenv("GC_SKIP_LAST_LAYERS", "0"))
        # 默认梯度检查点全开（Emu3 训练默认开启 GC）；可由 DRIVEVLA_GC_ON=0 显式关闭
        self._gc_on = True
        self._update_recompute_ratio()
        self._fused_gateup = os.getenv("EMU3_FUSED_GATEUP", "0") == "1"
        self._fused_qkv = os.getenv("EMU3_FUSED_QKV", "0") == "1" and os.getenv("EMU3_ATTN_BSH", "0") != "1"
        self._lm_head_not_hooked = os.getenv("EMU3_LMHEAD_HOOKED", "0") != "1"
        # HFU 精确重算拆分：层内 fused (gateup/qkv) 会随 checkpoint 层重算；lm_head 不重算
        self._extra_layer_flops = 0.0   # 层内 fused 一次前向
        self._extra_lmhead_flops = 0.0  # lm_head 一次前向（层外，不重算）
        # lm_head 重复计数诊断：hook 实际统计到的 lm_head 量级 vs extra 补的 lmhead_extra
        # 若 _lmhead_hook_flops 与 _extra_lmhead_flops 同量级 → lm_head 被算两次
        self._lmhead_modules = set()   # attach 时识别的 lm_head module id
        self._lmhead_hook_flops = 0.0  # hook 统计到的 lm_head FLOPs（本步）

    def _add(self, module, flops):
        w = getattr(module, "weight", None)
        if w is not None and w.requires_grad:
            self.forward_flops_trainable += flops
        else:
            self.forward_flops_frozen += flops

    def _linear_hook(self, module, inputs, output):
        mid = id(module)
        if mid in self._seen_modules:
            return
        self._seen_modules.add(mid)
        rows = inputs[0].numel() // module.in_features
        flops = 2.0 * rows * module.in_features * module.out_features
        # 诊断：单独累计 lm_head 被 hook 统计到的量级
        if mid in self._lmhead_modules:
            self._lmhead_hook_flops += flops
        self._add(module, flops)

    def _update_recompute_ratio(self):
        """根据 GC 开关与 gc_skip 计算 recompute_ratio。"""
        L = self._num_layers
        if self._gc_on and L > 0:
            recompute_layers = max(0, L - self._gc_skip)
            self._recompute_ratio = 1.0 + recompute_layers / L / 3.0
        else:
            self._recompute_ratio = 1.0

    def attach(self, model):
        if not self.enabled:
            return
        # 默认 GC 全开；仅当显式设置 DRIVEVLA_GC_ON 时才覆盖
        _manual = os.getenv("DRIVEVLA_GC_ON")
        if _manual is not None:
            self._gc_on = _manual == "1"
            self._update_recompute_ratio()
        # 用 named_modules 识别 lm_head（名字含 'lm_head'），记录其 id 用于重复计数诊断
        _lmhead_found = []
        for name, m in model.named_modules():
            if isinstance(m, torch.nn.Linear) and "lm_head" in name:
                self._lmhead_modules.add(id(m))
                _lmhead_found.append((name, m.in_features, m.out_features))
        for m in model.modules():
            if isinstance(m, torch.nn.Linear):
                h = m.register_forward_hook(self._linear_hook)
                self._hooks.append(h)
        _diag = ""
        if os.getenv("DRIVEVLA_LMHEAD_DIAG") == "1":
            _diag = f", lm_head_identified={len(_lmhead_found)}"
            for nm, inf, outf in _lmhead_found:
                _diag += f"\n  [LMHEAD_DIAG] {nm}: in={inf} out={outf}"
        print(f"[FLOPS] Attached hooks to {len(self._hooks)} Linear layers, "
              f"GC={'ON' if self._gc_on else 'OFF'}, "
              f"L={self._num_layers}, gc_skip={self._gc_skip}, "
              f"recompute_ratio={self._recompute_ratio:.4f}"
              f"{_diag}")

    def detach(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def reset(self):
        self.forward_flops_trainable = 0
        self.forward_flops_frozen = 0
        self._extra_flops_trainable = 0
        self._extra_layer_flops = 0.0
        self._extra_lmhead_flops = 0.0
        self._lmhead_hook_flops = 0.0
        self._seen_modules.clear()

    def add_extra_flops(self, model_config, tokens_per_step, labels_numel=None):
        """Add analytical FLOPs for fused ops that bypass nn.Linear hooks."""
        if not self.enabled:
            return
        H = model_config.hidden_size
        I = model_config.intermediate_size
        V = model_config.vocab_size
        L = model_config.num_hidden_layers
        head_dim = H // model_config.num_attention_heads
        q_dim = model_config.num_attention_heads * head_dim
        kv_dim = model_config.num_key_value_heads * head_dim
        rows = tokens_per_step
        rows_ce = labels_numel if labels_numel else tokens_per_step - 32
        layer_extra = 0.0   # 层内 fused（gateup/qkv），随 checkpoint 层重算
        lmhead_extra = 0.0   # lm_head（层外，不重算）
        if self._fused_gateup:
            layer_extra += 2.0 * rows * H * (2 * I) * L
        if self._fused_qkv:
            layer_extra += 2.0 * rows * H * (q_dim + 2 * kv_dim) * L
        if self._lm_head_not_hooked:
            lmhead_extra += 2.0 * rows_ce * H * V
        self._extra_layer_flops = layer_extra
        self._extra_lmhead_flops = lmhead_extra
        extra = layer_extra + lmhead_extra
        self._extra_flops_trainable = extra
        if os.getenv("DRIVEVLA_FLOP_DEBUG") == "1":
            pct = extra / (self.forward_flops_trainable + extra + 1e-9) * 100
            # lm_head 重复计数诊断：对比 hook 实际统计到的 lm_head 与 extra 补的 lmhead_extra
            # lmhead_hook≈0 且 lmhead_extra>0 → lm_head 没被 hook 到，extra 补一次（正确）
            # lmhead_hook≈lmhead_extra 且都>0 → lm_head 被算两次（重复，需修）
            _dup = "DUP!" if (self._lmhead_hook_flops > 0
                              and abs(self._lmhead_hook_flops - lmhead_extra) / max(lmhead_extra, 1) < 0.3
                              and lmhead_extra > 0) else "ok"
            print(f"[FLOP_DEBUG] hook={self.forward_flops_trainable:.3e} extra={extra:.3e} ({pct:.1f}%) "
                  f"layer_extra={layer_extra:.3e} lmhead_extra={lmhead_extra:.3e} "
                  f"lmhead_hook={self._lmhead_hook_flops:.3e} [{_dup}] "
                  f"total={self.forward_flops_trainable+extra:.3e} "
                  f"GC={'ON' if self._gc_on else 'OFF'} L={self._num_layers} gc_skip={self._gc_skip} "
                  f"recompute_ratio={self._recompute_ratio:.4f}")

    @property
    def model_training_flops(self):
        return (3.0 * (self.forward_flops_trainable + self._extra_flops_trainable)
                + 1.0 * self.forward_flops_frozen)

    def compute_mfu(self, step_time_sec, num_cards=8):
        """计算MFU

        Args:
            step_time_sec: 单步耗时（秒）
            num_cards: 卡数（默认8）
        Returns:
            (achieved_tflops, mfu_pct, hfu_pct)
        """
        if not self.enabled or step_time_sec <= 0:
            return 0.0, 0.0, 0.0
        flops = self.model_training_flops
        peak = self._peak_tflops * 1e12
        achieved_tflops = flops / (step_time_sec * 1e12)
        mfu = flops / (step_time_sec * peak) * 100.0
        # HFU 精确重算：只对被 checkpoint 的层内前向补回一次重算，lm_head 不重算。
        # 层内一次前向 = hook 统计的 Linear + 层内 fused (gateup/qkv)
        if self._gc_on and self._num_layers > 0:
            rec_frac = max(0, self._num_layers - self._gc_skip) / self._num_layers
        else:
            rec_frac = 0.0
        layer_fwd_once = self.forward_flops_trainable + self._extra_layer_flops
        hfu_flops = flops + rec_frac * layer_fwd_once
        hfu = hfu_flops / (step_time_sec * peak) * 100.0
        print(f"[MFU] achieved={achieved_tflops:.2f}TFLOPS, "
              f"MFU={mfu:.2f}%, HFU={hfu:.2f}% "
              f"(GC={'ON' if self._gc_on else 'OFF'}, L={self._num_layers}, "
              f"gc_skip={self._gc_skip}, rec_frac={rec_frac:.3f})")
        return achieved_tflops, mfu, hfu


# ============================================================
# 3. 统一入口
# ============================================================

def build_monitor():
    """构建监控模块，返回(hbm_monitor, flops_counter)"""
    hbm = HbmMonitor()
    flops = FlopsCounter()
    if hbm.enabled or flops.enabled:
        print(f"[MONITOR] HBM={'ON' if hbm.enabled else 'OFF'}, "
              f"FLOPS={'ON' if flops.enabled else 'OFF'}, "
              f"Peak={flops._peak_tflops}TFLOPS, "
              f"GC={'ON' if flops._gc_on else 'OFF'}, "
              f"L={flops._num_layers}, gc_skip={flops._gc_skip}, "
              f"recompute_ratio={flops._recompute_ratio:.4f}")
    return hbm, flops
