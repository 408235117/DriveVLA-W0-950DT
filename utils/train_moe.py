from msprobe.pytorch import seed_all
seed_all(seed=1234, mode=True, rm_dropout=True)

import os
import os.path as osp
import random
import numpy as np
import torch
import gc
from dataclasses import dataclass, field
from typing import Optional, List
import pathlib
import transformers as tf
from drivevla_datasets import Emu3SFTDataset
import sys
import hashlib
import itertools
import json
import torch.distributed as dist
from datetime import datetime
import threading
from queue import Queue
import time
import inspect

# ---------------------------------------------------------------------------
# Device detection: NPU > CUDA > CPU  (override via DEVICE env var)
# ---------------------------------------------------------------------------
_device_override = os.environ.get("DEVICE", "auto")

if _device_override == "npu":
    # When the user explicitly asks for NPU, try importing torch_npu.
    # The bare-except at module level is fine here — we want the ImportError
    # to propagate so the user sees what's wrong.
    import torch_npu  # noqa: F401 — will raise ImportError if missing
    _npu_available = torch.npu.is_available()
    if not _npu_available:
        raise RuntimeError("DEVICE=npu set but no NPU detected (torch.npu.is_available()=False)")
    _device_type = "npu"

elif _device_override == "cuda":
    _device_type = "cuda"

elif _device_override == "cpu":
    _device_type = "cpu"

else:
    # "auto" — import torch_npu quietly; failure is fine, fall back to cuda/cpu
    try:
        import torch_npu  # noqa: F401
        _npu_available = torch.npu.is_available()
    except Exception:
        _npu_available = False
    _device_type = "npu" if _npu_available else ("cuda" if torch.cuda.is_available() else "cpu")


def device_synchronize():
    if _device_type == "npu":
        torch.npu.synchronize()
    elif _device_type == "cuda":
        torch.cuda.synchronize()


def device_empty_cache():
    if _device_type == "npu":
        torch.npu.empty_cache()
    elif _device_type == "cuda":
        torch.cuda.empty_cache()


def device_manual_seed_all(seed: int):
    if _device_type == "npu":
        torch.npu.manual_seed_all(seed)
    elif _device_type == "cuda":
        torch.cuda.manual_seed_all(seed)
# 获取当前脚本的目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取父目录(即包含train和reference的目录)
parent_dir = os.path.dirname(current_dir)
# 添加reference/Emu3路径到sys.path
sys.path.append(os.path.join(parent_dir, "reference", "Emu3"))
from emu3.mllm import Emu3Config, Emu3Tokenizer, Emu3ForCausalLM, Emu3MoE, Emu3MoEConfig
from transformers import AutoModel, Trainer, TrainerCallback
from drivevla_datasets import Emu3DrivingDataset
from drivevla_datasets import Emu3DrivingVAVADataset
from drivevla_datasets import Emu3DrivingNuplan6VADataset
from torch.utils.data import WeightedRandomSampler, DataLoader, RandomSampler, SequentialSampler
from transformers.trainer_utils import has_length

# ---------------------------------------------------------------------------
# Gradient-clip verification (--log_grad_clip)
#
# HF Trainer already writes `grad_norm` (the PRE-clip global gradient norm) into
# each train log entry — for both the plain-torch and DeepSpeed paths. To double
# check that --max_grad_norm actually clamps, we additionally measure the
# POST-clip norm:
#   * torch path: wrap torch.nn.utils.clip_grad_norm_ and re-measure the norm of
#     the clipped grads right after it runs (a real measurement).
#   * DeepSpeed: clipping happens inside the engine's optimizer.step(), which is
#     not readable afterwards, so post = min(pre, max) — exact for global-norm
#     clipping — and grad_clip_measured=False flags it as derived.
# ---------------------------------------------------------------------------
_GCLIP = {}            # most recent clip event: {pre, post, clipped, max}
_CLIP_PATCHED = False


def _install_grad_clip_hook():
    """Wrap torch.nn.utils.clip_grad_norm_ once per process (idempotent).

    Records the pre-clip norm (the function's return value) and, only when
    clipping actually triggered, re-measures the global norm of the clipped
    grads. Stored in module-level _GCLIP, read by LoggingTrainer.log().
    """
    global _CLIP_PATCHED
    if _CLIP_PATCHED:
        return
    _orig = torch.nn.utils.clip_grad_norm_

    def _hook(parameters, max_norm, norm_type=2.0):
        pre = _orig(parameters, max_norm, norm_type=norm_type)
        if not (max_norm and max_norm > 0):
            return pre
        pre_f = float(pre)
        clipped = pre_f > float(max_norm)
        post = None
        if clipped:
            grads = [p.grad.detach() for p in parameters if p.grad is not None]
            if grads:
                with torch.no_grad():
                    post = float((sum(g.float().abs().pow(norm_type).sum() for g in grads)) ** (1.0 / norm_type))
        else:
            post = pre_f  # no clipping applied → post == pre
        _GCLIP.update(pre=pre_f, post=post, clipped=clipped, max=float(max_norm))
        return pre

    torch.nn.utils.clip_grad_norm_ = _hook
    _CLIP_PATCHED = True


from monitor import build_monitor, hbm_trace, hbm_pool_snapshot  # hbm_trace/pool: 训练前显存轨迹+池块尺寸(受 perf_monitor 控制)
# ===== GC Diagnostic =====
import os as _d_os, json as _d_json
from collections import defaultdict as _d_dd
_D=_d_os.environ.get('GC_DIAG','0')=='1'
_DM=_d_os.environ.get('GC_DIAG_MODE','full_gc')
_DS=int(_d_os.environ.get('GC_DIAG_STEPS','3'))
_DL=_d_os.environ.get('GC_DIAG_LOG','/data2/z00543838/gc_diag.jsonl')
_DC=[0]
class _DT:
    def __init__(s):s.tb=0;s.tc=0;s.ts=_d_dd(int);s.ctx=None;s.mb=0;s.ma=0
    def pack(s,t):
        z=t.numel()*t.element_size();s.tb+=z;s.tc+=1
        # Track by shape+grad_fn for context
        gn=type(t.grad_fn).__name__ if t.grad_fn else 'none'
        if hasattr(t.grad_fn,'next_functions') and t.grad_fn.next_functions:
            nf=t.grad_fn.next_functions
            names=[]
            for fn in nf[:3]:
                if fn and fn[0]:
                    names.append(type(fn[0]).__name__)
            gn=gn+'<-'+','.join(names) if names else gn
        key=str(tuple(t.shape))+'|'+gn
        s.ts[key]+=z
        return t
    def unpack(s,p):return p
    def reset(s):s.tb=0;s.tc=0;s.ts.clear()
    def enter(s):
        import torch;s.ctx=torch.autograd.graph.saved_tensors_hooks(s.pack,s.unpack);s.ctx.__enter__()
    def exit(s):
        if s.ctx:s.ctx.__exit__(None,None,None);s.ctx=None
_T=_DT()
def _DP():
    global _T
    if not _D or _DC[0]>=_DS:return
    import torch,torch.npu;_T.reset();_T.mb=torch.npu.memory_allocated();_T.enter()
def _DQ():
    global _T
    if not _D or _DC[0]>=_DS:return
    import torch,torch.npu;_T.exit();_T.ma=torch.npu.memory_allocated()
    sg=_T.tb/1e9;mb=_T.mb/1e9;ma=_T.ma/1e9;st=_DC[0]
    ss=sorted(_T.ts.items(),key=lambda x:x[1],reverse=True);t10=[(s,b/1e6) for s,b in ss[:10]]
    lg={'step':st,'mode':_DM,'mem_before_GB':round(mb,4),'mem_after_GB':round(ma,4),
        'mem_delta_GB':round(ma-mb,4),'saved_GB':round(sg,4),'count':_T.tc,
        'top10_MB':[(s,round(m,1)) for s,m in t10]}
    with open(_DL,'a') as fw:_d_json.dump(lg,fw,ensure_ascii=False);fw.write('\n')
    print(f"\n[GC_DIAG] step={st} mode={_DM} mem={mb:.3f}->{ma:.3f}GB delta={ma-mb:.3f}GB saved={sg:.3f}GB ({_T.tc} tensors)")
    for s,m in t10:print(f"  {s}: {m:.1f}MB")
    _DC[0]+=1
# ===== End GC Diagnostic =====

class _RawGradNormCallback(TrainerCallback):
    """Report the raw pre-clip global grad norm when --max_grad_norm is disabled.

    HF Trainer only computes `grad_norm` inside the clipping branch, so when
    --max_grad_norm is 0 (clipping off) it logs nothing. This callback measures
    the norm every sync step instead, and _inject_grad_clip_logs writes it under
    the same `grad_norm` key as clipped runs → no-clip tiers stay comparable.

    DeepSpeed computes the true global norm via the engine's collective
    (get_global_grad_norm); non-DeepSpeed falls back to a local L2 over grads.
    """
    def __init__(self, trainer):
        self._trainer = trainer
        self.value = None

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if args.max_grad_norm is not None and args.max_grad_norm > 0:
            return  # HF already logs pre-clip grad_norm in the clipping branch
        self.value = self._global_grad_norm()

    def on_log(self, args, state, control, logs, **kwargs):
        # Consume the value so a later eval log entry can't reuse it.
        self.value = None

    def _global_grad_norm(self):
        # With DeepSpeed, self.model is the raw model; the engine (which owns
        # get_global_grad_norm) is self.model_wrapped / self.deepspeed.
        models = (
            getattr(self._trainer, "model_wrapped", None),
            getattr(self._trainer, "deepspeed", None),
            self._trainer.model,
        )
        for m in models:
            get_global = getattr(m, "get_global_grad_norm", None)
            if get_global is not None:
                try:
                    v = get_global()
                    return float(v) if v is not None else None
                except Exception:
                    return None
        params = [p for p in self._trainer.model.parameters() if p.grad is not None]
        if not params:
            return None
        with torch.no_grad():
            return float(sum(p.grad.float().norm().item() ** 2 for p in params) ** 0.5)


class NpuProfilerCallback(TrainerCallback):
    """Wrap the HF Trainer loop with torch_npu.profiler (NPU-only, opt-in).

    Mirrors a manual `with torch_npu.profiler.profile(...) as prof:` +
    `prof.step()` per train_dataloader batch: start on_train_begin, step once
    per micro-batch (on_step_end), stop on_train_end. Schedule is the
    low-overhead one — skip N steps, then one wait/warmup/active window →
    a single fully-warmed trace.

    level 0 (default): NPU activity only, minimal overhead.
    level 1: CPU+NPU activities, record_shapes=False, profiler_level=Level1 —
    op_statistic/timeline 由 activities=NPU 生成, 不依赖 record_shapes。
    record_shapes/profile_memory 是双机 ZeRO-2 HBM 临界 OOM 头号嫌疑 (见 task47/49/51), 关闭。
    """
    def __init__(self, trace_dir: str, level: int = 0):
        self._trace_dir = trace_dir
        self._level = level
        self._prof = None

    @classmethod
    def from_training_args(cls, trace_dir, level, training_args):
        # skip_first=30: 前30步跳过; wait=0, warmup=0/5, active=10/20: 采集 step30-39/49
        return cls(trace_dir, level)

    def _build(self):
        if self._level >= 2:
            return torch_npu.profiler.profile(
                activities=[
                    torch_npu.profiler.ProfilerActivity.CPU,
                    torch_npu.profiler.ProfilerActivity.NPU,
                ],
                with_stack=False,
                record_shapes=False,
                profile_memory=False,
                schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=20, repeat=1, skip_first=30),
                experimental_config=torch_npu.profiler._ExperimentalConfig(
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level2,
                    aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                    l2_cache=True,
                    op_attr=False,
                    gc_detect_threshold=10,
                    data_simplification=False,
                    sys_interconnection=True,  # 采集 HCCS/PCIE 链路级传输量（transit_size），供各 rank 间通信量分析
                    sys_io=True,  # 采集 NIC/RoCE(RDMA) 链路级传输量/带宽，多机跨节点 RDMA 流量靠此 bean 解析，填补 CommAnalyzerMatrix/Bandwidth
                    export_type=torch_npu.profiler.ExportType.Db,  # Db 模式才完整解析 CommAnalyzerMatrix(逐对热力图 src/dst_rank+transit_size+bandwidth) 与 CommAnalyzerBandwidth；Text/Trace 模式两表为空
                ),
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(self._trace_dir),
            )
        if self._level == 1:
            return torch_npu.profiler.profile(
                activities=[
                    torch_npu.profiler.ProfilerActivity.CPU,
                    torch_npu.profiler.ProfilerActivity.NPU,
                ],
                with_stack=False,
                record_shapes=False,
                profile_memory=False,
                schedule=torch_npu.profiler.schedule(wait=0, warmup=5, active=10, repeat=1, skip_first=30),
                experimental_config=torch_npu.profiler._ExperimentalConfig(
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                    aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                    op_attr=False,
                    gc_detect_threshold=10,
                    sys_interconnection=True,  # 采集 HCCS/RDMA 链路级传输量（transit_size/带宽），供各 rank 通信量一致性与热力图分析
                    sys_io=True,  # 采集 NIC/RoCE(RDMA) 链路级传输量/带宽，多机跨节点 RDMA 流量靠此 bean 解析，填补 CommAnalyzerMatrix/Bandwidth
                    export_type=torch_npu.profiler.ExportType.Db,  # Db 模式才完整解析 CommAnalyzerMatrix(逐对热力图 src/dst_rank+transit_size+bandwidth) 与 CommAnalyzerBandwidth；Text/Trace 模式两表为空
                ),
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(self._trace_dir),
            )
        return torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=10, repeat=1, skip_first=30),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(self._trace_dir),
        )

    def on_train_begin(self, args, state, control, **kwargs):
        self._prof = self._build()
        self._prof.start()

    def on_step_end(self, args, state, control, **kwargs):
        self._prof.step()

    def on_train_end(self, args, state, control, **kwargs):
        self._prof.stop()



# TensorIndex optimization for NPU (optional, via env flag)
if os.getenv("EMU3_NPU_TENSOR_INDEX") == "1" and _device_type == "npu":
    try:
        import torch_npu
        # npu_fast_gather can accelerate index_select operations
        torch_npu.npu.config.allow_internal_format = True
        print("[NPU] TensorIndex optimization enabled (allow_internal_format)")
    except Exception as e:
        print(f"[NPU] TensorIndex optimization failed: {e}")

class MemoryEfficientTrainer(tf.Trainer):
    """最简单的显存回收Trainer"""
    def evaluation_loop(self, dataloader, description, prediction_loss_only=None, ignore_keys=None, metric_key_prefix="eval"):
        # 评估前清理显存
        device_empty_cache()
        gc.collect()

        # 执行评估
        result = super().evaluation_loop(dataloader, description, prediction_loss_only, ignore_keys, metric_key_prefix)

        # 评估后清理显存
        device_empty_cache()
        gc.collect()
        
        return result

class LoggingTrainer(tf.Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._hbm, self._flops = build_monitor()
        if self._flops.enabled and hasattr(self, 'model') and self.model is not None:
            self._flops.attach(self.model)

        # Wall-clock timestamp of the last log() call, for per-step time tracking
        self._last_log_time = None
        # Accumulated token count (non-padding) since last log() call — populated
        # by training_step() from attention_mask.sum() and consumed by log().
        self._tokens_since_last_log = 0

        # Data hash logging for cross-platform (NPU vs GPU) data-order verification
        self._hash_logfile = None
        if getattr(self.args, 'log_data_hash', False):
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            hash_dir = os.path.join(self.args.output_dir, 'data_hashes')
            os.makedirs(hash_dir, exist_ok=True)
            hash_path = os.path.join(hash_dir, f'rank{rank}.jsonl')
            self._hash_logfile = open(hash_path, 'w')
            if self.state.is_world_process_zero:
                print(f'[DataHash] Logging batch hashes to {hash_path}')

        # Submodule timing logging for profiling per-component training time.
        # All ranks record — ZeRO-3 all-gather times can differ per rank.
        self._submodule_logfile = None
        self._submodule_last_step = 0
        if getattr(self.args, 'log_submodule_time', False):
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            sub_dir = os.path.join(self.args.output_dir, 'submodule_times')
            os.makedirs(sub_dir, exist_ok=True)
            sub_path = os.path.join(sub_dir, f'rank{rank}.jsonl')
            self._submodule_logfile = open(sub_path, 'w')
            if self.state.is_world_process_zero:
                print(f'[SubmoduleTime] Logging submodule times to {sub_dir}/rank*.jsonl')

        self.log_queue = None
        # Only the main process will handle file I/O and the logging thread.
        if self.state.is_world_process_zero:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            log_filename = f"sample_log_consolidated_{timestamp}.json"
            self.log_filepath = osp.join(self.args.output_dir, log_filename)

            self.log_queue = Queue()
            self.logging_thread = threading.Thread(target=self._log_writer, daemon=True)
            self.logging_thread.start()

        # Gradient-clip verification (--log_grad_clip): measure pre/post clip
        # norms so trainer_state.json can confirm --max_grad_norm takes effect.
        # The callback also reports the raw pre-clip norm when clipping is
        # disabled (HF skips grad_norm entirely when max_grad_norm <= 0).
        if getattr(self.args, 'log_grad_clip', False):
            _install_grad_clip_hook()
            self._raw_grad_norm_cb = _RawGradNormCallback(self)
            self.add_callback(self._raw_grad_norm_cb)

    def get_train_dataloader(self):
        """确定性数据路径 (opt-in, 非 invasive)。

        环境变量 ``DRIVEVLA_DET_FIXED_RANGE`` 非零时启用: 用 ``_FixedRepeatSampler``
        固定前 N 个样本循环, 且**直接构造 DataLoader (不经 ``accelerator.prepare``)**,
        绕过 DDP 分片 → 每个 rank 每个 step 拿到同一批固定样本。env 未设时走
        ``super().get_train_dataloader()`` (默认行为, 零改动)。

        - ``DRIVEVLA_DET_FIXED_RANGE``: 固定样本数 N (建议 = per_device_batch_size)。
        - ``DRIVEVLA_DET_DIAG=1``: 额外打印首批索引哈希, 便于事后逐 rank 核对数据一致。

        可观察性: 构造时打印 ``[DET_DATA]`` 行 (rank/N/total/batch_size/bypass),
        事后可从各 rank 日志确认是否启用 + 参数。
        """
        _fixed_env = os.environ.get('DRIVEVLA_DET_FIXED_RANGE', '0')
        if not _fixed_env or _fixed_env == '0':
            return super().get_train_dataloader()

        dataset = self.train_dataset
        if dataset is None or not has_length(dataset):
            return super().get_train_dataloader()

        fixed_n = int(_fixed_env)
        total = len(dataset)
        sampler = _FixedRepeatSampler(dataset, fixed_n, total)

        _rank = dist.get_rank() if dist.is_initialized() else 0
        _bs = self.args.per_device_train_batch_size
        _steps_per_epoch = max(1, total // _bs) if _bs else 0
        print(
            f"[DET_DATA] rank={_rank} fixed_range=N={fixed_n} total={total} "
            f"batch_size={_bs} steps_per_epoch={_steps_per_epoch} "
            f"bypass_accelerator_prepare=True (DRIVEVLA_DET_FIXED_RANGE={_fixed_env})",
            flush=True,
        )

        # 直接构造 DataLoader, 不经 accelerator.prepare (该步才是 DDP 分片所在)。
        dataloader = DataLoader(
            dataset,
            batch_size=self._train_batch_size,
            sampler=sampler,
            collate_fn=self.data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            persistent_workers=self.args.dataloader_persistent_workers,
        )

        # 事后核对: 首批索引的哈希 (各 rank 应相同 → 数据一致印证)
        if os.environ.get('DRIVEVLA_DET_DIAG', '0') == '1':
            try:
                _first = next(iter(sampler))
                _first_batch = list(itertools.islice(itertools.cycle(sampler._base), _bs))
                _h = hashlib.sha256(str(_first_batch).encode()).hexdigest()[:16]
                print(f"[DET_DIAG] rank={_rank} first_batch_idx_hash={_h} first={_first_batch[:8]}...", flush=True)
            except Exception as _e:
                print(f"[DET_DIAG] rank={_rank} diag failed: {_e}", flush=True)

        return dataloader

    def log(self, logs: dict, start_time=None) -> None:
        self._inject_grad_clip_logs(logs)
        # Wall-clock seconds since the previous log() call, written into each
        # trainer_state.json log_history entry as `time_elapsed`. With
        # logging_steps=1 (alignment experiments) this is the time per step.
        now = time.time()
        if self._last_log_time is not None:
            logs["time_elapsed"] = round(now - self._last_log_time, 3)
            logs["tokens_per_step"] = self._tokens_since_last_log
            # tokens/sec = actual non-padding tokens (from attention_mask) / time_elapsed
            # Multiply by world_size for global throughput, consistent with the
            # old bs × ws × sl formula.
            if self._tokens_since_last_log > 0 and logs["time_elapsed"] > 0:
                ws = getattr(self.args, "world_size", 1)
                logs["tokens_per_sec"] = round(self._tokens_since_last_log * ws / logs["time_elapsed"], 1)
                # MFU and HBM output
                if hasattr(self, '_flops') and self._flops.enabled and hasattr(self, '_last_flops'):
                    step_time = logs.get("time_elapsed", 0)
                    if step_time > 0:
                        achieved, mfu, hfu = self._flops.compute_mfu(step_time)
                        logs["achieved_tflops"] = round(achieved, 1)
                        logs["mfu_pct"] = round(mfu, 1)
                        logs["hfu_pct"] = round(hfu, 1)
                if hasattr(self, '_hbm') and self._hbm.enabled and self._hbm._records:
                    snap = self._hbm._records[-1]
                    logs["hbm_peak_gb"] = snap["max_allocated_gb"]
        self._last_log_time = now
        self._tokens_since_last_log = 0
        # Older installed transformers: Trainer.log(logs) only; 4.56+ also accepts start_time
        if start_time is not None and "start_time" in inspect.signature(Trainer.log).parameters:
            super().log(logs, start_time)
        else:
            super().log(logs)

        # Collect per-submodule forward times for profiling.
        # All ranks record independently — ZeRO-3 all-gather and rank-0
        # overhead (logging, callbacks) can cause per-rank timing variance.
        if getattr(self.args, 'log_submodule_time', False):
            model = self.model.module if hasattr(self.model, 'module') else self.model
            record = {'step': int(self.state.global_step),
                      'steps': int(self.state.global_step - self._submodule_last_step)}
            for name, module in model.named_modules():
                st = getattr(module, '_submodule_times', None)
                if st:
                    prefix = f'{name}.' if name else ''
                    for k, v in st.items():
                        record[f'{prefix}{k}'] = round(v, 6)
            self._submodule_logfile.write(json.dumps(record) + '\n')
            self._submodule_logfile.flush()
            self._submodule_last_step = int(self.state.global_step)
            model.reset_submodule_times()

    def _inject_grad_clip_logs(self, logs: dict) -> None:
        """Add pre/post gradient-clip norms to a train log entry (--log_grad_clip).

        Only fires on steps where HF logged a `grad_norm` (i.e. train steps with
        max_grad_norm > 0 — eval/val log entries have none and are left alone).
        HF's `grad_norm` is the pre-clip global norm in both the torch and
        DeepSpeed paths. The post-clip value is measured by the clip hook when it
        fired for this step (pre matches); DeepSpeed clips inside optimizer.step()
        so its post value is min(pre, max), flagged via grad_clip_measured=False.
        """
        if not getattr(self.args, 'log_grad_clip', False):
            return
        max_norm = getattr(self.args, "max_grad_norm", None)
        if max_norm is None or max_norm <= 0:
            # Clipping disabled: HF won't log grad_norm at all. Inject the raw
            # pre-clip norm captured by _RawGradNormCallback, under the same
            # `grad_norm` key as clipped runs so tiers stay comparable.
            cb = getattr(self, "_raw_grad_norm_cb", None)
            if cb is not None and cb.value is not None:
                logs["grad_norm"] = round(float(cb.value), 4)
            return
        pre = logs.get("grad_norm")
        if pre is None:
            return
        pre = float(pre)
        max_f = float(max_norm)
        # The hook's post value only belongs to this step if its pre matches HF's.
        measured = _GCLIP.get("pre") is not None and abs(_GCLIP["pre"] - pre) < 1e-3
        post = _GCLIP.get("post") if measured and _GCLIP.get("post") is not None else min(pre, max_f)
        logs["grad_norm_before_clip"] = round(pre, 4)
        logs["grad_norm_after_clip"] = round(float(post), 4)
        logs["grad_clipped"] = bool(pre > max_f)
        logs["grad_clip_measured"] = measured

    def _get_train_sampler(self, train_dataset=None) -> Optional[torch.utils.data.Sampler]:
        if train_dataset is None:
            train_dataset = self.train_dataset
        if train_dataset is None or not has_length(train_dataset):
            return None

        if self.args.group_by_length:
            return super()._get_train_sampler(train_dataset)

        if self.args.dataloader_shuffle:
            return RandomSampler(train_dataset)
        else:
            return SequentialSampler(train_dataset)

    def _log_writer(self):
        log_data = {}
        with open(self.log_filepath, 'w') as f:
            while True:
                # Blocks until an item is available
                data = self.log_queue.get()
                
                # A sentinel value (None) indicates the end of training
                if data is None:
                    break
                
                step, indices = data
                log_data[step] = indices
                
                # Overwrite the file with the updated data at each step
                f.seek(0)
                json.dump(log_data, f, indent=4)
                f.truncate()
                f.flush() # Ensure data is written to disk

    # Non-model keys added by VAVA/AR datasets that Emu3MoE.forward() doesn't accept.
    # Pop in both training_step and compute_loss so evaluation doesn't crash on them.
    _VAVA_EXTRA_KEYS = {"pre_action", "token", "vlm_input_ids", "vlm_attention_mask", "vlm_labels", "action_input_ids"}

    def _strip_non_model_keys(self, inputs: dict) -> dict:
        """Remove dataset keys that aren't accepted by model.forward().

        Mutates inputs in place and returns it for convenience.
        """
        inputs.pop("index", None)
        inputs.pop("cmd", None)
        for k in self._VAVA_EXTRA_KEYS:
            inputs.pop(k, None)
        return inputs

    def create_optimizer(self):
        opt = super().create_optimizer()
        if os.getenv("EMU3_NPU_FUSED_ADAMW") == "1" and _device_type == "npu":
            from torch_npu.optim import NpuFusedAdamW
            fused_opt = NpuFusedAdamW(
                self.model.parameters(),
                lr=self.args.learning_rate,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon,
                weight_decay=self.args.weight_decay,
            )
            print(f"[NPU] Optimizer replaced: {type(opt).__name__} -> NpuFusedAdamW")
            return fused_opt
        print(f"[NPU] Optimizer: {type(opt).__name__} (NpuFusedAdamW disabled)")
        return opt

    def training_step(self, model: torch.nn.Module, inputs: dict) -> torch.Tensor:
        # Data hash logging -- compute BEFORE forward (the model can mutate inputs)
        if self._hash_logfile is not None:
            step = self.state.global_step
            batch_hash = compute_batch_hash(inputs)
            record = {'step': step, 'hash': batch_hash}
            self._hash_logfile.write(json.dumps(record) + '\n')
            self._hash_logfile.flush()  # survive crashes

        # Pop the index first, since it's not a model input.
        indices = inputs.pop("index", None)
        # Pop VAVA-only keys that the model forward doesn't accept
        _DP()
        self._strip_non_model_keys(inputs)
        # Count non-padding tokens in this batch for TPS logging.
        # Use input_ids.numel() rather than attention_mask.sum() because TPS
        # is a compute-cost metric: padding tokens still consume FLOPs and
        # memory even though they're masked from the loss.
        ids = inputs.get("input_ids")
        if ids is not None:
            self._tokens_since_last_log += int(ids.numel())

        # HBM: reset peak before this step, then snapshot
        if hasattr(self, '_hbm') and self._hbm.enabled:
            self._hbm.reset_peak()
            self._hbm.snapshot(f"step{self.state.global_step}_start")
        loss = super().training_step(model, inputs)
        # HBM snapshot after compute
        if hasattr(self, '_hbm') and self._hbm.enabled:
            self._hbm.snapshot(f"step{self.state.global_step}_end")
            # 池内 block 尺寸: 仅 step1 详打(确立池结构)+step2 验稳态, 其余不采
            gs = self.state.global_step
            if gs == 1:
                hbm_pool_snapshot(f"step{gs}_end", detail=True)
            elif gs == 2:
                hbm_pool_snapshot(f"step{gs}_end", detail=False)

        # ponytail: flush device stream so DeepSpeed get_global_grad_norm()
        # returns the actual gradient (not 0.0) on all platforms. Without this,
        # CUDA reports 3 zero-grad_norm steps vs NPU's 2 due to async allreduce.
        if self.state.global_step < 5:
            device_synchronize()

        # Only proceed with logging if we have indices and are in training mode
        # DRIVEVLA_SKIP_INDICES_GATHER=1: 跳过跨 rank all_gather_object(indices), 仅 rank0 用本地 indices。
        # 诊断用: 该 host 侧 object gather (logging_steps=1 每步触发) 可能放大 AR 跨 rank 不均衡。
        _skip_gather = os.environ.get('DRIVEVLA_SKIP_INDICES_GATHER', '0') == '1'
        if indices is not None and self.is_in_train and self.state.global_step % self.args.logging_steps == 0 and not getattr(self.args, "skip_inference", False):
            if dist.is_initialized() and not _skip_gather:
                # 🔥 CRITICAL: ALL processes must participate in this collective operation
                gathered_indices_list = [None] * dist.get_world_size()
                dist.all_gather_object(gathered_indices_list, indices.cpu().tolist())

                # Only the main process will log the consolidated data
                if self.state.is_world_process_zero:
                    # Flatten the list of lists into a single list
                    consolidated_indices = [item for sublist in gathered_indices_list for item in sublist]
                    # Put the data into the queue for the logging thread to process.
                    self.log_queue.put((self.state.global_step, consolidated_indices))
            else:
                # Non-distributed case (或 SKIP_INDICES_GATHER=1): only main process logs
                if self.state.is_world_process_zero:
                    consolidated_indices = indices.cpu().tolist()
                    self.log_queue.put((self.state.global_step, consolidated_indices))

        return loss

    def compute_loss(self, model, inputs, return_outputs=False):
        """Strip non-model keys before model(**inputs) — mirrors training_step.

        Without this, evaluation (which calls compute_loss → model(**inputs) via
        prediction_step) crashes with ``unexpected keyword argument 'pre_action'``
        when the dataset adds VAVA / AR auxiliary keys.
        """
        self._strip_non_model_keys(inputs)
        # GC_DIAG: start saved_tensors tracking before forward
        _DP()
        # FLOPs: reset before forward, read after forward (before backward)
        if hasattr(self, '_flops') and self._flops.enabled:
            self._flops.reset()
        _cal = os.environ.get("DRIVEVLA_FLOP_CALIBRATE", "0") == "1"
        if _cal and hasattr(self, "_flops") and self._flops.enabled:
            from torch.utils.flop_counter import FlopCounterMode as _FCM
            _fcm = _FCM(display=False)
            _fcm.__enter__()
            loss = super().compute_loss(model, inputs, return_outputs=return_outputs)
            _fcm.__exit__(None, None, None)
            _hf = self._flops.forward_flops_trainable
            _ft = _fcm.get_total_flops()
            _r = _hf / _ft if _ft > 0 else 0
            print(f"[CALIB] hook={_hf:.3e} FCM={_ft:.3e} ratio={_r:.3f}")
        else:
            loss = super().compute_loss(model, inputs, return_outputs=return_outputs)
        if hasattr(self, "_flops") and self._flops.enabled:
            _ids = inputs.get("input_ids")
            _tps = int(_ids.numel()) if _ids is not None else 0
            _labels = inputs.get("labels")
            _ln = int(_labels[..., 1:].numel()) if _labels is not None else None
            self._flops.add_extra_flops(self.model.config, _tps, _ln)
        _DQ()
        if hasattr(self, '_flops') and self._flops.enabled:
            self._last_flops = self._flops.model_training_flops
        return loss

    def __del__(self):
        # Gracefully shut down the logging thread
        if self.state.is_world_process_zero and hasattr(self, 'log_queue') and self.log_queue is not None:
            # Signal the logging thread to terminate
            self.log_queue.put(None)
            # Wait for the logging thread to finish its work
            self.logging_thread.join()


class _FixedRepeatSampler(torch.utils.data.Sampler):
    """固定范围循环 sampler: 取前 ``fixed_n`` 个样本循环, 产出 ``total`` 个索引。

    用于数据确定性测试: 绕过 ``accelerator.prepare`` 的 DDP 分片 (见
    ``WeightedSamplerTrainer.get_train_dataloader``), 使每个 rank 每个 step 拿到**同一批
    固定样本**。当 ``fixed_n == per_device_train_batch_size`` 时, 每个 step 恰好是
    一整轮 ``range(fixed_n)``, 因此 step 间与 rank 间数据完全恒定 —— 消除数据/计算/
    通信量波动, 使线性度对比 (1→2→4 节点) 与快慢卡分析只隔离通信开销。

    - ``__getitem__(index)`` 需是 index 的纯函数 (``use_flip=False`` 默认即满足),
      否则同 index 仍可能产出不同输出。
    - 非 invasive: 仅在 ``DRIVEVLA_DET_FIXED_RANGE`` 显式启用时构造, 不影响默认数据路径。
    """

    def __init__(self, data_source, fixed_n: int, total: int):
        self.data_source = data_source
        self.fixed_n = max(1, int(fixed_n))
        self.total = int(total)
        # 每次 __iter__ 重建 cycle, 保证多次 epoch 一致 (确定性)
        self._base = list(range(min(self.fixed_n, len(data_source))))

    def __iter__(self):
        return itertools.islice(itertools.cycle(self._base), self.total)

    def __len__(self):
        return self.total


class WeightedSamplerTrainer(Trainer):
    def get_train_dataloader(self):
        # 从 train_dataset 中获取 sample_weights
        # NPU does not support float64; use float32 everywhere
        sample_weights = torch.tensor(
            self.train_dataset.sample_weights, dtype=torch.float32
        )
        # 用 sample_weights 构建 WeightedRandomSampler
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )

        return DataLoader(
            self.train_dataset,
            batch_size=self.args.train_batch_size,
            sampler=sampler,
            collate_fn=self.data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )

    def compute_loss(self, model, inputs, return_outputs=False):
        """Strip non-model keys before model(**inputs).

        Same as LoggingTrainer.compute_loss: VAVA/AR datasets add pre_action,
        cmd, token, etc. that Emu3MoE.forward() doesn't accept.
        """
        inputs.pop("index", None)
        inputs.pop("cmd", None)
        for k in ({"pre_action", "token", "vlm_input_ids", "vlm_attention_mask",
                   "vlm_labels", "action_input_ids"}):
            inputs.pop(k, None)
        return super().compute_loss(model, inputs, return_outputs=return_outputs)


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="BAAI/Emu3-Gen")
    model_config_path: Optional[str] = field(default="pretrain/Emu3-Base")

@dataclass
class DataArguments:
    data_path: Optional[str] = field(default=None)
    null_prompt_prob: float = field(default=0.05)
    apply_loss_on_only_vision: bool = field(default=True)
    apply_loss_on_only_text: bool = field(default=False)
    apply_loss_on_only_action: bool = field(default=False) 
    ignore_index: int = field(default=-100)
    visual_token_pattern: str = field(default="<|visual token {token_id:0>6d}|>")
    codebook_size: Optional[int] = field(default=32768)
    frames: int = field(default=4)
    VL: bool = field(default=False)
    actions: bool = field(default=False)
    actions_format: str = field(default="openvla")
    action_frames: int = field(default=8)
    use_gripper: bool = field(default=False)
    action_tokenizer_path: Optional[str] = field(default=None)
    video_format: str = field(default=None)
    random_frame_sampling: bool = field(default=True)
    raw_image: bool = field(default=False)
    post_training: bool = field(default=False)
    datasets_weight: bool = field(default=False)
    without_text: bool = field(default=False)
    real_robot: bool = field(default=False)
    driving: bool = field(default=False)
    use_previous_actions: bool = field(default=False)
    use_flip: bool = field(default=False)
    cur_frame_idx: int = field(default=3)
    data_type: str = field(default="navsim") 
    vq_root: str = field(default="/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/data/nuplan/processed_data/vq_codes")
    pre_action_frames: int = field(default=3)
    resolution: str = field(default="36,64")
    action_hz: float = field(default=2)
    va_pair_num: int = field(default=6)
    
@dataclass
class TrainingArguments(tf.TrainingArguments):
    report_to: List[str] = field(default_factory=list)
    remove_unused_columns: bool = field(default=False)
    min_learning_rate: Optional[float] = field(default=None)
    attn_type: Optional[str] = field(default=None)  # None → auto: fa2 on CUDA (fallback sdpa), sdpa on NPU/CPU
    image_area: Optional[int] = field(default=None)
    max_position_embeddings: Optional[int] = field(default=None)
    from_scratch: bool = field(default=False)
    dataloader_num_workers: Optional[int] = field(default=0)
    dataloader_shuffle: bool = field(default=True)  # False → deterministic data order (NPU/GPU alignment)
    evaluation_strategy: str = field(default="steps")  # or "epoch"
    eval_steps: Optional[int] = field(default=1000)     # 每 1000 step 验证一次
    per_device_eval_batch_size: Optional[int] = field(default=1)
    eval_accumulation_steps: Optional[int] = field(default=1)
    save_on_each_node: bool = field(default=False)  # 只在主节点保存
    save_only_model: bool = field(default=False)
    deterministic: bool = field(default=False)  # enable strict reproducibility for NPU vs GPU debugging
    log_data_hash: bool = field(default=False)  # log SHA256 hash per batch for cross-platform data verification
    log_submodule_time: bool = field(default=False)  # log per-submodule forward times for profiling
    log_grad_clip: bool = field(default=False)  # log pre/post gradient-clip norms to verify --max_grad_norm takes effect
    npu_profiling: bool = field(default=False)  # wrap the train loop with torch_npu.profiler (NPU only)
    npu_profiler_level: int = field(default=0)  # 0=NPU only, 1=CPU+NPU + record_shapes + ProfilerLevel.Level1
    no_save_weights: bool = field(default=False)  # skip final save_state/save_model (smoke runs) — save_strategy=no must also be set

def load_model(model_args, model_config, training_args):
    """
    Load model based on whether to train from scratch or fine-tune from a pre-trained model.
    """
    # FA2 is CUDA-only and must be explicitly requested. On non-CUDA an explicit
    # fa2 is an error (no silent fallback); on CUDA we fall back to sdpa if
    # flash-attn isn't installed.
    attn_impl = training_args.attn_type
    if attn_impl in ("fa2", "flash_attention_2"):
        if _device_type != "cuda":
            raise ValueError(
                f"attn_type='{attn_impl}' is CUDA-only (got device={_device_type}); "
                f"use attn_type='sdpa' (the NPU/CPU default)."
            )
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            attn_impl = "sdpa"
            print("[Device] flash-attn not installed — falling back to sdpa")

    # Map CLI shorthand to the HF/model implementation name — Emu3's attention
    # classes key on "flash_attention_2", not "fa2".
    attn_impl = {"fa2": "flash_attention_2"}.get(attn_impl, attn_impl)
    print(f"[Device] attention implementation: {attn_impl}")

    if training_args.from_scratch:
        model_config.torch_dtype = torch.bfloat16 if training_args.bf16 else None
        model_config.attn_implementation = attn_impl
        model = Emu3MoE(config=model_config)
    else:
        # Suppress DeepSpeed auto-init during model loading — the Trainer
        # will wrap the model with DeepSpeed later.  Without this, ZeRO-3's
        # batch-size assertion fires before the Trainer can set the values.
        _ds_env = os.environ.pop("DS_CONFIG", None)
        _cf_env = os.environ.pop("CONFIG_FILE", None)
        try:
            _load_attn_impl = attn_impl
            if attn_impl == "npu_fusion":
                _load_attn_impl = "sdpa"  # load with sdpa, swap after
            model = Emu3MoE.from_pretrained(
                model_args.model_name_or_path,
                config=model_config,
                attn_implementation=_load_attn_impl,
                torch_dtype=torch.bfloat16 if training_args.bf16 else None,
            )
        finally:
            if _ds_env is not None:
                os.environ["DS_CONFIG"] = _ds_env
            if _cf_env is not None:
                os.environ["CONFIG_FILE"] = _cf_env

    # NPU: monkey-patch self_attn.forward with npu_flash_attn_func
    if _device_type == "npu" and attn_impl == "npu_fusion":
        from emu3.mllm.npu_flash_attention import npu_flash_attn_func
        from emu3.mllm.modeling_emu3 import apply_rotary_pos_emb
        # EMU3_ATTN_BSH=1: native-BSH attention pipeline. q/k/v stay [B,S,H,D]
        # contiguous (no .transpose(1,2)), RoPE broadcast via unsqueeze_dim=2,
        # FA called with 3D "BSH" inputs ([B,S,H*D], head_dim passed explicitly),
        # output [B,S,H*D] feeds o_proj directly. Removes every layout transpose
        # in the chain (the non-contiguous BSND path pays ~5 TransposeAiCore
        # kernels/layer-pass inside the ACL ops: rotary / FA fwd / FA bwd /
        # contiguous / inplace-copy, ~67ms/step kernel-time nominal — see
        # scripts_analysis/probe_attn_layout.py, bsh pipeline: Transpose n=0).
        _attn_bsh = os.environ.get("EMU3_ATTN_BSH", "0") == "1"

        def _npu_fusion_forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None, output_attentions=False, use_cache=False):
            bsz, q_len, _ = hidden_states.size()
            query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            kv_seq_len = key_states.shape[-2]
            cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos.to(query_states.dtype), sin.to(key_states.dtype), position_ids)
            # Convert BNSD to BSND for npu_flash_attn_func (native GQA: no repeat_kv needed)
            query_states = query_states.transpose(1, 2)
            key_states = key_states.transpose(1, 2)
            value_states = value_states.transpose(1, 2)
            scale = 1.0 / (self.head_dim ** 0.5)
            attn_output = npu_flash_attn_func(
                query_states, key_states, value_states,
                dropout_p=self.attention_dropout if self.training else 0.0,
                softmax_scale=scale, causal=True)
            attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)
            attn_output = self.o_proj(attn_output)
            return attn_output, None, past_key_value

        def _npu_fusion_forward_bsh(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None, output_attentions=False, use_cache=False):
            bsz, q_len, _ = hidden_states.size()
            # [B,S,H,D] contiguous views of the projection outputs — no transpose.
            query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
            key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
            value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
            kv_seq_len = key_states.shape[1]  # BSHD: seq sits on dim 1
            cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
            query_states, key_states = apply_rotary_pos_emb(
                query_states, key_states, cos.to(query_states.dtype), sin.to(key_states.dtype),
                position_ids, unsqueeze_dim=2)
            # Flatten back to [B,S,H*D] (zero-copy view; RoPE output of a
            # contiguous input stays contiguous — reshape fallback is a guard).
            query_states = query_states.view(bsz, q_len, -1) if query_states.is_contiguous() else query_states.reshape(bsz, q_len, -1)
            key_states = key_states.view(bsz, q_len, -1) if key_states.is_contiguous() else key_states.reshape(bsz, q_len, -1)
            value_states = value_states.reshape(bsz, q_len, -1)
            scale = 1.0 / (self.head_dim ** 0.5)
            attn_output = npu_flash_attn_func(
                query_states, key_states, value_states,
                dropout_p=self.attention_dropout if self.training else 0.0,
                softmax_scale=scale, causal=True, head_dim=self.head_dim)
            attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)
            attn_output = self.o_proj(attn_output)
            return attn_output, None, past_key_value

        _attn_fwd = _npu_fusion_forward_bsh if _attn_bsh else _npu_fusion_forward
        import types
        for layer in model.model.layers:
            layer.self_attn.forward = types.MethodType(_attn_fwd, layer.self_attn)
        print(f"[NPU] Monkey-patched to npu_fusion attention (via npu_flash_attn_func, "
              f"layout={'BSH' if _attn_bsh else 'BSND'})")

    # Training best-practices:
    #   1. Disable KV cache — wasteful during training (no generation),
    #      saves ~2 GiB of peak memory.
    #   2. Gradient checkpointing is handled by the Trainer via the
    #      --gradient_checkpointing flag, but we keep use_cache=False
    #      regardless so the model doesn't allocate unused KV buffers.
    model.config.use_cache = False

    # ===== torch.compile (NPU backend) — opt-in via env =====
    # torch.compile fuses adjacent small ops (Add/Cast/TensorMove/elementwise chains)
    # into larger execution units, cutting kernel-launch + memory-traffic overhead
    # that the prof identified as ~6% of the compute stream. NPU backend "npu"
    # (torch_npu registered) and "npugraphs" (cudagraphs-equivalent) are available.
    # GC compatibility: use_reentrant=False checkpoint forwards are themselves
    # re-run in backward; compiling the layer forward accelerates BOTH the original
    # forward and the recompute. DeepSpeed ZeRO-2 wraps parameters but the module
    # call graph is still compilable.
    # Risks: custom autograd.Function (_FusedAddRMSNorm), monkey-patched attn,
    # dynamic shapes (variable seq len). Mode="default" is safest; "reduce-overhead"
    # uses cudagraphs (npugraphs) which needs static shapes.
    _tc_mode = os.environ.get('EMU3_TORCH_COMPILE', '0')  # 0=off, default, reduce-overhead
    if _tc_mode != '0':
        # Compile the decoder backbone ONLY (model.model), not lm_head/CE — the
        # fused chunked CE uses aten.amax.default which the NPU ge backend doesn't
        # convert (NotImplementedError). The backbone holds the Add/Cast/elementwise
        # chains + the GC-recompute path that fusion accelerates. lm_head/CE/action
        # heads stay eager. GC(use_reentrant=False) re-runs the layer forward in
        # backward, so compiling the layer accelerates both fwd and recompute.
        _tc_backend = os.environ.get('EMU3_TORCH_COMPILE_BACKEND', 'npu')
        _tc_kwargs = {}
        if _tc_mode in ('default', 'reduce-overhead', 'max-autotune'):
            _tc_kwargs['mode'] = _tc_mode
        try:
            # Compile the transformer trunk; leave lm_head / action heads eager.
            _backbone = getattr(model, 'model', None) or model
            # Emu3MoE: model.model is the Emu3Model trunk (layers + embed + final norm).
            _compiled_backbone = torch.compile(_backbone, backend=_tc_backend, **_tc_kwargs)
            if getattr(model, 'model', None) is not None:
                model.model = _compiled_backbone
            print(f"[COMPILE] torch.compile enabled: backend={_tc_backend} mode={_tc_kwargs.get('mode','default')} "
                  f"scope=model.model (backbone only, lm_head/CE eager)")
        except Exception as e:
            print(f"[COMPILE] torch.compile FAILED ({type(e).__name__}): {e}")
    # ===== End =====

    return model

def get_dataset(data_args, tokenizer):
    """
    Initialize and return the training dataset.
    """
    if data_args.post_training:
        return Emu3WorldModelDataset(data_args, tokenizer=tokenizer)
    elif data_args.real_robot:
        return Emu3RealRobotDataset(data_args, tokenizer=tokenizer)
    elif data_args.driving:
        return Emu3DrivingDataset(data_args, tokenizer=tokenizer)
    return Emu3SFTDataset(data_args, tokenizer=tokenizer)

def get_dataset_split(data_args, tokenizer):
    if data_args.data_type == "navsim_vava":
        full_dataset = Emu3DrivingVAVADataset(data_args, tokenizer=tokenizer)
    elif data_args.data_type == "nuplan_6va":
        full_dataset = Emu3DrivingNuplan6VADataset(data_args, tokenizer=tokenizer)
    else:
        full_dataset = Emu3DrivingDataset(data_args, tokenizer=tokenizer)
        
    split = full_dataset.train_test_split(test_size=0.05, seed=42)
    return split["train"], split["test"]

def update_configs(model_config, args, fields):
    cross_update = lambda a, b, field_name: (
        setattr(b, field_name, getattr(a, field_name))
        if getattr(b, field_name, None) is None else
        setattr(a, field_name, getattr(b, field_name))
    )

    for f in fields:
        cross_update(model_config, args, f)

def set_reproducibility(seed: int, deterministic: bool = True):
    """Strict reproducibility setup for cross-platform (NPU vs GPU) comparison.

    Mirrors the msprobe.pytorch.seed_all() approach — see
    https://gitcode.com/Ascend/msprobe/blob/master/docs/zh/best_practices/train_debug_guide.md
    """
    # Python-level hash seed — must be set BEFORE any dict/set operations
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device_manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if _device_type == "cuda":
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            # NCCL deterministic communication (GPU)
            os.environ.setdefault("NCCL_DETERMINISTIC", "TRUE")
            os.environ.setdefault("NCCL_CROSS_NIC", "1")
        # HCCL (NPU) deterministic communication
        os.environ.setdefault("HCCL_DETERMINISTIC", "TRUE")
        # NPU non-saturation mode: ensure overflow → Inf/NaN (matches GPU default)
        os.environ.setdefault("INF_NAN_MODE_ENABLE", "1")

    return seed  # useful for callers to chain


def disable_model_dropout(model: torch.nn.Module) -> None:
    """Disable all dropout layers in the model for deterministic precision comparison.

    Walks the module tree and sets p=0 on every Dropout/DropoutNd instance.
    Mirrors msprobe.pytorch.seed_all(rm_dropout=True) behavior.
    """
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            module.p = 0.0
            print(f"[Reproducibility] Dropout disabled: {name}")


def compute_batch_hash(inputs):
    """Compute a deterministic SHA256 hash of a batch for cross-platform comparison.

    Each tensor is converted float32 -> CPU numpy -> tobytes() for bit-identical
    hashing across NPU and GPU platforms.
    """
    h = hashlib.sha256()
    for key in sorted(inputs.keys()):
        val = inputs[key]
        h.update(key.encode())
        if isinstance(val, torch.Tensor):
            h.update(val.detach().float().cpu().numpy().tobytes())
        elif val is None:
            h.update(b"<NONE>")
        elif isinstance(val, (list, tuple)):
            for v in val:
                if isinstance(v, torch.Tensor):
                    h.update(v.detach().float().cpu().numpy().tobytes())
                else:
                    h.update(str(v).encode())
        else:
            h.update(str(val).encode())
    return h.hexdigest()


def train():
    """
    Main function to train the model.
    """
    # Parse arguments
    parser = tf.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    print(f"[Device] detected: {_device_type}")

    # Auto-resolve attention implementation: FA2 on CUDA (fallback to sdpa in
    # load_model if flash-attn is missing), SDPA on NPU/CPU. An explicit fa2 on
    # NPU errors loudly — no silent fallback. "auto" covers DEVICE=auto shells
    # that defer resolution to the real device.
    if training_args.attn_type in (None, "auto"):
        training_args.attn_type = "fa2" if _device_type == "cuda" else "sdpa"
        print(f"[Device] attn_type auto → {training_args.attn_type}")

    # Strict reproducibility for cross-platform (NPU vs GPU) comparison
    if training_args.deterministic:
        set_reproducibility(training_args.seed, deterministic=True)
        print(f"[Reproducibility] enabled (seed={training_args.seed})")

    # Handle resolution parameter conversion from string to tuple
    if isinstance(data_args.resolution, str):
        print(f"Converting resolution from string '{data_args.resolution}' to tuple")
        data_args.resolution = tuple(map(int, data_args.resolution.split(',')))
        print(f"Resolution after conversion: {data_args.resolution}")

    # Set environment variable for WANDB logging
    os.environ["WANDB_DIR"] = osp.join(training_args.output_dir, "wandb")

    # Load model configuration and tokenizer
    model_config = Emu3MoEConfig.from_pretrained(model_args.model_config_path)
    update_configs(model_config, training_args, ["image_area", "max_position_embeddings"])
    model_config.log_submodule_time = training_args.log_submodule_time
    if training_args.min_learning_rate is not None:
        training_args.lr_scheduler_kwargs["min_lr"] = training_args.min_learning_rate
    tokenizer = Emu3Tokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.max_position_embeddings,
        padding_side="right",
        use_fast=False,
    )

    # Initialize model
    hbm_trace("before_load_model")
    model = load_model(model_args, model_config, training_args)
    hbm_trace("after_load_model")

    if training_args.deterministic:
        disable_model_dropout(model)

    # Initialize dataset
    train_dataset, eval_dataset = get_dataset_split(data_args, tokenizer)
    # train_dataset = get_dataset(data_args, tokenizer)

    if data_args.datasets_weight:
        trainer = WeightedSamplerTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset, 
            tokenizer=tokenizer,
        )
    else:
        # Setup Trainer
        trainer = LoggingTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,  # ✅ 加上这个
            tokenizer=tokenizer,
        )

    hbm_trace("after_trainer_init")

    # ── odd/even optimizer-step CPU-stall diagnosis (env-gated, rank0-only) ──
    # 奇偶707ms 100%在optimizer-step gap (allReduce末→weight allGather), NPU空转(free)等CPU.
    # 本块在rank0用wallclock计时ZeroOptimizer.step的各子阶段, 定位奇数步哪个子op暴涨:
    #   norm=scaled_global_norm, adam=_optimizer_step(每组1次), ag=all_gather_dp_groups,
    #   rest=flatten/clip/copy (inline, = step_total - norm - sum(adam) - ag).
    # 用法: DRIVEVLA_OPTSTEP_TIME=1 启动; 输出 [OPTSTEP] s{step} norm=.. adam=.. ag=.. rest=.. tot=..
    if os.environ.get('DRIVEVLA_OPTSTEP_TIME', '0') == '1' and _device_type == "npu":
        import time as _otime, types as _otypes
        from deepspeed.runtime.zero import stage_1_and_2 as _zmod
        _eng = getattr(trainer, "deepspeed", None) or getattr(trainer, "model_wrapped", None)
        _zo = getattr(_eng, "optimizer", None)
        _is_r0 = (not dist.is_initialized()) or dist.get_rank() == 0
        if _zo is not None and _is_r0:
            _acc = {"norm": 0.0, "adam": 0.0, "ag": 0.0}

            def _wrap_method(obj, attr, acc_key):
                _orig = getattr(obj, attr)  # bound method (self captured)
                def _w(*a, **kw):
                    _t0 = _otime.time()
                    _r = _orig(*a, **kw)
                    _acc[acc_key] += _otime.time() - _t0
                    return _r
                setattr(obj, attr, _w)

            # instance methods (bound) — self captured via getattr
            _wrap_method(_zo, "scaled_global_norm", "norm")
            _wrap_method(_zo, "_optimizer_step", "adam")
            # module global function — step() references _zmod.all_gather_dp_groups
            _orig_ag = _zmod.all_gather_dp_groups
            def _ag_w(*a, **kw):
                _t0 = _otime.time()
                _r = _orig_ag(*a, **kw)
                _acc["ag"] += _otime.time() - _t0
                return _r
            _zmod.all_gather_dp_groups = _ag_w

            _orig_step = _zo.step  # bound method
            def _step_wrapped(closure=None):
                for k in _acc:
                    _acc[k] = 0.0
                _t0 = _otime.time()
                _r = _orig_step(closure=closure)
                _tot = _otime.time() - _t0
                try:
                    _gs = _eng.global_step
                except Exception:
                    _gs = "?"
                _rest = max(0.0, _tot - _acc["norm"] - _acc["adam"] - _acc["ag"])
                print(f"[OPTSTEP] s{_gs} norm={_acc['norm']*1e3:.0f}ms "
                      f"adam={_acc['adam']*1e3:.0f}ms ag={_acc['ag']*1e3:.0f}ms "
                      f"rest={_rest*1e3:.0f}ms tot={_tot*1e3:.0f}ms", flush=True)
                return _r
            _zo.step = _step_wrapped
            print("[OPTSTEP] optimizer-step sub-op timing enabled on rank0 "
                  "(norm/adam/ag/rest, ms). Watch for one sub-op bursting on odd steps.",
                  flush=True)

    # NPU-only profiling (opt-in via --npu_profiling). Trace dir under
    # output_dir so a run's traces live with the run.
    if training_args.npu_profiling:
        if _device_type == "npu":
            lvl = training_args.npu_profiler_level
            trace_dir = osp.join(osp.abspath(training_args.output_dir), "npu_profile" if lvl == 0 else f"npu_profile_level{lvl}")
            trainer.add_callback(NpuProfilerCallback.from_training_args(trace_dir, lvl, training_args))
            print(f"[NpuProfiler] torch_npu profiler level {lvl} active — traces → {trace_dir}")
        else:
            print(f"[NpuProfiler] --npu_profiling requires NPU (got {_device_type}) — ignored")

    # NPU Metrics: non-invasive mem/power monitoring
    # 已关闭: NpuMetricsCallback 每10步打印 mem_allocated/mem_reserved/max_reserved,
    # 虽为轻量快照(非 profiler profile_memory), 但为保持日志干净 + 隔离采集变量, 暂关闭。
    # 需要时取消下面注释即可恢复。
    # try:
    #     from npu_metrics_callback import NpuMetricsCallback
    #     trainer.add_callback(NpuMetricsCallback())
    # except ImportError:
    #     pass


    # 训练前显存碎片整理: init 阶段留下的碎片化缓存会让首步 kernel launch
    # (如 GatherElements) 偶发 OOM (errno 361001)。empty_cache+gc 归还显存留余量。
    device_synchronize()
    device_empty_cache()
    gc.collect()
    device_empty_cache()
    device_synchronize()
    if dist.is_initialized() and dist.get_rank() == 0:
        print("[MEM] 训练启动前显存清理完成 (empty_cache → gc → empty_cache → sync)")
    hbm_trace("after_mem_cleanup")

    # 预热默认组 HCCL communicator: overlap=false 时该 communicator 惰性初始化推迟到
    # step1（HBM 高且碎片化），此处 dummy all_gather 在 HBM 低点提前建好，避 step1 OOM。
    # DRIVEVLA_HCCL_PREHEAT=0 可关。
    if os.environ.get('DRIVEVLA_HCCL_PREHEAT', '1') != '0' and dist.is_initialized():
        _dev = training_args.device
        _warm = torch.zeros(1, device=_dev)
        _out = [torch.zeros(1, device=_dev) for _ in range(dist.get_world_size())]
        dist.all_gather(_out, _warm)
        dist.barrier()
        del _warm, _out
        device_empty_cache()
        if dist.get_rank() == 0:
            print("[HCCL] 默认组 communicator 预热完成 (dummy all_gather)")
    hbm_trace("after_hccl_preheat")

    hbm_trace("before_train", summary=True)
    hbm_pool_snapshot("before_train")

    # Check if resuming from checkpoint
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    # Save training state (always) and model weights (skipped for smoke runs)
    trainer.save_state()
    device_synchronize()
    if not training_args.no_save_weights:
        trainer.save_model(training_args.output_dir)

if __name__ == "__main__":
    gc.disable()  # kill GC-pause jitter in step timings; refcounting still frees memory
    train()
