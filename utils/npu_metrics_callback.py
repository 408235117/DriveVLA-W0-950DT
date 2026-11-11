
# ===== NpuMetricsCallback: 非侵入式NPU显存/功耗采集 (通过TrainerCallback注入) =====
# 随--npu_profiling开关启用, 无需额外环境变量
# 方案A: 采集mem_allocated/mem_reserved对比(替代不兼容的_record_memory_history)
# 方案C: 打印各rank的ZeRO-2参数分片大小(在on_step_end首次调用时, 此时DeepSpeed已完成分片)

import os, time, json
import torch
import torch.distributed as dist
from transformers import TrainerCallback

class NpuMetricsCallback(TrainerCallback):
    """非侵入式NPU Metrics采集, 通过TrainerCallback注入, 不修改训练逻辑。"""

    _INTERVAL = 10

    def __init__(self):
        self._enabled = False
        self._step_count = 0
        self._log_dir = None
        self._log_file = None
        self._shard_logged = False

    def _get_npu_metrics(self):
        metrics = {}
        try:
            dev = torch.npu.current_device()
            metrics['device'] = dev
            metrics['mem_allocated_mb'] = round(torch.npu.memory_allocated(dev) / (1024**2), 1)
            metrics['mem_reserved_mb'] = round(torch.npu.memory_reserved(dev) / (1024**2), 1)
            metrics['max_mem_reserved_mb'] = round(torch.npu.max_memory_reserved(dev) / (1024**2), 1)
        except Exception:
            metrics['mem_allocated_mb'] = -1
            metrics['mem_reserved_mb'] = -1
            metrics['max_mem_reserved_mb'] = -1
        metrics['power_w'] = self._read_power()
        return metrics

    def _read_power(self):
        try:
            import torch_npu
            if hasattr(torch_npu.npu, 'get_device_power_info'):
                dev = torch.npu.current_device()
                return round(float(torch_npu.npu.get_device_power_info(dev)), 1)
        except Exception:
            pass
        try:
            import glob
            for path in glob.glob("/sys/class/hwmon/hwmon*/power*_input"):
                with open(path, "r") as f:
                    val = float(f.read().strip())
                    if val > 1000:
                        return round(val / 1000000.0, 1)
                    elif val > 0:
                        return round(val, 1)
        except Exception:
            pass
        try:
            import subprocess
            dev = torch.npu.current_device()
            result = subprocess.run(
                ["npu-smi", "info", "-t", "board", "-i", str(dev)],
                capture_output=True, text=True, timeout=5
            )
            for line in result.stdout.split('\n'):
                if 'Power' in line and 'W' in line:
                    parts = line.split(':')
                    if len(parts) >= 2:
                        val = parts[1].strip().replace('W', '').strip()
                        return round(float(val), 1)
        except Exception:
            pass
        return -1.0

    def on_train_begin(self, args, state, control, **kwargs):
        self._enabled = getattr(args, 'npu_profiling', False)
        if not self._enabled:
            return
        rank = dist.get_rank() if dist.is_initialized() else 0
        self._log_dir = os.path.join(args.output_dir, 'npu_metrics')
        os.makedirs(self._log_dir, exist_ok=True)
        self._log_file = os.path.join(self._log_dir, f'rank{rank}.jsonl')
        if rank == 0:
            print(f'[NpuMetrics] Enabled (via --npu_profiling), logging to {self._log_dir}/rank*.jsonl every {self._INTERVAL} steps')

    def _log_zero_shard_sizes(self, model, rank):
        """方案C: 打印各rank的ZeRO-2参数分片大小"""
        shard_info = []
        total_shard = 0
        total_full = 0
        for name, param in model.named_parameters():
            try:
                if hasattr(param, 'ds_numel') and param.ds_numel is not None:
                    ds_numel = param.ds_numel
                    full_numel = param.ds_full_numel if hasattr(param, 'ds_full_numel') else ds_numel
                    ds_status = getattr(param, 'ds_status', -1)
                    shard_bytes = ds_numel * param.element_size()
                    total_shard += shard_bytes
                    total_full += full_numel * param.element_size()
                    if ds_numel != full_numel:
                        shard_info.append({
                            'name': name,
                            'ds_numel': ds_numel,
                            'full_numel': full_numel,
                            'shard_mb': round(shard_bytes / (1024**2), 2),
                            'full_mb': round(full_numel * param.element_size() / (1024**2), 2),
                            'ds_status': ds_status,
                        })
            except Exception:
                pass

        shard_log = os.path.join(self._log_dir, f'rank{rank}_shard_sizes.json')
        with open(shard_log, 'w') as f:
            json.dump({
                'rank': rank,
                'total_shard_mb': round(total_shard / (1024**2), 1),
                'total_full_mb': round(total_full / (1024**2), 1),
                'partitioned_params': shard_info,
            }, f, indent=2)

        if dist.is_initialized() and dist.get_world_size() > 1:
            all_shards = [None] * dist.get_world_size()
            dist.all_gather_object(all_shards, {
                'rank': rank,
                'total_shard_mb': round(total_shard / (1024**2), 1),
                'total_full_mb': round(total_full / (1024**2), 1),
            })
            if rank == 0:
                print(f'\n[NpuMetrics] ZeRO-2 param shard sizes (plan C):')
                print(f"  {'Rank':>5} {'shard_mb':>12} {'full_mb':>12} {'ratio':>10}")
                for s in all_shards:
                    if s:
                        ratio = s['total_shard_mb'] / s['total_full_mb'] * 100 if s['total_full_mb'] > 0 else 0
                        print(f"  rank{s['rank']:>2}: {s['total_shard_mb']:>10.1f}MB {s['total_full_mb']:>10.1f}MB {ratio:>8.2f}%")
                shard_mbs = [(s['rank'], s['total_shard_mb']) for s in all_shards if s]
                if shard_mbs:
                    max_s = max(m[1] for m in shard_mbs)
                    min_s = min(m[1] for m in shard_mbs)
                    print(f"  shard diff: {max_s - min_s:.1f}MB (min={min_s:.1f}MB, max={max_s:.1f}MB)")
        else:
            print(f'[NpuMetrics] rank{rank}: shard={total_shard/(1024**2):.1f}MB, full={total_full/(1024**2):.1f}MB')

    def on_step_end(self, args, state, control, **kwargs):
        if not self._enabled:
            return
        self._step_count += 1
        if self._step_count % self._INTERVAL != 0:
            return

        rank = dist.get_rank() if dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist.is_initialized() else 1

        # 方案C: 首次采集时打印ZeRO-2分片大小(此时DeepSpeed已完成分片)
        if not self._shard_logged:
            self._shard_logged = True
            model = kwargs.get('model', None)
            if model is None:
                model = kwargs.get('trainer', None)
                if model is not None:
                    model = getattr(model, 'model', None)
            if model is not None:
                self._log_zero_shard_sizes(model, rank)

        local_metrics = self._get_npu_metrics()
        local_metrics['step'] = state.global_step
        local_metrics['rank'] = rank
        local_metrics['timestamp'] = time.time()

        if self._log_file:
            with open(self._log_file, 'a') as f:
                f.write(json.dumps(local_metrics) + '\n')

        if world_size > 1 and dist.is_initialized():
            all_metrics = [None] * world_size
            dist.all_gather_object(all_metrics, local_metrics)

            if rank == 0:
                mems = [(m['rank'], m['mem_reserved_mb']) for m in all_metrics if m]
                if mems:
                    max_mem = max(m[1] for m in mems)
                    min_mem = min(m[1] for m in mems)
                    mem_diff = max_mem - min_mem

                    allocs = [(m['rank'], m['mem_allocated_mb']) for m in all_metrics if m]
                    max_alloc = max(a[1] for a in allocs)
                    min_alloc = min(a[1] for a in allocs)
                    alloc_diff = max_alloc - min_alloc

                    powers = [(m['rank'], m['power_w']) for m in all_metrics if m and m['power_w'] > 0]

                    print(f"\n[NpuMetrics Step {state.global_step}] "
                          f"mem_allocated: min={min_alloc:.0f}MB max={max_alloc:.0f}MB diff={alloc_diff:.0f}MB | "
                          f"mem_reserved: min={min_mem:.0f}MB max={max_mem:.0f}MB diff={mem_diff:.0f}MB")
                    if powers:
                        min_p = min(p[1] for p in powers)
                        max_p = max(p[1] for p in powers)
                        print(f"  power: min={min_p:.1f}W max={max_p:.1f}W")
                    for m in all_metrics:
                        if m:
                            print(f"  rank{m['rank']:>2}: mem_alloc={m['mem_allocated_mb']:.0f}MB "
                                  f"mem_reserved={m['mem_reserved_mb']:.0f}MB "
                                  f"max_reserved={m['max_mem_reserved_mb']:.0f}MB "
                                  f"power={m['power_w']:.1f}W")
        else:
            print(f"[NpuMetrics Step {state.global_step}] rank{rank}: "
                  f"mem_alloc={local_metrics['mem_allocated_mb']:.0f}MB "
                  f"mem_reserved={local_metrics['mem_reserved_mb']:.0f}MB "
                  f"power={local_metrics['power_w']:.1f}W")

    def on_train_end(self, args, state, control, **kwargs):
        if not self._enabled:
            return
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0 and self._log_file:
            print(f'[NpuMetrics] Done, logs saved to {self._log_dir}/rank*.jsonl')

# ===== End NpuMetricsCallback =====
