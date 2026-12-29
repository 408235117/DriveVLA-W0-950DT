"""NpuFusedAdamW 的 ZeRO-2 陈旧梯度修复 wrapper。

问题: NpuFusedAdamW 首步 combine 后冻结 combined grad buffer; DeepSpeed ZeRO-2 每步重赋值
.grad 为新 tensor, 与别名断开导致读陈旧梯度发散。
方案: 首步捕获 grad slice(别名进 combined buffer), 后续每步把当前 .grad 原地 copy 回 slice 刷新,
不重新 alias(避免 NaN)。须用单 param group (model.parameters()), 多 group 下会 KeyError。
"""

import torch

try:
    from torch_npu.optim import NpuFusedAdamW as _NpuFusedAdamW
    _HAS_NPU_FUSED = True
except Exception:  # pragma: no cover
    _NpuFusedAdamW = None
    _HAS_NPU_FUSED = False


class NpuFusedAdamWZeRO2(_NpuFusedAdamW if _HAS_NPU_FUSED else object):
    """修复 ZeRO-2 陈旧梯度的 NpuFusedAdamW; 仅覆盖 step() 刷新 combined grad buffer。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._grad_slices = None  # id(param) -> 别名进 combined grad buffer 的 slice

    @torch.no_grad()
    def step(self, closure=None):
        if not self.is_params_grads_combined:
            super().step(closure)
            self._grad_slices = {id(p): p.grad
                                 for g in self.param_groups for p in g['params']
                                 if p.grad is not None}
            return
        slices = self._grad_slices
        for g in self.param_groups:
            for p in g['params']:
                sl = slices.get(id(p))
                if sl is not None and p.grad is not None and sl.shape == p.grad.shape:
                    sl.copy_(p.grad)
        super().step(closure)


__all__ = ["NpuFusedAdamWZeRO2", "_HAS_NPU_FUSED"]
