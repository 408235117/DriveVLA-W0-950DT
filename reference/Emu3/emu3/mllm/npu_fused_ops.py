"""Fused Add + RMSNorm for Emu3 NPU training.

fused_add_rms_norm wraps npu_add_rms_norm_v2_functional, which has no autograd
registration — its fallback backward silently drops the weight gradient. We wrap
it in a custom autograd.Function using npu_rms_norm_backward in backward.
"""
import torch
import os

try:
    import torch_npu
except ImportError:
    torch_npu = None

_NPU_ADD_RMSNORM = os.environ.get('EMU3_NPU_ADD_RMSNORM', '1') == '1'


def _npu_ready(op_name):
    if torch_npu is None or not hasattr(torch, "npu") or not torch.npu.is_available():
        return False
    return hasattr(torch_npu, op_name)


def _npu_tensor(x):
    """True only when x is a tensor resident on the NPU."""
    return torch.is_tensor(x) and x.device.type == "npu"


def fused_add_rms_norm(x, residual, weight, eps):
    """Fused residual Add + RMSNorm via npu_add_rms_norm_v2_functional.

    Returns (normed_output, residual_out), or None if not enabled.
    """
    try:
        import torch_npu
        if not _NPU_ADD_RMSNORM or \
           not _npu_tensor(x) or \
           not _npu_ready("npu_add_rms_norm_v2_functional") or \
           not hasattr(torch.ops.npu, "npu_rms_norm_backward"):
            return None
        return _FusedAddRMSNorm.apply(x, residual, weight, eps)
    except Exception as e:
        print(f"[NPU] fused_add_rms_norm failed: {e}")
        return None


class _FusedAddRMSNorm(torch.autograd.Function):
    """Differentiable fused Add + RMSNorm.

    forward: out = RMSNorm(residual + x); returns (out, x_back=residual+x).
    backward: npu_rms_norm_backward gives (dx_back, dw); dx=dr=dx_back+grad_x_back.
    """

    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        rstd, output, x_back = torch_npu.npu_add_rms_norm_v2_functional(
            x, residual, weight, eps)
        ctx.save_for_backward(x_back, weight, rstd)
        return output, x_back

    @staticmethod
    def backward(ctx, grad_output, grad_x_back):
        x_back, weight, rstd = ctx.saved_tensors
        dx_back, dw = torch.ops.npu.npu_rms_norm_backward(
            grad_output, x_back, weight, rstd)
        # x_back = x + residual  =>  dx = dr = dx_back + grad_x_back
        dx = dx_back + grad_x_back
        dr = dx_back + grad_x_back
        return dx, dr, dw, None
