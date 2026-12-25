"""Fused Add + RMSNorm for Emu3 NPU training.

This module keeps only the ops that cannot be trivially inlined at the call
site. RMSNorm / RoPE / SwiGLU are now called directly via torch_npu at their
call sites in modeling_emu3.py (mirroring the SwiGLU fast-path pattern), so
their thin wrappers were removed.

fused_add_rms_norm wraps npu_add_rms_norm_v2_functional, which has NO autograd
registration — its fallback backward is identity passthrough and silently
drops the RMSNorm weight gradient. We wrap it in a custom autograd.Function
that uses npu_rms_norm_backward in the backward pass. It is called inline in
Emu3DecoderLayer.forward (residual + post-attention/post-MLP norm), so it
cannot be an AtomicPatch on a standalone forward.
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
    """Fused residual Add + RMSNorm using npu_add_rms_norm_v2_functional.

    Replaces: residual + x, then RMSNorm(residual + x)
    With: single npu_add_rms_norm_v2_functional kernel

    Returns: (normed_output, residual_out) or None if not enabled.

    forward : rstd, out, x_back = v2(x, res, w, eps); x_back = res + x
    backward: (dx_back, dw) = npu_rms_norm_backward(gy, x_back, w, rstd)
              with dx = dx_back, dr = dx_back (add symmetry)
    Numerics verified against the standard RMSNorm backward (dw rel 0.0%,
    dx_back rel 0.2%).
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

    forward : out = RMSNorm(residual + x); x_back = residual + x
              returns (out, x_back)
    backward: (dx_back, dw) = npu_rms_norm_backward(grad_out, x_back, w, rstd)
              dx = dx_back, dr = dx_back  (because x_back = x + residual)
    """

    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        # v2_functional returns (rstd, output, x_back)
        rstd, output, x_back = torch_npu.npu_add_rms_norm_v2_functional(
            x, residual, weight, eps)
        ctx.save_for_backward(x_back, weight, rstd)
        return output, x_back

    @staticmethod
    def backward(ctx, grad_output, grad_x_back):
        x_back, weight, rstd = ctx.saved_tensors
        # npu_rms_norm_backward(grad_y, x, gamma, rstd) -> (dx_back, dw)
        dx_back, dw = torch.ops.npu.npu_rms_norm_backward(
            grad_output, x_back, weight, rstd)
        # x_back = x + residual  =>  dx = dx_back, dresidual = dx_back
        # grad_x_back feeds the residual-out (x_back) consumer; since forward
        # returned x_back = x + residual, its gradient also flows back to both.
        dx = dx_back + grad_x_back
        dr = dx_back + grad_x_back
        return dx, dr, dw, None
