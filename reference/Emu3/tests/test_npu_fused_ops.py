"""Numerical-correctness tests for the Emu3 NPU fused ops.

Validates that each fused op (when the NPU kernel is available) produces output
numerically equal to the plain-PyTorch reference, and that every op cleanly
returns None (falling back to the caller's reference path) when the NPU kernel
is unavailable or the tensor is on CPU.

Run:
    python3 reference/Emu3/tests/test_npu_fused_ops.py
"""
from __future__ import annotations

import sys
import os
import math

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

# --- reference implementations (plain PyTorch) -----------------------------

def ref_rms_norm(x, weight, eps):
    input_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return (weight * x.to(input_dtype))


def ref_swiglu(gate, up):
    return (torch.nn.functional.silu(gate) * up)


def ref_rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def ref_rotary_mul(x, cos, sin):
    return (x * cos) + (ref_rotate_half(x) * sin)


def ref_add_rms_norm(x, residual, weight, eps):
    """out = RMSNorm(residual + x); x_back = residual + x."""
    x_back = residual + x
    input_dtype = x_back.dtype
    xb = x_back.to(torch.float32)
    variance = xb.pow(2).mean(-1, keepdim=True)
    xb = xb * torch.rsqrt(variance + eps)
    out = weight * xb.to(input_dtype)
    return out, x_back


def ref_chunked_ce(hidden, lm_head_weight, labels, ignore_index=-100):
    logits = torch.nn.functional.linear(hidden, lm_head_weight)
    N = logits.reshape(-1, logits.shape[-1]).shape[0]
    flat_logits = logits.reshape(N, -1).float()
    flat_labels = labels.reshape(-1)
    loss = torch.nn.functional.cross_entropy(flat_logits, flat_labels, ignore_index=ignore_index)
    return loss


# --- helpers ----------------------------------------------------------------

def _rel_error(a, b):
    a = a.float()
    b = b.float()
    denom = b.abs().clamp(min=1e-8)
    return ((a - b).abs() / denom).max().item()


def _device():
    return torch.device("npu") if hasattr(torch, "npu") and torch.npu.is_available() else torch.device("cpu")


PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        raise AssertionError(name)


# --- tests ------------------------------------------------------------------

def test_fallback_returns_none_on_cpu():
    """On a CPU tensor every fused op must return None (reference path)."""
    from emu3.mllm.npu_fused_ops import (
        fused_rms_norm, fused_swiglu, fused_rotary_mul, fused_add_rms_norm,
    )
    x = torch.randn(2, 8, 16)
    w = torch.ones(16)
    eps = 1e-6
    check("fused_rms_norm None on CPU", fused_rms_norm(x, w, eps) is None)
    check("fused_swiglu None on CPU", fused_swiglu(x, x) is None)
    check("fused_rotary_mul None on CPU", fused_rotary_mul(x, x, x) is None)
    check("fused_add_rms_norm None on CPU", fused_add_rms_norm(x, x, w, eps) is None)


def test_rms_norm():
    from emu3.mllm.npu_fused_ops import fused_rms_norm
    dev = _device()
    x = torch.randn(2, 8, 64, device=dev, dtype=torch.float32)
    w = torch.randn(64, device=dev, dtype=torch.float32)
    eps = 1e-6
    fused = fused_rms_norm(x, w, eps)
    if fused is None:
        print(f"[SKIP] fused_rms_norm (no NPU kernel)")
        return
    ref = ref_rms_norm(x, w, eps)
    rel = _rel_error(fused, ref)
    check("fused_rms_norm matches reference", rel < 1e-5, f"rel_err={rel:.2e}")


def test_swiglu():
    from emu3.mllm.npu_fused_ops import fused_swiglu
    dev = _device()
    gate = torch.randn(2, 8, 64, device=dev, dtype=torch.float32)
    up = torch.randn(2, 8, 64, device=dev, dtype=torch.float32)
    fused = fused_swiglu(gate, up)
    if fused is None:
        print(f"[SKIP] fused_swiglu (no NPU kernel)")
        return
    ref = ref_swiglu(gate, up)
    rel = _rel_error(fused, ref)
    check("fused_swiglu matches reference", rel < 1e-5, f"rel_err={rel:.2e}")


def test_rotary_mul():
    from emu3.mllm.npu_fused_ops import fused_rotary_mul
    dev = _device()
    head_dim = 64
    x = torch.randn(2, 4, 8, head_dim, device=dev, dtype=torch.float32)
    cos = torch.randn(2, 4, 1, head_dim, device=dev, dtype=torch.float32)
    sin = torch.randn(2, 4, 1, head_dim, device=dev, dtype=torch.float32)
    fused = fused_rotary_mul(x, cos, sin)
    if fused is None:
        print(f"[SKIP] fused_rotary_mul (no NPU kernel)")
        return
    ref = ref_rotary_mul(x, cos, sin)
    rel = _rel_error(fused, ref)
    check("fused_rotary_mul matches reference", rel < 1e-5, f"rel_err={rel:.2e}")


def test_add_rms_norm_forward():
    from emu3.mllm.npu_fused_ops import fused_add_rms_norm
    dev = _device()
    x = torch.randn(2, 8, 64, device=dev, dtype=torch.float32)
    residual = torch.randn(2, 8, 64, device=dev, dtype=torch.float32)
    w = torch.randn(64, device=dev, dtype=torch.float32)
    eps = 1e-6
    fused = fused_add_rms_norm(x, residual, w, eps)
    if fused is None:
        print(f"[SKIP] fused_add_rms_norm (no NPU kernel)")
        return
    out, x_back = fused
    ref_out, ref_x_back = ref_add_rms_norm(x, residual, w, eps)
    rel_out = _rel_error(out, ref_out)
    rel_xb = _rel_error(x_back, ref_x_back)
    check("fused_add_rms_norm out matches", rel_out < 1e-4, f"rel_err={rel_out:.2e}")
    check("fused_add_rms_norm x_back matches", rel_xb < 1e-5, f"rel_err={rel_xb:.2e}")


def test_add_rms_norm_backward():
    """Grad w.r.t. x must equal grad w.r.t. residual (x_back = x + residual)."""
    from emu3.mllm.npu_fused_ops import fused_add_rms_norm
    dev = _device()
    x = torch.randn(2, 8, 64, device=dev, dtype=torch.float32, requires_grad=True)
    residual = torch.randn(2, 8, 64, device=dev, dtype=torch.float32, requires_grad=True)
    w = torch.randn(64, device=dev, dtype=torch.float32, requires_grad=True)
    eps = 1e-6
    fused = fused_add_rms_norm(x, residual, w, eps)
    if fused is None:
        print(f"[SKIP] fused_add_rms_norm backward (no NPU kernel)")
        return
    out, x_back = fused
    # grad_output flows only through out (not x_back) for this grad check
    out.float().sum().backward()
    check("fused_add_rms_norm dx == dresidual",
          _rel_error(x.grad, residual.grad) < 1e-4,
          f"rel_err={_rel_error(x.grad, residual.grad):.2e}")
    check("fused_add_rms_norm dw is finite",
          bool(torch.isfinite(w.grad).all()),
          f"max|dw|={w.grad.abs().max().item():.4e}")


def test_chunked_ce_bit_faithful():
    """FusedChunkedLinearCrossEntropy loss vs F.cross_entropy must match closely."""
    from emu3.mllm.fused_chunked_ce import fused_chunked_linear_cross_entropy
    dev = _device()
    torch.manual_seed(42)
    N, H, V = 16, 64, 1000
    hidden = torch.randn(N, H, device=dev, dtype=torch.float32)
    lm_head_weight = torch.randn(V, H, device=dev, dtype=torch.float32)
    labels = torch.randint(0, V, (N,), device=dev)
    # reference (no chunking)
    ref_loss = ref_chunked_ce(hidden, lm_head_weight, labels)
    # fused (chunked)
    fused_loss = fused_chunked_linear_cross_entropy(hidden, lm_head_weight, labels, chunk_size=256)
    rel = abs(fused_loss.item() - ref_loss.item()) / abs(ref_loss.item())
    check("fused_chunked_ce loss matches F.cross_entropy", rel < 1e-5,
          f"fused={fused_loss.item():.6f} ref={ref_loss.item():.6f} rel={rel:.2e}")


def test_chunked_ce_ignore_index():
    from emu3.mllm.fused_chunked_ce import fused_chunked_linear_cross_entropy
    dev = _device()
    torch.manual_seed(7)
    N, H, V = 8, 32, 500
    hidden = torch.randn(N, H, device=dev, dtype=torch.float32)
    lm_head_weight = torch.randn(V, H, device=dev, dtype=torch.float32)
    labels = torch.randint(0, V, (N,), device=dev)
    labels[:3] = -100  # half ignored
    ref_loss = ref_chunked_ce(hidden, lm_head_weight, labels, ignore_index=-100)
    fused_loss = fused_chunked_linear_cross_entropy(hidden, lm_head_weight, labels, chunk_size=128, ignore_index=-100)
    rel = abs(fused_loss.item() - ref_loss.item()) / abs(ref_loss.item())
    check("fused_chunked_ce ignore_index matches", rel < 1e-5,
          f"fused={fused_loss.item():.6f} ref={ref_loss.item():.6f} rel={rel:.2e}")


def test_chunked_ce_grad_shape():
    """backward grad must keep the original hidden_states shape (3-D)."""
    from emu3.mllm.fused_chunked_ce import fused_chunked_linear_cross_entropy
    dev = _device()
    B, S, H, V = 2, 4, 16, 300
    hidden = torch.randn(B, S, H, device=dev, dtype=torch.float32, requires_grad=True)
    lm_head_weight = torch.randn(V, H, device=dev, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, V, (B * S,), device=dev)
    loss = fused_chunked_linear_cross_entropy(hidden, lm_head_weight, labels, chunk_size=100)
    loss.backward()
    check("fused_chunked_ce grad_hidden keeps 3-D shape", hidden.grad.shape == (B, S, H),
          f"got {tuple(hidden.grad.shape)}")
    check("fused_chunked_ce grad_weight shape", lm_head_weight.grad.shape == (V, H),
          f"got {tuple(lm_head_weight.grad.shape)}")


def main():
    print(f"device: {_device()}")
    tests = [
        test_fallback_returns_none_on_cpu,
        test_rms_norm,
        test_swiglu,
        test_rotary_mul,
        test_add_rms_norm_forward,
        test_add_rms_norm_backward,
        test_chunked_ce_bit_faithful,
        test_chunked_ce_ignore_index,
        test_chunked_ce_grad_shape,
    ]
    n = 0
    for t in tests:
        n += 1
        t()
    print(f"\n{PASS} all {n} tests passed")


if __name__ == "__main__":
    main()
