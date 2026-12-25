"""Fused chunked lm_head + cross-entropy (1-pass online logsumexp + Liger backward).

Forward: single-pass online logsumexp over vocab chunks (running-max + rescaled
accumulator), dropping the zero-gradient max pass of the two-pass reference.
Backward: single recompute of per-chunk logits (Liger pattern) instead of
autograd's double recompute. Never materialises full [N,V] logits; saves only
hidden_states (3-D, unmodified) + scalar lse [N] for backward.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

# Fixed vocab chunk size. Larger → fewer per-chunk kernel launches; HBM cost
# scales linearly with cs (transient [N, cs] fp32). Numerically identical across sizes.
_DEFAULT_CHUNK_SIZE = 8192


def _resolve_chunk_size(V: int, chunk_size: int) -> int:
    if chunk_size <= 0 or chunk_size > V:
        return V
    return chunk_size


class FusedChunkedLinearCrossEntropy(torch.autograd.Function):
    """lm_head (F.linear over vocab chunks) + cross-entropy, fused, 1-pass.

    Never materialises the full [N, V] logits tensor. Backward uses a single
    recompute of per-chunk logits (Liger pattern).
    """

    @staticmethod
    def forward(ctx, hidden_states, lm_head_weight, labels,
                chunk_size=_DEFAULT_CHUNK_SIZE, ignore_index=-100, weight=None):
        # Keep hidden_states in its ORIGINAL shape; F.linear handles 3-D natively.
        orig_ndim = hidden_states.ndim
        if orig_ndim == 3:
            B, S, H = hidden_states.shape
            N = B * S
        else:
            N, H = hidden_states.shape
        V = lm_head_weight.shape[0]
        device = hidden_states.device
        cs = _resolve_chunk_size(V, chunk_size)

        # Single-pass online logsumexp: lse[m] = log(sum_v exp(logits[m,v] - max)) + max
        running_max = torch.full((N,), float("-inf"), device=device, dtype=torch.float32)
        running_lse = torch.zeros((N,), device=device, dtype=torch.float32)
        label_logit = torch.zeros((N,), device=device, dtype=torch.float32)

        for i in range(0, V, cs):
            chunk_w = lm_head_weight[i:i + cs]
            chunk_l = F.linear(hidden_states, chunk_w).reshape(N, -1)   # [N, c]
            chunk_l_f = chunk_l.float()

            chunk_max = chunk_l_f.amax(dim=-1)                          # [N]
            new_max = torch.maximum(running_max, chunk_max)
            running_lse = (running_lse * torch.exp(running_max - new_max)
                          + torch.exp(chunk_l_f - new_max.unsqueeze(-1)).sum(dim=-1))
            running_max = new_max

            # gather logit at each token's label position (vectorised, no host sync)
            local_idx = labels - i
            valid = (local_idx >= 0) & (local_idx < cs)
            safe_idx = local_idx.clamp(min=0, max=cs - 1)
            gathered = chunk_l_f.gather(1, safe_idx.unsqueeze(-1)).squeeze(-1)
            label_logit = torch.where(valid, gathered, label_logit)

        lse = running_lse.log() + running_max                            # [N]
        nll = lse - label_logit                                          # [N]

        if weight is not None:
            w = weight[labels.clamp(min=0)]
            w = torch.where(labels == ignore_index, torch.zeros_like(w), w)
            nll = nll * w

        mask = labels != ignore_index
        n_valid = mask.sum()
        if weight is not None:
            denom = torch.where(mask, w, torch.zeros_like(w)).sum().clamp(min=1).to(nll.dtype)
        else:
            denom = n_valid.clamp(min=1).to(nll.dtype)
        loss = torch.where(mask, nll, torch.zeros_like(nll)).sum() / denom

        # Save hidden_states (original shape) + lse; logits recomputed in backward.
        ctx.save_for_backward(hidden_states, lm_head_weight, labels, lse.detach())
        ctx.chunk_size = cs
        ctx.ignore_index = ignore_index
        ctx.denom = denom.detach()
        ctx.V = V
        ctx.orig_ndim = orig_ndim
        ctx.needs_weight_grad = lm_head_weight.requires_grad
        ctx.save_weight = weight.detach() if weight is not None else None
        ctx.mask = mask
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        hidden_states, lm_head_weight, labels, lse = ctx.saved_tensors
        cs = ctx.chunk_size
        ignore_index = ctx.ignore_index
        denom = ctx.denom
        V = ctx.V
        mask = ctx.mask
        weight = ctx.save_weight
        device = hidden_states.device
        dtype = hidden_states.dtype
        orig_ndim = ctx.orig_ndim

        if orig_ndim == 3:
            B, S, H = hidden_states.shape
            N = B * S
        else:
            N, H = hidden_states.shape

        go = grad_output / denom

        grad_hidden = torch.zeros_like(hidden_states) if hidden_states.requires_grad else None
        grad_weight = torch.zeros_like(lm_head_weight) if ctx.needs_weight_grad else None

        # Recompute per-chunk logits, grad_logits = (softmax - onehot) * scale.
        # All ops out-of-place: in-place on autograd tensors breaks NPU CANN
        # stream/version accounting (aclnnRmsNormGrad "dy==nullptr").
        hidden_2d = hidden_states.reshape(N, H)
        arange = torch.arange(N, device=device)
        for i in range(0, V, cs):
            chunk_w = lm_head_weight[i:i + cs]
            chunk_l = F.linear(hidden_states, chunk_w).reshape(N, -1)   # [N, c]
            chunk_l_f = chunk_l.float()
            softmax = torch.exp(chunk_l_f - lse.unsqueeze(-1))         # [N, c]

            # subtract one-hot at label position, out-of-place
            local_idx = labels - i
            valid = (local_idx >= 0) & (local_idx < cs)
            safe_idx = local_idx.clamp(min=0, max=cs - 1)
            delta = torch.zeros_like(softmax)
            delta[arange, safe_idx] = -valid.to(delta.dtype)
            softmax = softmax + delta

            if weight is not None:
                w_tok = weight[labels.clamp(min=0)]
                w_tok = torch.where(labels == ignore_index, torch.zeros_like(w_tok), w_tok)
                scale = go * w_tok.unsqueeze(-1) * mask.unsqueeze(-1).to(softmax.dtype)
            else:
                scale = go * mask.unsqueeze(-1).to(softmax.dtype)
            grad_logits = (softmax * scale).to(dtype)                  # [N, c]

            # in-place add_ keeps accumulation on one tensor/stream (ZeRO-safe)
            if grad_hidden is not None:
                gh_chunk = F.linear(grad_logits, chunk_w.t()).reshape_as(grad_hidden)
                grad_hidden.add_(gh_chunk)
            if grad_weight is not None:
                grad_weight[i:i + cs] = grad_logits.t() @ hidden_2d

        return (grad_hidden, grad_weight, None, None, None, None)


def fused_chunked_linear_cross_entropy(hidden_states, lm_head_weight, labels,
                                       chunk_size=_DEFAULT_CHUNK_SIZE, ignore_index=-100, weight=None):
    """Public entry: FusedChunkedLinearCrossEntropy.apply(...)."""
    return FusedChunkedLinearCrossEntropy.apply(
        hidden_states, lm_head_weight, labels, chunk_size, ignore_index, weight)
