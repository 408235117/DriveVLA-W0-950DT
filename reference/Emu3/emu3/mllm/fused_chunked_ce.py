"""Fused chunked lm_head + cross-entropy custom autograd operator.

A drop-in replacement for ``chunked_lm_head_cross_entropy`` that cuts the number
of lm_head matmuls per training step from ~3x to ~1.5x by:

  * Forward: single-pass online logsumexp over the vocab dimension
    (running-max + rescaled accumulator), instead of the original two-pass
    "find-global-max-then-lse" scan. The first pass computes ``running_max``
    purely for numerical stability of the exp(); its gradient w.r.t. the loss
    is mathematically zero (max is a stop-gradient for the lse), so dropping it
    is numerically faithful *and* removes ~1/3 of the lm_head matmuls.
  * Backward: a hand-written ``backward`` that recomputes the per-chunk logits
    exactly once (standard Liger-Kernel pattern), instead of letting autograd
    recompute them *twice* (once for the max pass, once for the lse pass of the
    two-pass forward) — i.e. autograd would otherwise redo the whole forward
    scan in backward.

Net: vocab is chunked (default 8192); peak intermediate stays [N, chunk]. Only
``hidden_states`` (kept in its original 3-D [B,S,H] form, ~335 MiB at
bs32/seq1280/H4096/bf16) + the scalar ``lse [N]`` are saved for backward — no
full [N,V] logits (~13 GiB), and ``lm_head_weight`` is saved by reference only
(it is a model parameter already resident in HBM, so this costs nothing extra).

Shape handling: ``hidden_states`` is passed through UNMODIFIED (no flatten, no
reshape) — it stays 3-D [B,S,H] (or 2-D [N,H]) exactly as received, so the
backward gradient returned to its producer (fused RMSNorm) has the identical
shape/contiguity, keeping the autograd edge clean under async NPU streams +
ZeRO. Only the per-chunk logits are reshaped to 2-D [N, c] for vocab-dim ops.

HBM regime: ~37 GiB free (58.79/96 GB used at bs32), so saving the small
``hidden_states`` activation is strictly better than the reentrant-checkpoint
recompute trade (which saves HBM by burning compute — the wrong trade in a
compute-bound step).

This is the verified baseline path (clean default). The unused online rewrite
and save-logits HBM-for-compute trade were removed: they were never enabled in
the clean launch scripts and added dead code/branches.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

# Fixed vocab chunk size (verified default in the clean launch scripts).
# Larger chunks → fewer chunks → fewer per-chunk elementwise kernel launches
# (amax/exp/sum/gather…), reclaiming host-dispatch idle in the CE region.
# Each chunk materialises a transient [N, cs] fp32 intermediate, so the HBM cost
# scales linearly with cs. Pure chunk-boundary re-grouping — numerically
# identical across chunk sizes.
_DEFAULT_CHUNK_SIZE = 8192


def _resolve_chunk_size(V: int, chunk_size: int) -> int:
    if chunk_size <= 0 or chunk_size > V:
        return V
    return chunk_size


class FusedChunkedLinearCrossEntropy(torch.autograd.Function):
    """lm_head (F.linear over vocab chunks) + cross-entropy, fused, 1-pass.

    Forward computes ``loss = mean( logsumexp(logits[label]) - logits[label] )``
    over valid (non-ignore) tokens, without ever materialising the full
    ``[N, V]`` logits tensor.

    Backward computes ``grad_hidden`` (and ``grad_weight`` if requested) via a
    single recompute of the per-chunk logits (Liger-Kernel pattern), avoiding
    the double-recompute that autograd performs on the two-pass reference impl.
    """

    @staticmethod
    def forward(ctx, hidden_states, lm_head_weight, labels,
                chunk_size=_DEFAULT_CHUNK_SIZE, ignore_index=-100, weight=None):
        # Keep hidden_states in its ORIGINAL shape (3-D or 2-D). Never flatten
        # it — the autograd edge back to the fused RMSNorm producer must receive
        # a gradient of identical shape/contiguity. F.linear handles 3-D natively.
        orig_ndim = hidden_states.ndim
        if orig_ndim == 3:
            B, S, H = hidden_states.shape
            N = B * S
        else:
            N, H = hidden_states.shape
        V = lm_head_weight.shape[0]
        device = hidden_states.device
        cs = _resolve_chunk_size(V, chunk_size)

        # --- Single-pass online logsumexp over vocab chunks ---
        # running_max[m] = max_v logits[m,v]
        # running_lse[m] = sum_v exp(logits[m,v] - running_max[m])
        # final lse[m]    = log(running_lse[m]) + running_max[m]
        # Accumulate in fp32 for numerical stability (the reference impl
        # accumulates in bf16 — fp32 here is strictly more accurate, and HBM
        # headroom makes the 2x lse tensor size a non-issue).
        running_max = torch.full((N,), float("-inf"), device=device, dtype=torch.float32)
        running_lse = torch.zeros((N,), device=device, dtype=torch.float32)
        label_logit = torch.zeros((N,), device=device, dtype=torch.float32)

        for i in range(0, V, cs):
            chunk_w = lm_head_weight[i:i + cs]                       # [c, H]
            chunk_l = F.linear(hidden_states, chunk_w)               # [B,S,c] or [N,c]
            # flatten ONLY the logits (contiguous F.linear output, free view)
            # for vocab-dim reductions — hidden_states is left untouched.
            chunk_l = chunk_l.reshape(N, -1)                         # [N, c]
            chunk_l_f = chunk_l.float()                               # [N, c] fp32

            chunk_max = chunk_l_f.amax(dim=-1)                        # [N]
            new_max = torch.maximum(running_max, chunk_max)
            # rescale running accumulator to the new max, then add this chunk
            running_lse = (running_lse * torch.exp(running_max - new_max)
                          + torch.exp(chunk_l_f - new_max.unsqueeze(-1)).sum(dim=-1))
            running_max = new_max

            # gather the logit at each token's label position, fully vectorised
            # (no .any() host sync, no Python control-flow branch per chunk).
            local_idx = labels - i
            valid = (local_idx >= 0) & (local_idx < cs)
            safe_idx = local_idx.clamp(min=0, max=cs - 1)
            gathered = chunk_l_f.gather(1, safe_idx.unsqueeze(-1)).squeeze(-1)
            label_logit = torch.where(valid, gathered, label_logit)

        lse = running_lse.log() + running_max                          # [N] logsumexp
        nll = lse - label_logit                                        # [N]

        if weight is not None:
            w = weight[labels.clamp(min=0)]
            w = torch.where(labels == ignore_index, torch.zeros_like(w), w)
            nll = nll * w

        mask = labels != ignore_index
        n_valid = mask.sum()
        # Static-shape masked sum: the pre-fix boolean indexing lowered to
        # aclnnNonzeroV2, whose dynamic output size forces a host sync —
        # prof_54 api_statistic shows one call blocking the host for 1.69s
        # (device kernel: 8.9us), draining the queue and opening a ~30ms
        # 8-rank bubble between the forward tail and backward entry.
        # torch.where computes the identical sum with static shapes, and —
        # unlike nll*mask — cannot propagate a non-finite nll at an ignored
        # position into the loss.
        loss = torch.where(mask, nll, torch.zeros_like(nll)).sum() / n_valid.clamp(min=1).to(nll.dtype)

        # --- save for backward ---
        # Save hidden_states in its ORIGINAL shape (3-D or 2-D) + lse (cheap
        # [N] fp32). We do NOT save logits (would be [N,V] ~13 GiB).
        # lm_head_weight is saved by reference (it is a parameter; not copied).
        # Backward recomputes per-chunk logits.
        ctx.save_for_backward(hidden_states, lm_head_weight, labels, lse.detach())
        ctx.chunk_size = cs
        ctx.ignore_index = ignore_index
        ctx.n_valid = n_valid.detach()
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
        # n_valid stays a 0-dim tensor: pulling it to host (int(...item()))
        # is a sync of the same family as the nonzero removed in forward.
        # The division below broadcasts; fp32/int64 promotion reproduces the
        # original scalar division exactly (n_valid < 2^24 is exact in fp32).
        n_valid = ctx.n_valid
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

        # grad w.r.t. each valid token's loss is grad_output / n_valid (mean
        # over valid tokens). Ignored tokens contribute zero gradient.
        go = grad_output / n_valid.clamp(min=1)                            # 0-dim tensor, no host sync

        # grad_hidden keeps the EXACT shape of hidden_states (3-D or 2-D) so the
        # autograd edge back to the fused RMSNorm producer is shape-faithful.
        grad_hidden = torch.zeros_like(hidden_states) if hidden_states.requires_grad else None
        grad_weight = torch.zeros_like(lm_head_weight) if ctx.needs_weight_grad else None

        # softmax = exp(logits - lse). Recompute logits per chunk, build
        # grad_logits = (softmax - onehot) * scale, then accumulate
        #   grad_hidden += grad_logits @ W_chunk   (via F.linear)
        #   grad_W_chunk += grad_logits^T @ hidden
        # NOTE: everything here is out-of-place (functional). In-place ops on
        # autograd-graph tensors break NPU CANN's stream/version accounting under
        # async exec + fused RMSNorm (manifests as aclnnRmsNormGrad "dy==nullptr").
        # hidden_2d is a view of hidden_states (3-D) used only for the grad_W
        # matmul, never modifying hidden_states itself.
        hidden_2d = hidden_states.reshape(N, H)
        arange = torch.arange(N, device=device)
        for i in range(0, V, cs):
            chunk_w = lm_head_weight[i:i + cs]                        # [c, H] (cheap slice; needed for the grad matmuls below)
            chunk_l = F.linear(hidden_states, chunk_w)                # [B,S,c] or [N,c]
            chunk_l = chunk_l.reshape(N, -1)                          # [N, c]
            chunk_l_f = chunk_l.float()
            softmax = torch.exp(chunk_l_f - lse.unsqueeze(-1))       # [N, c] (new tensor)

            # subtract one-hot at the label position, OUT-OF-PLACE: build a
            # delta tensor (zeros everywhere except -1 at in-chunk label rows)
            # and add it to softmax. Avoids in-place scatter on the autograd
            # tensor that fused-RMSNorm backward is sensitive to.
            local_idx = labels - i
            valid = (local_idx >= 0) & (local_idx < cs)
            safe_idx = local_idx.clamp(min=0, max=cs - 1)
            delta = torch.zeros_like(softmax)
            delta[arange, safe_idx] = -valid.to(delta.dtype)
            softmax = softmax + delta

            # per-token scale: grad_output/n_valid * class_weight * ignore-mask
            if weight is not None:
                w_tok = weight[labels.clamp(min=0)]
                w_tok = torch.where(labels == ignore_index, torch.zeros_like(w_tok), w_tok)
                scale = go * w_tok.unsqueeze(-1) * mask.unsqueeze(-1).to(softmax.dtype)
            else:
                scale = go * mask.unsqueeze(-1).to(softmax.dtype)
            grad_logits = (softmax * scale).to(dtype)                # [N, c]

            # grad_hidden += grad_logits @ W_chunk  ->  [N, H]
            # F.linear(grad_logits, W_chunk.t()) = grad_logits @ W_chunk.
            # In-place add_ onto the pre-allocated grad_hidden keeps every chunk's
            # accumulation on the SAME tensor/stream — avoiding the per-chunk
            # tensor rebuilds that confused ZeRO's copy_stream bookkeeping
            # (aclnnRmsNormGrad "dy==nullptr" was triggered by the stream churn
            # of `grad_hidden = grad_hidden + ...` across 23 chunks).
            if grad_hidden is not None:
                gh_chunk = F.linear(grad_logits, chunk_w.t())        # [N, H]
                gh_chunk = gh_chunk.reshape_as(grad_hidden)
                grad_hidden.add_(gh_chunk)
            # grad_W_chunk += grad_logits^T @ hidden  ->  [c, H]
            if grad_weight is not None:
                grad_weight[i:i + cs] = grad_logits.t() @ hidden_2d

        # 6 return values correspond to the 6 forward inputs:
        # (hidden_states, lm_head_weight, labels, chunk_size, ignore_index, weight)
        return (grad_hidden, grad_weight, None, None, None, None)


def fused_chunked_linear_cross_entropy(hidden_states, lm_head_weight, labels,
                                       chunk_size=_DEFAULT_CHUNK_SIZE, ignore_index=-100, weight=None):
    """Public entry: FusedChunkedLinearCrossEntropy.apply(...).

    Verified baseline path (clean default). The unused online rewrite and
    save-logits HBM-for-compute trade were removed.
    """
    return FusedChunkedLinearCrossEntropy.apply(
        hidden_states, lm_head_weight, labels, chunk_size, ignore_index, weight)
