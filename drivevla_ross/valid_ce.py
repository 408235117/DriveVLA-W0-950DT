"""Valid-token cross entropy used by the ROSS language-model loss."""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def valid_token_ce_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    labels: torch.Tensor,
    num_items_in_batch: Optional[Union[int, torch.Tensor]] = None,
) -> Optional[torch.Tensor]:
    """Compute shifted-label cross entropy on valid labels only.

    Hidden states are assumed to have shape ``[batch, seq, hidden]`` and be
    already sliced for ``logits_to_keep``.  Returns ``None`` when there are no
    valid (non ``-100``) shifted labels so the caller can fall back to the
    standard loss path.
    """
    if labels is None:
        return None

    shift_labels = F.pad(labels, (0, 1), value=-100)[..., 1:].reshape(-1)
    valid = shift_labels != -100
    if not bool(valid.any()):
        return None

    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])[valid]
    valid_logits = lm_head(flat_hidden).float()
    loss = F.cross_entropy(
        valid_logits,
        shift_labels[valid],
        reduction="sum" if num_items_in_batch is not None else "mean",
    )
    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(loss.device)
            if torch.is_tensor(num_items_in_batch)
            else num_items_in_batch
        )
        loss = loss / denom
    return loss
