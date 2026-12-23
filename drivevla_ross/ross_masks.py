"""Shared mask-based hidden-state extraction for ROSS Qwen models."""

from typing import List, Optional, Tuple, Union

import torch


def _pad_and_cat_masks(mask_list: List[torch.Tensor], target_len: int) -> torch.Tensor:
    padded_list = []
    for mask in mask_list:
        pad = target_len - mask.shape[-1]
        if pad > 0:
            mask = torch.nn.functional.pad(mask, (0, pad), mode="constant", value=0)
        padded_list.append(mask)
    return torch.cat(padded_list, dim=0)


def prepare_ross_masks(
    image_token_masks: Optional[Union[torch.Tensor, List[torch.Tensor]]],
    action_future_masks: Optional[Union[torch.Tensor, List[torch.Tensor]]],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    img_max_len = 0
    if image_token_masks is not None:
        img_max_len = (
            max(m.shape[-1] for m in image_token_masks)
            if isinstance(image_token_masks, (list, tuple))
            else image_token_masks.shape[-1]
        )
    act_max_len = 0
    if action_future_masks is not None:
        act_max_len = (
            max(m.shape[-1] for m in action_future_masks)
            if isinstance(action_future_masks, (list, tuple))
            else action_future_masks.shape[-1]
        )
    target_length = max(img_max_len, act_max_len)

    if image_token_masks is not None and isinstance(image_token_masks, (list, tuple)):
        image_token_masks = _pad_and_cat_masks(image_token_masks, target_length)
    if action_future_masks is not None and isinstance(action_future_masks, (list, tuple)):
        action_future_masks = _pad_and_cat_masks(action_future_masks, target_length)
    return image_token_masks, action_future_masks


def extract_hidden_with_masks(
    hidden: torch.Tensor,
    image_masks: Optional[torch.Tensor] = None,
    action_masks: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Extract image [B, T, N, L_img, C] and action [B, T, L_act, C] hidden states."""
    B, L, C = hidden.shape
    image_hidden = None
    action_hidden = None

    if image_masks is not None:
        _B, T, N, L_mask = image_masks.shape
        if L_mask != L:
            if L_mask > L:
                image_masks = image_masks[..., :L]
            else:
                image_masks = torch.nn.functional.pad(
                    image_masks, (0, L - L_mask), value=False
                )

        image_hidden_list = []
        for t in range(T):
            time_step_images = []
            for n in range(N):
                batch_images = []
                for b in range(B):
                    mask = image_masks[b, t, n]
                    if mask.any():
                        batch_images.append(hidden[b][mask])
                    else:
                        batch_images.append(
                            torch.zeros(0, C, device=hidden.device, dtype=hidden.dtype)
                        )
                max_tokens = max(img.shape[0] for img in batch_images) if batch_images else 0
                if max_tokens > 0:
                    padded_batch = []
                    for img in batch_images:
                        if img.shape[0] < max_tokens:
                            img = torch.cat(
                                [
                                    img,
                                    torch.zeros(
                                        max_tokens - img.shape[0],
                                        C,
                                        device=img.device,
                                        dtype=img.dtype,
                                    ),
                                ],
                                dim=0,
                            )
                        padded_batch.append(img)
                    time_step_images.append(torch.stack(padded_batch, dim=0))
                else:
                    time_step_images.append(
                        torch.zeros(B, 0, C, device=hidden.device, dtype=hidden.dtype)
                    )
            if time_step_images:
                time_tensor = torch.stack(time_step_images, dim=0)
                image_hidden_list.append(time_tensor.permute(1, 0, 2, 3))

        if image_hidden_list:
            max_l_img = max(t.size(2) for t in image_hidden_list)
            padded_time = []
            for t_tensor in image_hidden_list:
                if t_tensor.size(2) < max_l_img:
                    t_tensor = torch.nn.functional.pad(
                        t_tensor, (0, 0, 0, max_l_img - t_tensor.size(2)), value=0
                    )
                padded_time.append(t_tensor)
            image_hidden = torch.stack(padded_time, dim=1)

    if action_masks is not None:
        _B, T, L_mask = action_masks.shape
        if L_mask != L:
            if L_mask > L:
                action_masks = action_masks[..., :L]
            else:
                action_masks = torch.nn.functional.pad(
                    action_masks, (0, L - L_mask), value=False
                )

        action_hidden_list = []
        for t in range(T):
            batch_actions = []
            for b in range(B):
                mask = action_masks[b, t]
                if mask.any():
                    batch_actions.append(hidden[b][mask])
                else:
                    batch_actions.append(
                        torch.zeros(0, C, device=hidden.device, dtype=hidden.dtype)
                    )
            max_tokens = max(act.shape[0] for act in batch_actions) if batch_actions else 0
            if max_tokens > 0:
                padded_batch = []
                for act in batch_actions:
                    if act.shape[0] < max_tokens:
                        act = torch.cat(
                            [
                                act,
                                torch.zeros(
                                    max_tokens - act.shape[0],
                                    C,
                                    device=act.device,
                                    dtype=act.dtype,
                                ),
                            ],
                            dim=0,
                        )
                    padded_batch.append(act)
                action_hidden_list.append(torch.stack(padded_batch, dim=0))
            else:
                action_hidden_list.append(
                    torch.zeros(B, 0, C, device=hidden.device, dtype=hidden.dtype)
                )

        if action_hidden_list:
            max_l_act = max(t.size(1) for t in action_hidden_list)
            padded_time = []
            for t_tensor in action_hidden_list:
                if t_tensor.size(1) < max_l_act:
                    t_tensor = torch.nn.functional.pad(
                        t_tensor, (0, 0, 0, max_l_act - t_tensor.size(1)), value=0
                    )
                padded_time.append(t_tensor)
            action_hidden = torch.stack(padded_time, dim=1)

    return image_hidden, action_hidden


class RossHiddenMasksMixin:
    def extract_hidden_with_masks(
        self,
        hidden: torch.Tensor,
        image_masks: Optional[torch.Tensor] = None,
        action_masks: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        return extract_hidden_with_masks(hidden, image_masks, action_masks)
