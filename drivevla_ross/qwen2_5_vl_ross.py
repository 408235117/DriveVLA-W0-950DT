"""
Qwen2.5-VL with ROSS (Raw-pixel Observation State Separation) support.
This module extends the base Qwen2.5-VL model to support extracting hidden states
for image and action tokens based on provided spans.
"""

import torch
from typing import Optional, Union, Tuple, Any
from dataclasses import dataclass
from einops import rearrange
from diffusers import AutoencoderKL

from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLCausalLMOutputWithPast,
)
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
from transformers.utils import ModelOutput
from .denoiser_sd import RossStableDiffusionXOmni
from .ross_masks import RossHiddenMasksMixin, prepare_ross_masks

## 直接copy
@dataclass
class Qwen2_5_VLROSSOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    rope_deltas: Optional[torch.LongTensor] = None
    image_hidden_states: Optional[torch.FloatTensor] = None
    action_hidden_states: Optional[torch.FloatTensor] = None
    last_hidden_state: Optional[torch.FloatTensor] = None
    raw_pixel_values_vae: Optional[torch.FloatTensor] = None


class Qwen2_5_VLConfigROSS(Qwen2_5_VLConfig):
    """Extended config with ROSS support."""
    
    def __init__(
        self,
        enable_ross: bool = False,
        extract_image_hidden: bool = True,
        extract_action_hidden: bool = True,
        sd_model_path: Optional[str] = None,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.enable_ross = enable_ross
        self.extract_image_hidden = extract_image_hidden
        self.extract_action_hidden = extract_action_hidden
        self.sd_model_path = sd_model_path


class Qwen2_5_VLForConditionalGenerationROSS(Qwen2_5_VLForConditionalGeneration, RossHiddenMasksMixin):

    config_class = Qwen2_5_VLConfigROSS
    
    def __init__(self, config: Qwen2_5_VLConfigROSS):
        super().__init__(config)
        self.enable_ross = getattr(config, 'enable_ross', True)
        self.extract_image_hidden = getattr(config, 'extract_image_hidden', True)
        self.extract_action_hidden = getattr(config, 'extract_action_hidden', True)
        self.denoiser = RossStableDiffusionXOmni(
            unet_path=getattr(config, 'sd_model_path', 'pretrained_models/stable-diffusion-v1-5/unet'),
            z_channel=getattr(config, 'hidden_size', 3584),
            mlp_depth=2,
            n_patches=180,
        )
        # 优先使用更安全的 safetensors 格式，如果不可用则使用 pickle 格式
        vae_path = getattr(config, 'sd_model_path', 'pretrained_models/stable-diffusion-v1-5/unet').replace('/unet', '/vae')
        try:
            # 尝试不使用 pickle 加载 (safetensors)
            self.vae = AutoencoderKL.from_config(AutoencoderKL.load_config(vae_path))
        except:
            # 如果失败，则使用 pickle 格式
            self.vae = AutoencoderKL.from_pretrained(
                vae_path, allow_pickle=True, low_cpu_mem_usage=False
            )
        self.vae.eval()
        self.vae.requires_grad_(False)
        self.vae_shift_factor = self.vae.config.shift_factor if self.vae.config.shift_factor is not None else 0.
        self.vae_scaling_factor = self.vae.config.scaling_factor if self.vae.config.scaling_factor is not None else 1.
        
        self.post_init()
    
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Any] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        # ROSS-specific inputs
        raw_pixel_values_vae: Optional[torch.Tensor] = None,  # [B, T, N, C, H, W]
        image_token_masks: Optional[torch.Tensor] = None,  # [B, T, N, L] boolean mask
        action_future_masks: Optional[torch.Tensor] = None,  # [B, T, L] boolean mask
        **kwargs,
    ) -> Union[Qwen2_5_VLCausalLMOutputWithPast, Qwen2_5_VLROSSOutput]:

        output_hidden_states = True
        
        # Call parent forward

        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            rope_deltas=rope_deltas,
            cache_position=cache_position,
            second_per_grid_ts=second_per_grid_ts,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )
        
        # Extract hidden states if requested
        image_hidden = None
        action_hidden = None
        last_hidden = None
        
        last_hidden = outputs.hidden_states[-1]  # [B, L, C]
        
        image_token_masks, action_future_masks = prepare_ross_masks(
            image_token_masks, action_future_masks
        )

        # Extract hidden states using masks
        if (self.extract_image_hidden or self.extract_action_hidden) and (image_token_masks is not None or action_future_masks is not None):
            image_hidden, action_hidden = self.extract_hidden_with_masks(
                last_hidden,
                image_masks=image_token_masks if self.extract_image_hidden else None,
                action_masks=action_future_masks if self.extract_action_hidden else None,
            )

        ### conditions from t to **predict** t+1
        assert image_hidden.shape[1] == 2, "Currently only support 2 images for each sample"
        assert action_hidden.shape[1] == 2, "Currently only support 2 images for each sample"
        assert raw_pixel_values_vae.shape[0] == 2, "Currently only support 2 images for each sample"

        image_hidden = image_hidden[:, 0].squeeze()             # [bsz, seq_len, dim]
        action_hidden = action_hidden.mean(2)[:, 0].squeeze()   # [bsz, dim]
        cond_pixel_values = raw_pixel_values_vae[0]
        raw_pixel_values_vae = raw_pixel_values_vae[1]          # [bsz, 3, h, w]

        ### conditions from t to **reconstruct** t
        # image_hidden = image_hidden.flatten(0, 1).squeeze()                                 # [bsz * t, seq_len, dim]
        # action_hidden = action_hidden.mean(2).flatten(0, 1)                                 # [bsz * t, dim]
        # raw_pixel_values_vae = raw_pixel_values_vae.permute(1, 0, 2, 3, 4).flatten(0, 1)    # [bsz * t, 3, h, w]

        raw_pixel_values_vae = torch.nn.functional.interpolate(raw_pixel_values_vae, size=(280, 504), mode='bilinear', align_corners=False)

        with torch.no_grad():
            posterior = self.vae.encode(raw_pixel_values_vae).latent_dist
            z_q = (posterior.sample() - self.vae_shift_factor) * self.vae_scaling_factor

        with torch.amp.autocast(image_hidden.device.type, dtype=torch.float32):
            action_hidden = self.denoiser.ln_pre_a(action_hidden)
            image_hidden = self.denoiser.ln_pre(image_hidden)
            # image_hidden = image_hidden + self.denoiser.pos_embed
            image_hidden = rearrange(image_hidden, 'b (h w) c -> b c h w', h=10, w=18)
            ross_loss = self.denoiser(z=image_hidden.float(), target=z_q.float(), z_a=action_hidden.float())
            # NO actions for **reconstruction**
            # ross_loss = self.denoiser(z=image_hidden.float(), target=z_q.float(), z_a=None)


        self._last_logs = {
            "action_loss": float(outputs.loss.detach().cpu()),
            "ross_loss": float(ross_loss.mean().detach().cpu()),
        } 

        outputs.loss = outputs.loss + ross_loss.mean()
        
        # Return ROSS output
        return Qwen2_5_VLROSSOutput(
            loss=outputs.loss,
            logits=outputs.logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=outputs.rope_deltas if hasattr(outputs, 'rope_deltas') else None,
            image_hidden_states=image_hidden.float(),
            action_hidden_states=action_hidden.float(),
            last_hidden_state=last_hidden,
            raw_pixel_values_vae=[cond_pixel_values, raw_pixel_values_vae],
        )
    
    # @classmethod
    # def from_pretrained(cls, *args, **kwargs):
    #     """Load pretrained model (no extra ROSS-side wiring here)."""
    #     return super().from_pretrained(*args, **kwargs)


__all__ = [
    "Qwen2_5_VLConfigROSS",
    "Qwen2_5_VLForConditionalGenerationROSS",
    "Qwen2_5_VLROSSOutput",
]
