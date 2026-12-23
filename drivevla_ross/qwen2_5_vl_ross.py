"""Qwen2.5-VL ROSS wrapper reusing the upstream author's model implementation."""

from diffusers import AutoencoderKL
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration,
)

from .denoiser_sd import RossStableDiffusionXOmni
from .upstream_ross import (
    Qwen2_5_VLConfigROSS,
    Qwen2_5_VLROSSOutput,
    Qwen2_5_VLForConditionalGenerationROSSBase as _OriginalQwen2_5ROSS,
)


class Qwen2_5_VLForConditionalGenerationROSS(_OriginalQwen2_5ROSS):
    def __init__(self, config: Qwen2_5_VLConfigROSS):
        # Reuse the upstream base __init__ while replacing the denoiser/VAE
        # construction with the ZeRO-3-safe config-based path.
        Qwen2_5_VLForConditionalGeneration.__init__(self, config)
        self.enable_ross = getattr(config, "enable_ross", True)
        self.extract_image_hidden = getattr(config, "extract_image_hidden", True)
        self.extract_action_hidden = getattr(config, "extract_action_hidden", True)
        sd_model_path = getattr(
            config, "sd_model_path", "pretrained_models/stable-diffusion-v1-5/unet"
        )
        self.denoiser = RossStableDiffusionXOmni(
            unet_path=sd_model_path,
            z_channel=getattr(config, "hidden_size", 3584),
            mlp_depth=2,
            n_patches=180,
        )
        vae_path = sd_model_path.replace("/unet", "/vae")
        try:
            self.vae = AutoencoderKL.from_config(AutoencoderKL.load_config(vae_path))
        except Exception:
            self.vae = AutoencoderKL.from_pretrained(vae_path, allow_pickle=True)
        self.vae.eval()
        self.vae.requires_grad_(False)
        self.vae_shift_factor = (
            self.vae.config.shift_factor if self.vae.config.shift_factor is not None else 0.0
        )
        self.vae_scaling_factor = (
            self.vae.config.scaling_factor if self.vae.config.scaling_factor is not None else 1.0
        )
        self.post_init()


__all__ = [
    "Qwen2_5_VLConfigROSS",
    "Qwen2_5_VLForConditionalGenerationROSS",
    "Qwen2_5_VLROSSOutput",
]
