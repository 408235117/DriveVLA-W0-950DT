"""SD denoiser for ROSS, reusing the upstream author's forward unchanged."""

import math
import os
import sys

import torch
import torch.nn as nn
from diffusers import DDPMScheduler

from .upstream_ross import OriginalRossStableDiffusionXOmni, UNet2DConditionModel


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_UPSTREAM_NEGATIVE_PROMPT = os.path.join(
    _REPO_ROOT,
    "reference",
    "transformers",
    "src",
    "transformers",
    "models",
    "qwen2_5_vl",
    "modeling_ross",
    "negative_prompt_sd15.pt",
)


class _CpuLoadTorch:
    """Delegate torch attrs, but load negative prompt safely on CPU."""

    def __getattr__(self, name):
        return getattr(torch, name)

    def load(self, *args, **kwargs):
        kwargs.setdefault("map_location", "cpu")
        kwargs.setdefault("weights_only", False)
        return torch.load(*args, **kwargs)


# Upstream forward/inference call torch.load(negative_prompt_path) without
# map_location; the asset was saved on CUDA, so NPU needs an explicit CPU load.
_denoiser_module = sys.modules[OriginalRossStableDiffusionXOmni.__module__]
if getattr(_denoiser_module, "torch", None) is torch:
    _denoiser_module.torch = _CpuLoadTorch()


class _RossLinear(nn.Linear):
    """Linear layer whose init still works under transformers' no_init_weights."""

    def reset_parameters(self):
        bound = 1.0 / math.sqrt(self.in_features)
        with torch.no_grad():
            self.weight.uniform_(-bound, bound)
            if self.bias is not None:
                self.bias.uniform_(-bound, bound)


class RossStableDiffusionXOmni(OriginalRossStableDiffusionXOmni):
    def __init__(
        self,
        unet_path,
        z_channel,
        mlp_depth,
        n_patches=576,
        negative_prompt_path=None,
    ):
        # Skip upstream __init__: it calls from_pretrained under ZeRO-3 meta
        # init and uses nn.Linear, which no_init_weights leaves uninitialized.
        nn.Module.__init__(self)
        self.ln_pre = nn.LayerNorm(z_channel, elementwise_affine=False)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, z_channel), requires_grad=True)
        if negative_prompt_path is None:
            negative_prompt_path = _UPSTREAM_NEGATIVE_PROMPT
        self.negative_prompt_path = negative_prompt_path
        self.ln_pre_a = nn.LayerNorm(z_channel, elementwise_affine=False)

        self.unet_path = unet_path
        unet_config = UNet2DConditionModel.load_config(unet_path)
        self.unet = UNet2DConditionModel.from_config(unet_config)
        self.unet.train()
        self.unet.requires_grad_(True)

        mlp_out = self.unet.config.block_out_channels[0]
        mlp_modules = [_RossLinear(z_channel, mlp_out)]
        for _ in range(1, mlp_depth):
            mlp_modules.append(nn.GELU())
            mlp_modules.append(_RossLinear(mlp_out, mlp_out, bias=False))
        self.mlp = nn.Sequential(*mlp_modules)
        self.factor = nn.Parameter(torch.tensor(0.), requires_grad=True)

        mlp_modules_a = [_RossLinear(z_channel, mlp_out)]
        for _ in range(1, mlp_depth):
            mlp_modules_a.append(nn.GELU())
            mlp_modules_a.append(_RossLinear(mlp_out, mlp_out, bias=False))
        self.mlp_a = nn.Sequential(*mlp_modules_a)
        self.factor_a = nn.Parameter(torch.tensor(0.), requires_grad=True)

        self.noise_scheduler = DDPMScheduler.from_pretrained(unet_path.replace("/unet", "/scheduler"))


__all__ = ["RossStableDiffusionXOmni", "UNet2DConditionModel"]
