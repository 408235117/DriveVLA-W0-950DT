import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from diffusers import DDPMScheduler

from .unet_2d_condition import UNet2DConditionModel


class _RossLinear(nn.Linear):
    """Linear layer whose init still works under transformers' no_init_weights."""

    def reset_parameters(self):
        bound = 1.0 / math.sqrt(self.in_features)
        with torch.no_grad():
            self.weight.uniform_(-bound, bound)
            if self.bias is not None:
                self.bias.uniform_(-bound, bound)


class RossStableDiffusionXOmni(nn.Module):
    def __init__(
        self,
        unet_path,
        z_channel,
        mlp_depth,
        n_patches=576,
        negative_prompt_path=os.path.join(os.path.dirname(__file__), "negative_prompt_sd15.pt"),
    ):
        super().__init__()
        self.ln_pre = nn.LayerNorm(z_channel, elementwise_affine=False)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, z_channel), requires_grad=True)
        # torch.nn.init.normal_(self.pos_embed, std=.02)
        self.negative_prompt_path = negative_prompt_path

        self.ln_pre_a = nn.LayerNorm(z_channel, elementwise_affine=False)

        self.unet_path = unet_path
        unet_config = UNet2DConditionModel.load_config(unet_path)
        self.unet = UNet2DConditionModel.from_config(unet_config)
        self.unet.train()
        self.unet.requires_grad_(True)
        # self.unet.eval()
        # self.unet.requires_grad_(False)
        # self.unet.conv_in.requires_grad_(True)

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

    def forward(self, z, target, z_a=None):
        # z: [B, C, H, W] LMM output features
        # target: [B, C, H*2, W*2] clean latent features (before 2x2 grouping)

        noise = torch.randn_like(target)
        bsz, channels, height, width = target.shape
        # Sample a random timestep for each image
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (bsz,), device=target.device
        )
        timesteps = timesteps.long()

        # Add noise to the model input according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_model_input = self.noise_scheduler.add_noise(target, noise, timesteps)

        # Obtain hidden states
        encoder_hidden_states = torch.load(self.negative_prompt_path, map_location="cpu", weights_only=False).to(target.device).to(target.dtype)
        encoder_hidden_states = encoder_hidden_states.repeat(bsz, 1, 1)

        # interpolate
        z = z.contiguous()
        if z.shape[2] != noisy_model_input.shape[2] or z.shape[3] != noisy_model_input.shape[3]:
            z = F.interpolate(z, size=noisy_model_input.shape[-2:], mode="bilinear").contiguous()
        _, _, z_h, z_w = z.shape
        z = self.mlp(rearrange(z, "b c h w -> b (h w) c").contiguous())
        z = rearrange(z, "b (h w) c -> b c h w", h=z_h, w=z_w).contiguous()

        if z_a is not None:
            z_a = self.mlp_a(z_a).unsqueeze(-1).unsqueeze(-1).contiguous()

        # Predict the noise residual
        model_pred = self.unet(
            noisy_model_input,
            timesteps,
            encoder_hidden_states,
            class_labels=None,
            return_dict=False,
            z=self.factor * z + self.factor_a * z_a if z_a is not None else self.factor * z,
        )[0]

        if model_pred.shape[1] == 6:
            model_pred, _ = torch.chunk(model_pred, 2, dim=1)

         # Get the target for loss depending on the prediction type
        if self.noise_scheduler.config.prediction_type == "epsilon":
            noise_target = noise
        elif self.noise_scheduler.config.prediction_type == "v_prediction":
            noise_target = self.noise_scheduler.get_velocity(target, noise, timesteps)
        else:
            raise ValueError(f"Unknown prediction type {self.noise_scheduler.config.prediction_type}")

        loss = F.mse_loss(model_pred.float(), noise_target.float(), reduction="none")

        return loss
