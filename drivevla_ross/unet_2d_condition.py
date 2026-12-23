"""Diffusers UNet2DConditionModel with ROSS's additive latent conditioning.

ROSS adds a projected latent ``z`` to the first conv output. Subclassing the
installed diffusers model avoids vendoring its full 1,200-line implementation.
"""

from diffusers import UNet2DConditionModel as _DiffusersUNet2DConditionModel


class UNet2DConditionModel(_DiffusersUNet2DConditionModel):
    def forward(self, *args, z=None, **kwargs):
        if z is None:
            return super().forward(*args, **kwargs)
        handle = self.conv_in.register_forward_hook(
            lambda _module, _inputs, output: output + z
        )
        try:
            return super().forward(*args, **kwargs)
        finally:
            handle.remove()
