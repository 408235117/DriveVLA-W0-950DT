import unittest

try:
    import torch
    from diffusers import UNet2DConditionModel as DiffusersUNet
    from drivevla_ross.unet_2d_condition import UNet2DConditionModel
except ImportError:  # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "torch and diffusers are required")
class RossUnetTest(unittest.TestCase):
    def test_wraps_installed_diffusers_and_adds_z_after_conv_in(self):
        self.assertTrue(issubclass(UNet2DConditionModel, DiffusersUNet))
        device = (
            torch.device("npu:0")
            if hasattr(torch, "npu") and torch.npu.is_available()
            else torch.device("cpu")
        )
        torch.manual_seed(0)
        unet = UNet2DConditionModel(
            sample_size=4,
            in_channels=4,
            out_channels=4,
            down_block_types=("CrossAttnDownBlock2D",),
            up_block_types=("CrossAttnUpBlock2D",),
            block_out_channels=(8,),
            layers_per_block=1,
            norm_num_groups=4,
            cross_attention_dim=8,
            attention_head_dim=2,
        ).to(device).eval()
        sample = torch.randn(1, 4, 4, 4, device=device)
        timestep = torch.tensor([1], device=device)
        encoder_hidden_states = torch.randn(1, 2, 8, device=device)
        z = torch.randn(1, 8, 4, 4, device=device, requires_grad=True)

        with torch.no_grad():
            base = unet(sample, timestep, encoder_hidden_states, return_dict=False)[0]
        with_z = unet(sample, timestep, encoder_hidden_states, return_dict=False, z=z)[0]
        self.assertFalse(torch.equal(base, with_z.detach()))

        with_z.sum().backward()
        self.assertIsNotNone(z.grad)
        self.assertGreater(z.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
