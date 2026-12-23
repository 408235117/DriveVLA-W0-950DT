import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "torch is required")
class RossLinearInitTest(unittest.TestCase):
    def test_initializes_under_no_init_weights_and_is_deterministic(self):
        from transformers.modeling_utils import no_init_weights
        from drivevla_ross.denoiser_sd import _RossLinear

        torch.manual_seed(42)
        with no_init_weights():
            first = _RossLinear(4, 8)
        torch.manual_seed(42)
        with no_init_weights():
            second = _RossLinear(4, 8)
        self.assertGreater(first.weight.abs().sum().item(), 0.0)
        self.assertTrue(torch.equal(first.weight, second.weight))
        self.assertTrue(torch.equal(first.bias, second.bias))
        self.assertTrue(torch.equal(first.bias, second.bias))


if __name__ == "__main__":
    unittest.main()
