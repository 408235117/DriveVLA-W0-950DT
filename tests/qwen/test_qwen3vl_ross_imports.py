import inspect
import unittest

from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

from drivevla_ross.qwen3_vl_ross import (
    Qwen3VLConfigROSS,
    Qwen3VLForConditionalGenerationROSS,
    Qwen3VLROSSOutput,
)


class Qwen3VLROSSTest(unittest.TestCase):
    def test_ross_classes_subclass_installed_transformers(self):
        self.assertTrue(
            issubclass(Qwen3VLForConditionalGenerationROSS, Qwen3VLForConditionalGeneration)
        )
        self.assertTrue(issubclass(Qwen3VLConfigROSS, Qwen3VLConfig))
        base_module = Qwen3VLForConditionalGeneration.__module__
        self.assertTrue(base_module.startswith("transformers."), base_module)
        self.assertFalse(base_module.startswith("reference."), base_module)

    def test_ross_forward_keeps_ross_arguments(self):
        params = inspect.signature(Qwen3VLForConditionalGenerationROSS.forward).parameters
        for name in ("raw_pixel_values_vae", "image_token_masks", "action_future_masks"):
            self.assertIn(name, params)
        self.assertTrue(hasattr(Qwen3VLROSSOutput, "__dataclass_fields__"))


if __name__ == "__main__":
    unittest.main()
