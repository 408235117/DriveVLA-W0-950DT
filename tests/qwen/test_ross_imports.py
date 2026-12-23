import unittest

from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration,
)

from drivevla_ross.qwen2_5_vl_ross import (
    Qwen2_5_VLConfigROSS,
    Qwen2_5_VLForConditionalGenerationROSS,
    Qwen2_5_VLROSSOutput,
)


class Qwen2_5VLROSSTest(unittest.TestCase):
    def test_ross_classes_subclass_installed_transformers(self):
        self.assertTrue(issubclass(Qwen2_5_VLForConditionalGenerationROSS, Qwen2_5_VLForConditionalGeneration))
        self.assertIn(Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLForConditionalGenerationROSS.__mro__)
        self.assertTrue(issubclass(Qwen2_5_VLConfigROSS, Qwen2_5_VLConfig))

    def test_base_modules_are_installed_transformers(self):
        base_module = Qwen2_5_VLForConditionalGeneration.__module__
        self.assertTrue(base_module.startswith("transformers."), base_module)
        self.assertFalse(base_module.startswith("reference."), base_module)
        self.assertTrue(hasattr(Qwen2_5_VLROSSOutput, "__dataclass_fields__"))


if __name__ == "__main__":
    unittest.main()
