from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]

RUNTIME_FILES = (
    "utils/train_qwen_vla.py",
    "inference/qwen/inference_action_navsim_vava.py",
    "utils/flops_mindspeed.py",
    "scripts/scripts_train/train_qwen_vla_navsim.sh",
    "scripts/scripts_train/train_qwen_vla_navsim_align.sh",
    "requirements_qwen.txt",
)


class NoVendoredRuntimeImportsTest(unittest.TestCase):
    def test_no_reference_transformers_runtime_imports(self):
        for rel in RUNTIME_FILES:
            text = (ROOT / rel).read_text()
            self.assertNotIn("reference.transformers", text, rel)
            self.assertNotIn("reference/transformers", text, rel)

    def test_trainer_applies_npu_patcher_and_uses_drivevla_ross(self):
        text = (ROOT / "utils/train_qwen_vla.py").read_text()
        self.assertIn("apply_npu_kernel_patches", text)
        self.assertIn("drivevla_ross.qwen2_5_vl_ross", text)
        self.assertIn("drivevla_ross.qwen3_vl_ross", text)
        self.assertIn("drivevla_ross.unet_2d_condition", text)
        self.assertIn("drivevla_ross", text)
        self.assertNotIn("from reference.transformers", text)


if __name__ == "__main__":
    unittest.main()
