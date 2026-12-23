from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]


class DependencyContractTest(unittest.TestCase):
    def test_requirements_pin_installed_transformers(self):
        text = (ROOT / "requirements_qwen.txt").read_text()
        self.assertIn("transformers==4.57.6", text)
        self.assertNotIn("-e ./reference/transformers", text)

    def test_launchers_do_not_add_vendored_transformers(self):
        for rel in (
            "scripts/scripts_train/train_qwen_vla_navsim.sh",
            "scripts/scripts_train/train_qwen_vla_navsim_align.sh",
        ):
            self.assertNotIn("reference/transformers/src", (ROOT / rel).read_text())


if __name__ == "__main__":
    unittest.main()
