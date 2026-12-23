from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]


class QwenEnvDocsTest(unittest.TestCase):
    def test_readme_documents_installed_transformers_and_patcher(self):
        text = (ROOT / "README_ASCEND.md").read_text()
        self.assertIn("transformers==4.57.6", text)
        self.assertIn("mx_driving", text)
        self.assertIn("QWen3VLNPU", text)
        self.assertIn("Patcher().add(QWen3VLNPU).apply()", text)
        self.assertNotIn("editable 方式安装 `./reference/transformers`", text)
        self.assertNotIn("4.56.0", text)

    def test_requirements_mentions_mx_driving_prerequisite(self):
        text = (ROOT / "requirements_qwen.txt").read_text()
        self.assertIn("transformers==4.57.6", text)
        self.assertIn("mx_driving", text)

    def test_env_npu_drops_replaced_ross_kernel_switches(self):
        text = (ROOT / "scripts/scripts_train/env_npu.sh").read_text()
        active = "\n".join(
            line for line in text.splitlines() if not line.lstrip().startswith("#")
        )
        self.assertIsNone(re.search(r"^export ROSS_NPU_RMSNORM=", active, re.M))
        self.assertIsNone(re.search(r"^export ROSS_NPU_ROPE=", active, re.M))
        self.assertIsNotNone(re.search(r"^export ROSS_VALID_CE=", active, re.M), "ROSS_VALID_CE should remain active")


if __name__ == "__main__":
    unittest.main()
