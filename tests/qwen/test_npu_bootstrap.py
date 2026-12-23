import sys
import types
import unittest
from unittest.mock import patch

from drivevla_ross.npu import apply_npu_kernel_patches


def _fake_module(name, **attrs):
    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


class NpuBootstrapTest(unittest.TestCase):
    def _fake_torch(self, available):
        npu = types.SimpleNamespace(is_available=lambda: available)
        torch_mod = _fake_module("torch")
        torch_mod.npu = npu
        return torch_mod

    def test_noop_when_npu_unavailable(self):
        modules = {
            "torch": self._fake_torch(False),
            "torch_npu": _fake_module("torch_npu"),
        }
        with patch.dict(sys.modules, modules):
            self.assertFalse(apply_npu_kernel_patches())

    def test_patcher_applied_when_npu_available(self):
        applied = []

        class FakePatcher:
            def __init__(self):
                self.items = []

            def add(self, item):
                self.items.append(item)
                return self

            def apply(self):
                applied.append(list(self.items))

        marker = object()
        fake_patcher_mod = _fake_module(
            "mx_driving.patcher", Patcher=FakePatcher, QWen3VLNPU=marker
        )
        fake_mx = _fake_module("mx_driving")
        modules = {
            "torch": self._fake_torch(True),
            "torch_npu": _fake_module("torch_npu"),
            "mx_driving": fake_mx,
            "mx_driving.patcher": fake_patcher_mod,
        }
        with patch.dict(sys.modules, modules):
            self.assertTrue(apply_npu_kernel_patches())
        self.assertEqual(applied, [[marker]])


if __name__ == "__main__":
    unittest.main()
