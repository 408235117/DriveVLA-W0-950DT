"""Apply DrivingSDK's NPU transformer patches for the Qwen3-VL path."""

from __future__ import annotations


def apply_npu_kernel_patches() -> bool:
    """Apply ``QWen3VLNPU`` on an available Ascend NPU.

    Returns ``True`` only when the patcher was invoked; off NPU (or without
    ``torch_npu``) it is a no-op returning ``False``.
    """
    try:
        import torch
        import torch_npu  # noqa: F401
    except ImportError:
        return False

    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        return False

    from mx_driving.patcher import Patcher, QWen3VLNPU

    Patcher().add(QWen3VLNPU).apply()
    return True
