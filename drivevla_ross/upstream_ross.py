"""Reuse the upstream author's ROSS implementation from the vendored tree.

The upstream repo ships the Qwen2.5-VL ROSS model, SD denoiser, and UNet under
``reference/transformers``. Load those original files directly, aliasing their
relative imports to the installed ``transformers`` package.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path

_PACKAGE = "drivevla_ross._upstream_ross"
_REPO_ROOT = Path(__file__).resolve().parents[1]
_QWEN_DIR = _REPO_ROOT / "reference" / "transformers" / "src" / "transformers" / "models" / "qwen2_5_vl"


def _module(name: str, path: Path | None = None) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__package__ = name
    if path is not None:
        module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


def _load_upstream_ross():
    root = _module(_PACKAGE)
    utils = importlib.import_module("transformers.utils")
    sys.modules[f"{_PACKAGE}.utils"] = utils
    root.utils = utils

    models = _module(f"{_PACKAGE}.models")
    root.models = models
    qwen = _module(f"{_PACKAGE}.models.qwen2_5_vl", _QWEN_DIR)
    models.qwen2_5_vl = qwen

    for name in ("configuration_qwen2_5_vl", "modeling_qwen2_5_vl"):
        installed = importlib.import_module(f"transformers.models.qwen2_5_vl.{name}")
        sys.modules[f"{_PACKAGE}.models.qwen2_5_vl.{name}"] = installed
        setattr(qwen, name, installed)

    ross_dir = _QWEN_DIR / "modeling_ross"
    ross_pkg = _module(f"{_PACKAGE}.models.qwen2_5_vl.modeling_ross", ross_dir)
    qwen.modeling_ross = ross_pkg

    path = _QWEN_DIR / "modeling_qwen2_5_vl_ross.py"
    name = f"{_PACKAGE}.models.qwen2_5_vl.modeling_qwen2_5_vl_ross"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    qwen.modeling_qwen2_5_vl_ross = module
    spec.loader.exec_module(module)

    denoiser = sys.modules[f"{_PACKAGE}.models.qwen2_5_vl.modeling_ross.denoiser_sd"]
    return module, denoiser


_ross_module, _denoiser_module = _load_upstream_ross()

Qwen2_5_VLConfigROSS = _ross_module.Qwen2_5_VLConfigROSS
Qwen2_5_VLROSSOutput = _ross_module.Qwen2_5_VLROSSOutput
Qwen2_5_VLForConditionalGenerationROSSBase = (
    _ross_module.Qwen2_5_VLForConditionalGenerationROSS
)
OriginalRossStableDiffusionXOmni = _denoiser_module.RossStableDiffusionXOmni
UNet2DConditionModel = _denoiser_module.UNet2DConditionModel
