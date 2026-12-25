# coding=utf-8
"""Static verification that modeling_emu3.py kept the required NPU optimisations
and dropped the default-off experimental code (timing probes, fused-QKV, the
FALSIFIED cross-layer residual chain, Pi0 FA, and the selective-checkpoint
save-qkv/selective-CE variants).

These checks are pure string/grep based — they do NOT require an NPU or
torch_npu install, so they run in any CI environment. They guard against an
over-eager cleanup deleting a default-on optimisation or re-introducing a
default-off block.
"""
import ast
import py_compile
import re
from pathlib import Path

MODELING = Path(__file__).resolve().parents[1] / "emu3" / "mllm" / "modeling_emu3.py"
SRC = MODELING.read_text(encoding="utf-8")


# --- helpers -----------------------------------------------------------------

def _count(pattern: str) -> int:
    return len(re.findall(pattern, SRC))


# --- kept: default-on NPU op inlining ---------------------------------------

def test_npu_rmsnorm_branch_kept():
    # Emu3RMSNorm.forward NPU path
    assert "npu_rms_norm" in SRC, "Emu3RMSNorm NPU branch was removed"


def test_npu_rope_branch_kept():
    # apply_rotary_pos_emb NPU path
    assert "npu_rotary_mul" in SRC, "apply_rotary_pos_emb NPU branch was removed"


def test_npu_swiglu_branch_kept():
    # Emu3MLP NPU swiglu path
    assert "npu_swiglu" in SRC, "Emu3MLP npu_swiglu branch was removed"


def test_default_on_flags_kept():
    for flag in ("_NPU_RMSNORM", "_NPU_ROPE", "_NPU_SWIGLU",
                 "_NPU_ADD_RMSNORM", "_FUSED_CE", "_FUSED_GATEUP", "_GC_SKIP_LAST"):
        assert re.search(rf"\b{flag}\b", SRC), f"default-on flag {flag} missing"


def test_fused_add_rms_norm_kept():
    # post-attention fused Add+RMSNorm call must survive (default-on optimisation)
    assert _count(r"fused_add_rms_norm\(") >= 1, "fused_add_rms_norm call site removed"


def test_fused_chunked_linear_cross_entropy_kept():
    assert "from emu3.mllm.fused_chunked_ce import fused_chunked_linear_cross_entropy" in SRC
    assert re.search(r"fused_chunked_linear_cross_entropy\(", SRC), \
        "fused_chunked_linear_cross_entropy call removed"


def test_npu_flash_attention_routing_kept():
    # native transformers npu_flash_attention override
    assert "npu_flash_attn_func" in SRC, "NPU flash attention routing removed"


def test_fused_gateup_branch_kept():
    # _FUSED_GATEUP branch in Emu3MLP.forward (single MatMul + npu_swiglu)
    assert re.search(r"if _FUSED_GATEUP:", SRC), "FUSED_GATEUP branch removed"


# --- removed: default-off experimental code ---------------------------------

REMOVED = [
    "_FUSED_QKV",
    "_FUSED_RESIDUAL_CHAIN",
    "_PI0_FA",
    "_PI0_FA_MASK_CACHE",
    "_GC_SAVE_QKV",
    "_GC_SAVE_DOWN",
    "_GC_SAVE_INTERMEDIATE",
    "_SAVE_QKV_NOOP",
    "_save_qkv_policy",
    "_save_qkv_ctx_fn",
    "_GC_SELECTIVE_CE",
    "_timing_event_start",
    "_timing_event_end",
    "_NPU_EVENT_OK",
    "_submodule_times",
    "reset_submodule_times",
    "residual_carry",
    "return_residual",
    "chunked_lm_head_cross_entropy_fn",
    "chunked_lm_head_cross_entropy_selective",
    "_npu_fa_pi0",
    "_pi0_fa_bool_mask",
]


def test_removed_symbols_absent():
    missing = [sym for sym in REMOVED if sym in SRC]
    assert not missing, f"removed symbols still present: {missing}"


def test_no_timing_blocks():
    # no `if _timing:` branches should remain
    assert _count(r"\bif _timing:") == 0, "timing branch still present"


def test_no_fused_residual_chain_logic():
    assert "_FUSED_RESIDUAL_CHAIN" not in SRC
    # the chain deferred-final-norm helper must be gone
    assert "fused_final" not in SRC


# --- file still parses -------------------------------------------------------

def test_modeling_compiles():
    py_compile.compile(str(MODELING), doraise=True)


def test_modeling_parses_ast():
    ast.parse(SRC)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
