#!/usr/bin/env python3
"""
Unified training script for Qwen-VL VLA model
Combines Qwen-VL's multimodal capabilities with VLA action prediction
"""
import os
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _deterministic_requested(argv):
    for i, arg in enumerate(argv):
        if arg == "--deterministic":
            if i + 1 < len(argv):
                nxt = argv[i + 1].strip().lower()
                if nxt in {"true", "1", "yes"}:
                    return True
                if nxt in {"false", "0", "no"}:
                    return False
            return True
        if arg.startswith("--deterministic="):
            return arg.split("=", 1)[1].strip().lower() in {"true", "1", "yes"}
    return False


_NPU_DETERMINISTIC_ENV = {
    "HCCL_DETERMINISTIC": "TRUE",
    "INF_NAN_MODE_ENABLE": "1",
    "CLOSE_MATMUL_K_SHIFT": "1",
    "ATB_MATMUL_SHUFFLE_K_ENABLE": "0",
    "ACL_OP_DETERMINISTIC": "1",
    "TASK_QUEUE_ENABLE": "0",
    "FLAGS_npu_storage_format": "0",
}

if _deterministic_requested(sys.argv):
    for _key, _value in _NPU_DETERMINISTIC_ENV.items():
        os.environ.setdefault(_key, _value)

import logging
import pathlib
import random as _random
import pickle
from pathlib import Path
import numpy as _np
import torch

try:  # registers the "npu" backend on Ascend; ImportError on CUDA-only hosts
    import torch_npu  # noqa: F401
except ImportError:
    pass

from drivevla_ross.npu import apply_npu_kernel_patches
apply_npu_kernel_patches()

import transformers
from typing import Dict
from collections import defaultdict

# Add paths to import Qwen-VL components
qwen_vl_path = Path(__file__).parent.parent / "reference" / "Qwen2.5-VL" / "qwen-vl-finetune"
sys.path.append(str(qwen_vl_path))

# Ensure trainer monkey patches (optimizer grouping, print helpers) are applied
import qwenvl.train.trainer  # noqa: F401

# Optional utilities from trainer
from qwenvl.train.trainer import replace_qwen2_vl_attention_class  # noqa: F401

# Import Qwen-VL components
from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLConfig,
    AutoTokenizer,
    AutoProcessor,
    Trainer,
    TrainerCallback,
)

from drivevla_ross.qwen2_5_vl_ross import (
    Qwen2_5_VLConfigROSS,
    Qwen2_5_VLForConditionalGenerationROSS,
)



from qwenvl.dataset.data_qwen_vla import (
    make_supervised_data_module_navsim2_vla_ross,
    make_supervised_data_module_nuplan2_vla_ross
)
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)

# Import VLA-specific components
sys.path.append(str(qwen_vl_path / "qwenvl" / "utils"))
from token_utils import smart_load_model_and_tokenizer, prepare_action_tokenizer_mapping, check_and_add_vla_tokens

local_rank = None


def npu_fa2_available() -> bool:
    """Whether NPU FA2 is available on this process."""
    return hasattr(torch, "npu") and torch.npu.is_available()


class RossTrainer(Trainer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._acc_sum = defaultdict(float)
        self._acc_n = 0
        self._micro_in_accum = 0  # 当前累积里的 micro-step 计数

    def _log_mean_and_reset(self):
        if self._acc_n == 0:
            return
        mean_logs = {k: (s / float(self._acc_n)) for k, s in self._acc_sum.items()}

        # 仅主进程写
        acc = getattr(self, "accelerator", None)
        is_main = acc.is_main_process if acc is not None else self.is_world_process_zero()
        if is_main:
            self.log(mean_logs)

        self._acc_sum.clear()
        self._acc_n = 0

    def training_step(self, model, inputs, num_items_in_batch=None):
        t0 = time.perf_counter() if _STEP_TIMING else None
        loss = super().training_step(model, inputs, num_items_in_batch)

        # 累积 forward 写入的 _last_logs
        logs = getattr(model, "_last_logs", None)
        if logs:
            if _STEP_TIMING:
                _device_synchronize()
                step_s = time.perf_counter() - t0
                logs["step_time_s"] = step_s
                logs["samples_per_s"] = (
                    float(self.args.per_device_train_batch_size * self.args.world_size)
                    / max(step_s, 1e-9)
                )
            ids = inputs.get("input_ids") if isinstance(inputs, dict) else None
            if isinstance(ids, torch.Tensor) and ids.dim() >= 2:
                logs["seq_len"] = float(ids.shape[-1])
            for k, v in logs.items():
                try:
                    self._acc_sum[k] += float(v)
                except Exception:
                    pass
            self._acc_n += 1

        # 统计当前累积内的 micro-step，并在到达 optimizer step 时输出
        self._micro_in_accum += 1
        gas = max(1, int(self.args.gradient_accumulation_steps))
        if self._micro_in_accum % gas == 0:
            self._log_mean_and_reset()

        return loss


class SkipLastLayersCheckpointCallback(TrainerCallback):
    """Keep the last N decoder layers out of gradient checkpointing."""

    def __init__(self, n: int):
        self.n = max(0, int(n))

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if self.n <= 0 or model is None:
            return
        module = model
        layers = None
        for _ in range(6):
            language_model = getattr(getattr(module, "model", module), "language_model", None)
            if language_model is not None and hasattr(language_model, "layers"):
                layers = language_model.layers
                break
            if hasattr(module, "module"):
                module = module.module
            else:
                break
        if layers is None:
            rank0_print("[gc] skip-last: could not locate decoder layers")
            return
        count = min(self.n, len(layers))
        for layer in layers[-count:]:
            if hasattr(layer, "gradient_checkpointing"):
                layer.gradient_checkpointing = False
        rank0_print(f"[gc] skipping checkpoint on last {count}/{len(layers)} decoder layers")


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def _device_manual_seed_all(seed: int) -> None:
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.manual_seed_all(seed)
    elif torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device_synchronize() -> None:
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()


_STEP_TIMING = os.getenv("ROSS_STEP_TIMING", "1") == "1"


def set_reproducibility(seed: int, deterministic: bool = False) -> int:
    """Seed all RNGs and, when requested, enable deterministic execution."""
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    _random.seed(seed)
    _np.random.seed(seed)
    torch.manual_seed(seed)
    _device_manual_seed_all(seed)

    if deterministic:
        # Strict mode: fail loudly instead of silently using a non-deterministic
        # kernel (e.g. attention backward / cuBLAS without a fixed workspace).
        torch.use_deterministic_algorithms(True, warn_only=False)
        if hasattr(torch, "npu") and torch.npu.is_available():
            try:
                torch.npu.conv.allow_hf32 = False
                torch.npu.matmul.allow_hf32 = False
            except Exception as exc:
                rank0_print(f"[Reproducibility] failed to disable NPU HF32: {exc!r}")
            for key, value in _NPU_DETERMINISTIC_ENV.items():
                os.environ.setdefault(key, value)
        else:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            os.environ.setdefault("NCCL_DETERMINISTIC", "TRUE")
    return seed


def disable_model_dropout(model: torch.nn.Module) -> int:
    """Set every Dropout module's probability to zero."""
    n = 0
    for _, module in model.named_modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            if module.p != 0.0:
                module.p = 0.0
                n += 1
    rank0_print(f"[Reproducibility] disabled {n} Dropout modules")
    return n


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""
    if trainer.deepspeed:
        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)

def setup_vla_model_and_tokenizer(model_args, training_args):
    """
    Complete VLA model setup: load model, configure training parameters, and set up tokenizer
    """
    
    import json as _json
    _cfg_path = os.path.join(model_args.model_name_or_path, "config.json")
    _family = "qwen25"
    if os.path.exists(_cfg_path):
        with open(_cfg_path) as _cfg_f:
            if _json.load(_cfg_f).get("model_type") == "qwen3_vl":
                _family = "qwen3vl"
    model_type = "qwen3vl_ross" if _family == "qwen3vl" else "qwen2.5vl_ross"
    rank0_print(f"[model] backbone family: {_family}")

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)

    if _family == "qwen3vl":
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
        from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
        from drivevla_ross.qwen3_vl_ross import (
            Qwen3VLConfigROSS,
            Qwen3VLForConditionalGenerationROSS,
        )

        model_class = Qwen3VLForConditionalGenerationROSS
        base_cfg = Qwen3VLConfig.from_pretrained(
                model_args.model_name_or_path, trust_remote_code=True
        )
        cfg_kwargs = base_cfg.to_dict()
        if "enable_ross" in cfg_kwargs:
            ross_cfg = Qwen3VLConfigROSS(**cfg_kwargs)
        else:
            ross_cfg = Qwen3VLConfigROSS(
                **cfg_kwargs,
                enable_ross=True,
                extract_image_hidden=True,
                extract_action_hidden=True,
                sd_model_path=model_args.sd_model_path,
            )
        use_npu_fa2 = os.getenv("ROSS_NPU_FA2", "0") == "1"
        if use_npu_fa2 and npu_fa2_available():
            attn_impl = "flash_attention_2"
            rank0_print("[device] Qwen3-VL NPU FA2: enabled")
        else:
            attn_impl = "sdpa"
            if use_npu_fa2:
                rank0_print("[device] Qwen3-VL NPU FA2 unavailable; using sdpa")
    else:
        model_class = Qwen2_5_VLForConditionalGenerationROSS
        base_cfg = Qwen2_5_VLConfig.from_pretrained(
                model_args.model_name_or_path, trust_remote_code=True
        )
        if "enable_ross" in base_cfg.to_dict().keys():
            ross_cfg = Qwen2_5_VLConfigROSS(
                    **base_cfg.to_dict(),
            )
        else:
            ross_cfg = Qwen2_5_VLConfigROSS(
                    **base_cfg.to_dict(),
                    enable_ross=True,
                    extract_image_hidden=True,
                    extract_action_hidden=True,
                    sd_model_path=model_args.sd_model_path,
                )
        attn_impl = "flash_attention_2"
    if training_args.bf16:
        load_dtype = torch.bfloat16
    elif training_args.fp16:
        load_dtype = torch.float16
    else:
        load_dtype = torch.float32
    model = model_class.from_pretrained(
            model_args.model_name_or_path,
            config=ross_cfg,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_impl,
            torch_dtype=load_dtype,
            trust_remote_code=True,
    )
    from diffusers import AutoencoderKL
    from drivevla_ross.denoiser_sd import UNet2DConditionModel
    model.vae = AutoencoderKL.from_pretrained(model_args.sd_model_path.replace("/unet", "/vae"), torch_dtype=model.dtype)
    model.vae.eval()
    model.vae.requires_grad_(False)
    model.denoiser.unet = UNet2DConditionModel.from_pretrained(model_args.sd_model_path, torch_dtype=model.dtype)
    model.denoiser.unet.train()
    model.denoiser.unet.requires_grad_(True)
    # These raw Parameters are absent from the Qwen checkpoint. HF's
    # low_cpu_mem_usage path materializes missing tensors without running the
    # constructor defaults, so restore the intended zero initialization.
    with torch.no_grad():
        model.denoiser.pos_embed.zero_()
        model.denoiser.factor.zero_()
        model.denoiser.factor_a.zero_()

    tokenizer, model, _ = check_and_add_vla_tokens(tokenizer, model)

    if bool(getattr(model_args, "deterministic", False)):
        _seed = int(getattr(training_args, "seed", 42))
        set_reproducibility(_seed, deterministic=True)
        disable_model_dropout(model)
        rank0_print(f"[Reproducibility] seed={_seed} deterministic=True")
    
    rank0_print(f"Loaded {model_class.__name__} from {model_args.model_name_or_path}")

    if _family == "qwen3vl":
        image_processor = Qwen3VLProcessor.from_pretrained(
            model_args.model_name_or_path
        ).image_processor
    else:
        image_processor = AutoProcessor.from_pretrained(model_args.model_name_or_path).image_processor

    tokenizer.model_max_length = training_args.model_max_length
    tokenizer.padding_side = "right"
    
    model.config.use_cache = False
    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
    
    # Configure which parts of the model to train
    # Vision encoder
    if getattr(model_args, 'tune_mm_vision', True):
        for n, p in model.visual.named_parameters():
            p.requires_grad = True
        rank0_print("Vision encoder: TRAINABLE")
    else:
        for n, p in model.visual.named_parameters():
            p.requires_grad = False
        rank0_print("Vision encoder: FROZEN")
    
    # Vision-language connector (merger)
    if getattr(model_args, 'tune_mm_mlp', True):
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = True
        rank0_print("Vision-language merger: TRAINABLE")
    else:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = False
        rank0_print("Vision-language merger: FROZEN")
    
    # Language model
    if getattr(model_args, 'tune_mm_llm', True):
        for n, p in model.model.named_parameters():
            p.requires_grad = True
        model.lm_head.requires_grad = True
        rank0_print("Language model: TRAINABLE")
    else:
        for n, p in model.model.named_parameters():
            p.requires_grad = False
        model.lm_head.requires_grad = False
        rank0_print("Language model: FROZEN")
    
    # Denoiser
    for n, p in model.denoiser.named_parameters():
        p.requires_grad = True
    rank0_print("Denoiser: TRAINABLE")

    # VAE
    for n, p in model.vae.named_parameters():
        p.requires_grad = False
    rank0_print("VAE: FROZEN")
    
    def count(m):
        tot = sum(p.numel() for p in m.parameters())
        trn = sum(p.numel() for p in m.parameters() if p.requires_grad)
        return tot, trn

    tot, trn = count(model)
    if local_rank in (0, None):
        print(f"[PARAM] total={tot/1e6:.1f}M, trainable={trn/1e6:.1f}M")

    # 粗估初始化上界（单卡、ZeRO-3 之前）
    bytes_per_param = 4 if model.dtype == torch.float32 else 2
    adam_state = 16       # Adam m,v 各 8B
    master_fp32 = 4       # FP32 master
    rough = trn*(bytes_per_param+adam_state+master_fp32)/(1024**3)
    print(f"[EST] optimizer+master upper bound ~= {rough:.1f} GiB")

    return model, tokenizer, image_processor, model_type

def setup_vla_data_args(data_args, image_processor, model_type):
    """Setup data arguments for VLA training"""
    # Standard Qwen-VL data args
    data_args.image_processor = image_processor
    data_args.model_type = model_type
    if hasattr(data_args, 'max_pixels'):
        data_args.image_processor.max_pixels = getattr(data_args, 'max_pixels', 1280*28*28)
    if hasattr(data_args, 'min_pixels'):
        data_args.image_processor.min_pixels = getattr(data_args, 'min_pixels', 256*28*28)
        
    data_args.image_processor.size = {
        "longest_edge": data_args.max_pixels,
        "shortest_edge": data_args.min_pixels
    }
    
    # VLA-specific args (with defaults)
    data_args.use_actions = getattr(data_args, 'use_actions', True)
    data_args.actions_format = getattr(data_args, 'actions_format', 'fast')
    data_args.action_tokenizer_path = getattr(data_args, 'action_tokenizer_path', None)
    data_args.action_dim = getattr(data_args, 'action_dim', 3)  # steering, acceleration, braking
    
    # Driving-specific args
    data_args.use_previous_actions = getattr(data_args, 'use_previous_actions', False)
    data_args.cur_frame_idx = getattr(data_args, 'cur_frame_idx', 3)
    
    rank0_print(f"VLA Data Config:")
    rank0_print(f"  - use_actions: {data_args.use_actions}")
    rank0_print(f"  - actions_format: {data_args.actions_format}")
    rank0_print(f"  - action_tokenizer_path: {data_args.action_tokenizer_path}")
    rank0_print(f"  - action_dim: {data_args.action_dim}")
    
    return data_args

def train():
    global local_rank
    
    # Parse arguments
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    
    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    _det = bool(getattr(model_args, "deterministic", False))
    if _det:
        _seed = int(getattr(training_args, "seed", 42))
        os.environ.setdefault("PYTHONHASHSEED", str(_seed))
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ.setdefault("NCCL_DETERMINISTIC", "TRUE")
        os.environ.setdefault("HCCL_DETERMINISTIC", "TRUE")
        set_reproducibility(_seed, deterministic=False)
        rank0_print(f"[Reproducibility] pre-model seed={_seed} deterministic={_det}")
    
    rank0_print("="*50)
    rank0_print("Qwen-VL VLA Training Setup")
    rank0_print("="*50)
    
    # Setup model and tokenizer (includes all training configuration)
    model, tokenizer, image_processor, model_type = setup_vla_model_and_tokenizer(model_args, training_args)
    
    # Setup data
    data_args = setup_vla_data_args(data_args, image_processor, model_type)
    
    if data_args.dataset_type == "navsim2va_ross":
        data_module = make_supervised_data_module_navsim2_vla_ross(tokenizer=tokenizer, data_args=data_args)
    elif data_args.dataset_type == "nuplan2va_ross":
        data_module = make_supervised_data_module_nuplan2_vla_ross(tokenizer=tokenizer, data_args=data_args)
    else:
        raise ValueError(f"Unsupported dataset type: {data_args.dataset_type}")
    rank0_print("Using standard VLA data format")
    
        
    # Create trainer
    trainer = RossTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        **data_module
    )
    
    gc_skip = int(os.getenv("ROSS_GC_SKIP_LAST_LAYERS", "0"))
    if gc_skip > 0:
        trainer.add_callback(SkipLastLayersCheckpointCallback(gc_skip))

    # Print dataloader len
    if torch.distributed.get_rank() == 0:
        rank0_print(f"dataloader len:")
        rank0_print(f"{len(trainer.get_train_dataloader())}")
        rank0_print(f"{training_args.gradient_accumulation_steps}")
        print("len(train_dataset) =", len(data_module["train_dataset"]))
        print("per_device_train_batch_size =", training_args.per_device_train_batch_size)
        print("TrainingArguments.world_size =", training_args.world_size)
        print("torch.distributed.get_world_size() =", torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1)
    
    # Start training
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        rank0_print("Checkpoint found, resuming training...")
        trainer.train(resume_from_checkpoint=True)
    else:
        rank0_print("Starting training from scratch...")
        trainer.train()
    
    trainer.save_state()

    if os.getenv("ROSS_SAVE_MODEL", "1") == "1":
        if hasattr(data_args, "image_processor"):
            data_args.image_processor.save_pretrained(training_args.output_dir)
        tokenizer.save_pretrained(training_args.output_dir)
        model.config.use_cache = True
        safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
    else:
        rank0_print("[save] ROSS_SAVE_MODEL=0; skipped model/tokenizer checkpoint")
    
    rank0_print("="*50)
    rank0_print("Training completed successfully!")
    rank0_print(f"Model saved to: {training_args.output_dir}")
    rank0_print("="*50)

if __name__ == "__main__":
    train()
