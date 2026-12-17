import os
import os.path as osp
import random
import numpy as np
import torch
import gc
import hashlib
from dataclasses import dataclass, field
from typing import Optional, List
import pathlib
import transformers as tf
from datasets import Emu3SFTDataset
import sys
import json
import torch.distributed as dist
from datetime import datetime
import threading
from queue import Queue

# ---------------------------------------------------------------------------
# Precision-alignment seeding (msprobe). Runs at import time, matching clean.
# msprobe (MindStudio Precision Toolkit) is an external, non-pip tool; guard so
# the training path still imports in environments without it. When msprobe is
# absent, the opt-in set_reproducibility() / disable_model_dropout() (gated by
# --deterministic) provide the equivalent pure-torch determinism.
# ---------------------------------------------------------------------------
try:
    from msprobe.pytorch import seed_all
    seed_all(seed=1234, mode=True, rm_dropout=True)
except ImportError:
    pass
# 获取当前脚本的目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取父目录(即包含train和reference的目录)
parent_dir = os.path.dirname(current_dir)
# 添加reference/Emu3路径到sys.path
sys.path.append(os.path.join(parent_dir, "reference", "Emu3"))
from emu3.mllm import Emu3Config, Emu3Tokenizer, Emu3ForCausalLM, Emu3MoE, Emu3MoEConfig
from transformers import AutoModel,Trainer
from datasets import Emu3DrivingDataset
from datasets import Emu3DrivingVAVADataset
from datasets import Emu3DrivingNuplan6VADataset
from torch.utils.data import WeightedRandomSampler, DataLoader

# ---------------------------------------------------------------------------
# Device detection: NPU > CUDA > CPU  (override via DEVICE env var)
# ---------------------------------------------------------------------------
_device_override = os.environ.get("DEVICE", "auto")
if _device_override == "npu":
    import torch_npu  # noqa: F401
    _device_type = "npu"
elif _device_override == "cuda":
    _device_type = "cuda"
elif _device_override == "cpu":
    _device_type = "cpu"
else:
    try:
        import torch_npu  # noqa: F401
        if hasattr(torch, "npu") and torch.npu.is_available():
            _device_type = "npu"
        else:
            raise ImportError
    except ImportError:
        if torch.cuda.is_available():
            _device_type = "cuda"
        else:
            _device_type = "cpu"


def device_manual_seed_all(seed: int):
    """Seed the device RNG(s) — pure-torch mirror of msprobe's device seeding."""
    if _device_type == "npu":
        torch.npu.manual_seed_all(seed)
    elif _device_type == "cuda":
        torch.cuda.manual_seed_all(seed)


def device_synchronize():
    """Device-agnostic synchronize (replaces torch.cuda.synchronize)."""
    if _device_type == "npu":
        torch.npu.synchronize()
    elif _device_type == "cuda":
        torch.cuda.synchronize()


def device_empty_cache():
    """Device-agnostic empty_cache (replaces torch.cuda.empty_cache)."""
    if _device_type == "npu":
        torch.npu.empty_cache()
    elif _device_type == "cuda":
        torch.cuda.empty_cache()


class MemoryEfficientTrainer(tf.Trainer):
    """最简单的显存回收Trainer"""
    def evaluation_loop(self, dataloader, description, prediction_loss_only=None, ignore_keys=None, metric_key_prefix="eval"):
        # 评估前清理显存
        device_empty_cache()
        gc.collect()

        # 执行评估
        result = super().evaluation_loop(dataloader, description, prediction_loss_only, ignore_keys, metric_key_prefix)

        # 评估后清理显存
        device_empty_cache()
        gc.collect()
        
        return result

class LoggingTrainer(tf.Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_queue = None
        # Only the main process will handle file I/O and the logging thread.
        if self.state.is_world_process_zero:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            log_filename = f"sample_log_consolidated_{timestamp}.json"
            self.log_filepath = osp.join(self.args.output_dir, log_filename)

            self.log_queue = Queue()
            self.logging_thread = threading.Thread(target=self._log_writer, daemon=True)
            self.logging_thread.start()

        # Data hash logging for cross-platform (NPU vs GPU) data-order verification
        # (opt-in via --log_data_hash). All ranks record.
        self._hash_logfile = None
        if getattr(self.args, 'log_data_hash', False):
            rank = dist.get_rank() if dist.is_initialized() else 0
            hash_dir = os.path.join(self.args.output_dir, 'data_hashes')
            os.makedirs(hash_dir, exist_ok=True)
            hash_path = os.path.join(hash_dir, f'rank{rank}.jsonl')
            self._hash_logfile = open(hash_path, 'w')
            if self.state.is_world_process_zero:
                print(f'[DataHash] Logging batch hashes to {hash_path}')

    def create_optimizer(self):
        opt = super().create_optimizer()
        # NpuFusedAdamW: enabled by default on NPU (verified in clean config).
        if _device_type == "npu":
            from torch_npu.optim import NpuFusedAdamW
            fused_opt = NpuFusedAdamW(
                self.model.parameters(),
                lr=self.args.learning_rate,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon,
                weight_decay=self.args.weight_decay,
            )
            print(f"[NPU] Optimizer replaced: {type(opt).__name__} -> NpuFusedAdamW")
            return fused_opt
        print(f"[NPU] Optimizer: {type(opt).__name__} (NpuFusedAdamW disabled, device={_device_type})")
        return opt

    # Non-model keys added by VAVA/AR datasets that Emu3MoE.forward() doesn't accept.
    # Pop in both training_step and compute_loss so evaluation doesn't crash on them.
    _VAVA_EXTRA_KEYS = {"pre_action", "token", "vlm_input_ids", "vlm_attention_mask", "vlm_labels", "action_input_ids"}

    def _strip_non_model_keys(self, inputs: dict) -> dict:
        """Remove dataset keys that aren't accepted by model.forward().

        Mutates inputs in place and returns it for convenience.
        """
        inputs.pop("index", None)
        inputs.pop("cmd", None)
        for k in self._VAVA_EXTRA_KEYS:
            inputs.pop(k, None)
        return inputs

    def compute_loss(self, model, inputs, return_outputs=False):
        """Strip non-model keys before model(**inputs) — mirrors training_step.

        Without this, evaluation (which calls compute_loss → model(**inputs) via
        prediction_step) crashes with ``unexpected keyword argument 'pre_action'``
        when the dataset adds VAVA / AR auxiliary keys.
        """
        self._strip_non_model_keys(inputs)
        return super().compute_loss(model, inputs, return_outputs=return_outputs)

    def _log_writer(self):
        log_data = {}
        with open(self.log_filepath, 'w') as f:
            while True:
                # Blocks until an item is available
                data = self.log_queue.get()
                
                # A sentinel value (None) indicates the end of training
                if data is None:
                    break
                
                step, indices = data
                log_data[step] = indices
                
                # Overwrite the file with the updated data at each step
                f.seek(0)
                json.dump(log_data, f, indent=4)
                f.truncate()
                f.flush() # Ensure data is written to disk

    def training_step(self, model: torch.nn.Module, inputs: dict) -> torch.Tensor:
        # Data hash logging -- compute BEFORE forward (the model can mutate inputs)
        if self._hash_logfile is not None:
            step = self.state.global_step
            batch_hash = compute_batch_hash(inputs)
            record = {'step': step, 'hash': batch_hash}
            self._hash_logfile.write(json.dumps(record) + '\n')
            self._hash_logfile.flush()  # survive crashes

        # Pop the index first, since it's not a model input.
        # Handle the case where 'index' might not be present in inputs
        indices = inputs.pop("index", None)
        # Pop VAVA/AR-only keys that the model forward doesn't accept
        self._strip_non_model_keys(inputs)

        loss = super().training_step(model, inputs)

        # Only proceed with logging if we have indices and are in training mode.
        # DRIVEVLA_SKIP_INDICES_GATHER=1: 跳过跨 rank all_gather_object(indices),
        # 仅 rank0 用本地 indices (该 host 侧 object gather 每步触发, 可放大 AR 跨 rank 不均衡)。
        # 仅在 logging_steps 边界触发, 并在 skip_inference 时跳过。
        _skip_gather = os.environ.get('DRIVEVLA_SKIP_INDICES_GATHER', '0') == '1'
        if indices is not None and self.is_in_train and self.state.global_step % self.args.logging_steps == 0 and not getattr(self.args, "skip_inference", False):
            if dist.is_initialized() and not _skip_gather:
                # 🔥 CRITICAL: ALL processes must participate in this collective operation
                gathered_indices_list = [None] * dist.get_world_size()
                dist.all_gather_object(gathered_indices_list, indices.cpu().tolist())

                # Only the main process will log the consolidated data
                if self.state.is_world_process_zero:
                    # Flatten the list of lists into a single list
                    consolidated_indices = [item for sublist in gathered_indices_list for item in sublist]
                    # Put the data into the queue for the logging thread to process.
                    self.log_queue.put((self.state.global_step, consolidated_indices))
            else:
                # Non-distributed case (或 SKIP_INDICES_GATHER=1): only main process logs
                if self.state.is_world_process_zero:
                    consolidated_indices = indices.cpu().tolist()
                    self.log_queue.put((self.state.global_step, consolidated_indices))

        return loss

    def __del__(self):
        # Gracefully shut down the logging thread
        if self.state.is_world_process_zero and hasattr(self, 'log_queue') and self.log_queue is not None:
            # Signal the logging thread to terminate
            self.log_queue.put(None)
            # Wait for the logging thread to finish its work
            self.logging_thread.join()


class WeightedSamplerTrainer(Trainer):
    def get_train_dataloader(self):
        # 从 train_dataset 中获取 sample_weights
        sample_weights = torch.tensor(
            self.train_dataset.sample_weights, dtype=torch.float32
        )
        # 用 sample_weights 构建 WeightedRandomSampler
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )

        return DataLoader(
            self.train_dataset,
            batch_size=self.args.train_batch_size,
            sampler=sampler,
            collate_fn=self.data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="BAAI/Emu3-Gen")
    model_config_path: Optional[str] = field(default="pretrain/Emu3-Base")

@dataclass
class DataArguments:
    data_path: Optional[str] = field(default=None)
    null_prompt_prob: float = field(default=0.05)
    apply_loss_on_only_vision: bool = field(default=True)
    apply_loss_on_only_text: bool = field(default=False)
    apply_loss_on_only_action: bool = field(default=False) 
    ignore_index: int = field(default=-100)
    visual_token_pattern: str = field(default="<|visual token {token_id:0>6d}|>")
    codebook_size: Optional[int] = field(default=32768)
    frames: int = field(default=4)
    VL: bool = field(default=False)
    actions: bool = field(default=False)
    actions_format: str = field(default="openvla")
    action_frames: int = field(default=8)
    use_gripper: bool = field(default=False)
    action_tokenizer_path: Optional[str] = field(default=None)
    video_format: str = field(default=None)
    random_frame_sampling: bool = field(default=True)
    raw_image: bool = field(default=False)
    post_training: bool = field(default=False)
    datasets_weight: bool = field(default=False)
    without_text: bool = field(default=False)
    real_robot: bool = field(default=False)
    driving: bool = field(default=False)
    use_previous_actions: bool = field(default=False)
    use_flip: bool = field(default=False)
    cur_frame_idx: int = field(default=3)
    data_type: str = field(default="navsim") 
    vq_root: str = field(default="/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/data/nuplan/processed_data/vq_codes")
    pre_action_frames: int = field(default=3)
    resolution: str = field(default="36,64")
    action_hz: float = field(default=2)
    va_pair_num: int = field(default=6)
    
@dataclass
class TrainingArguments(tf.TrainingArguments):
    report_to: List[str] = field(default_factory=list)
    remove_unused_columns: bool = field(default=False)
    min_learning_rate: Optional[float] = field(default=None)
    attn_type: Optional[str] = field(default=None)  # None → auto: npu_fusion on NPU, fa2 on CUDA (脚本解析 auto 并传 --attn_type)
    image_area: Optional[int] = field(default=None)
    max_position_embeddings: Optional[int] = field(default=None)
    from_scratch: bool = field(default=False)
    dataloader_num_workers: Optional[int] = field(default=0)
    evaluation_strategy: str = field(default="steps")  # or "epoch"
    eval_steps: Optional[int] = field(default=1000)     # 每 1000 step 验证一次
    per_device_eval_batch_size: Optional[int] = field(default=1)
    eval_accumulation_steps: Optional[int] = field(default=1)
    save_on_each_node: bool = field(default=False)  # 只在主节点保存
    save_only_model: bool = field(default=False)
    deterministic: bool = field(default=False)  # enable strict reproducibility for NPU vs GPU debugging
    log_data_hash: bool = field(default=False)  # log SHA256 hash per batch for cross-platform data verification

def load_model(model_args, model_config, training_args):
    """
    Load model based on whether to train from scratch or fine-tune from a pre-trained model.
    """
    # Map CLI shorthand to the HF/model implementation name — Emu3's attention
    # classes key on "flash_attention_2", not "fa2". On NPU the verified path is
    # "npu_fusion" (monkey-patched to npu_flash_attn_func below); on CUDA it is
    # flash_attention_2 (falls back to sdpa if flash-attn isn't installed).
    attn_impl = training_args.attn_type
    if attn_impl in ("fa2", "flash_attention_2"):
        if _device_type != "cuda":
            raise ValueError(
                f"attn_type='{attn_impl}' is CUDA-only (got device={_device_type}); "
                f"use attn_type='npu_fusion' on NPU (sdpa 加载 + BSH monkey-patch) or 'sdpa'."
            )
        else:
            try:
                import flash_attn  # noqa: F401
            except ImportError:
                attn_impl = "sdpa"
                print("[Device] flash-attn not installed — falling back to sdpa")
    attn_impl = {"fa2": "flash_attention_2"}.get(attn_impl, attn_impl)
    print(f"[Device] attention implementation: {attn_impl}")

    if training_args.from_scratch:
        model_config.torch_dtype = torch.bfloat16 if training_args.bf16 else None
        model_config.attn_implementation = attn_impl
        model = Emu3MoE(config=model_config)
    else:
        # Suppress DeepSpeed auto-init during model loading — the Trainer
        # will wrap the model with DeepSpeed later. Without this, ZeRO-3's
        # batch-size assertion fires before the Trainer can set the values.
        _ds_env = os.environ.pop("DS_CONFIG", None)
        _cf_env = os.environ.pop("CONFIG_FILE", None)
        try:
            _load_attn_impl = attn_impl
            if attn_impl == "npu_fusion":
                _load_attn_impl = "sdpa"  # load with sdpa, swap after
            model = Emu3MoE.from_pretrained(
                model_args.model_name_or_path,
                config=model_config,
                attn_implementation=_load_attn_impl,
                torch_dtype=torch.bfloat16 if training_args.bf16 else None,
            )
        finally:
            if _ds_env is not None:
                os.environ["DS_CONFIG"] = _ds_env
            if _cf_env is not None:
                os.environ["CONFIG_FILE"] = _cf_env

    # NPU: monkey-patch self_attn.forward with npu_flash_attn_func.
    # Verified BSH pipeline (q/k/v stay [B,S,H,D] contiguous, no .transpose(1,2),
    # RoPE broadcast via unsqueeze_dim=2, FA called with 3D "BSH" inputs,
    # output [B,S,H*D] feeds o_proj directly). Removes every layout transpose
    # in the chain — the non-contiguous BSND path pays ~5 TransposeAiCore
    # kernels/layer-pass inside the ACL ops.
    if _device_type == "npu" and attn_impl == "npu_fusion":
        from emu3.mllm.npu_flash_attention import npu_flash_attn_func
        from emu3.mllm.modeling_emu3 import apply_rotary_pos_emb

        def _npu_fusion_forward_bsh(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None, output_attentions=False, use_cache=False):
            bsz, q_len, _ = hidden_states.size()
            # [B,S,H,D] contiguous views of the projection outputs — no transpose.
            query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
            key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
            value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
            kv_seq_len = key_states.shape[1]  # BSHD: seq sits on dim 1
            cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
            query_states, key_states = apply_rotary_pos_emb(
                query_states, key_states, cos.to(query_states.dtype), sin.to(query_states.dtype),
                position_ids, unsqueeze_dim=2)
            # Flatten back to [B,S,H*D] (zero-copy view; RoPE output of a
            # contiguous input stays contiguous — reshape fallback is a guard).
            query_states = query_states.view(bsz, q_len, -1) if query_states.is_contiguous() else query_states.reshape(bsz, q_len, -1)
            key_states = key_states.view(bsz, q_len, -1) if key_states.is_contiguous() else key_states.reshape(bsz, q_len, -1)
            value_states = value_states.reshape(bsz, q_len, -1)
            scale = 1.0 / (self.head_dim ** 0.5)
            attn_output = npu_flash_attn_func(
                query_states, key_states, value_states,
                dropout_p=self.attention_dropout if self.training else 0.0,
                softmax_scale=scale, causal=True, head_dim=self.head_dim)
            attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)
            attn_output = self.o_proj(attn_output)
            return attn_output, None, past_key_value

        import types
        for layer in model.model.layers:
            layer.self_attn.forward = types.MethodType(_npu_fusion_forward_bsh, layer.self_attn)
        print("[NPU] Monkey-patched to npu_fusion attention (via npu_flash_attn_func, layout=BSH)")

    # Training best-practice: disable KV cache during training (no generation,
    # saves ~2 GiB of peak memory).
    model.config.use_cache = False

    return model

def get_dataset(data_args, tokenizer):
    """
    Initialize and return the training dataset.
    """
    if data_args.post_training:
        return Emu3WorldModelDataset(data_args, tokenizer=tokenizer)
    elif data_args.real_robot:
        return Emu3RealRobotDataset(data_args, tokenizer=tokenizer)
    elif data_args.driving:
        return Emu3DrivingDataset(data_args, tokenizer=tokenizer)
    return Emu3SFTDataset(data_args, tokenizer=tokenizer)

def get_dataset_split(data_args, tokenizer):
    if data_args.data_type == "navsim_vava":
        full_dataset = Emu3DrivingVAVADataset(data_args, tokenizer=tokenizer)
    elif data_args.data_type == "nuplan_6va":
        full_dataset = Emu3DrivingNuplan6VADataset(data_args, tokenizer=tokenizer)
    else:
        full_dataset = Emu3DrivingDataset(data_args, tokenizer=tokenizer)
        
    split = full_dataset.train_test_split(test_size=0.05, seed=42)
    return split["train"], split["test"]

def update_configs(model_config, args, fields):
    cross_update = lambda a, b, field_name: (
        setattr(b, field_name, getattr(a, field_name))
        if getattr(b, field_name, None) is None else
        setattr(a, field_name, getattr(b, field_name))
    )

    for f in fields:
        cross_update(model_config, args, f)


def set_reproducibility(seed: int, deterministic: bool = True):
    """Strict reproducibility setup for cross-platform (NPU vs GPU) comparison.

    Mirrors the msprobe.pytorch.seed_all() approach — see
    https://gitcode.com/Ascend/msprobe/blob/master/docs/zh/best_practices/train_debug_guide.md
    """
    # Python-level hash seed — must be set BEFORE any dict/set operations
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device_manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if _device_type == "cuda":
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            # NCCL deterministic communication (GPU)
            os.environ.setdefault("NCCL_DETERMINISTIC", "TRUE")
            os.environ.setdefault("NCCL_CROSS_NIC", "1")
        # HCCL (NPU) deterministic communication
        os.environ.setdefault("HCCL_DETERMINISTIC", "TRUE")
        # NPU non-saturation mode: ensure overflow → Inf/NaN (matches GPU default)
        os.environ.setdefault("INF_NAN_MODE_ENABLE", "1")

    return seed  # useful for callers to chain


def disable_model_dropout(model: torch.nn.Module) -> None:
    """Disable all dropout layers in the model for deterministic precision comparison.

    Walks the module tree and sets p=0 on every Dropout/DropoutNd instance.
    Mirrors msprobe.pytorch.seed_all(rm_dropout=True) behavior.
    """
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            module.p = 0.0
            print(f"[Reproducibility] Dropout disabled: {name}")


def compute_batch_hash(inputs):
    """Compute a deterministic SHA256 hash of a batch for cross-platform comparison.

    Each tensor is converted float32 -> CPU numpy -> tobytes() for bit-identical
    hashing across NPU and GPU platforms.
    """
    h = hashlib.sha256()
    for key in sorted(inputs.keys()):
        val = inputs[key]
        h.update(key.encode())
        if isinstance(val, torch.Tensor):
            h.update(val.detach().float().cpu().numpy().tobytes())
        elif val is None:
            h.update(b"<NONE>")
        elif isinstance(val, (list, tuple)):
            for v in val:
                if isinstance(v, torch.Tensor):
                    h.update(v.detach().float().cpu().numpy().tobytes())
                else:
                    h.update(str(v).encode())
        else:
            h.update(str(val).encode())
    return h.hexdigest()


def train():
    """
    Main function to train the model.
    """
    # Parse arguments
    parser = tf.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    print(f"[Device] detected: {_device_type}")

    # Strict reproducibility for cross-platform (NPU vs GPU) comparison (opt-in
    # via --deterministic). Mirrors msprobe.pytorch.seed_all() determinism.
    if training_args.deterministic:
        set_reproducibility(training_args.seed, deterministic=True)
        print(f"[Reproducibility] enabled (seed={training_args.seed})")

    # Handle resolution parameter conversion from string to tuple
    if isinstance(data_args.resolution, str):
        print(f"Converting resolution from string '{data_args.resolution}' to tuple")
        data_args.resolution = tuple(map(int, data_args.resolution.split(',')))
        print(f"Resolution after conversion: {data_args.resolution}")

    # Set environment variable for WANDB logging
    os.environ["WANDB_DIR"] = osp.join(training_args.output_dir, "wandb")

    # Load model configuration and tokenizer
    model_config = Emu3MoEConfig.from_pretrained(model_args.model_config_path)
    update_configs(model_config, training_args, ["image_area", "max_position_embeddings"])
    if training_args.min_learning_rate is not None:
        training_args.lr_scheduler_kwargs["min_lr"] = training_args.min_learning_rate
    tokenizer = Emu3Tokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.max_position_embeddings,
        padding_side="right",
        use_fast=False,
    )

    # Initialize model
    model = load_model(model_args, model_config, training_args)

    # Disable dropout for deterministic precision comparison (opt-in via
    # --deterministic). Mirrors msprobe.pytorch.seed_all(rm_dropout=True).
    if training_args.deterministic:
        disable_model_dropout(model)

    # Initialize dataset
    train_dataset, eval_dataset = get_dataset_split(data_args, tokenizer)
    # train_dataset = get_dataset(data_args, tokenizer)

    if data_args.datasets_weight:
        trainer = WeightedSamplerTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset, 
            tokenizer=tokenizer,
        )
    else:
        # Setup Trainer — LoggingTrainer (matches clean): handles VAVA non-model
        # key stripping, per-step index logging, and opt-in data-hash logging.
        trainer = LoggingTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,  # ✅ 加上这个
            tokenizer=tokenizer,
        )

    # 训练前显存碎片整理: init 阶段留下的碎片化缓存会让首步 kernel launch
    # (如 GatherElements) 偶发 OOM (errno 361001)。empty_cache+gc 归还显存留余量。
    device_synchronize()
    device_empty_cache()
    gc.collect()
    device_empty_cache()
    device_synchronize()
    if dist.is_initialized() and dist.get_rank() == 0:
        print("[MEM] 训练启动前显存清理完成 (empty_cache → gc → empty_cache → sync)")

    # 预热默认组 HCCL communicator: overlap=false 时该 communicator 惰性初始化推迟到
    # step1（HBM 高且碎片化），此处 dummy all_gather 在 HBM 低点提前建好，避 step1 OOM。
    # DRIVEVLA_HCCL_PREHEAT=0 可关。
    if os.environ.get('DRIVEVLA_HCCL_PREHEAT', '1') != '0' and dist.is_initialized():
        _dev = training_args.device
        _warm = torch.zeros(1, device=_dev)
        _out = [torch.zeros(1, device=_dev) for _ in range(dist.get_world_size())]
        dist.all_gather(_out, _warm)
        dist.barrier()
        del _warm, _out
        device_empty_cache()
        if dist.get_rank() == 0:
            print("[HCCL] 默认组 communicator 预热完成 (dummy all_gather)")

    # Check if resuming from checkpoint
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    # Save model and training state
    trainer.save_state()
    device_synchronize()
    trainer.save_model(training_args.output_dir)

if __name__ == "__main__":
    train()
