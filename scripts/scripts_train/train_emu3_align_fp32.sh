#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"

export DEVICE=npu
export HCCL_IFNAME=${HCCL_IFNAME:-enp39s0f3}
export HCCL_SOCKET_IFNAME=${HCCL_IFNAME}
export HCCL_CONNECT_TIMEOUT=7200
export HCCL_EXEC_TIMEOUT=7200

# Paths
DATAPATH="$ROOT/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s.pkl"
ACTION_TOKENIZER_PATH="$ROOT/configs/fast"
MODEL_NAME_OR_PATH="$ROOT/pretrained_models/Emu3-Stage1"
MODEL_CONFIG_PATH="$ROOT/configs/moe_fast_video.json"
EXP_NAME=train_emu3_align_fp32

# Deterministic environment (align with V100)
export PYTHONHASHSEED=42
export HCCL_DETERMINISTIC=TRUE
export NCCL_DETERMINISTIC=TRUE
export TORCH_DETERMINISTIC=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# NPU deterministic settings
export INF_NAN_MODE_ENABLE=1
export CLOSE_MATMUL_K_SHIFT=1
export ATB_MATMUL_SHUFFLE_K_ENABLE=0
export ACL_OP_DETERMINISTIC=1
export TASK_QUEUE_ENABLE=0
export FLAGS_npu_storage_format=0
export ASCEND_LAUNCH_BLOCKING=0

# Disable ALL NPU fused ops and FA2 (pure PyTorch/SDPA path)
export EMU3_NPU_RMSNORM=0
export EMU3_NPU_SWIGLU=0
export EMU3_NPU_ROPE=0
export EMU3_NPU_ADD_RMSNORM=0
export EMU3_FUSED_CE=0
export EMU3_FUSED_GATEUP=0
export EMU3_FUSED_QKV=0
export EMU3_ATTN_BSH=0
export GC_SKIP_LAST_LAYERS=0
export GC_SELECTIVE_CE=0

# Python path
export PYTHONPATH="$ROOT:$ROOT/reference/Emu3:$PYTHONPATH"

# Clean output
rm -rf logs/$EXP_NAME

torchrun \
    --nproc_per_node=8 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=127.0.0.1 \
    --master_port=23457 \
    utils/train_moe.py \
    --model_name_or_path $MODEL_NAME_OR_PATH \
    --model_config_path $MODEL_CONFIG_PATH \
    --actions_format fast \
    --action_tokenizer_path $ACTION_TOKENIZER_PATH \
    --deepspeed scripts/sft/zero3_offload.json \
    --output_dir logs/$EXP_NAME \
    --learning_rate 8e-5 \
    --null_prompt_prob 0.15 \
    --weight_decay 0.1 \
    --min_learning_rate 1e-6 \
    --max_grad_norm 5.0 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-6 \
    --fp16 False \
    --bf16 False \
    --tf32 False \
    --data_path $DATAPATH \
    --max_steps 50 \
    --dataloader_num_workers 8 \
    --lr_scheduler_type cosine_with_min_lr \
    --warmup_steps 10 \
    --per_device_train_batch_size 1 \
    --frames 1 \
    --action_frames 8 \
    --max_position_embeddings 1400 \
    --seed 42 \
    --deterministic True \
    --logging_steps 1 \
    --gradient_checkpointing True \
    --gradient_accumulation_steps 1 \
    --save_strategy no \
    --eval_strategy no \
    --apply_loss_on_only_vision True \
    --apply_loss_on_only_action False \
    --actions True \
    --use_gripper False \
    --driving True \
    --use_previous_actions True \
    --report_to none \
    --data_type navsim_vava \
    --attn_type sdpa
