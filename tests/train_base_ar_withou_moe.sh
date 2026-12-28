#!/usr/bin/env bash
#
# DriveVLA-W0 Emu3 NPU 训练启动脚本
#
# 默认值即 950DT 8 卡性能配置 (bf16 / flash_attention_2 / zero2_noffload / bs32 /
# 融合算子全开)。LOSS_EVAL=1 切换到精度对齐配置 (fp32 / sdpa / 融合全关 / 确定性)。
#
# 主要环境变量:
#   NGPUS / NNODES / RANK / MASTER_ADDR / MASTER_PORT   分布式参数
#   DEVICE / ATTN_TYPE                                    设备 / attention (默认 npu / flash_attention_2)
#   MODEL_NAME_OR_PATH / MODEL_CONFIG_PATH                模型权重 / 配置
#   ACTION_TOKENIZER_PATH                                 FAST action tokenizer
#   DATA_PATH                                             训练数据 pkl
#   DEEPSPEED_CONFIG                                      DeepSpeed 配置 (默认 zero2_noffload.json)
#   LR / BATCH_SIZE / MAX_STEPS / GC_SKIP_LAST_LAYERS     训练超参
#   WARMUP_STEPS / GRAD_ACCUM / MAX_POSITION_EMBEDDINGS   其余训练参数
#   BF16 / FP16 / DETERMINISTIC / LOG_DATA_HASH           精度与可复现性
#   LOGGING_STEPS / SAVE_STRATEGY / SAVE_STEPS / REPORT_TO 日志与存盘
#   RUN_INFERENCE                                          训练后是否跑 inference (1/0, 默认 1)
#   LOSS_EVAL                                              0=融合算子路径 (默认), 1=纯 PyTorch 路径
#   HCCL_IFNAME / HCCL_SOCKET_IFNAME                      多机 HCCL 网卡 (单机无害)
#
# 用法:
#   MAX_STEPS=4 RUN_INFERENCE=0 bash tests/train_base_ar_withou_moe.sh        # smoke
#   LR=8e-5 MAX_STEPS=4000 bash tests/train_base_ar_withou_moe.sh             # 正式训练
#   MAX_STEPS=20 LOGGING_STEPS=1 RUN_INFERENCE=0 bash tests/train_base_ar_withou_moe.sh  # 测稳态 s/it
#   DEEPSPEED_CONFIG=scripts/sft/zero3_offload.json MAX_STEPS=4 bash tests/train_base_ar_withou_moe.sh  # 切 zero3
#   LOSS_EVAL=1 bash tests/train_base_ar_withou_moe.sh                        # loss 精度对齐

set -euo pipefail

# ==================== 仓库根目录 ====================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
resolve_repo_root() {
  if [ -n "${DRIVEVLA_ROOT:-}" ] && [ -f "$DRIVEVLA_ROOT/utils/train_moe.py" ]; then
    (cd "$DRIVEVLA_ROOT" && pwd)
    return 0
  fi
  if [ -f "$SCRIPT_DIR/utils/train_moe.py" ]; then
    printf '%s\n' "$SCRIPT_DIR"
    return 0
  fi
  if [ -f "$SCRIPT_DIR/../utils/train_moe.py" ]; then
    (cd "$SCRIPT_DIR/.." && pwd)
    return 0
  fi
  return 1
}
ROOT=$(resolve_repo_root) || {
  echo "[ERROR] 无法定位 DriveVLA-W0 根目录（请设置 DRIVEVLA_ROOT，或将脚本放在仓库根目录/tests 目录下）" >&2
  exit 1
}
cd "$ROOT"

# ==================== 分布式 / 多机参数 ====================
NGPUS=${NGPUS:-8}
NNODES=${NNODES:-1}
RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-23457}

# ==================== 精度对齐模式开关 ====================
# LOSS_EVAL=0 (默认): 融合算子路径 — bf16 / flash_attention_2 / NPU 融合算子全开
# LOSS_EVAL=1        : 纯 PyTorch 路径 — fp32 / sdpa / 融合算子全关 / 确定性 env 全开
LOSS_EVAL=${LOSS_EVAL:-0}

# ==================== 设备 / Attention ====================
DEVICE=${DEVICE:-npu}
if [ "${LOSS_EVAL}" = "1" ]; then
  ATTN_TYPE=${ATTN_TYPE:-sdpa}
else
  ATTN_TYPE=${ATTN_TYPE:-flash_attention_2}
fi

# ==================== 路径 (按实际环境覆盖) ====================
MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/logs/train_nuplan_6va_v0.2_multi_node}
MODEL_CONFIG_PATH=${MODEL_CONFIG_PATH:-/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/configs/moe_fast_video.json}
ACTION_TOKENIZER_PATH=${ACTION_TOKENIZER_PATH:-/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/pretrained_models/fast}
DATA_PATH=${DATA_PATH:-/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s.pkl}
EXP_NAME=${EXP_NAME:-train_navsim_vava_with_vision_loss}

# ==================== DeepSpeed 配置 ====================
# 默认 zero2_noffload; 显存不足改 zero3_offload.json (offload 到 CPU, cpu_adam 补丁已内置)
DEEPSPEED_CONFIG=${DEEPSPEED_CONFIG:-scripts/sft/zero2_noffload.json}

# ==================== 训练超参 (可覆盖) ====================
LR=${LR:-8e-5}
# 精度对齐 (LOSS_EVAL=1) 默认 bs1/50步/warmup10/gc0/1400; 性能路径默认 bs32/4000步/warmup1/gc4/1280
if [ "${LOSS_EVAL}" = "1" ]; then
  BATCH_SIZE=${BATCH_SIZE:-1}
  MAX_STEPS=${MAX_STEPS:-50}
  WARMUP_STEPS=${WARMUP_STEPS:-10}
  GC_SKIP_LAST_LAYERS=${GC_SKIP_LAST_LAYERS:-0}
  MAX_POSITION_EMBEDDINGS=${MAX_POSITION_EMBEDDINGS:-1400}
else
  BATCH_SIZE=${BATCH_SIZE:-32}
  MAX_STEPS=${MAX_STEPS:-4000}
  WARMUP_STEPS=${WARMUP_STEPS:-1}
  GC_SKIP_LAST_LAYERS=${GC_SKIP_LAST_LAYERS:-4}
  MAX_POSITION_EMBEDDINGS=${MAX_POSITION_EMBEDDINGS:-1280}
fi
GRAD_ACCUM=${GRAD_ACCUM:-1}

# ==================== 精度 / 日志 / 存盘 (可覆盖) ====================
if [ "${LOSS_EVAL}" = "1" ]; then
  BF16=${BF16:-False}
  FP16=${FP16:-False}
  ATTN_TYPE=${ATTN_TYPE:-sdpa}
  DETERMINISTIC=${DETERMINISTIC:-True}
  LOG_DATA_HASH=${LOG_DATA_HASH:-True}
  LOGGING_STEPS=${LOGGING_STEPS:-1}
  SAVE_STRATEGY=${SAVE_STRATEGY:-no}
  REPORT_TO=${REPORT_TO:-none}
  RUN_INFERENCE=${RUN_INFERENCE:-0}
  EXP_NAME=${EXP_NAME:-train_emu3_align_fp32}
else
  BF16=${BF16:-True}
  FP16=${FP16:-False}
  DETERMINISTIC=${DETERMINISTIC:-False}
  LOG_DATA_HASH=${LOG_DATA_HASH:-False}
  LOGGING_STEPS=${LOGGING_STEPS:-10}
  SAVE_STRATEGY=${SAVE_STRATEGY:-steps}
  REPORT_TO=${REPORT_TO:-tensorboard}
  RUN_INFERENCE=${RUN_INFERENCE:-1}
fi
SAVE_STEPS=${SAVE_STEPS:-20000}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-12}
EMPTY_CACHE_STEPS=${EMPTY_CACHE_STEPS:-200}

# ==================== Python 路径 ====================
export PYTHONPATH="$ROOT:$PYTHONPATH"
export PYTHONPATH="$ROOT/reference/Emu3:${PYTHONPATH}"

# 注意: PYTORCH_NPU_ALLOC_CONF 用 ${VAR-默认} 而非 ${VAR:-默认}, 空值是"关闭"的合法取值
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF-expandable_segments:True}

# ==================== Emu3 NPU 融合功能配置 ====================
export GC_SKIP_LAST_LAYERS
export CPU_AFFINITY_CONF=1
export DRIVEVLA_SKIP_INDICES_GATHER=${DRIVEVLA_SKIP_INDICES_GATHER:-1}
export DRIVEVLA_HCCL_PREHEAT=${DRIVEVLA_HCCL_PREHEAT:-1}

# 融合算子 (modeling_emu3.py / npu_fused_ops.py 读取, 代码默认全开)
if [ "${LOSS_EVAL}" = "1" ]; then
  export EMU3_NPU_RMSNORM=0
  export EMU3_NPU_SWIGLU=0
  export EMU3_NPU_ROPE=0
  export EMU3_NPU_ADD_RMSNORM=0
  export EMU3_FUSED_CE=0
  export EMU3_FUSED_GATEUP=0
else
  export EMU3_NPU_RMSNORM=${EMU3_NPU_RMSNORM:-1}
  export EMU3_NPU_SWIGLU=${EMU3_NPU_SWIGLU:-1}
  export EMU3_NPU_ROPE=${EMU3_NPU_ROPE:-1}
  export EMU3_NPU_ADD_RMSNORM=${EMU3_NPU_ADD_RMSNORM:-1}
  export EMU3_FUSED_CE=${EMU3_FUSED_CE:-1}
  export EMU3_FUSED_GATEUP=${EMU3_FUSED_GATEUP:-1}
fi

# ==================== NPU 性能 env (性能路径开启; 精度对齐路径关闭并改确定性) ====================
if [ "${LOSS_EVAL}" = "1" ]; then
  export PYTHONHASHSEED=42
  export HCCL_DETERMINISTIC=TRUE
  export NCCL_DETERMINISTIC=TRUE
  export TORCH_DETERMINISTIC=1
  export CUBLAS_WORKSPACE_CONFIG=:4096:8
  export INF_NAN_MODE_ENABLE=1
  export CLOSE_MATMUL_K_SHIFT=1
  export ATB_MATMUL_SHUFFLE_K_ENABLE=0
  export ACL_OP_DETERMINISTIC=1
  export TASK_QUEUE_ENABLE=0
  export FLAGS_npu_storage_format=0
  export ASCEND_LAUNCH_BLOCKING=0
else
  export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
  export INF_NAN_MODE_ENABLE=${INF_NAN_MODE_ENABLE:-1}
  export ATB_MATMUL_SHUFFLE_K_ENABLE=${ATB_MATMUL_SHUFFLE_K_ENABLE:-1}
  export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-2}
  export FLAGS_npu_storage_format=${FLAGS_npu_storage_format:-0}
  export HCCL_DETERMINISTIC=${HCCL_DETERMINISTIC:-TRUE}
fi

# ==================== 多机 HCCL 通信配置 (单机无害, 多机需按集群实际网卡配置) ====================
export HCCL_IFNAME=${HCCL_IFNAME:-enp39s0f3}
export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-${HCCL_IFNAME}}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-7200}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-7200}

export DEVICE
export ATTN_TYPE

# ==================== 预检: 关键路径是否存在 ====================
for p in "$MODEL_NAME_OR_PATH" "$MODEL_CONFIG_PATH" "$ACTION_TOKENIZER_PATH" "$DEEPSPEED_CONFIG" "$DATA_PATH"; do
  if [ ! -e "$p" ]; then
    echo "[ERROR] 路径不存在: $p" >&2
    echo "        请通过环境变量 (MODEL_NAME_OR_PATH / MODEL_CONFIG_PATH / ACTION_TOKENIZER_PATH / DEEPSPEED_CONFIG / DATA_PATH) 覆盖为实际路径" >&2
    exit 1
  fi
done

# ==================== 启动配置摘要 ====================
echo "==================== DriveVLA-W0 Emu3 训练配置 ===================="
echo "  ROOT:                    $ROOT"
echo "  分布式:                  NNODES=$NNODES RANK=$RANK NGPUS=$NGPUS"
echo "  master:                  $MASTER_ADDR:$MASTER_PORT"
echo "  DEVICE/ATTN_TYPE:        $DEVICE / $ATTN_TYPE"
echo "  model_name_or_path:      $MODEL_NAME_OR_PATH"
echo "  model_config_path:       $MODEL_CONFIG_PATH"
echo "  action_tokenizer_path:   $ACTION_TOKENIZER_PATH"
echo "  data_path:               $DATA_PATH"
echo "  deepspeed_config:        $DEEPSPEED_CONFIG"
echo "  LR / BATCH_SIZE:         $LR / $BATCH_SIZE"
echo "  MAX_STEPS:               $MAX_STEPS"
echo "  GC_SKIP_LAST_LAYERS:     $GC_SKIP_LAST_LAYERS"
echo "  max_position_embeddings: $MAX_POSITION_EMBEDDINGS"
echo "  warmup / grad_accum:     $WARMUP_STEPS / $GRAD_ACCUM"
echo "  bf16 / fp16:             $BF16 / $FP16"
echo "  deterministic:           $DETERMINISTIC"
echo "  logging / save:          每 $LOGGING_STEPS 步 / $SAVE_STRATEGY ($SAVE_STEPS)"
echo "  empty_cache_steps:       $EMPTY_CACHE_STEPS"
echo "  alloc_conf:              ${PYTORCH_NPU_ALLOC_CONF:-<关闭>}"
echo "  RUN_INFERENCE:           $RUN_INFERENCE"
echo "  LOSS_EVAL:               $LOSS_EVAL (0=融合算子路径, 1=纯PyTorch路径)"
echo "  HCCL_IFNAME:             $HCCL_IFNAME"
echo "==================================================================="

# ==================== 训练 ====================
torchrun \
    --nproc_per_node=${NGPUS} \
    --nnodes=${NNODES} \
    --node_rank=${RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    utils/train_moe.py \
    --model_name_or_path ${MODEL_NAME_OR_PATH} \
    --model_config_path ${MODEL_CONFIG_PATH} \
    --actions_format fast \
    --action_tokenizer_path ${ACTION_TOKENIZER_PATH} \
    --deepspeed ${DEEPSPEED_CONFIG} \
    --output_dir logs/${EXP_NAME} \
    --learning_rate ${LR} \
    --null_prompt_prob 0.15 \
    --weight_decay 0.1 \
    --min_learning_rate 1e-6 \
    --max_grad_norm 5.0 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-6 \
    --bf16 ${BF16} \
    --fp16 ${FP16} \
    --attn_type ${ATTN_TYPE} \
    --tf32 False \
    --data_path ${DATA_PATH} \
    --max_steps ${MAX_STEPS} \
    --dataloader_num_workers ${DATALOADER_NUM_WORKERS} \
    --lr_scheduler_type cosine_with_min_lr \
    --warmup_steps ${WARMUP_STEPS} \
    --per_device_train_batch_size ${BATCH_SIZE} \
    --frames 1 \
    --action_frames 8 \
    --max_position_embeddings ${MAX_POSITION_EMBEDDINGS} \
    --seed 42 \
    --logging_steps ${LOGGING_STEPS} \
    --gradient_checkpointing True \
    --gradient_accumulation_steps ${GRAD_ACCUM} \
    --deterministic ${DETERMINISTIC} \
    --log_data_hash ${LOG_DATA_HASH} \
    --torch_empty_cache_steps ${EMPTY_CACHE_STEPS} \
    --save_strategy ${SAVE_STRATEGY} \
    --save_steps ${SAVE_STEPS} \
    --eval_strategy no \
    --apply_loss_on_only_vision True \
    --apply_loss_on_only_action False \
    --actions True \
    --use_gripper False \
    --driving True \
    --evaluation_strategy steps \
    --eval_steps 400 \
    --per_device_eval_batch_size 4 \
    --eval_accumulation_steps 1 \
    --use_previous_actions True \
    --report_to ${REPORT_TO} \
    --data_type navsim_vava

# ==================== Inference (可选) ====================
# smoke 测试不会保存 checkpoint, 此时推理无意义, 用 RUN_INFERENCE=0 跳过
if [ "${RUN_INFERENCE}" = "1" ]; then
  echo "==================== Inference ===================="
  torchrun --nproc_per_node=${NGPUS} inference/vla/inference_action_navsim_with_previous_action_last_VAVA.py \
      --emu_hub "logs/${EXP_NAME}" \
      --output_dir "logs/${EXP_NAME}/json_output_VAVA" \
      --train_meta_pkl "${DATA_PATH}" \
      --input_num_frame "1"
else
  echo "[INFO] RUN_INFERENCE=0, 跳过 inference。"
fi
