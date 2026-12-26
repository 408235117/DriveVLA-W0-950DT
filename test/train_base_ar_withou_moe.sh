#!/usr/bin/env bash
#
# DriveVLA-W0 Emu3 NPU 训练启动脚本 (drivingsdk-emu3-fusion)
#
# 性能训练脚本: 默认值即 950DT 8 卡实测配置 (bf16 / flash_attention_2 / zero2_noffload /
# bs32 / 融合算子全开 / 性能 env 全开), 8 卡稳态 6.86 s/it。
# loss 精度对齐 (fp32 / sdpa / 融合算子全关 / 确定性): 设 LOSS_EVAL=1, 同一脚本切换到
# 精度对齐配置 (fp32 / sdpa / zero3_offload / bs1 / 50步 / 确定性 env 全开)。
#
# 所有训练超参与路径均可通过环境变量覆盖 (带默认值), 单机直接运行即用默认值;
# 多机由外层 start_multi_node.sh 或手动注入 NNODES/RANK/MASTER_ADDR/MASTER_PORT。
#
# 主要环境变量:
#   NGPUS / NNODES / RANK / MASTER_ADDR / MASTER_PORT   分布式参数
#   DEVICE / ATTN_TYPE                                    NPU 路径 (默认 npu / flash_attention_2)
#   MODEL_NAME_OR_PATH / MODEL_CONFIG_PATH                模型权重 / 配置
#   ACTION_TOKENIZER_PATH                                 FAST action tokenizer
#   DATA_PATH                                              训练数据 pkl
#   DEEPSPEED_CONFIG                                       DeepSpeed 配置 (默认 zero2_noffload.json)
#   LR / BATCH_SIZE / MAX_STEPS / GC_SKIP_LAST_LAYERS     训练超参
#   WARMUP_STEPS / GRAD_ACCUM / MAX_POSITION_EMBEDDINGS   其余训练参数
#   BF16 / FP16 / DETERMINISTIC / LOG_DATA_HASH           精度与可复现性
#   LOGGING_STEPS / SAVE_STRATEGY / SAVE_STEPS / REPORT_TO  日志与存盘
#   RUN_INFERENCE                                          训练后是否跑 inference (1/0, 默认 1)
#   LOSS_EVAL                                               0=融合算子路径(bf16/fa2/NPU算子, 默认)
#                                                          1=纯PyTorch路径(fp32/sdpa/融合全关)
#                                                          两者均可做精度对齐, 仅实现方式不同
#   HCCL_IFNAME / HCCL_SOCKET_IFNAME                       多机 HCCL 网卡 (单机无害)
#
# 用法示例:
#   MAX_STEPS=4 RUN_INFERENCE=0 bash scripts/scripts_train/train_base_ar_withou_moe.sh   # smoke
#   LR=8e-5 MAX_STEPS=4000 bash scripts/scripts_train/train_base_ar_withou_moe.sh         # 正式训练
#   MAX_STEPS=20 LOGGING_STEPS=1 RUN_INFERENCE=0 \
#     bash scripts/scripts_train/train_base_ar_withou_moe.sh                             # 测稳态 s/it
#   DEEPSPEED_CONFIG=scripts/sft/zero3_offload.json MAX_STEPS=4 \
#     bash scripts/scripts_train/train_base_ar_withou_moe.sh                             # 切 zero3
#   LOSS_EVAL=1 bash scripts/scripts_train/train_base_ar_withou_moe.sh                 # loss 精度对齐

set -euo pipefail

# ==================== 仓库根目录 ====================
# 脚本可从任意目录调用; ROOT 固定为本脚本所在目录的上两级 (仓库根)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# ==================== 校验源码目录 ====================
if [ ! -f "utils/train_moe.py" ]; then
    echo "[ERROR] utils/train_moe.py 不存在，请确认脚本位于 DriveVLA-W0 源码目录的 test/ 子目录下" >&2
    echo "  当前 ROOT=$ROOT" >&2
    exit 1
fi

# ==================== 分布式 / 多机参数 ====================
NGPUS=${NGPUS:-8}
NNODES=${NNODES:-1}
RANK=${RANK:-0}                      # torchrun --node_rank
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-23457}

# ==================== 精度对齐模式开关 ====================
# LOSS_EVAL=0 (默认): 融合算子路径 — bf16 / flash_attention_2 / NPU 融合算子全开
# LOSS_EVAL=1        : 纯 PyTorch 路径 — fp32 / sdpa / 融合算子全关 / 确定性 env 全开
# 两者均可做精度对齐, 仅前向/反向实现方式不同。
LOSS_EVAL=${LOSS_EVAL:-0}

# ==================== 设备 / Attention ====================
DEVICE=${DEVICE:-npu}
if [ "${LOSS_EVAL}" = "1" ]; then
  ATTN_TYPE=${ATTN_TYPE:-sdpa}
else
  ATTN_TYPE=${ATTN_TYPE:-flash_attention_2}
fi

# ==================== 路径 (按实际环境覆盖) ====================
# 默认值与原硬编码一致; 部署时通过环境变量指向实际位置
MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/logs/train_nuplan_6va_v0.2_multi_node}
MODEL_CONFIG_PATH=${MODEL_CONFIG_PATH:-/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/configs/moe_fast_video.json}
ACTION_TOKENIZER_PATH=${ACTION_TOKENIZER_PATH:-/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/pretrained_models/fast}
DATA_PATH=${DATA_PATH:-/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s.pkl}
EXP_NAME=${EXP_NAME:-train_navsim_vava_with_vision_loss}

# ==================== DeepSpeed 配置 ====================
# 默认 zero2_noffload: stage2 不 offload, overlap_comm=false, 无需 cpu_adam 补丁。
# 显存不足时改 zero3_offload.json (offload optimizer+param 到 CPU, cpu_adam 补丁已内置)。
# 注: 竞品不支持 zero2, 与竞品精度对齐时改用 zero3_offload: DEEPSPEED_CONFIG=scripts/sft/zero3_offload.json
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
  BATCH_SIZE=${BATCH_SIZE:-32}          # per-device batch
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
EMPTY_CACHE_STEPS=${EMPTY_CACHE_STEPS:-200}   # 每 N 步 empty_cache (0=关闭)

# ==================== Python 路径 ====================
export PYTHONPATH="$ROOT:$PYTHONPATH"
export PYTHONPATH="$ROOT/reference/Emu3:${PYTHONPATH}"

# ==================== caching allocator (抗奇偶 step 抖动) ====================
# PYTORCH_NPU_ALLOC_CONF=expandable_segments:True。
# 关闭用空值覆盖: export PYTORCH_NPU_ALLOC_CONF=
# 注意这里用 ${VAR-默认} 而非 ${VAR:-默认}: 空值是"关闭"的合法取值, 不能被默认值顶掉。
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF-expandable_segments:True}

# ==================== Emu3 NPU 融合功能配置 (功能性, 默认开启) ====================
export GC_SKIP_LAST_LAYERS                         # 末 N 层不 recompute (modeling_emu3.py 读取)
export CPU_AFFINITY_CONF=1                        # NPU CPU 亲和性 (CANN runtime 消费)
export DRIVEVLA_SKIP_INDICES_GATHER=${DRIVEVLA_SKIP_INDICES_GATHER:-1}  # 跳过跨 rank indices all_gather, 仅 rank0 用本地
export DRIVEVLA_HCCL_PREHEAT=${DRIVEVLA_HCCL_PREHEAT:-1}   # 训练前 dummy all_gather 预建 communicator

# 融合算子 (modeling_emu3.py / npu_fused_ops.py 读取, 代码默认全开)。
# 性能路径 (LOSS_EVAL=0): 全开; 精度对齐路径 (LOSS_EVAL=1): 全关走纯 PyTorch/SDPA。
if [ "${LOSS_EVAL}" = "1" ]; then
  export EMU3_NPU_RMSNORM=0
  export EMU3_NPU_SWIGLU=0
  export EMU3_NPU_ROPE=0
  export EMU3_NPU_ADD_RMSNORM=0
  export EMU3_FUSED_CE=0
  export EMU3_FUSED_GATEUP=0
else
  export EMU3_NPU_RMSNORM=${EMU3_NPU_RMSNORM:-1}         # npu_rms_norm
  export EMU3_NPU_SWIGLU=${EMU3_NPU_SWIGLU:-1}           # npu_swiglu
  export EMU3_NPU_ROPE=${EMU3_NPU_ROPE:-1}               # npu_rotary_mul
  export EMU3_NPU_ADD_RMSNORM=${EMU3_NPU_ADD_RMSNORM:-1} # npu_add_rms_norm_v2_functional
  export EMU3_FUSED_CE=${EMU3_FUSED_CE:-1}               # 分块交叉熵 (1-pass logsumexp)
  export EMU3_FUSED_GATEUP=${EMU3_FUSED_GATEUP:-1}       # 合并 gate/up 单 MatMul
fi

# ==================== NPU 性能训练 env (性能路径开启; 精度对齐路径关闭) ====================
# 这些 env 会影响数值一致性。精度对齐 (LOSS_EVAL=1) 时关闭, 并打开确定性 env。
if [ "${LOSS_EVAL}" = "1" ]; then
  # 确定性 env (与竞品同配置)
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
  export INF_NAN_MODE_ENABLE=${INF_NAN_MODE_ENABLE:-1}            # IEEE 754 (overflow → Inf/NaN)
  export ATB_MATMUL_SHUFFLE_K_ENABLE=${ATB_MATMUL_SHUFFLE_K_ENABLE:-1}    # MatMul shuffle 优化
  export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-2}              # task queue 优化
  export FLAGS_npu_storage_format=${FLAGS_npu_storage_format:-0}
  export HCCL_DETERMINISTIC=${HCCL_DETERMINISTIC:-TRUE}         # train_moe.py 亦默认 TRUE
fi

# ==================== 确定性 / 精度对齐 ====================
# 精度对齐用 LOSS_EVAL=1, 会设置:
#   PYTHONHASHSEED / TORCH_DETERMINISTIC / CUBLAS_WORKSPACE_CONFIG / ACL_OP_DETERMINISTIC
#   并关闭 shuffle_k / task_queue 等影响数值的性能 env, 同时关掉全部融合算子。
# 融合算子路径 (LOSS_EVAL=0) 上手动开确定性 (性能 env 未关, 数值不可复现):
#   DETERMINISTIC=True LOG_DATA_HASH=True bash scripts/scripts_train/train_base_ar_withou_moe.sh

# ==================== 多机 HCCL 通信配置 (多机必填; 具体值需按部署环境配置) ====================
# ⚠ 以下取值为示例/默认, 实际部署需按集群环境配置:
#   HCCL_IFNAME        HCCL 通信网卡名, 须与各节点实际网卡一致 (用 `ip addr` 查看, 如 enp39s0f3 / eth0 / bond0)
#   HCCL_SOCKET_IFNAME  HCCL socket 通信网卡 (一般同 HCCL_IFNAME)
#   HCCL_CONNECT_TIMEOUT / HCCL_EXEC_TIMEOUT  HCCL 建链/执行超时(秒), 多机大模型建议 ≥7200
# 单机时这些变量无害 (HCCL 走节点内通信), 可保留。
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
# smoke 测试 (MAX_STEPS 小 + save_steps 大) 不会保存 checkpoint, 此时推理无意义, 用 RUN_INFERENCE=0 跳过。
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
