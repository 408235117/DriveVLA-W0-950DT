#!/usr/bin/env bash
#
# DriveVLA-W0 Emu3 NPU 训练启动脚本 (drivingsdk-emu3-fusion)
#
# 性能训练脚本: 默认值即 950DT 8 卡实测配置 (bf16 / flash_attention_2 / zero2_noffload /
# bs32 / 融合算子全开 / 性能 env 全开), 8 卡稳态 6.86 s/it。
# loss 精度对齐 (fp32 / sdpa / 融合算子全关 / 确定性) 用独立脚本
# train_emu3_align_fp32.sh, 两者配置互斥, 不要混用同一个 run。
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
#   HCCL_IFNAME / HCCL_SOCKET_IFNAME                       多机 HCCL 网卡 (单机无害)
#
# 用法示例:
#   MAX_STEPS=4 RUN_INFERENCE=0 bash scripts/scripts_train/train_base_ar_withou_moe.sh   # smoke
#   LR=8e-5 MAX_STEPS=4000 bash scripts/scripts_train/train_base_ar_withou_moe.sh         # 正式训练
#   MAX_STEPS=20 LOGGING_STEPS=1 RUN_INFERENCE=0 \
#     bash scripts/scripts_train/train_base_ar_withou_moe.sh                             # 测稳态 s/it
#   DEEPSPEED_CONFIG=scripts/sft/zero3_offload.json MAX_STEPS=4 \
#     bash scripts/scripts_train/train_base_ar_withou_moe.sh                             # 切 zero3

set -euo pipefail

# ==================== 仓库根目录 ====================
# 脚本可从任意目录调用; ROOT 固定为本脚本所在目录的上两级 (仓库根)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

# ==================== 分布式 / 多机参数 ====================
NGPUS=${NGPUS:-8}
NNODES=${NNODES:-1}
RANK=${RANK:-0}                      # torchrun --node_rank
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-23457}

# ==================== 设备 / Attention ====================
DEVICE=${DEVICE:-npu}
ATTN_TYPE=${ATTN_TYPE:-flash_attention_2}

# ==================== 路径 (按实际环境覆盖) ====================
# 默认值与原硬编码一致; 部署时通过环境变量指向实际位置
MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/logs/train_nuplan_6va_v0.2_multi_node}
MODEL_CONFIG_PATH=${MODEL_CONFIG_PATH:-/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/configs/moe_fast_video.json}
ACTION_TOKENIZER_PATH=${ACTION_TOKENIZER_PATH:-/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/pretrained_models/fast}
DATA_PATH=${DATA_PATH:-/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s.pkl}
EXP_NAME=${EXP_NAME:-train_navsim_vava_with_vision_loss}

# ==================== DeepSpeed 配置 ====================
# 默认 zero2_noffload: stage2 不 offload, overlap_comm=false, 无需 cpu_adam 补丁,
# 且 communicator 不会惰性初始化撞 step1 HBM 高点 (error 15)。
# 显存不足时改 zero3_offload.json (offload optimizer+param 到 CPU, cpu_adam 补丁已内置)。
DEEPSPEED_CONFIG=${DEEPSPEED_CONFIG:-scripts/sft/zero2_noffload.json}

# ==================== 训练超参 (可覆盖) ====================
LR=${LR:-8e-5}
BATCH_SIZE=${BATCH_SIZE:-32}          # per-device; 950DT 96GB 实测不 OOM。910C 64GB 须降 (如 6)
MAX_STEPS=${MAX_STEPS:-4000}
WARMUP_STEPS=${WARMUP_STEPS:-1}
GRAD_ACCUM=${GRAD_ACCUM:-1}
MAX_POSITION_EMBEDDINGS=${MAX_POSITION_EMBEDDINGS:-1280}
GC_SKIP_LAST_LAYERS=${GC_SKIP_LAST_LAYERS:-4}
RUN_INFERENCE=${RUN_INFERENCE:-1}

# ==================== 精度 / 日志 / 存盘 (可覆盖) ====================
BF16=${BF16:-True}
FP16=${FP16:-False}
DETERMINISTIC=${DETERMINISTIC:-False}    # True: 严格可复现 (数值对齐用), 影响性能
LOG_DATA_HASH=${LOG_DATA_HASH:-False}    # True: 记录每 batch SHA256 (跨平台数据核对用)
LOGGING_STEPS=${LOGGING_STEPS:-10}
SAVE_STRATEGY=${SAVE_STRATEGY:-steps}
SAVE_STEPS=${SAVE_STEPS:-20000}
REPORT_TO=${REPORT_TO:-tensorboard}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-12}
EMPTY_CACHE_STEPS=${EMPTY_CACHE_STEPS:-200}   # 每 N 步 empty_cache 抗碎片 (0=关闭)

# ==================== Python 路径 ====================
export PYTHONPATH="$ROOT:$PYTHONPATH"
export PYTHONPATH="$ROOT/reference/Emu3:${PYTHONPATH}"

# ==================== caching allocator (抗奇偶 step 抖动) ====================
# PYTORCH_NPU_ALLOC_CONF=expandable_segments:True 是最佳实践 (减碎片抗抖动)。
# 摸高/性能上限场景须关闭 (段扩展额外占 HBM 会压低 batch 上限), 用空值覆盖:
#   export PYTORCH_NPU_ALLOC_CONF=          # 空 = 关闭 expandable_segments
# 注意这里用 ${VAR-默认} 而非 ${VAR:-默认}: 空值是"关闭"的合法取值, 不能被默认值顶掉。
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF-expandable_segments:True}

# ==================== Emu3 NPU 融合功能配置 (功能性, 默认开启) ====================
export GC_SKIP_LAST_LAYERS                         # 末 N 层不 recompute (modeling_emu3.py 读取)
export CPU_AFFINITY_CONF=1                        # NPU CPU 亲和性 (CANN runtime 消费)
export DRIVEVLA_SKIP_INDICES_GATHER=${DRIVEVLA_SKIP_INDICES_GATHER:-1}  # 跳过跨 rank indices all_gather, 仅 rank0 用本地
export DRIVEVLA_HCCL_PREHEAT=${DRIVEVLA_HCCL_PREHEAT:-1}   # 训练前 dummy all_gather 预建 communicator, 避 step1 OOM

# 融合算子 (modeling_emu3.py / npu_fused_ops.py 读取, 代码默认全开)。性能路径全开:
export EMU3_NPU_RMSNORM=${EMU3_NPU_RMSNORM:-1}         # npu_rms_norm
export EMU3_NPU_SWIGLU=${EMU3_NPU_SWIGLU:-1}           # npu_swiglu
export EMU3_NPU_ROPE=${EMU3_NPU_ROPE:-1}               # npu_rotary_mul
export EMU3_NPU_ADD_RMSNORM=${EMU3_NPU_ADD_RMSNORM:-1} # npu_add_rms_norm_v2_functional
export EMU3_FUSED_CE=${EMU3_FUSED_CE:-1}               # 分块交叉熵 (1-pass logsumexp)
export EMU3_FUSED_GATEUP=${EMU3_FUSED_GATEUP:-1}       # 合并 gate/up 单 MatMul
# 以下默认关闭: 未实测有收益或 HBM 代价过大
export EMU3_FUSED_QKV=${EMU3_FUSED_QKV:-0}             # 与 BSH 路径互斥, 默认走 3 投影
export EMU3_SAVE_QKV=${EMU3_SAVE_QKV:-0}               # bs32 下 HBM 余量不足, 开了会 OOM
export EMU3_SAVE_DOWN=${EMU3_SAVE_DOWN:-0}             # +10.8GB, 摸高场景不开
export EMU3_FUSED_RESIDUAL_CHAIN=${EMU3_FUSED_RESIDUAL_CHAIN:-0}  # 实测负收益 (~450us/次)

# ==================== NPU 性能训练 env (默认开启) ====================
# 注: 这些 env 会影响数值一致性。做 NPU vs GPU 精度对齐时不要用本脚本,
# 改用 train_emu3_align_fp32.sh (会全部关掉并打开确定性 env)。
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export INF_NAN_MODE_ENABLE=${INF_NAN_MODE_ENABLE:-1}            # IEEE 754 (overflow → Inf/NaN)
export ATB_MATMUL_SHUFFLE_K_ENABLE=${ATB_MATMUL_SHUFFLE_K_ENABLE:-1}    # MatMul shuffle 优化
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-2}              # task queue 优化
export FLAGS_npu_storage_format=${FLAGS_npu_storage_format:-0}
export HCCL_DETERMINISTIC=${HCCL_DETERMINISTIC:-TRUE}         # train_moe.py 亦默认 TRUE

# ==================== 确定性 / 精度对齐 ====================
# 精度对齐请直接用 scripts/scripts_train/train_emu3_align_fp32.sh, 它会设置:
#   PYTHONHASHSEED / TORCH_DETERMINISTIC / CUBLAS_WORKSPACE_CONFIG / ACL_OP_DETERMINISTIC
#   并关闭 shuffle_k / task_queue 等影响数值的性能 env, 同时关掉全部融合算子。
# 如需在本脚本上手动开确定性 (不推荐, 性能 env 未关会导致数值不可复现):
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
