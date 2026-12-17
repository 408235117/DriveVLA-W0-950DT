#!/usr/bin/env bash

NGPUS=${NGPUS:-8}
DEVICE=${DEVICE:-auto}
ATTN_TYPE=${ATTN_TYPE:-auto}

# ==================== 分布式 / 多机参数 ====================
# 单机: 直接使用默认值即可。
# 多机: 各节点各起一次, 通过环境变量注入 (或由外层 start_multi_node.sh 设置):
#   NNODES       节点数 (单机默认 1)
#   RANK         本节点序号 (0..NNODES-1, 单机默认 0)
#   MASTER_ADDR  node0 的 IP (多机必填, 单机默认 127.0.0.1)
#   MASTER_PORT  torchrun 端口 (各节点须一致, 默认 23457)
NNODES=${NNODES:-1}
RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-23457}

DATAPATH='/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s.pkl'
ACTION_TOKENIZER_PATH="/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/pretrained_models/fast"
EXP_NAME=train_navsim_vava_with_vision_loss

export PYTHONPATH=$(pwd)
export PYTHONPATH="/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/reference/Emu3:$PYTHONPATH"

# ==================== Emu3 NPU 融合功能配置 (功能性, 默认开启) ====================
export GC_SKIP_LAST_LAYERS=${GC_SKIP_LAST_LAYERS:-4}                # 末 N 层不 recompute (modeling_emu3.py 已读取; 缺省则不生效)
export CPU_AFFINITY_CONF=1                                          # NPU CPU 亲和性 (CANN runtime 消费)
export DRIVEVLA_SKIP_INDICES_GATHER=${DRIVEVLA_SKIP_INDICES_GATHER:-1}  # 跳过跨 rank indices all_gather, 仅 rank0 用本地

# ==================== NPU 性能训练 env (默认开启) ====================
# 注: 精度对齐 (NPU vs GPU) 时改用下方"确定性"块 (性能 env 可能影响数值一致性)。
export CUDA_DEVICE_MAX_CONNECTIONS=1
export INF_NAN_MODE_ENABLE=1            # IEEE 754 (overflow → Inf/NaN)
export ATB_MATMUL_SHUFFLE_K_ENABLE=1    # MatMul shuffle 优化
export TASK_QUEUE_ENABLE=2              # task queue 优化

# ==================== 确定性 / 精度对齐 env (默认关闭, 精度对齐时取消注释) ====================
# 与 train_moe.py 的 --deterministic 配合, 用于 NPU vs GPU 精度核对。
# export PYTHONHASHSEED=1234
# export NCCL_DETERMINISTIC=TRUE
# export HCCL_DETERMINISTIC=TRUE

# ==================== 多机 HCCL 通信配置 (多机必填; 具体值需按部署环境配置) ====================
# ⚠ 以下取值为示例/默认, 实际部署需客户按集群环境配置:
#   HCCL_IFNAME        HCCL 通信网卡名, 须与各节点实际网卡一致 (用 `ip addr` 查看, 如 enp39s0f3 / eth0 / bond0)
#   HCCL_SOCKET_IFNAME  HCCL socket 通信网卡 (一般同 HCCL_IFNAME)
#   HCCL_CONNECT_TIMEOUT / HCCL_EXEC_TIMEOUT  HCCL 建链/执行超时(秒), 多机大模型建议 ≥7200
# 单机时这些变量无害 (HCCL 走节点内通信), 可保留。
export HCCL_IFNAME=${HCCL_IFNAME:-enp39s0f3}                 # ⚠ 客户需按实际网卡配置
export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-${HCCL_IFNAME}}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-7200}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-7200}

# auto → npu_fusion on NPU, fa2 on CUDA; fa2 on NPU 报错 (不做静默 fallback)
if [ "$ATTN_TYPE" = "auto" ]; then
  case "$DEVICE" in
    npu)  ATTN_TYPE="npu_fusion" ;;
    cuda) ATTN_TYPE="fa2" ;;
    *)    ATTN_TYPE="auto" ;;
  esac
elif [ "$DEVICE" = "npu" ] && [ "$ATTN_TYPE" = "fa2" ]; then
  echo "ERROR: attn_type fa2 is CUDA-only. On NPU use npu_fusion or sdpa."
  exit 1
fi
export DEVICE
export ATTN_TYPE

torchrun \
    --nproc_per_node=${NGPUS} \
    --nnodes=${NNODES} \
    --node_rank=${RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    utils/train_moe.py \
    --model_name_or_path /mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/logs/train_nuplan_6va_v0.2_multi_node \
    --model_config_path /mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/configs/moe_fast_video.json \
    --actions_format fast \
    --action_tokenizer_path ${ACTION_TOKENIZER_PATH} \
    --deepspeed scripts/sft/zero3_offload.json \
    --output_dir logs/${EXP_NAME} \
    --learning_rate 8e-5 \
    --null_prompt_prob 0.15 \
    --weight_decay 0.1 \
    --min_learning_rate 1e-6 \
    --max_grad_norm 5.0 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-6 \
    --bf16 True \
    --attn_type ${ATTN_TYPE} \
    --tf32 False \
    --data_path ${DATAPATH} \
    --max_steps 4000 \
    --dataloader_num_workers 12 \
    --lr_scheduler_type cosine_with_min_lr \
    --warmup_steps 50 \
    --per_device_train_batch_size 6 \
    --frames 1 \
    --action_frames 8 \
    --max_position_embeddings 1400 \
    --seed 42 \
    --logging_steps 10 \
    --gradient_checkpointing True \
    --gradient_accumulation_steps 1 \
    --save_strategy steps \
    --save_steps 20000 \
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
    --report_to tensorboard \
    --data_type navsim_vava \

# inference
torchrun --nproc_per_node=${NGPUS} inference/vla/inference_action_navsim_with_previous_action_last_VAVA.py \
    --emu_hub "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/logs/${EXP_NAME}" \
    --output_dir "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/logs/${EXP_NAME}/json_output_VAVA" \
    --train_meta_pkl "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s.pkl" \
    --input_num_frame "1"
