#!/bin/bash

# DriveVLA-W0 Emu3 多机一键启动脚本
# 用法: bash start_multi_node.sh --nnodes 2 --node_rank 0 --master_addr 10.0.16.215 --batch_size 32 --max_steps 40 --profiling
echo "----"
set -e

# ==================== 默认参数 ====================
NNODES=1
NODE_RANK=0
MASTER_ADDR=""
MASTER_PORT=23496
HCCL_IFNAME=enp39s0f3
BATCH_SIZE=32
MAX_STEPS=50
LOGGING_STEPS=1
SAVE_STEPS=500
PROFILING=false
DEEPSPEED_CONFIG_NAME="scripts/sft/zero2_noffload.json"
# ==================== 解析参数 ====================
while [[ $# -gt 0 ]]; do
    case $1 in
        --nnodes) NNODES="$2"; shift 2;;
        --node_rank) NODE_RANK="$2"; shift 2;;
        --master_addr) MASTER_ADDR="$2"; shift 2;;
        --master_port) MASTER_PORT="$2"; shift 2;;
        --hccl_ifname) HCCL_IFNAME="$2"; shift 2;;
        --batch_size) BATCH_SIZE="$2"; shift 2;;
        --max_steps) MAX_STEPS="$2"; shift 2;;
        --logging_steps) LOGGING_STEPS="$2"; shift 2;;
        --save_steps) SAVE_STEPS="$2"; shift 2;;
        --deepspeed_config) DEEPSPEED_CONFIG_NAME="$2"; shift 2;;
        --profiling) PROFILING="$2"; shift 2;;
        *) echo "[ERROR] Unknown option: $1"; exit 1;;
    esac
done

# ==================== 参数校验 ====================
echo "=== 参数校验 ==="

# NNODES: 必须>=1
if [ -z "${NNODES}" ] || [ "${NNODES}" -lt 1 ]; then
    echo "[ERROR] NNODES invalid: ${NNODES}"
    exit 1
fi

# NODE_RANK: 必须>=0且<NNODES
if [ -z "${NODE_RANK}" ] || [ "${NODE_RANK}" -lt 0 ] || [ "${NODE_RANK}" -ge "${NNODES}" ]; then
    echo "[ERROR] NODE_RANK invalid: ${NODE_RANK} (must be 0~$((NNODES-1)))"
    exit 1
fi

# MASTER_ADDR: 多机必须指定, 单机可不指定(默认127.0.0.1)
if [ -z "${MASTER_ADDR}" ]; then
    if [ "${NNODES}" -gt 1 ]; then
        echo "[ERROR] MASTER_ADDR must be specified for multi-node training (NNODES=${NNODES})"
        exit 1
    fi
    MASTER_ADDR="127.0.0.1"
    echo "[INFO] MASTER_ADDR not specified, use default: ${MASTER_ADDR}"
fi

# MASTER_ADDR格式校验(简单校验: 包含数字和点)
if ! echo "${MASTER_ADDR}" | grep -qE '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$'; then
    echo "[ERROR] MASTER_ADDR format invalid: ${MASTER_ADDR} (expected IP like 10.0.16.215)"
    exit 1
fi

# BATCH_SIZE: 必须>0
if [ -z "${BATCH_SIZE}" ] || [ "${BATCH_SIZE}" -lt 1 ]; then
    echo "[ERROR] BATCH_SIZE invalid: ${BATCH_SIZE}"
    exit 1
fi

# MAX_STEPS: 必须>0
if [ -z "${MAX_STEPS}" ] || [ "${MAX_STEPS}" -lt 1 ]; then
    echo "[ERROR] MAX_STEPS invalid: ${MAX_STEPS}"
    exit 1
fi

# MASTER_PORT: 检查是否被占用
if ss -tlnp 2>/dev/null | grep -q ":${MASTER_PORT} " || netstat -tlnp 2>/dev/null | grep -q ":${MASTER_PORT} "; then
    echo "[ERROR] MASTER_PORT ${MASTER_PORT} is in use, please specify another port (--master_port <port>)"
    exit 1
fi

echo "[OK] All parameters valid"

# ==================== 配置列表 ====================
echo ""
echo "========================================"
echo "  DriveVLA-W0 Emu3 训练配置"
echo "========================================"
echo "  NNODES:        ${NNODES}"
echo "  NODE_RANK:     ${NODE_RANK}"
echo "  MASTER_ADDR:   ${MASTER_ADDR}"
echo "  MASTER_PORT:   ${MASTER_PORT}"
echo "  HCCL_IFNAME:   ${HCCL_IFNAME}"
echo "  BATCH_SIZE:    ${BATCH_SIZE}"
echo "  MAX_STEPS:     ${MAX_STEPS}"
echo "  PROFILING:     ${PROFILING}"
echo "  GC_SKIP:       ${GC_SKIP_LAST_LAYERS}"
echo "  DEEPSPEED:     ${DEEPSPEED_CONFIG_NAME}"
echo "  OPTIMIZER:     NpuFusedAdamW"
echo "  PROFILE:       skip_first=30, active=10"
echo "========================================"
echo ""

# ==================== 固定环境变量 ====================
CODE_DIR=/mnt/sfs_turbo/zjj/driverVLA-W0/test/DriveVLA-W0-950DT
LOG_DIR=/mnt/sfs_turbo/zjj/driverVLA-W0/logs
mkdir -p ${LOG_DIR}
# ==================== 任务ID（共享盘自增） ====================
TASKS_DIR=/mnt/sfs_turbo/zjj/driverVLA-W0/test/tasks
TASK_ID_FILE=${TASKS_DIR}/task_id.txt
mkdir -p ${TASKS_DIR}

if [ ! -f "${TASK_ID_FILE}" ]; then
    echo "0" > ${TASK_ID_FILE}
fi

if [ "${NODE_RANK}" -eq 0 ]; then
    # 主节点: 读取+递增
    exec 9>${TASK_ID_FILE}.lock
    flock 9
    TASK_ID=$(cat ${TASK_ID_FILE})
    TASK_ID=$((TASK_ID + 1))
    echo ${TASK_ID} > ${TASK_ID_FILE}
    flock -u 9
    exec 9>&-
else
    # 从节点: 只读不递增
    sleep 3
    TASK_ID=$(cat ${TASK_ID_FILE})
fi

if [ "${PROFILING}" = "true" ]; then
    TAG="${NNODES}node_task${TASK_ID}_prof"
else
    TAG="${NNODES}node_task${TASK_ID}"
fi

TASK_DIR=${TASKS_DIR}/${TAG}

if [ "${NODE_RANK}" -eq 0 ]; then
    mkdir -p ${TASK_DIR}/logs
else
    for i in $(seq 1 30); do
        [ -d "${TASK_DIR}" ] && break
        echo "[INFO] 等待主节点创建任务目录... (${i}/30)"
        sleep 2
    done
    if [ ! -d "${TASK_DIR}" ]; then
        echo "[ERROR] 任务目录不存在: ${TASK_DIR}，请确认主节点已启动"
        exit 1
    fi
fi

echo "TASK_ID: ${TASK_ID}"
echo "TAG: ${TAG}"
echo "TASK_DIR: ${TASK_DIR}"

# Source CANN env
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || source /usr/local/Ascend/cann-9.2.0/set_env.sh
cd ${CODE_DIR}

# Export环境变量
export NNODES=${NNODES}
export NODE_RANK=${NODE_RANK}
export MASTER_ADDR=${MASTER_ADDR}
export MASTER_PORT=${MASTER_PORT}
export HCCL_SOCKET_IFNAME=${HCCL_IFNAME}
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export HCCL_CONNECT_TIMEOUT=7200
export HCCL_EXEC_TIMEOUT=7200
# export HCCL_PROFILING_ENABLE=1  # P0: Enable HCCL link-level profiling
# export HCCL_ALLREDUCE_ALGO=1  # P2: HalvingDoubling for 16-card cross-node
export GC_SKIP_LAST_LAYERS=4
export EMU3_NPU_RMSNORM=1
export EMU3_NPU_SWIGLU=1
export EMU3_NPU_ROPE=1
export EMU3_NPU_ADD_RMSNORM=1
export EMU3_FUSED_CE=1
export EMU3_NPU_FUSED_ADAMW=1
export EMU3_FUSED_QKV=0
export EMU3_ATTN_BSH=1
export TASK_QUEUE_ENABLE=2
export DRIVEVLA_MFU_FLAG=1
export DRIVEVLA_MONITOR_HBM=1
export DRIVEVLA_PEAK_TFLOPS=486.354
export DRIVEVLA_FLOP_DEBUG=1
export CPU_AFFINITY_CONF=1
#export CPU_AFFINITY_CONF=2,npu0:168-179,npu1:180-191,npu2:72-83,npu3:84-95,npu4:48-59,npu5:60-71,npu6:144-155,npu7:156-167

# ==================== 根据deepspeed_config设置ZeRO阶段 ====================
if echo "${DEEPSPEED_CONFIG_NAME}" | grep -q "zero3"; 
   then    export ZERO_STAGE=3
elif echo "${DEEPSPEED_CONFIG_NAME}" | grep -q "zero2"; 
   then    export ZERO_STAGE=2
else    
   export ZERO_STAGE=0
fi
echo "ZERO_STAGE: ${ZERO_STAGE}"

# ==================== 启动训练 ====================
if [ "${PROFILING}" = "true" ]; then
    echo "Starting with profiling..."
    bash scripts/scripts_train/train_base_ar_withou_moe.sh \
        --device npu \
        --deepspeed_config ${DEEPSPEED_CONFIG_NAME} \
        --batch_size ${BATCH_SIZE} \
        --max_steps ${MAX_STEPS} \
        --logging_steps ${LOGGING_STEPS} \
        --save_steps ${SAVE_STEPS} \
        --skip_inference \
        --no_save_weights \
        --npu_profiling \
        --npu_profiler_level 2 \
        --output_dir ${TASK_DIR}/profiling \
        2>&1 | tee ${TASK_DIR}/logs/${TAG}_rank${NODE_RANK}.log
else
    echo "Starting training..."
    bash scripts/scripts_train/train_base_ar_withou_moe.sh \
        --device npu \
        --deepspeed_config ${DEEPSPEED_CONFIG_NAME} \
        --batch_size ${BATCH_SIZE} \
        --max_steps ${MAX_STEPS} \
        --logging_steps ${LOGGING_STEPS} \
        --save_steps ${SAVE_STEPS} \
        --skip_inference \
        --no_save_weights \
        --output_dir ${TASK_DIR}/profiling \
        2>&1 | tee ${TASK_DIR}/logs/${TAG}_rank${NODE_RANK}.log
fi

EXIT_CODE=$?
echo "Training exit code: ${EXIT_CODE}"
echo "Log: ${TASK_DIR}/logs/${TAG}_rank${NODE_RANK}.log"
echo "TaskDir: ${TASK_DIR}"
