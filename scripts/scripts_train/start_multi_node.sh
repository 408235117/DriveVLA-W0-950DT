#!/bin/bash
#
# DriveVLA-W0 Emu3 多机一键启动脚本（与内层 train_base_ar_withou_moe.sh 同目录）
#
# 用法:
#   bash scripts/scripts_train/start_multi_node.sh \
#       --nnodes 2 --node_rank 0 --master_addr 10.0.16.12 --max_steps 50 --perf_monitor
#
# 单机: --nnodes 1（--master_addr 可省略）
# 多机: 各节点各起一次，--node_rank 0..N-1，--master_addr 指向 node0
#
# 参数:
#   --nnodes <N>            节点数（默认 1）
#   --node_rank <R>         本节点序号（默认 0）
#   --master_addr <IP>      多机必填，node0 的 IP（单机默认 127.0.0.1）
#   --master_port <PORT>    torchrun 端口（默认 23496）
#   --hccl_ifname <IF>      HCCL 通信网卡（默认 enp39s0f3）
#   --max_steps <N>         训练步数（默认 50）
#   --profiling <bool>      采集 NPU trace（默认 false）
#   --profiler_level <1|2>  profiler 级别（默认 1；2=Level2）
#   --perf_monitor          开启 MFU/HFU 采集（flag，默认关）
#   --deterministic_data <bool>  确定性数据（默认 true）
#   其余参数原样透传给内层 train_base_ar_withou_moe.sh
#
# 注: profiling (trace 采集) 与 perf_monitor (MFU/HFU 指标) 相互独立，互不影响。
#
echo "----"
set -eo pipefail

# torch/lib 加入 LD_LIBRARY_PATH（与 det start_clean_prof.sh 一致，前置无条件 export）
export LD_LIBRARY_PATH=/usr/local/python3.12.15/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH

# ==================== 默认参数 ====================
NNODES=1
NODE_RANK=0
MASTER_ADDR=""
MASTER_PORT=23496
HCCL_IFNAME=enp39s0f3
MAX_STEPS=50
PROFILING=false
PERF_MONITOR=false
DETERMINISTIC_DATA=true
PROFILER_LEVEL=""      # 空=自动 Level1

# ==================== 源码根目录（动态解析） ====================
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
CODE_DIR="$ROOT"

# ==================== 解析参数 ====================
# 已知参数单独解析；未知参数透传内层
FORWARD=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --nnodes) NNODES="$2"; shift 2;;
        --node_rank) NODE_RANK="$2"; shift 2;;
        --master_addr) MASTER_ADDR="$2"; shift 2;;
        --master_port) MASTER_PORT="$2"; shift 2;;
        --hccl_ifname) HCCL_IFNAME="$2"; shift 2;;
        --max_steps) MAX_STEPS="$2"; shift 2;;
        --profiling) PROFILING="$2"; shift 2;;
        --perf_monitor) PERF_MONITOR=true; shift;;
        --deterministic_data) DETERMINISTIC_DATA="$2"; shift 2;;
        --profiler_level) PROFILER_LEVEL="$2"; shift 2;;
        *) FORWARD+=("$1"); shift;;
    esac
done

[ -z "${PROFILER_LEVEL}" ] && PROFILER_LEVEL=1

# ==================== 参数校验 ====================
echo "=== 参数校验 ==="

if [ -z "${NNODES}" ] || [ "${NNODES}" -lt 1 ]; then
    echo "[ERROR] NNODES invalid: ${NNODES}"; exit 1
fi
if [ -z "${NODE_RANK}" ] || [ "${NODE_RANK}" -lt 0 ] || [ "${NODE_RANK}" -ge "${NNODES}" ]; then
    echo "[ERROR] NODE_RANK invalid: ${NODE_RANK} (must be 0~$((NNODES-1)))"; exit 1
fi
if [ -z "${MASTER_ADDR}" ]; then
    if [ "${NNODES}" -gt 1 ]; then
        echo "[ERROR] MASTER_ADDR must be specified for multi-node (NNODES=${NNODES})"; exit 1
    fi
    MASTER_ADDR="127.0.0.1"
    echo "[INFO] single-node: MASTER_ADDR default ${MASTER_ADDR}"
fi
if ! echo "${MASTER_ADDR}" | grep -qE '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$'; then
    echo "[ERROR] MASTER_ADDR format invalid: ${MASTER_ADDR}"; exit 1
fi
if [ -z "${MAX_STEPS}" ] || [ "${MAX_STEPS}" -lt 1 ]; then
    echo "[ERROR] MAX_STEPS invalid: ${MAX_STEPS}"; exit 1
fi
if [ ! -d "${CODE_DIR}" ]; then echo "[ERROR] CODE_DIR not found: ${CODE_DIR}"; exit 1; fi
INNER="${CODE_DIR}/scripts/scripts_train/train_base_ar_withou_moe.sh"
if [ ! -f "${INNER}" ]; then echo "[ERROR] inner script not found: ${INNER}"; exit 1; fi
if ss -tlnp 2>/dev/null | grep -q ":${MASTER_PORT} " || netstat -tlnp 2>/dev/null | grep -q ":${MASTER_PORT} "; then
    echo "[ERROR] MASTER_PORT ${MASTER_PORT} is in use, specify another (--master_port <port>)"; exit 1
fi

echo "[OK] All parameters valid"

# ==================== 配置打印 ====================
export DRIVEVLA_PROF_SKIP_FIRST=${DRIVEVLA_PROF_SKIP_FIRST:-30}
export DRIVEVLA_NPU_METRICS_INTERVAL=${DRIVEVLA_NPU_METRICS_INTERVAL:-$([ "$PROFILING" = "true" ] && echo 0 || echo 10)}
# HBM 显存轨迹归 perf_monitor 控制（与 profiling 独立）
export DRIVEVLA_MONITOR_HBM=${DRIVEVLA_MONITOR_HBM:-$([ "$PERF_MONITOR" = "true" ] && echo 1 || echo 0)}
echo ""
echo "========================================"
echo "  DriveVLA-W0 Emu3 训练配置"
echo "========================================"
echo "  NNODES:        ${NNODES}"
echo "  NODE_RANK:     ${NODE_RANK}"
echo "  MASTER_ADDR:   ${MASTER_ADDR}"
echo "  MASTER_PORT:   ${MASTER_PORT}"
echo "  HCCL_IFNAME:   ${HCCL_IFNAME}"
echo "  MAX_STEPS:     ${MAX_STEPS}"
echo "  PROFILING:     ${PROFILING}"
echo "  PERF_MONITOR:  ${PERF_MONITOR}"
echo "  DET_DATA:      ${DETERMINISTIC_DATA}"
echo "  PROF_SKIP:     ${DRIVEVLA_PROF_SKIP_FIRST}"
echo "  NPU_METRICS:   ${DRIVEVLA_NPU_METRICS_INTERVAL}"
echo "  PROF_LEVEL:    ${PROFILER_LEVEL}"
echo "  CODE_DIR:      ${CODE_DIR}"
echo "========================================"
echo ""

# ==================== 任务ID（自增，区分日志/产物） ====================
# 日志与性能产物落在代码根目录下 logs/tasks，不写死绝对路径（多机依赖该目录在共享盘上）
TASKS_DIR=${ROOT}/logs/tasks
TASK_ID_FILE=${TASKS_DIR}/task_id.txt
mkdir -p ${TASKS_DIR}

if [ ! -f "${TASK_ID_FILE}" ]; then echo "0" > ${TASK_ID_FILE}; fi

if [ "${NODE_RANK}" -eq 0 ]; then
    exec 9>${TASK_ID_FILE}.lock
    flock 9
    TASK_ID=$(cat ${TASK_ID_FILE})
    TASK_ID=$((TASK_ID + 1))
    echo ${TASK_ID} > ${TASK_ID_FILE}
    flock -u 9
    exec 9>&-
else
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
        echo "[ERROR] 任务目录不存在: ${TASK_DIR}，请确认主节点已启动"; exit 1
    fi
fi

echo "TASK_ID: ${TASK_ID}"
echo "TAG: ${TAG}"
echo "TASK_DIR: ${TASK_DIR}"

source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || source /usr/local/Ascend/cann-9.2.0/set_env.sh
cd ${CODE_DIR}

# ==================== 固定环境变量 ====================
export NNODES=${NNODES}
export NODE_RANK=${NODE_RANK}
export MASTER_ADDR=${MASTER_ADDR}
export MASTER_PORT=${MASTER_PORT}
export HCCL_SOCKET_IFNAME=${HCCL_IFNAME}
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export HCCL_CONNECT_TIMEOUT=7200
export HCCL_EXEC_TIMEOUT=7200

export DETERMINISTIC_DATA=${DETERMINISTIC_DATA}
if [ "$DETERMINISTIC_DATA" = "true" ]; then
  export DRIVEVLA_DET_FIXED_RANGE=${DRIVEVLA_DET_FIXED_RANGE:-32}
fi

# ==================== 启动训练 ====================
# profiling 与 perf_monitor 独立透传内层; profiler_level=2 用 --npu_profiling 绕过内层 level1
if [ "${PERF_MONITOR}" = "true" ]; then
    PERF_FLAG="--perf_monitor"
else
    PERF_FLAG=""
fi

if [ "${PROFILING}" != "true" ]; then
    PROF_FLAGS="--profiling false"
elif [ "${PROFILER_LEVEL}" = "2" ]; then
    PROF_FLAGS="--npu_profiling --npu_profiler_level 2"
    echo "[INFO] Level2 profiling: ${PROF_FLAGS}"
else
    PROF_FLAGS="--profiling true"
fi

echo "Starting training... (profiling=${PROFILING}, prof_level=${PROFILER_LEVEL}, perf_monitor=${PERF_MONITOR})"
TUNE_ARGS=(--batch_size 32)

set +e
bash "${INNER}" \
    --device npu \
    --max_steps ${MAX_STEPS} \
    --skip_inference \
    --no_save_weights \
    --output_dir ${TASK_DIR}/profiling \
    ${PROF_FLAGS} \
    ${PERF_FLAG} \
    "${TUNE_ARGS[@]}" \
    "${FORWARD[@]}" \
    2>&1 | tee ${TASK_DIR}/logs/${TAG}_rank${NODE_RANK}.log
EXIT_CODE=${PIPESTATUS[0]}
set -e

echo "Training exit code: ${EXIT_CODE}"
echo "Log: ${TASK_DIR}/logs/${TAG}_rank${NODE_RANK}.log"
echo "TaskDir: ${TASK_DIR}"
exit ${EXIT_CODE}
