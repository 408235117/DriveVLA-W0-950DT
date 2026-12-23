#!/bin/bash
# NPU runtime environment for the DriveVLA-W0 Qwen3-VL training path.
# Usage:
#   source scripts/scripts_train/env_npu.sh

# ==================== CANN environment ====================
CANN_INSTALL_PATH_CONF='/etc/Ascend/ascend_cann_install.info'

CANN_INSTALL_PATH='/usr/local/Ascend'
if [ -f "$CANN_INSTALL_PATH_CONF" ]; then
    _cann_path=$(grep -m1 'Install_Path' "$CANN_INSTALL_PATH_CONF" | cut -d '=' -f 2 | tr -d '[:space:]')
    if [ -n "$_cann_path" ]; then
        CANN_INSTALL_PATH="$_cann_path"
    fi
fi

if [ -f "${CANN_INSTALL_PATH}/ascend-toolkit/set_env.sh" ]; then
    source "${CANN_INSTALL_PATH}/ascend-toolkit/set_env.sh"
elif [ -f "${CANN_INSTALL_PATH}/nnae/set_env.sh" ]; then
    source "${CANN_INSTALL_PATH}/nnae/set_env.sh"
else
    echo "[env_npu] WARNING: CANN set_env.sh not found under ${CANN_INSTALL_PATH}" >&2
fi
unset _cann_path

# ==================== NPU runtime environment ====================
# 设置是否开启均匀绑核,0-关闭/1-开启粗粒度绑核/2-开启细粒度绑核
export CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1}
# 设置是否开启taskque,0-关闭/1-开启/2-流水优化
# Qwen3-VL 确定性训练要求同步执行，默认使用 0；非确定性场景可覆盖为 1
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-0}
# 设置是否开启combined标志,0-关闭/1-开启
export COMBINED_ENABLE=${COMBINED_ENABLE:-1}
# 启用可扩展内存段分配策略，避免大 backward 分配碎片化阻塞集合通信
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
# 启用多流复用，降低集合通信跨流依赖内存延迟释放带来的内存峰值上升
export MULTI_STREAM_MEMORY_REUSE=${MULTI_STREAM_MEMORY_REUSE:-1}
# 配置初始化模式
export ACL_OP_INIT_MODE=${ACL_OP_INIT_MODE:-0}
# 避免新版本 torch 加载无 metadata 权重时报 weights_only 错误
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}

# ==================== Qwen3-VL path environment ====================
# 误差模式 / 确定性通信 / 避免隐式同步
export INF_NAN_MODE_ENABLE=${INF_NAN_MODE_ENABLE:-1}
export HCCL_DETERMINISTIC=${HCCL_DETERMINISTIC:-TRUE}
export ASCEND_LAUNCH_BLOCKING=${ASCEND_LAUNCH_BLOCKING:-0}

# ROSS 训练特性开关（详见 README_ASCEND.md Qwen3-VL 路径）
export ROSS_VALID_CE=${ROSS_VALID_CE:-1}
export ROSS_STEP_TIMING=${ROSS_STEP_TIMING:-1}
# Qwen3-VL text RMSNorm / vision RoPE / placeholder mask / perf patches are
# provided by mx_driving.patcher.QWen3VLNPU (applied in drivevla_ross.npu).

# Dataloader pin_memory 需要充足的锁页内存
ulimit -l unlimited 2>/dev/null || true

# ==================== Device log settings ====================
# 设置device侧日志等级为error
if command -v msnpureport >/dev/null 2>&1; then
    msnpureport -g error -d 0
    msnpureport -g error -d 1
    msnpureport -g error -d 2
    msnpureport -g error -d 3
    msnpureport -g error -d 4
    msnpureport -g error -d 5
    msnpureport -g error -d 6
    msnpureport -g error -d 7
    # 关闭Device侧Event日志
    msnpureport -e disable
fi

# ==================== Torch library path ====================
if command -v python3 >/dev/null 2>&1; then
    path_lib=$(python3 -c """
import re
import sys

result = ''
for path in sys.path:
    if re.search('-packages', path) is not None:
        match_lib = re.search('lib', path)
        if match_lib is not None:
            result += path[:match_lib.end()] + ':'
        result += path + '/torch/lib:'
print(result)
""")
    if [ -n "$path_lib" ]; then
        path_lib=${path_lib%:}
        export LD_LIBRARY_PATH="${path_lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
fi
