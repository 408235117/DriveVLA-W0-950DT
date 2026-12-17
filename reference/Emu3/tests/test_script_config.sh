#!/usr/bin/env bash
# test_script_config.sh — 实测 train_base_ar_withou_moe.sh 配置块
# 抽取脚本的变量/导出段(第 3~50 行, torchrun 之前), 在子 shell 中 source 后核对解析值。
set +u
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$SCRIPT_DIR/../../.."
TARGET="$REPO/scripts/scripts_train/train_base_ar_withou_moe.sh"

PASS=0; FAIL=0
ok(){ echo "[PASS] $1"; PASS=$((PASS+1)); }
bad(){ echo "[FAIL] $1"; FAIL=$((FAIL+1)); }

# ---------- 0. 语法 + 入口 ----------
bash -n "$TARGET" && ok "bash -n syntax" || bad "bash -n syntax"
grep -qE '^\s+utils/train_moe\.py' "$TARGET" && ok "entry = utils/train_moe.py (no symlink)" || bad "entry not utils/train_moe.py"
grep -qE '^\s+train/train_moe\.py' "$TARGET" && bad "still uses train/train_moe.py (needs symlink)" || ok "no train/train_moe.py reference"
[ -f "$REPO/utils/train_moe.py" ] && ok "utils/train_moe.py exists" || bad "utils/train_moe.py missing"

# 抽取配置段 (第 3 行到 torchrun 之前的最后一条 export)
CONFIG_BLK=$(awk 'NR>=3 && /^torchrun/{exit} {print}' "$TARGET")
echo "$CONFIG_BLK" | grep -q 'export GC_SKIP_LAST_LAYERS' && ok "GC_SKIP_LAST_LAYERS exported" || bad "GC_SKIP_LAST_LAYERS missing"
echo "$CONFIG_BLK" | grep -q 'export DRIVEVLA_SKIP_INDICES_GATHER' && ok "DRIVEVLA_SKIP_INDICES_GATHER exported" || bad "missing"

# ---------- 1. 默认值解析 ----------
# source 配置段(含 export), 再读解析值
_unset_all(){ for v in NNODES RANK MASTER_ADDR MASTER_PORT NGPUS GC_SKIP_LAST_LAYERS \
  DRIVEVLA_SKIP_INDICES_GATHER CPU_AFFINITY_CONF CUDA_DEVICE_MAX_CONNECTIONS \
  INF_NAN_MODE_ENABLE ATB_MATMUL_SHUFFLE_K_ENABLE TASK_QUEUE_ENABLE \
  HCCL_IFNAME HCCL_SOCKET_IFNAME HCCL_CONNECT_TIMEOUT HCCL_EXEC_TIMEOUT; do unset "$v"; done; }
_unset_all
eval "$(echo "$CONFIG_BLK" | grep -E '^(NNODES|RANK|MASTER_ADDR|MASTER_PORT|NGPUS)|(export (GC_SKIP_LAST_LAYERS|DRIVEVLA_SKIP_INDICES_GATHER|CPU_AFFINITY_CONF|CUDA_DEVICE_MAX_CONNECTIONS|INF_NAN_MODE_ENABLE|ATB_MATMUL_SHUFFLE_K_ENABLE|TASK_QUEUE_ENABLE|HCCL_IFNAME|HCCL_SOCKET_IFNAME|HCCL_CONNECT_TIMEOUT|HCCL_EXEC_TIMEOUT))')" 2>/dev/null
[ "${NNODES:-}" = "1" ] && ok "default NNODES=1" || bad "default NNODES=$NNODES"
[ "${RANK:-}" = "0" ] && ok "default RANK=0" || bad "default RANK=$RANK"
[ "${MASTER_ADDR:-}" = "127.0.0.1" ] && ok "default MASTER_ADDR=127.0.0.1" || bad "default MASTER_ADDR=$MASTER_ADDR"
[ "${MASTER_PORT:-}" = "23457" ] && ok "default MASTER_PORT=23457" || bad "default MASTER_PORT=$MASTER_PORT"
[ "${GC_SKIP_LAST_LAYERS:-}" = "4" ] && ok "default GC_SKIP_LAST_LAYERS=4" || bad "default GC_SKIP_LAST_LAYERS=$GC_SKIP_LAST_LAYERS"
[ "${DRIVEVLA_SKIP_INDICES_GATHER:-}" = "1" ] && ok "default DRIVEVLA_SKIP_INDICES_GATHER=1" || bad "default DRIVEVLA_SKIP_INDICES_GATHER=$DRIVEVLA_SKIP_INDICES_GATHER"
[ "${HCCL_CONNECT_TIMEOUT:-}" = "7200" ] && ok "default HCCL_CONNECT_TIMEOUT=7200" || bad "default HCCL_CONNECT_TIMEOUT=$HCCL_CONNECT_TIMEOUT"

# ---------- 2. 环境变量覆盖 ----------
out=$(env -i PATH="$PATH" NNODES=2 RANK=1 MASTER_ADDR=10.0.16.12 MASTER_PORT=29999 \
      GC_SKIP_LAST_LAYERS=8 DRIVEVLA_SKIP_INDICES_GATHER=0 \
      HCCL_IFNAME=bond0 HCCL_CONNECT_TIMEOUT=3600 \
      bash -c '
        SCRIPT="'"$TARGET"'"
        # 只 source 配置段, 跑到 torchrun 前 exit
        eval "$(awk "NR>=3 && /^torchrun/{exit} {print}" "$SCRIPT")"
        echo "NNODES=$NNODES RANK=$RANK MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT"
        echo "GC_SKIP=$GC_SKIP_LAST_LAYERS SKIP_GATHER=$DRIVEVLA_SKIP_INDICES_GATHER"
        echo "HCCL_IF=$HCCL_IFNAME HCCL_SOCKET=$HCCL_SOCKET_IFNAME TIMEOUT=$HCCL_CONNECT_TIMEOUT"
      ')
echo "$out" | grep -q "NNODES=2 RANK=1 MASTER_ADDR=10.0.16.12 MASTER_PORT=29999" && ok "env override: NNODES/RANK/MASTER_ADDR/MASTER_PORT" || { bad "env override failed"; echo "$out"; }
echo "$out" | grep -q "GC_SKIP=8 SKIP_GATHER=0" && ok "env override: GC_SKIP_LAST_LAYERS / SKIP_INDICES_GATHER" || { bad "env override GC/SKIP failed"; echo "$out"; }
echo "$out" | grep -q "HCCL_IF=bond0 HCCL_SOCKET=bond0" && ok "env override: HCCL_IFNAME propagates to HCCL_SOCKET_IFNAME" || { bad "HCCL_SOCKET_IFNAME not derived"; echo "$out"; }
echo "$out" | grep -q "TIMEOUT=3600" && ok "env override: HCCL_CONNECT_TIMEOUT" || { bad "HCCL_CONNECT_TIMEOUT override failed"; echo "$out"; }

# ---------- 3. 默认网卡真实存在 ----------
DEFAULT_NIC=$(grep -oE 'HCCL_IFNAME=\$\{HCCL_IFNAME:-[^}]+\}' "$TARGET" | sed -E 's/.*:-([^}]+)\}/\1/')
if [ -e "/sys/class/net/$DEFAULT_NIC" ]; then
  ok "default NIC '$DEFAULT_NIC' exists on this host"
else
  bad "default NIC '$DEFAULT_NIC' does NOT exist on this host (ls /sys/class/net: $(ls /sys/class/net | tr '\n' ' '))"
fi

# ---------- 4. 确定性 env 默认注释 (不导出) ----------
echo "$CONFIG_BLK" | grep -qE '^export PYTHONHASHSEED' && bad "PYTHONHASHSEED should be commented out by default" || ok "PYTHONHASHSEED commented (determinism off by default)"
echo "$CONFIG_BLK" | grep -qE '^export (NCCL_DETERMINISTIC|HCCL_DETERMINISTIC)' && bad "determinism env should be commented" || ok "NCCL/HCCL_DETERMINISTIC commented (determinism off by default)"

# ---------- 5. 确定性 env 取消注释后能导出 ----------
DET_BLK=$(echo "$CONFIG_BLK" | sed -E 's/^# export (PYTHONHASHSEED|NCCL_DETERMINISTIC|HCCL_DETERMINISTIC)/export \1/')
eval "$(echo "$DET_BLK" | grep -E '^export (PYTHONHASHSEED|NCCL_DETERMINISTIC|HCCL_DETERMINISTIC)')" 2>/dev/null
[ "${PYTHONHASHSEED:-}" = "1234" ] && ok "determinism block uncomment-able: PYTHONHASHSEED=1234" || bad "determinism block not uncomment-able"
[ "${NCCL_DETERMINISTIC:-}" = "TRUE" ] && ok "NCCL_DETERMINISTIC uncomment-able" || bad "NCCL_DETERMINISTIC not uncomment-able"

# ---------- 6. --nnodes/--node_rank 用变量 ----------
grep -qE '\-\-nnodes=\$\{NNODES\}' "$TARGET" && ok "torchrun --nnodes=\${NNODES}" || bad "--nnodes not parameterized"
grep -qE '\-\-node_rank=\$\{RANK\}' "$TARGET" && ok "torchrun --node_rank=\${RANK}" || bad "--node_rank not parameterized"

echo
echo "=============================="
echo "PASS=$PASS  FAIL=$FAIL"
[ "$FAIL" = 0 ] && echo "ALL PASS" || echo "SOME FAIL"
exit $FAIL
