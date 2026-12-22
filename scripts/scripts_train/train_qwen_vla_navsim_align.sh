#!/usr/bin/env bash
#
# Qwen3-VL-2B FP32 deterministic training launcher for V100-vs-NPU alignment.
#
# This reproduces the NPU alignment configuration:
#   - Qwen3-VL-2B-Instruct + SD1.5 UNet/VAE, FP32 (--fp16/--bf16/--tf32 False)
#   - strict deterministic mode, seed=42 / data_seed=42 / PYTHONHASHSEED=42
#   - 8 NPUs, MBS=1, GA=1, ZeRO-3, max_pixels=147456, max_length=1400
#   - ROSS NPU fused ops and NPU FA2 disabled (pure PyTorch/SDPA path)
#
# Usage:
#   WEIGHTS_DIR=<dir> DATA_DIR=<dir> \
#     bash scripts/scripts_train/train_qwen_vla_navsim_align.sh [TAG] [OUT_DIR]
#
# Or override paths / config directly:
#   MODEL=<Qwen3-VL-2B-Instruct> SD_MODEL=<stable-diffusion-v1-5/unet> \
#     DATA=<navsim_emu_vla_256_144_trainval_pre_1s.pkl> CAM=<images root> \
#     STEPS=1000 SAVE_MODEL=1 \
#     bash scripts/scripts_train/train_qwen_vla_navsim_align.sh [TAG] [OUT_DIR]
#
# Optional env: STEPS (1000), NPUS (8), PORT (23830), SAVE_MODEL (1), DS (zero3.json)
#
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

die() { echo "ERROR: $*" >&2; exit 1; }

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  awk 'NR > 1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"
  exit 0
fi

TAG=${1:-fp32_det_qwen3vl2b_align}
OUT_DIR=${2:-"$ROOT/logs/$TAG"}
STEPS=${STEPS:-1000}
SAVE_MODEL=${SAVE_MODEL:-1}
NPUS=${NPUS:-8}
PORT=${PORT:-23830}
DS=${DS:-"$ROOT/scripts/sft/zero3.json"}

MODEL=${MODEL:-}
SD_MODEL=${SD_MODEL:-}
DATA=${DATA:-}
CAM=${CAM:-}

if [ -z "$MODEL" ]; then
  [ -n "${WEIGHTS_DIR:-}" ] || die "set WEIGHTS_DIR or MODEL (Qwen3-VL-2B-Instruct path)"
  MODEL="$WEIGHTS_DIR/Qwen3-VL-2B-Instruct"
fi
if [ -z "$SD_MODEL" ]; then
  [ -n "${WEIGHTS_DIR:-}" ] || die "set WEIGHTS_DIR or SD_MODEL (stable-diffusion-v1-5/unet path)"
  SD_MODEL="$WEIGHTS_DIR/stable-diffusion-v1-5/unet"
fi
if [ -z "$DATA" ]; then
  [ -n "${DATA_DIR:-}" ] || die "set DATA_DIR or DATA (NAVSIM trainval pickle)"
  DATA="$DATA_DIR/navsim_trainval.pkl"
fi
if [ -z "$CAM" ]; then
  [ -n "${DATA_DIR:-}" ] || die "set DATA_DIR or CAM (camera image root)"
  CAM="$DATA_DIR/openscene-v1.1/sensor_blobs/trainval"
fi

for p in "$MODEL" "$SD_MODEL" "$DATA" "$CAM" "$DS"; do
  [ -e "$p" ] || die "path not found: $p"
done

# NPU runtime environment (CANN, allocator, canonical Qwen3-VL settings).
# shellcheck source=scripts/scripts_train/env_npu.sh
source "$ROOT/scripts/scripts_train/env_npu.sh"

cd "$ROOT"

export PYTHONPATH="$ROOT:$ROOT/reference/Qwen2.5-VL/qwen-vl-finetune:$ROOT/reference/transformers/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-enp39s0f3}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export PYTHONHASHSEED=42
export HCCL_DETERMINISTIC=TRUE
export INF_NAN_MODE_ENABLE=1
export CLOSE_MATMUL_K_SHIFT=1
export ATB_MATMUL_SHUFFLE_K_ENABLE=0
export ACL_OP_DETERMINISTIC=1
export TASK_QUEUE_ENABLE=0
export FLAGS_npu_storage_format=0
export ASCEND_LAUNCH_BLOCKING=0
export ROSS_SAVE_MODEL="$SAVE_MODEL"

# Keep the alignment run on the standard PyTorch/SDPA path: disable all ROSS
# NPU fused-op / FA2 switches and env_npu-only optimizations that were off in
# the verified V100-vs-NPU alignment runs.
unset CPU_AFFINITY_CONF COMBINED_ENABLE MULTI_STREAM_MEMORY_REUSE ACL_OP_INIT_MODE TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD || true
unset ROSS_NPU_FA2 ROSS_NPU_RMSNORM ROSS_NPU_SWIGLU ROSS_NPU_ROPE ROSS_FUSED_GATEUP ROSS_FUSED_QKV ROSS_VALID_CE || true
unset ROSS_NPU_ADD_RMSNORM ROSS_NPU_ADD_RMSNORM_V2 ROSS_NPU_GN_SILU ROSS_NPU_SILU ROSS_STEP_TIMING || true

mkdir -p "$OUT_DIR"
echo "[$(date '+%Y-%m-%dT%H:%M:%S%z')] ROOT=$ROOT commit=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown) TAG=$TAG STEPS=$STEPS SAVE_MODEL=$SAVE_MODEL DS=$DS"
echo "  MODEL=$MODEL DATA=$DATA CAM=$CAM NPROC=$NPUS PORT=$PORT"
echo "  deterministic env: HCCL=$HCCL_DETERMINISTIC CLOSE_MATMUL_K_SHIFT=$CLOSE_MATMUL_K_SHIFT ATB_SHUFFLE=$ATB_MATMUL_SHUFFLE_K_ENABLE ACL_OP=$ACL_OP_DETERMINISTIC TASK_QUEUE=$TASK_QUEUE_ENABLE STORAGE_FMT=$FLAGS_npu_storage_format PYTHONHASHSEED=$PYTHONHASHSEED"

python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, transformers.__file__)"

torchrun --nproc_per_node="$NPUS" --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port="$PORT" utils/train_qwen_vla.py \
  --model_name_or_path "$MODEL" \
  --sd_model_path "$SD_MODEL" \
  --dataset_type navsim2va_ross \
  --data_path "$DATA" \
  --data_root "$CAM" \
  --action_tokenizer_path configs/fast \
  --actions_format fast --action_dim 3 \
  --cur_frame_idx 3 --future_nums 8 --use_previous_actions False \
  --max_pixels 147456 --min_pixels 12544 --model_max_length 1400 \
  --tune_mm_llm True --tune_mm_mlp True --tune_mm_vision True \
  --deterministic True \
  --deepspeed "$DS" \
  --output_dir "$OUT_DIR" \
  --fp16 False --bf16 False --tf32 False --optim adamw_torch \
  --learning_rate 8e-5 --weight_decay 0.1 \
  --lr_scheduler_type cosine_with_min_lr --lr_scheduler_kwargs '{"min_lr": 1e-6}' \
  --max_grad_norm 5.0 --adam_beta1 0.9 --adam_beta2 0.95 --adam_epsilon 1e-6 \
  --max_steps "$STEPS" --warmup_steps 10 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 1 \
  --gradient_checkpointing True \
  --dataloader_num_workers 8 --dataloader_pin_memory True --dataloader_shuffle True \
  --data_seed 42 --seed 42 --save_strategy no --eval_strategy no \
  --logging_steps 1 --report_to none
