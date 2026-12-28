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
#   bash tests/train_qwen_vla_navsim_align.sh \
#       --model_name_or_path $WEIGHTS_DIR/Qwen3-VL-2B-Instruct \
#       --sd_model_path $WEIGHTS_DIR/stable-diffusion-v1-5/unet \
#       --data_path $DATA_DIR/navsim_trainval.pkl \
#       --data_root $DATA_DIR/openscene-v1.1/sensor_blobs/trainval \
#       --max_steps 1000 --output_dir $PWD/logs/fp32_det_qwen3vl2b_align
#
# Environment defaults are also supported (CLI overrides them):
#   WEIGHTS_DIR=<dir> DATA_DIR=<dir> bash tests/train_qwen_vla_navsim_align.sh
#   MODEL=... SD_MODEL=... DATA=... CAM=... STEPS=1000 \
#     bash tests/train_qwen_vla_navsim_align.sh
#
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
die() { echo "ERROR: $*" >&2; exit 1; }

# ==================== 路径与环境变量配置（按实际环境修改） ====================
WEIGHTS_DIR="${WEIGHTS_DIR:-/path/to/weights}"
DATA_DIR="${DATA_DIR:-/path/to/navsim}"
DRIVEVLA_ROOT="${DRIVEVLA_ROOT:-}"
export ROSS_FUSED_GATEUP="${ROSS_FUSED_GATEUP:-0}"

resolve_repo_root() {
  if [ -n "${DRIVEVLA_ROOT:-}" ] && [ -f "$DRIVEVLA_ROOT/utils/train_qwen_vla.py" ]; then
    (cd "$DRIVEVLA_ROOT" && pwd)
    return 0
  fi
  if [ -f "$SCRIPT_DIR/utils/train_qwen_vla.py" ]; then
    printf '%s\n' "$SCRIPT_DIR"
    return 0
  fi
  if [ -f "$SCRIPT_DIR/../utils/train_qwen_vla.py" ]; then
    (cd "$SCRIPT_DIR/.." && pwd)
    return 0
  fi
  return 1
}

ROOT=$(resolve_repo_root) || die "cannot locate DriveVLA-W0 checkout (set DRIVEVLA_ROOT or place launcher in the repo root or tests/)"

usage() {
  cat <<EOF
Usage: $0 [OPTIONS]

Paths (CLI overrides env/default):
  --model_name_or_path <dir>   Qwen3-VL model directory (default: \$WEIGHTS_DIR/Qwen3-VL-2B-Instruct)
  --sd_model_path <dir>        Stable Diffusion 1.5 unet/ or parent dir (default: \$WEIGHTS_DIR/stable-diffusion-v1-5/unet)
  --data_path <pkl>            NAVSIM train pickle (default: \$DATA_DIR/navsim_trainval.pkl)
  --data_root <dir>            Camera image root (default: \$DATA_DIR/openscene-v1.1/sensor_blobs/trainval)

Training:
  --max_steps / --max_iter <n> Max training steps (default: 1000)
  --save_model <b>             Save final model/checkpoints (default: true)
  --node / --ngpus <n>         NPUs per node (default: 8)
  --master_port / --port <n>   torchrun master port (default: 23830)
  --exp_name / --tag <name>    Experiment tag used for default output_dir (default: fp32_det_qwen3vl2b_align)
  --output_dir <dir>           Explicit output directory (default: $ROOT/logs/<exp_name>)

Environment overrides (used when CLI flag is omitted):
  WEIGHTS_DIR, DATA_DIR, MODEL, SD_MODEL, DATA, CAM, STEPS, SAVE_MODEL, NPUS, PORT, DS
  DRIVEVLA_ROOT
  -h, --help                   Show this help message
EOF
}

TAG="${TAG:-fp32_det_qwen3vl2b_align}"
STEPS="${STEPS:-1000}"
SAVE_MODEL="${SAVE_MODEL:-true}"
NPUS="${NPUS:-8}"
PORT="${PORT:-23830}"
DS="${DS:-$ROOT/scripts/sft/zero3.json}"
OUT_DIR="${OUT_DIR:-}"

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-${MODEL:-}}"
SD_MODEL_PATH="${SD_MODEL_PATH:-${SD_MODEL:-}}"
DATA_PATH="${DATA_PATH:-${DATA:-}}"
DATA_ROOT="${DATA_ROOT:-${CAM:-}}"

if [ -z "$MODEL_NAME_OR_PATH" ] && [ -n "${WEIGHTS_DIR:-}" ]; then
  MODEL_NAME_OR_PATH="$WEIGHTS_DIR/Qwen3-VL-2B-Instruct"
fi
if [ -z "$SD_MODEL_PATH" ] && [ -n "${WEIGHTS_DIR:-}" ]; then
  SD_MODEL_PATH="$WEIGHTS_DIR/stable-diffusion-v1-5/unet"
fi
if [ -z "$DATA_PATH" ] && [ -n "${DATA_DIR:-}" ]; then
  DATA_PATH="$DATA_DIR/navsim_trainval.pkl"
fi
if [ -z "$DATA_ROOT" ] && [ -n "${DATA_DIR:-}" ]; then
  DATA_ROOT="$DATA_DIR/openscene-v1.1/sensor_blobs/trainval"
fi

need_value() {
  local opt="$1"
  shift
  if [ "$#" -lt 1 ] || [ -z "${1:-}" ] || [[ "$1" == --* ]]; then
    die "$opt requires a value"
  fi
}

while [[ $# -gt 0 ]]; do
  _opt="$1"
  shift
  case "$_opt" in
    --model_name_or_path|--model) need_value "$_opt" "$@"; MODEL_NAME_OR_PATH="$1"; shift ;;
    --sd_model_path|--sd_model)   need_value "$_opt" "$@"; SD_MODEL_PATH="$1";      shift ;;
    --data_path|--data)           need_value "$_opt" "$@"; DATA_PATH="$1";          shift ;;
    --data_root|--cam)            need_value "$_opt" "$@"; DATA_ROOT="$1";          shift ;;
    --max_steps|--max_iter|--steps) need_value "$_opt" "$@"; STEPS="$1";            shift ;;
    --save_model)                 need_value "$_opt" "$@"; SAVE_MODEL="$1";         shift ;;
    --node|--ngpus)               need_value "$_opt" "$@"; NPUS="$1";               shift ;;
    --master_port|--port)         need_value "$_opt" "$@"; PORT="$1";               shift ;;
    --exp_name|--tag)             need_value "$_opt" "$@"; TAG="$1";                shift ;;
    --output_dir)                 need_value "$_opt" "$@"; OUT_DIR="$1";            shift ;;
    --deepspeed_config)           need_value "$_opt" "$@"; DS="$1";                 shift ;;
    -h|--help)                    usage; exit 0 ;;
    *) die "unknown option: $_opt (see --help)" ;;
  esac
done

normalize_bool() {
  case "$1" in
    true|True|TRUE|1|yes|Yes|YES) echo True ;;
    false|False|FALSE|0|no|No|NO) echo False ;;
    *) die "invalid boolean value: '$1' (expected true/false)" ;;
  esac
}

SAVE_MODEL=$(normalize_bool "$SAVE_MODEL")
if [ -z "$OUT_DIR" ]; then
  OUT_DIR="$ROOT/logs/$TAG"
fi

# Resolve relative paths against the invocation directory before cd.
for _var in MODEL_NAME_OR_PATH SD_MODEL_PATH DATA_PATH DATA_ROOT OUT_DIR DS; do
  _val="${!_var}"
  if [ -n "$_val" ] && [[ "$_val" != /* ]]; then
    printf -v "$_var" '%s' "$PWD/$_val"
  fi
done
unset _val _var

[ -n "$MODEL_NAME_OR_PATH" ] || die "set --model_name_or_path, WEIGHTS_DIR, or MODEL"
[ -n "$SD_MODEL_PATH" ]      || die "set --sd_model_path, WEIGHTS_DIR, or SD_MODEL"
[ -n "$DATA_PATH" ]          || die "set --data_path, DATA_DIR, or DATA"
[ -n "$DATA_ROOT" ]          || die "set --data_root, DATA_DIR, or CAM"

for p in "$MODEL_NAME_OR_PATH" "$SD_MODEL_PATH" "$DATA_PATH" "$DATA_ROOT" "$DS"; do
  [ -e "$p" ] || die "path not found: $p"
done

# NPU runtime environment (CANN, allocator, canonical Qwen3-VL settings).
ENV_NPU="$SCRIPT_DIR/env_npu.sh"
if [ ! -f "$ENV_NPU" ] && [ -f "$ROOT/tests/env_npu.sh" ]; then
  ENV_NPU="$ROOT/tests/env_npu.sh"
fi
[ -f "$ENV_NPU" ] || die "env_npu.sh not found next to launcher: $SCRIPT_DIR/env_npu.sh"
# shellcheck source=tests/env_npu.sh
source "$ENV_NPU"

cd "$ROOT"

export PYTHONPATH="$ROOT:$ROOT/reference/Qwen2.5-VL/qwen-vl-finetune${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$(seq -s, 0 $((NPUS - 1)))}"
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
if [ "$SAVE_MODEL" = "True" ]; then
  export ROSS_SAVE_MODEL=1
else
  export ROSS_SAVE_MODEL=0
fi

# Keep the alignment run on the standard PyTorch/SDPA path: disable all ROSS
# NPU fused-op / FA2 switches and env_npu-only optimizations that were off in
# the verified V100-vs-NPU alignment runs.
unset CPU_AFFINITY_CONF COMBINED_ENABLE MULTI_STREAM_MEMORY_REUSE ACL_OP_INIT_MODE TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD || true
unset ROSS_NPU_FA2 ROSS_NPU_RMSNORM ROSS_NPU_SWIGLU ROSS_NPU_ROPE ROSS_FUSED_GATEUP ROSS_FUSED_QKV ROSS_VALID_CE || true
unset ROSS_NPU_ADD_RMSNORM ROSS_NPU_ADD_RMSNORM_V2 ROSS_NPU_GN_SILU ROSS_NPU_SILU ROSS_STEP_TIMING || true

mkdir -p "$OUT_DIR"
echo "[$(date '+%Y-%m-%dT%H:%M:%S%z')] ROOT=$ROOT commit=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown) TAG=$TAG STEPS=$STEPS SAVE_MODEL=$SAVE_MODEL DS=$DS"
echo "  MODEL=$MODEL_NAME_OR_PATH DATA=$DATA_PATH CAM=$DATA_ROOT NPROC=$NPUS PORT=$PORT"
echo "  deterministic env: HCCL=$HCCL_DETERMINISTIC CLOSE_MATMUL_K_SHIFT=$CLOSE_MATMUL_K_SHIFT ATB_SHUFFLE=$ATB_MATMUL_SHUFFLE_K_ENABLE ACL_OP=$ACL_OP_DETERMINISTIC TASK_QUEUE=$TASK_QUEUE_ENABLE STORAGE_FMT=$FLAGS_npu_storage_format PYTHONHASHSEED=$PYTHONHASHSEED"

python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, transformers.__file__)"

torchrun --nproc_per_node="$NPUS" --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port="$PORT" utils/train_qwen_vla.py \
  --model_name_or_path "$MODEL_NAME_OR_PATH" \
  --sd_model_path "$SD_MODEL_PATH" \
  --dataset_type navsim2va_ross \
  --data_path "$DATA_PATH" \
  --data_root "$DATA_ROOT" \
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
