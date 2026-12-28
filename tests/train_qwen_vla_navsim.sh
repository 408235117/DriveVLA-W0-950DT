#!/usr/bin/env bash
#
# Qwen3-VL ROSS NAVSIM SFT training launcher (single-node).
#
# Usage:
#   bash tests/train_qwen_vla_navsim.sh \
#       --model_name_or_path $WEIGHTS_DIR/Qwen3-VL-8B-Instruct \
#       --sd_model_path $WEIGHTS_DIR/stable-diffusion-v1-5 \
#       --data_path $DATA_DIR/navsim_trainval.pkl \
#       --data_root $DATA_DIR/openscene-v1.1/sensor_blobs/trainval \
#       --device npu --node 8 \
#       --batch_size 24 --max_pixels 903168 \
#       --max_steps 4000 --learning_rate 5e-5 --warmup_steps 50 \
#       --logging_steps 10 \
#       --save_model true --save_steps 2000 --save_total_limit 2 \
#       --output_dir $CODE_DIR/logs/qwen3vl8b_navsim_sft --exp_name run1
#
# Resume: rerun with the same --output_dir and --exp_name; utils/train_qwen_vla.py
# automatically resumes when checkpoint-* exists in the run directory.
#
# Before running:
#   pip install -r requirements_qwen.txt
#   (torch / torch_npu must already be installed - see README_ASCEND.md)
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
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

usage() {
  cat <<EOF
Usage: $0 [OPTIONS]

Required:
  --model_name_or_path <dir>   Qwen3-VL model directory (e.g. Qwen3-VL-8B-Instruct)
  --sd_model_path <dir>        Stable Diffusion 1.5 dir (with unet/, vae/,
                               scheduler/) or its unet/ directory
  --data_path <pkl>            NAVSIM train pickle
  --data_root <dir>            Camera image root containing <log>/CAM_F0/<frame>.jpg

Model / attention:
  --action_tokenizer_path <p>  FAST tokenizer (default: $ROOT/configs/fast)
  --device <npu|cuda>          Training device (default: npu)
  --ngpus / --node <n>         GPUs/NPUs per node (default: 8)
  --fp <bf16|fp16|fp32>        Precision (default: bf16)
  --attn_type <fa2|sdpa>       Attention implementation (default: fa2)
  --max_pixels <n>             Max image pixels (default: 150528; 903168 at bs24)
  --min_pixels <n>             Min image pixels (default: 12544)
  --model_max_length <n>       Tokenizer/model max length (default: 4096)
  --cur_frame_idx <n>          Current frame index (default: 3)
  --future_nums <n>            Future frame count (default: 8)
  --use_previous_actions <b>   Include previous actions (default: false)
  --tune_mm_llm <b>            Train language backbone (default: true)
  --tune_mm_mlp <b>            Train vision-language merger (default: true)
  --tune_mm_vision <b>         Train vision encoder (default: true)

Training:
  --batch_size <n>             Per-device batch size (default: 24)
  --grad_accum <n>             Gradient accumulation steps (default: 1)
  --max_steps / --max_iter <n>
                               Max training steps (default: 4000)
  --learning_rate <f>          Learning rate (default: 5e-5)
  --weight_decay <f>           Weight decay (default: 0.1)
  --warmup_steps <n>           Warmup steps (default: 50)
  --logging_steps <n>          Logging interval (default: 10)
  --seed <n>                   Training seed (default: 42)
  --data_seed <n>              Data seed (default: 42)
  --zero_stage <2|3>           DeepSpeed ZeRO stage (default: 2)
  --deepspeed_config <json>    Explicit DeepSpeed config (overrides --zero_stage)
  --num_workers <n>            Dataloader workers (default: 24)
  --pin_memory <b>             Dataloader pin_memory (default: true)

Output:
  --output_dir <dir>           Root output dir (default: $ROOT/logs/train_qwen_vla_$TIMESTAMP)
  --exp_name <s>               Experiment subdir (default: navsim)
  --save_model <b>             Save checkpoints + final model (default: false)
  --save_steps <n>             Checkpoint interval (default: 2000)
  --save_total_limit <n>       Max checkpoints (default: 2)
  --report_to <s>              Trainer report target (default: tensorboard)
  --master_port <n>            torchrun master port (default: 23458)
  -h, --help                   Show this help message
EOF
}

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-${WEIGHTS_DIR:+$WEIGHTS_DIR/Qwen3-VL-8B-Instruct}}"
SD_MODEL_PATH="${SD_MODEL_PATH:-${WEIGHTS_DIR:+$WEIGHTS_DIR/stable-diffusion-v1-5}}"
DATA_PATH="${DATA_PATH:-${DATA_DIR:+$DATA_DIR/navsim_trainval.pkl}}"
DATA_ROOT="${DATA_ROOT:-${DATA_DIR:+$DATA_DIR/openscene-v1.1/sensor_blobs/trainval}}"
ACTION_TOKENIZER_PATH="${ACTION_TOKENIZER_PATH:-$ROOT/configs/fast}"
DEVICE="npu"
NGPUS="8"
BATCH_SIZE="24"
GRAD_ACCUM="1"
MAX_STEPS="4000"
LR="5e-5"
WEIGHT_DECAY="0.1"
WARMUP_STEPS="50"
LOGGING_STEPS="10"
SAVE_MODEL="false"
SAVE_STEPS="2000"
SAVE_TOTAL_LIMIT="2"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/logs/train_qwen_vla_$TIMESTAMP}"
EXP_NAME="${EXP_NAME:-navsim}"
FP="bf16"
ATTN_TYPE="fa2"
ZERO_STAGE="2"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-}"
MAX_PIXELS="150528"
MIN_PIXELS="12544"
MODEL_MAX_LENGTH="4096"
CUR_FRAME_IDX="3"
FUTURE_NUMS="8"
USE_PREVIOUS_ACTIONS="false"
TUNE_MM_LLM="true"
TUNE_MM_MLP="true"
TUNE_MM_VISION="true"
SEED="42"
DATA_SEED="42"
NUM_WORKERS="24"
PIN_MEMORY="true"
REPORT_TO="tensorboard"
MASTER_PORT="23458"

ORIG_ARGS=("$@")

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
    --model_name_or_path)    need_value "$_opt" "$@"; MODEL_NAME_OR_PATH="$1";    shift ;;
    --sd_model_path)         need_value "$_opt" "$@"; SD_MODEL_PATH="$1";         shift ;;
    --data_path)             need_value "$_opt" "$@"; DATA_PATH="$1";             shift ;;
    --data_root)             need_value "$_opt" "$@"; DATA_ROOT="$1";             shift ;;
    --action_tokenizer_path) need_value "$_opt" "$@"; ACTION_TOKENIZER_PATH="$1"; shift ;;
    --device)                need_value "$_opt" "$@"; DEVICE="$1";                shift ;;
    --ngpus|--node)          need_value "$_opt" "$@"; NGPUS="$1";                 shift ;;
    --batch_size)            need_value "$_opt" "$@"; BATCH_SIZE="$1";            shift ;;
    --grad_accum)            need_value "$_opt" "$@"; GRAD_ACCUM="$1";            shift ;;
    --max_steps|--max_iter)  need_value "$_opt" "$@"; MAX_STEPS="$1";             shift ;;
    --learning_rate)         need_value "$_opt" "$@"; LR="$1";                    shift ;;
    --weight_decay)          need_value "$_opt" "$@"; WEIGHT_DECAY="$1";          shift ;;
    --warmup_steps)          need_value "$_opt" "$@"; WARMUP_STEPS="$1";          shift ;;
    --logging_steps)         need_value "$_opt" "$@"; LOGGING_STEPS="$1";         shift ;;
    --save_model)            need_value "$_opt" "$@"; SAVE_MODEL="$1";            shift ;;
    --save_steps)            need_value "$_opt" "$@"; SAVE_STEPS="$1";            shift ;;
    --save_total_limit)      need_value "$_opt" "$@"; SAVE_TOTAL_LIMIT="$1";      shift ;;
    --output_dir)            need_value "$_opt" "$@"; OUTPUT_DIR="$1";            shift ;;
    --exp_name)              need_value "$_opt" "$@"; EXP_NAME="$1";              shift ;;
    --fp)                    need_value "$_opt" "$@"; FP="$1";                    shift ;;
    --attn_type)             need_value "$_opt" "$@"; ATTN_TYPE="$1";             shift ;;
    --zero_stage)            need_value "$_opt" "$@"; ZERO_STAGE="$1";            shift ;;
    --deepspeed_config)      need_value "$_opt" "$@"; DEEPSPEED_CONFIG="$1";      shift ;;
    --max_pixels)            need_value "$_opt" "$@"; MAX_PIXELS="$1";            shift ;;
    --min_pixels)            need_value "$_opt" "$@"; MIN_PIXELS="$1";            shift ;;
    --model_max_length)      need_value "$_opt" "$@"; MODEL_MAX_LENGTH="$1";      shift ;;
    --cur_frame_idx)         need_value "$_opt" "$@"; CUR_FRAME_IDX="$1";         shift ;;
    --future_nums)           need_value "$_opt" "$@"; FUTURE_NUMS="$1";           shift ;;
    --use_previous_actions)  need_value "$_opt" "$@"; USE_PREVIOUS_ACTIONS="$1";  shift ;;
    --tune_mm_llm)           need_value "$_opt" "$@"; TUNE_MM_LLM="$1";           shift ;;
    --tune_mm_mlp)           need_value "$_opt" "$@"; TUNE_MM_MLP="$1";           shift ;;
    --tune_mm_vision)        need_value "$_opt" "$@"; TUNE_MM_VISION="$1";        shift ;;
    --seed)                  need_value "$_opt" "$@"; SEED="$1";                  shift ;;
    --data_seed)             need_value "$_opt" "$@"; DATA_SEED="$1";             shift ;;
    --num_workers)           need_value "$_opt" "$@"; NUM_WORKERS="$1";           shift ;;
    --pin_memory)            need_value "$_opt" "$@"; PIN_MEMORY="$1";            shift ;;
    --report_to)             need_value "$_opt" "$@"; REPORT_TO="$1";             shift ;;
    --master_port)           need_value "$_opt" "$@"; MASTER_PORT="$1";           shift ;;
    -h|--help)               usage; exit 0 ;;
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
USE_PREVIOUS_ACTIONS=$(normalize_bool "$USE_PREVIOUS_ACTIONS")
TUNE_MM_LLM=$(normalize_bool "$TUNE_MM_LLM")
TUNE_MM_MLP=$(normalize_bool "$TUNE_MM_MLP")
TUNE_MM_VISION=$(normalize_bool "$TUNE_MM_VISION")
PIN_MEMORY=$(normalize_bool "$PIN_MEMORY")

# Resolve relative paths against the invocation directory before cd.
for _var in MODEL_NAME_OR_PATH SD_MODEL_PATH DATA_PATH DATA_ROOT ACTION_TOKENIZER_PATH OUTPUT_DIR; do
  _val="${!_var}"
  if [ -n "$_val" ] && [[ "$_val" != /* ]]; then
    printf -v "$_var" '%s' "$PWD/$_val"
  fi
done
unset _val _var

# ============================================================
# Validate inputs
# ============================================================
[ -n "$MODEL_NAME_OR_PATH" ] || die "--model_name_or_path is required"
[ -n "$SD_MODEL_PATH" ]      || die "--sd_model_path is required"
[ -n "$DATA_PATH" ]          || die "--data_path is required"
[ -n "$DATA_ROOT" ]          || die "--data_root is required"

case "$MODEL_NAME_OR_PATH" in
  /*|./*|../*) [ -e "$MODEL_NAME_OR_PATH" ] || die "model path not found: $MODEL_NAME_OR_PATH" ;;
esac
[ -f "$DATA_PATH" ] || die "data pickle not found: $DATA_PATH"
[ -d "$DATA_ROOT" ] || die "data root not found: $DATA_ROOT"
[ -e "$ACTION_TOKENIZER_PATH" ] || die "action tokenizer not found: $ACTION_TOKENIZER_PATH"

# SD1.5: accept the parent directory (with unet/, vae/, scheduler/) or unet/.
if [ -f "$SD_MODEL_PATH/config.json" ]; then
  SD_UNET="$SD_MODEL_PATH"
elif [ -f "$SD_MODEL_PATH/unet/config.json" ]; then
  SD_UNET="$SD_MODEL_PATH/unet"
else
  die "no unet/config.json under $SD_MODEL_PATH (pass the SD1.5 parent dir or unet dir)"
fi
SD_PARENT=$(dirname "$SD_UNET")
[ -f "$SD_PARENT/vae/config.json" ] || die "missing $SD_PARENT/vae/config.json"
[ -f "$SD_PARENT/scheduler/scheduler_config.json" ] || die "missing $SD_PARENT/scheduler/scheduler_config.json"

case "$DEVICE" in
  npu|cuda) ;;
  *) die "--device must be npu or cuda (got '$DEVICE')" ;;
esac

if [ -z "$DEEPSPEED_CONFIG" ]; then
  case "$ZERO_STAGE" in
    2) DEEPSPEED_CONFIG="$ROOT/scripts/sft/zero2.json" ;;
    3) DEEPSPEED_CONFIG="$ROOT/scripts/sft/zero3.json" ;;
    *) die "--zero_stage must be 2 or 3 (got '$ZERO_STAGE')" ;;
  esac
else
  case "$DEEPSPEED_CONFIG" in
    /*) ;;
    *) DEEPSPEED_CONFIG="$PWD/$DEEPSPEED_CONFIG" ;;
  esac
fi
[ -f "$DEEPSPEED_CONFIG" ] || die "DeepSpeed config not found: $DEEPSPEED_CONFIG"

case "$FP" in
  bf16) FP_FLAGS=(--bf16 True --fp16 False) ;;
  fp16) FP_FLAGS=(--bf16 False --fp16 True) ;;
  fp32) FP_FLAGS=(--bf16 False --fp16 False) ;;
  *) die "--fp must be bf16, fp16, or fp32 (got '$FP')" ;;
esac

case "$ATTN_TYPE" in
  fa2|sdpa) ;;
  *) die "--attn_type must be fa2 or sdpa for the Qwen3-VL path (got '$ATTN_TYPE')" ;;
esac

# ============================================================
# Device / NPU environment
# ============================================================
if [ "$DEVICE" = "npu" ]; then
  ENV_NPU="$SCRIPT_DIR/env_npu.sh"
  if [ ! -f "$ENV_NPU" ] && [ -f "$ROOT/tests/env_npu.sh" ]; then
    ENV_NPU="$ROOT/tests/env_npu.sh"
  fi
  [ -f "$ENV_NPU" ] || die "env_npu.sh not found next to launcher: $SCRIPT_DIR/env_npu.sh"
  # shellcheck source=tests/env_npu.sh
  source "$ENV_NPU"
  export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$(seq -s, 0 $((NGPUS - 1)))}"
  export ROSS_NPU_FA2=0
  [ "$ATTN_TYPE" = "fa2" ] && export ROSS_NPU_FA2=1
else
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
  export ROSS_NPU_FA2=0
fi

# ============================================================
# Path / runtime setup
# ============================================================
cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/reference/Qwen2.5-VL/qwen-vl-finetune${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

if [ "$SAVE_MODEL" = "True" ]; then
  SAVE_STRATEGY="steps"
  export ROSS_SAVE_MODEL=1
else
  SAVE_STRATEGY="no"
  export ROSS_SAVE_MODEL=0
fi

RUN_DIR="$OUTPUT_DIR/$EXP_NAME"
mkdir -p "$RUN_DIR"
{
  echo "$0 ${ORIG_ARGS[*]}"
  echo "Launch time: $(date)"
  echo "Host: $(hostname)"
} > "$RUN_DIR/startup_command.txt"

# ============================================================
# Print configuration
# ============================================================
echo "=== Qwen3-VL VLA training ==="
echo "  model:                 $MODEL_NAME_OR_PATH"
echo "  sd unet:               $SD_UNET"
echo "  data_path:             $DATA_PATH"
echo "  data_root:             $DATA_ROOT"
echo "  action_tokenizer:      $ACTION_TOKENIZER_PATH"
echo "  output:                $RUN_DIR"
echo "  device / attn:         $DEVICE / $ATTN_TYPE"
echo "  precision:             $FP"
echo "  npus x batch x accum:  ${NGPUS} x ${BATCH_SIZE} x ${GRAD_ACCUM}"
echo "  max_steps / lr:        $MAX_STEPS / $LR"
echo "  max_pixels:            $MAX_PIXELS"
echo "  cur_frame_idx / fut:   $CUR_FRAME_IDX / $FUTURE_NUMS"
echo "  deepspeed:             $DEEPSPEED_CONFIG (zero stage $ZERO_STAGE)"
echo "  save_model:            $SAVE_MODEL (save_strategy=$SAVE_STRATEGY)"
echo "  ROSS_VALID_CE:         ${ROSS_VALID_CE:-0}"
echo "  ROSS_NPU_RMSNORM:      ${ROSS_NPU_RMSNORM:-0}"
echo "  ROSS_NPU_ROPE:         ${ROSS_NPU_ROPE:-0}"
echo "  ROSS_NPU_FA2:          ${ROSS_NPU_FA2:-0}"
echo ""

# ============================================================
# Launch
# ============================================================
torchrun \
  --nproc_per_node="$NGPUS" \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --master_port="$MASTER_PORT" \
  "$ROOT/utils/train_qwen_vla.py" \
    --model_name_or_path "$MODEL_NAME_OR_PATH" \
    --sd_model_path "$SD_UNET" \
    --dataset_type navsim2va_ross \
    --data_path "$DATA_PATH" \
    --data_root "$DATA_ROOT" \
    --action_tokenizer_path "$ACTION_TOKENIZER_PATH" \
    --actions_format fast \
    --action_dim 3 \
    --cur_frame_idx "$CUR_FRAME_IDX" \
    --future_nums "$FUTURE_NUMS" \
    --use_previous_actions "$USE_PREVIOUS_ACTIONS" \
    --max_pixels "$MAX_PIXELS" \
    --min_pixels "$MIN_PIXELS" \
    --model_max_length "$MODEL_MAX_LENGTH" \
    --tune_mm_llm "$TUNE_MM_LLM" \
    --tune_mm_mlp "$TUNE_MM_MLP" \
    --tune_mm_vision "$TUNE_MM_VISION" \
    --deepspeed "$DEEPSPEED_CONFIG" \
    --output_dir "$RUN_DIR" \
    "${FP_FLAGS[@]}" \
    --tf32 False \
    --optim adamw_torch \
    --learning_rate "$LR" \
    --weight_decay "$WEIGHT_DECAY" \
    --lr_scheduler_type cosine_with_min_lr \
    --lr_scheduler_kwargs '{"min_lr": 1e-6}' \
    --max_grad_norm 5.0 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-6 \
    --max_steps "$MAX_STEPS" \
    --warmup_steps "$WARMUP_STEPS" \
    --per_device_train_batch_size "$BATCH_SIZE" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --gradient_checkpointing True \
    --dataloader_num_workers "$NUM_WORKERS" \
    --dataloader_pin_memory "$PIN_MEMORY" \
    --dataloader_shuffle True \
    --data_seed "$DATA_SEED" \
    --seed "$SEED" \
    --save_strategy "$SAVE_STRATEGY" \
    --save_steps "$SAVE_STEPS" \
    --save_total_limit "$SAVE_TOTAL_LIMIT" \
    --eval_strategy no \
    --logging_steps "$LOGGING_STEPS" \
    --report_to "$REPORT_TO"

echo ""
echo "Training complete. Run dir: $RUN_DIR"
