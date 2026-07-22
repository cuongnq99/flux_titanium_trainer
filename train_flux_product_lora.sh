#!/usr/bin/env bash
set -Eeuo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${1:-configs/product.env}"
[[ -f "$CONFIG" ]] || { echo "Không thấy config: $CONFIG" >&2; exit 1; }
set -a; source "$CONFIG"; set +a
if ! python -c 'import accelerate, datasets' >/dev/null 2>&1; then
  echo "Thiếu dependency. Hãy chạy setup_runpod.sh rồi source /workspace/.venv-despoints-flux/bin/activate." >&2
  exit 1
fi
SCRIPT="$DIFFUSERS_DIR/examples/dreambooth/train_dreambooth_lora_flux.py"
TRAINER_PATCH="$PROJECT_DIR/patches/train_dreambooth_lora_flux_32gb.patch"
REPORT="$PREPARED_DATASET/dataset_report.json"
[[ -f "$SCRIPT" ]] || { echo "Không thấy trainer: $SCRIPT" >&2; exit 1; }
[[ -f "$TRAINER_PATCH" ]] || { echo "Không thấy bản vá trainer: $TRAINER_PATCH" >&2; exit 1; }
[[ -f "$PREPARED_DATASET/metadata.jsonl" ]] || { echo "Hãy chạy prepare_from_config.sh trước." >&2; exit 1; }
PATCHED_SCRIPT="$(mktemp /tmp/train_dreambooth_lora_flux_32gb.XXXXXX.py)"
trap 'rm -f "$PATCHED_SCRIPT"' EXIT
if ! patch --silent -p1 --output="$PATCHED_SCRIPT" "$SCRIPT" < "$TRAINER_PATCH"; then
  echo "Không thể áp dụng bản vá 32 GB; phiên bản Diffusers có thể đã thay đổi." >&2
  exit 1
fi
SCRIPT="$PATCHED_SCRIPT"
read -r IMAGE_COUNT SYN_RATIO <<< "$(python - "$REPORT" <<'PY'
import json,sys
r=json.load(open(sys.argv[1])); print(r['image_count'],r['synthetic_ratio'])
PY
)"
# max_train_steps là optimizer updates. Tính theo số lần mỗi ảnh được nhìn thấy,
# có xét batch và gradient accumulation để tránh vô tình train >100 epochs.
AUTO_STEPS=$(python - "$IMAGE_COUNT" "$TARGET_IMAGE_EXPOSURES" "$TRAIN_BATCH_SIZE" "$GRAD_ACCUM" "$MIN_STEPS" "$MAX_STEPS_CAP" <<'PY'
import math,sys
n,exp,b,g,lo,hi=map(float,sys.argv[1:])
steps=math.ceil(n*exp/(b*g))
print(int(max(lo,min(hi,steps))))
PY
)
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-$AUTO_STEPS}"
WARMUP_STEPS=$(python - "$MAX_TRAIN_STEPS" "$WARMUP_RATIO" <<'PY'
import sys
print(max(1,round(int(sys.argv[1])*float(sys.argv[2]))))
PY
)
mkdir -p "$OUTPUT_DIR"
printf 'Product: %s | images: %s | synthetic ratio: %s | steps: %s | effective batch: %s\n' "$PRODUCT_CODE" "$IMAGE_COUNT" "$SYN_RATIO" "$MAX_TRAIN_STEPS" "$((TRAIN_BATCH_SIZE*GRAD_ACCUM))"
ARGS=(
 --pretrained_model_name_or_path="$MODEL_NAME"
 --dataset_name="$PREPARED_DATASET"
 --image_column="image" --caption_column="text"
 --instance_prompt="$TRIGGER $PRODUCT_CLASS"
 --output_dir="$OUTPUT_DIR"
 --resolution="$RESOLUTION" --rank="$RANK"
 --train_batch_size="$TRAIN_BATCH_SIZE" --gradient_accumulation_steps="$GRAD_ACCUM"
 --max_train_steps="$MAX_TRAIN_STEPS"
 --learning_rate="$LEARNING_RATE" --lr_scheduler="$LR_SCHEDULER" --lr_warmup_steps="$WARMUP_STEPS"
 --optimizer="AdamW"
 --mixed_precision="$MIXED_PRECISION" --gradient_checkpointing --cache_latents --allow_tf32
 --dataloader_num_workers="$DATALOADER_WORKERS"
 --checkpointing_steps="$CHECKPOINT_STEPS" --checkpoints_total_limit="$CHECKPOINT_LIMIT"
 --validation_prompt="$VALIDATION_PROMPT" --num_validation_images="$NUM_VALIDATION_IMAGES" --validation_epochs="$VALIDATION_EVERY_EPOCHS"
 --seed="$SEED" --report_to="$REPORT_TO"
 --weighting_scheme="none"
)
[[ -n "${RESUME_FROM_CHECKPOINT:-}" ]] && ARGS+=(--resume_from_checkpoint="$RESUME_FROM_CHECKPOINT")
# Full FLUX.1-dev cannot be trained on a 32 GiB card without quantization.
# Set QLORA_CONFIG="" only when using a GPU with enough VRAM for the full bf16 model.
QLORA_CONFIG="${QLORA_CONFIG:-$PROJECT_DIR/configs/flux_qlora_nf4.json}"
if [[ -n "$QLORA_CONFIG" ]]; then
  [[ -f "$QLORA_CONFIG" ]] || { echo "Không thấy cấu hình QLoRA: $QLORA_CONFIG" >&2; exit 1; }
  ARGS+=(--bnb_quantization_config_path="$QLORA_CONFIG")
  echo "Dùng QLoRA NF4 4-bit cho FLUX transformer (phù hợp GPU 32 GiB)."
fi
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
if python -c 'import bitsandbytes' >/dev/null 2>&1; then
  ARGS+=(--use_8bit_adam)
else
  echo "Cảnh báo: thiếu bitsandbytes; dùng AdamW chuẩn cho tham số LoRA." >&2
fi
python -m accelerate.commands.accelerate_cli launch --num_processes=1 --num_machines=1 --dynamo_backend=no --mixed_precision="$MIXED_PRECISION" "$SCRIPT" "${ARGS[@]}"
