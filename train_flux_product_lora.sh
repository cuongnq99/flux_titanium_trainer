#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
usage() {
  cat >&2 <<'EOF'
Usage:
  ./train_flux_product_lora.sh configs/<product>.env

Gợi ý:
  TRAIN_DRY_RUN=1 ./train_flux_product_lora.sh configs/dp60_black_v4.env
EOF
}

[[ $# -ge 1 ]] || { usage; exit 2; }
CONFIG="$1"
[[ -f "$CONFIG" ]] || { echo "Không thấy config: $CONFIG" >&2; exit 1; }
set -a; source "$CONFIG"; set +a

RUN_STARTED_AT="$(date -u +%Y%m%dT%H%M%SZ)"
CONFIG_NAME="$(basename "$CONFIG" .env)"
LOG_DIR="${LOG_DIR:-$PROJECT_DIR/logs}"
LOG_FILE="$LOG_DIR/${CONFIG_NAME}_${RUN_STARTED_AT}.log"
LATEST_LOG="$LOG_DIR/latest.log"
LATEST_CONFIG_LOG="$LOG_DIR/latest_${CONFIG_NAME}.log"
mkdir -p "$LOG_DIR"
touch "$LOG_FILE"
ln -sfn "$(basename "$LOG_FILE")" "$LATEST_LOG"
ln -sfn "$(basename "$LOG_FILE")" "$LATEST_CONFIG_LOG"
exec > >(tee -a "$LOG_FILE") 2>&1

PATCHED_SCRIPT=""
RUN_ARTIFACT_DIR=""
PYTHON_BIN="${PYTHON_BIN:-/workspace/.venv-despoints-flux/bin/python}"
[[ -x "$PYTHON_BIN" ]] || PYTHON_BIN="python"
cleanup() {
  status=$?
  [[ -n "$PATCHED_SCRIPT" && -f "$PATCHED_SCRIPT" ]] && rm -f "$PATCHED_SCRIPT"
  printf '\nTrain log: %s\n' "$LOG_FILE"
  [[ -n "$RUN_ARTIFACT_DIR" ]] && printf 'Run artifacts: %s\n' "$RUN_ARTIFACT_DIR"
  if [[ $status -eq 0 ]]; then
    printf 'Train finished successfully at %s UTC.\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  else
    printf 'Train failed with exit code %s at %s UTC.\n' "$status" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  fi
}
trap cleanup EXIT

write_git_info() {
  local dest="$1"
  if git -C "$PROJECT_DIR" rev-parse --git-dir >/dev/null 2>&1; then
    git -C "$PROJECT_DIR" rev-parse HEAD > "$dest/git_commit.txt" 2> "$dest/git_error.txt" || true
    git -C "$PROJECT_DIR" status --short > "$dest/git_status.txt" 2>> "$dest/git_error.txt" || true
    git -C "$PROJECT_DIR" diff > "$dest/git_diff.patch" 2>> "$dest/git_error.txt" || true
    return 0
  fi

  printf 'git command unavailable or blocked; using .git fallback if possible.\n' > "$dest/git_error.txt"
  if [[ -f "$PROJECT_DIR/.git/HEAD" ]]; then
    cp "$PROJECT_DIR/.git/HEAD" "$dest/git_head.txt" || true
    local head
    head="$(cat "$PROJECT_DIR/.git/HEAD")"
    if [[ "$head" == ref:\ * ]]; then
      local ref="${head#ref: }"
      printf '%s\n' "$ref" > "$dest/git_ref.txt"
      [[ -f "$PROJECT_DIR/.git/$ref" ]] && cat "$PROJECT_DIR/.git/$ref" > "$dest/git_commit.txt" || true
    else
      printf '%s\n' "$head" > "$dest/git_commit.txt"
    fi
  else
    printf 'No .git/HEAD detected.\n' >> "$dest/git_error.txt"
  fi
}

printf 'Train started at %s UTC\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
printf 'Config: %s\n' "$CONFIG"
printf 'Log file: %s\n' "$LOG_FILE"
printf 'Latest config log: %s\n' "$LATEST_CONFIG_LOG"

if ! "$PYTHON_BIN" -c 'import accelerate, datasets' >/dev/null 2>&1; then
  echo "Thiếu dependency. Hãy chạy setup_runpod.sh rồi source /workspace/.venv-despoints-flux/bin/activate." >&2
  exit 1
fi

SCRIPT="$DIFFUSERS_DIR/examples/dreambooth/train_dreambooth_lora_flux.py"
TRAINER_PATCH="$PROJECT_DIR/patches/train_dreambooth_lora_flux_32gb.patch"
REPORT="$PREPARED_DATASET/dataset_report.json"
[[ -f "$SCRIPT" ]] || { echo "Không thấy trainer: $SCRIPT" >&2; exit 1; }
[[ -f "$TRAINER_PATCH" ]] || { echo "Không thấy bản vá trainer: $TRAINER_PATCH" >&2; exit 1; }
[[ -f "$PREPARED_DATASET/metadata.jsonl" ]] || { echo "Hãy chạy prepare_from_config.sh trước." >&2; exit 1; }
[[ -f "$REPORT" ]] || { echo "Không thấy dataset_report.json trong: $PREPARED_DATASET" >&2; exit 1; }

PATCHED_SCRIPT="$(mktemp /tmp/train_dreambooth_lora_flux_32gb.XXXXXX.py)"
if ! patch --silent -p1 --output="$PATCHED_SCRIPT" "$SCRIPT" < "$TRAINER_PATCH"; then
  echo "Không thể áp dụng bản vá 32 GB; phiên bản Diffusers có thể đã thay đổi." >&2
  exit 1
fi
if ! grep -q 'if "pipeline" in locals()' "$PATCHED_SCRIPT"; then
  echo "Bản trainer sau patch thiếu guard del pipeline; dừng để tránh fail giả cuối run." >&2
  exit 1
fi
SCRIPT="$PATCHED_SCRIPT"

read -r IMAGE_COUNT WEIGHTED_IMAGE_COUNT SYN_RATIO IDENTITY_APPENDED_COUNT <<< "$("$PYTHON_BIN" - "$REPORT" <<'PYREPORT'
import json, sys
report = json.load(open(sys.argv[1], encoding='utf-8'))
print(
    report['image_count'],
    report.get('weighted_image_count', report['image_count']),
    report['synthetic_ratio'],
    report.get('identity_appended_count', 0),
)
PYREPORT
)"
if [[ "${FAIL_ON_IDENTITY_APPENDED:-0}" == "1" && "$IDENTITY_APPENDED_COUNT" != "0" ]]; then
  echo "dataset_report cho thấy identity_appended_count=$IDENTITY_APPENDED_COUNT; dừng để tránh train caption lặp." >&2
  exit 1
fi

AUTO_STEPS=$("$PYTHON_BIN" - "$WEIGHTED_IMAGE_COUNT" "$TARGET_IMAGE_EXPOSURES" "$TRAIN_BATCH_SIZE" "$GRAD_ACCUM" "$MIN_STEPS" "$MAX_STEPS_CAP" <<'PYSTEPS'
import math, sys
n, exp, b, g, lo, hi = map(float, sys.argv[1:])
steps = math.ceil(n * exp / (b * g))
print(int(max(lo, min(hi, steps))))
PYSTEPS
)
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-$AUTO_STEPS}"
WARMUP_STEPS=$("$PYTHON_BIN" - "$MAX_TRAIN_STEPS" "$WARMUP_RATIO" <<'PYWARMUP'
import sys
print(max(1, round(int(sys.argv[1]) * float(sys.argv[2]))))
PYWARMUP
)

if [[ -d "$OUTPUT_DIR" && "${ALLOW_EXISTING_OUTPUT:-0}" != "1" && -z "${RESUME_FROM_CHECKPOINT:-}" ]]; then
  if find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 \( -name 'checkpoint-*' -o -name 'pytorch_lora_weights.safetensors' -o -name 'train_runs' \) | grep -q .; then
    cat >&2 <<EOF
OUTPUT_DIR đã có checkpoint/final/run cũ: $OUTPUT_DIR
Dừng để tránh trộn kết quả retrain.

Cách xử lý an toàn:
  1) Đổi OUTPUT_DIR trong config cho run mới, hoặc
  2) set RESUME_FROM_CHECKPOINT="checkpoint-XXXX" nếu muốn resume, hoặc
  3) set ALLOW_EXISTING_OUTPUT=1 nếu bạn cố ý ghi tiếp vào thư mục này.
EOF
    exit 1
  fi
fi

mkdir -p "$OUTPUT_DIR"
RUN_ARTIFACT_DIR="$OUTPUT_DIR/train_runs/${CONFIG_NAME}_${RUN_STARTED_AT}"
mkdir -p "$RUN_ARTIFACT_DIR"
cp "$CONFIG" "$RUN_ARTIFACT_DIR/config.env" || true
cp "$REPORT" "$RUN_ARTIFACT_DIR/dataset_report.json" || true
[[ -f "$PREPARED_DATASET/skipped_report.json" ]] && cp "$PREPARED_DATASET/skipped_report.json" "$RUN_ARTIFACT_DIR/skipped_report.json" || true
sha256sum "$PREPARED_DATASET/metadata.jsonl" > "$RUN_ARTIFACT_DIR/metadata.sha256" || true
sha256sum "$PATCHED_SCRIPT" > "$RUN_ARTIFACT_DIR/patched_trainer.sha256" || true
cp "$PATCHED_SCRIPT" "$RUN_ARTIFACT_DIR/patched_trainer.py" || true
SCRIPT="$RUN_ARTIFACT_DIR/patched_trainer.py"
"$PYTHON_BIN" - <<'PYVERS' > "$RUN_ARTIFACT_DIR/package_versions.json" || true
import importlib.metadata as md
import json
packages = ["torch", "diffusers", "transformers", "peft", "accelerate", "bitsandbytes", "datasets", "pillow"]
versions = {}
for package in packages:
    try:
        versions[package] = md.version(package)
    except md.PackageNotFoundError:
        versions[package] = None
print(json.dumps(versions, indent=2))
PYVERS
nvidia-smi > "$RUN_ARTIFACT_DIR/nvidia_smi.txt" 2>/dev/null || true
write_git_info "$RUN_ARTIFACT_DIR"

printf 'Run artifacts: %s\n' "$RUN_ARTIFACT_DIR"
printf 'Product: %s | images: %s | weighted images: %s | synthetic ratio: %s | identity appended: %s | steps: %s | effective batch: %s\n' \
  "$PRODUCT_CODE" "$IMAGE_COUNT" "$WEIGHTED_IMAGE_COUNT" "$SYN_RATIO" "$IDENTITY_APPENDED_COUNT" "$MAX_TRAIN_STEPS" "$((TRAIN_BATCH_SIZE*GRAD_ACCUM))"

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

QLORA_CONFIG="${QLORA_CONFIG:-$PROJECT_DIR/configs/flux_qlora_nf4.json}"
if [[ -n "$QLORA_CONFIG" ]]; then
  [[ -f "$QLORA_CONFIG" ]] || { echo "Không thấy cấu hình QLoRA: $QLORA_CONFIG" >&2; exit 1; }
  ARGS+=(--bnb_quantization_config_path="$QLORA_CONFIG")
  echo "Dùng QLoRA NF4 4-bit cho FLUX transformer (phù hợp GPU 32 GiB)."
  echo "Lưu ý: validation trong trainer bị tắt ở chế độ QLoRA 32GB; hãy test checkpoint bằng test_lora_checkpoints.py."
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
if "$PYTHON_BIN" -c 'import bitsandbytes' >/dev/null 2>&1; then
  ARGS+=(--use_8bit_adam)
else
  echo "Cảnh báo: thiếu bitsandbytes; dùng AdamW chuẩn cho tham số LoRA." >&2
fi

{
  printf '%q ' "$PYTHON_BIN" -m accelerate.commands.accelerate_cli launch --num_processes=1 --num_machines=1 --dynamo_backend=no --mixed_precision="$MIXED_PRECISION" "$SCRIPT" "${ARGS[@]}"
  printf '\n'
} > "$RUN_ARTIFACT_DIR/train_command.sh"

if [[ "${TRAIN_DRY_RUN:-0}" == "1" ]]; then
  echo "TRAIN_DRY_RUN=1: đã kiểm tra config/dataset/patch và ghi train_command.sh; không launch training."
  exit 0
fi

"$PYTHON_BIN" -m accelerate.commands.accelerate_cli launch --num_processes=1 --num_machines=1 --dynamo_backend=no --mixed_precision="$MIXED_PRECISION" "$SCRIPT" "${ARGS[@]}"
