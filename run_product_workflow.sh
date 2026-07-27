#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
usage() {
  cat >&2 <<'EOF'
Usage:
  ./run_product_workflow.sh configs/<product>.env [options]

Options:
  --audit             Run dataset audit
  --prepare           Run prepare_from_config.sh
  --dry-run           Validate train config/patch/provenance without launching training
  --train-tmux        Start training in tmux
  --review-dry-run    Count planned review images only
  --review-minimal    Render minimal checkpoint review
  --all-safe          audit + prepare + dry-run

Review options passthrough defaults:
  CHECKPOINTS="checkpoint-400 checkpoint-600" SCALES="1.0" SEEDS="<config seed>"
EOF
}

[[ $# -ge 1 ]] || { usage; exit 2; }
CONFIG="$1"
shift
[[ -f "$CONFIG" ]] || { echo "Không thấy config: $CONFIG" >&2; exit 1; }
PYTHON_BIN="${PYTHON_BIN:-/workspace/.venv-despoints-flux/bin/python}"
[[ -x "$PYTHON_BIN" ]] || PYTHON_BIN="python"

DO_AUDIT=0
DO_PREPARE=0
DO_DRY_RUN=0
DO_TRAIN_TMUX=0
DO_REVIEW_DRY_RUN=0
DO_REVIEW_MINIMAL=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --audit) DO_AUDIT=1 ;;
    --prepare) DO_PREPARE=1 ;;
    --dry-run) DO_DRY_RUN=1 ;;
    --train-tmux) DO_TRAIN_TMUX=1 ;;
    --review-dry-run) DO_REVIEW_DRY_RUN=1 ;;
    --review-minimal) DO_REVIEW_MINIMAL=1 ;;
    --all-safe) DO_AUDIT=1; DO_PREPARE=1; DO_DRY_RUN=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Option không hợp lệ: $1" >&2; usage; exit 2 ;;
  esac
  shift
done

if [[ $DO_AUDIT -eq 0 && $DO_PREPARE -eq 0 && $DO_DRY_RUN -eq 0 && $DO_TRAIN_TMUX -eq 0 && $DO_REVIEW_DRY_RUN -eq 0 && $DO_REVIEW_MINIMAL -eq 0 ]]; then
  usage
  exit 2
fi

if [[ $DO_AUDIT -eq 1 ]]; then
  "$PYTHON_BIN" "$PROJECT_DIR/audit_dataset.py" --config "$CONFIG"
fi
if [[ $DO_PREPARE -eq 1 ]]; then
  "$PROJECT_DIR/prepare_from_config.sh" "$CONFIG"
fi
if [[ $DO_DRY_RUN -eq 1 ]]; then
  TRAIN_DRY_RUN=1 "$PROJECT_DIR/train_flux_product_lora.sh" "$CONFIG"
fi
if [[ $DO_TRAIN_TMUX -eq 1 ]]; then
  "$PROJECT_DIR/train_flux_tmux.sh" "$CONFIG"
fi
if [[ $DO_REVIEW_DRY_RUN -eq 1 || $DO_REVIEW_MINIMAL -eq 1 ]]; then
  CHECKPOINTS_ARRAY=(${CHECKPOINTS:-checkpoint-400 checkpoint-600})
  SCALES_ARRAY=(${SCALES:-1.0})
  SEEDS_ARRAY=(${SEEDS:-})
  ARGS=(--config "$CONFIG" --checkpoints "${CHECKPOINTS_ARRAY[@]}" --scales "${SCALES_ARRAY[@]}" --include-control --prompt-suite minimal --batch-size 1)
  if [[ ${#SEEDS_ARRAY[@]} -gt 0 ]]; then
    ARGS+=(--seeds "${SEEDS_ARRAY[@]}")
  fi
  if [[ $DO_REVIEW_DRY_RUN -eq 1 ]]; then
    ARGS+=(--dry-run)
  fi
  "$PYTHON_BIN" "$PROJECT_DIR/test_lora_checkpoints.py" "${ARGS[@]}"
fi
