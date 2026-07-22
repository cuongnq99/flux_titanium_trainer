#!/usr/bin/env bash
set -Eeuo pipefail
CONFIG="${1:-configs/product.env}"
[[ -f "$CONFIG" ]] || { echo "Không thấy config: $CONFIG" >&2; exit 1; }
set -a; source "$CONFIG"; set +a
IFS=' ' read -r -a CAT_ARRAY <<< "$CATEGORIES"
ARGS=(--source "$DATASET_SOURCE" --output "$PREPARED_DATASET" --trigger "$TRIGGER" --product-class "$PRODUCT_CLASS" --categories "${CAT_ARRAY[@]}" --max-synthetic-ratio "$MAX_SYNTHETIC_RATIO" --overwrite)
[[ -n "${PRODUCT_IDENTITY:-}" ]] && ARGS+=(--identity-description "$PRODUCT_IDENTITY")
[[ "$EXCLUDE_SYNTHETIC" == "1" ]] && ARGS+=(--exclude-synthetic)
python "$(dirname "$0")/prepare_eyewear_dataset.py" "${ARGS[@]}"
