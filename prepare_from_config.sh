#!/usr/bin/env bash
set -Eeuo pipefail
usage() {
  echo "Usage: ./prepare_from_config.sh configs/<product>.env" >&2
}

[[ $# -ge 1 ]] || { usage; exit 2; }
CONFIG="$1"
[[ -f "$CONFIG" ]] || { echo "Không thấy config: $CONFIG" >&2; exit 1; }
set -a; source "$CONFIG"; set +a
PYTHON_BIN="${PYTHON_BIN:-/workspace/.venv-despoints-flux/bin/python}"
[[ -x "$PYTHON_BIN" ]] || PYTHON_BIN="python"
IFS=' ' read -r -a CAT_ARRAY <<< "$CATEGORIES"
ARGS=(--source "$DATASET_SOURCE" --output "$PREPARED_DATASET" --trigger "$TRIGGER" --product-class "$PRODUCT_CLASS" --categories "${CAT_ARRAY[@]}" --max-synthetic-ratio "$MAX_SYNTHETIC_RATIO" --overwrite)
[[ -n "${PRODUCT_IDENTITY:-}" ]] && ARGS+=(--identity-description "$PRODUCT_IDENTITY")
[[ -n "${IDENTITY_APPEND_MODE:-}" ]] && ARGS+=(--identity-append-mode "$IDENTITY_APPEND_MODE")
[[ -n "${DATASET_MANIFEST:-}" ]] && ARGS+=(--manifest "$DATASET_MANIFEST")
[[ -n "${CATEGORY_REPEATS:-}" ]] && ARGS+=(--category-repeats "$CATEGORY_REPEATS")
[[ "${ALLOW_EXTRA_CATEGORIES:-0}" == "1" ]] && ARGS+=(--allow-extra-categories)
[[ "${FAIL_ON_IDENTITY_APPENDED:-0}" == "1" ]] && ARGS+=(--fail-on-identity-appended)
[[ "$EXCLUDE_SYNTHETIC" == "1" ]] && ARGS+=(--exclude-synthetic)
"$PYTHON_BIN" "$(dirname "$0")/prepare_eyewear_dataset.py" "${ARGS[@]}"
