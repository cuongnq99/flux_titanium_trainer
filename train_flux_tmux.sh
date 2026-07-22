#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${1:-configs/product.env}"
SESSION="${2:-flux-train}"
VENV="${VENV:-/workspace/.venv-despoints-flux}"

command -v tmux >/dev/null 2>&1 || {
  echo "Thiếu tmux. Hãy cài bằng: apt-get update && apt-get install -y tmux" >&2
  exit 1
}

[[ -f "$PROJECT_DIR/$CONFIG" || -f "$CONFIG" ]] || {
  echo "Không thấy config: $CONFIG" >&2
  exit 1
}

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "Session tmux '$SESSION' đang tồn tại. Xem bằng: tmux attach -t $SESSION" >&2
  exit 1
fi

mkdir -p "$PROJECT_DIR/logs"
LOG="$PROJECT_DIR/logs/${SESSION}_$(date -u +%Y%m%dT%H%M%SZ).log"

printf -v COMMAND 'cd %q && source %q/bin/activate && exec ./train_flux_product_lora.sh %q 2>&1 | tee -a %q' \
  "$PROJECT_DIR" "$VENV" "$CONFIG" "$LOG"

tmux new-session -d -s "$SESSION" "$COMMAND"

echo "Đã chạy train trong tmux session: $SESSION"
echo "Xem tiến trình: tmux attach -t $SESSION"
echo "Thoát khỏi màn hình mà vẫn giữ train: Ctrl+B, rồi D"
echo "Xem log: tail -f $LOG"
