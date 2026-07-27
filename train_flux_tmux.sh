#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
usage() {
  echo "Usage: ./train_flux_tmux.sh configs/<product>.env [tmux_session]" >&2
}

[[ $# -ge 1 ]] || { usage; exit 2; }
CONFIG="$1"
CONFIG_NAME="$(basename "$CONFIG" .env)"
SESSION="${2:-train_${CONFIG_NAME}}"
VENV="${VENV:-/workspace/.venv-despoints-flux}"

command -v tmux >/dev/null 2>&1 || {
  echo "Thiếu tmux. Hãy cài bằng: apt-get update && apt-get install -y tmux" >&2
  exit 1
}

if [[ -f "$PROJECT_DIR/$CONFIG" ]]; then
  CONFIG_PATH="$PROJECT_DIR/$CONFIG"
elif [[ -f "$CONFIG" ]]; then
  CONFIG_PATH="$CONFIG"
else
  echo "Không thấy config: $CONFIG" >&2
  exit 1
fi
[[ -x "$VENV/bin/activate" || -f "$VENV/bin/activate" ]] || {
  echo "Không thấy venv activate: $VENV/bin/activate" >&2
  exit 1
}

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "Session tmux '$SESSION' đang tồn tại. Xem bằng: tmux attach -t $SESSION" >&2
  exit 1
fi

mkdir -p "$PROJECT_DIR/logs"

printf -v COMMAND 'cd %q && source %q/bin/activate && exec ./train_flux_product_lora.sh %q' \
  "$PROJECT_DIR" "$VENV" "$CONFIG_PATH"

tmux new-session -d -s "$SESSION" "$COMMAND"

echo "Đã chạy train trong tmux session: $SESSION"
echo "Xem tiến trình: tmux attach -t $SESSION"
echo "Thoát khỏi màn hình mà vẫn giữ train: Ctrl+B, rồi D"
echo "Xem log config này: tail -f $PROJECT_DIR/logs/latest_${CONFIG_NAME}.log"
echo "Xem log global mới nhất: tail -f $PROJECT_DIR/logs/latest.log"
