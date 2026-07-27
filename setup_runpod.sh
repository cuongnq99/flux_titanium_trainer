#!/usr/bin/env bash
set -Eeuo pipefail
WORKSPACE="${WORKSPACE:-/workspace}"
DIFFUSERS_REF="${DIFFUSERS_REF:-}" # set to a tested commit/tag for reproducible installs
ALLOW_LATEST_DIFFUSERS="${ALLOW_LATEST_DIFFUSERS:-0}" # 1 = cho phép clone/pull latest khi chưa pin ref
VENV="$WORKSPACE/.venv-despoints-flux"
TMPDIR="${TMPDIR:-$WORKSPACE/.tmp}"
PIP_CACHE_DIR="${PIP_CACHE_DIR:-$WORKSPACE/.cache/pip}"
PIP_NO_CACHE_DIR="${PIP_NO_CACHE_DIR:-1}"
PIP_NO_COMPILE="${PIP_NO_COMPILE:-1}"
export TMPDIR PIP_CACHE_DIR PIP_NO_CACHE_DIR PIP_NO_COMPILE
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  for candidate in /usr/bin/python3.12 /usr/bin/python3.11 /usr/bin/python3.10 python3.12 python3.11 python3.10; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PYTHON_BIN="$(command -v "$candidate")"
      break
    fi
  done
fi
if [[ -z "$PYTHON_BIN" ]]; then
  echo "Không tìm thấy Python >= 3.10. PyTorch CUDA 12.8 không hỗ trợ Python 3.8." >&2
  exit 1
fi
PYTHON_VERSION="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
PYTHON_APT_PACKAGE="python${PYTHON_VERSION}-venv"

apt-get update && apt-get install -y git "$PYTHON_APT_PACKAGE" libgl1

if [[ -x "$VENV/bin/python" ]]; then
  VENV_VERSION="$("$VENV/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  if [[ "$VENV_VERSION" != "$PYTHON_VERSION" ]]; then
    echo "Venv hiện tại dùng Python $VENV_VERSION, nhưng cần Python $PYTHON_VERSION để cài PyTorch CUDA 12.8." >&2
    echo "Hãy xóa hoặc đổi tên $VENV rồi chạy lại setup_runpod.sh." >&2
    exit 1
  fi
fi

"$PYTHON_BIN" -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install -U pip "setuptools<82" wheel
# Giữ PyTorch từ template RunPod nếu đã có; nếu chưa có thì cài bản CUDA qua index chính thức.
python - <<'PY' || pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
import torch
print(f"PyTorch: {torch.__version__} | CUDA wheel: {torch.version.cuda}")
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
else:
    print("Cảnh báo: PyTorch đã cài, nhưng pod hiện tại chưa thấy NVIDIA GPU/driver.")
PY
cd "$WORKSPACE"
if [[ ! -d diffusers/.git ]]; then
  if [[ -z "$DIFFUSERS_REF" && "$ALLOW_LATEST_DIFFUSERS" != "1" ]]; then
    cat >&2 <<'EOF'
Chưa có /workspace/diffusers và DIFFUSERS_REF đang trống.
Production setup không clone latest ngầm để tránh môi trường trôi theo thời gian.

Chọn một trong hai cách:
  DIFFUSERS_REF="<tested-commit-or-tag>" ./setup_runpod.sh
  ALLOW_LATEST_DIFFUSERS=1 ./setup_runpod.sh
EOF
    exit 1
  fi
  git clone https://github.com/huggingface/diffusers.git
fi
git config --global --add safe.directory "$WORKSPACE/diffusers" || true
git config --global --add safe.directory "$WORKSPACE/despoints_flux_titanium_trainer" || true
cd diffusers
if [[ -n "$DIFFUSERS_REF" ]]; then
  git fetch --all --tags
  git checkout "$DIFFUSERS_REF"
elif [[ "$ALLOW_LATEST_DIFFUSERS" == "1" ]]; then
  git pull --ff-only
else
  echo "Giữ nguyên diffusers hiện có; set DIFFUSERS_REF hoặc ALLOW_LATEST_DIFFUSERS=1 nếu muốn đổi version."
fi
pip install -e .
pip install -r examples/dreambooth/requirements_flux.txt
pip install bitsandbytes tensorboard pillow datasets
accelerate config default
python - <<'PY'
import torch
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f'GPU: {p.name} | VRAM: {p.total_memory/1024**3:.1f} GiB | bf16: {torch.cuda.is_bf16_supported()}')
else:
    print('Cảnh báo: không thấy NVIDIA GPU/driver trong pod hiện tại. Setup Python đã xong, nhưng train LoRA cần GPU visible.')
PY
printf '\nCài đặt xong. Chạy: source %s/bin/activate\n' "$VENV"
