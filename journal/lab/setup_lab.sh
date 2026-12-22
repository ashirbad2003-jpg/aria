#!/usr/bin/env bash
# Lab day on a LINUX GPU server (ssh): Python environment with GPU PyTorch. ~10-20 min, needs internet (pip).
#   cd ~/aria_lab/aria_journal && bash lab/setup_lab.sh
# Creates .venv_lab, installs torch (PyPI Linux wheels bring their own CUDA 12 libraries) + lab/requirements_lab.txt,
# points CTranslate2 (faster-whisper) at torch's cuBLAS/cuDNN, then checks the GPU.
set -e
cd "$(dirname "$0")/.."
echo "== GPU"; nvidia-smi || { echo "nvidia-smi failed: no GPU visible on this machine. Tell Claude."; exit 1; }
CUDA=$(nvidia-smi | grep -o "CUDA Version: [0-9]*" | grep -o "[0-9]*$" || echo 12)
echo "== Python"
PY=""
for c in python3.11 python3.12 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)'; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "No Python 3.10-3.12. If conda exists:  conda create -y -p ./.venv_lab python=3.11  then re-run this script."
  [ -x .venv_lab/bin/python ] || exit 1
else
  [ -x .venv_lab/bin/python ] || "$PY" -m venv .venv_lab || { echo "venv failed (python3-venv missing?). Try: $PY -m pip install --user virtualenv && $PY -m virtualenv .venv_lab"; exit 1; }
fi
. .venv_lab/bin/activate
python -m pip install --upgrade pip
if [ "$CUDA" -lt 12 ]; then
  echo "driver supports CUDA $CUDA only -> torch cu118 build"; python -m pip install torch --index-url https://download.pytorch.org/whl/cu118
else
  python -m pip install torch
fi
python -m pip install -r lab/requirements_lab.txt
SITE=$(python -c 'import site; print(site.getsitepackages()[0])')
LIBS="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib"
grep -q "nvidia/cudnn/lib" .venv_lab/bin/activate || echo "export LD_LIBRARY_PATH=\"$LIBS:\${LD_LIBRARY_PATH}\"" >> .venv_lab/bin/activate
export LD_LIBRARY_PATH="$LIBS:${LD_LIBRARY_PATH}"
echo "== check"
python -c "import torch, ctranslate2, bitsandbytes, transformers, peft, faster_whisper; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', '| GPUs', torch.cuda.device_count(), '| ctranslate2 GPUs', ctranslate2.get_cuda_device_count())"
echo "Setup done. In every new shell:  cd ~/aria_lab/aria_journal && . .venv_lab/bin/activate"
