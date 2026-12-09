#!/usr/bin/env bash
# Creates the Python virtual environment (venv/) for the experiments, inside the repository folder
# Usage (from the repository root):  conda deactivate ; bash setup_env.sh
set -e

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
ENV_DIR="$PROJECT_DIR/venv"

echo "== 1. Checking the GPU driver"
if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found: install the NVIDIA driver (version 550 or newer) first."; exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv

echo "== 2. Checking Python, venv and ffmpeg"
if [ -n "$CONDA_DEFAULT_ENV" ]; then echo "NOTE: conda env '$CONDA_DEFAULT_ENV' is active; using the system Python /usr/bin/python3 instead."; fi
PY=/usr/bin/python3
[ -x "$PY" ] || PY=python3
$PY --version
MISSING=""
$PY -c "import venv, ensurepip" 2>/dev/null || MISSING="$MISSING python3-venv"
command -v ffmpeg >/dev/null || MISSING="$MISSING ffmpeg"
if [ -n "$MISSING" ]; then
  echo "Installing:$MISSING (needs sudo)"
  sudo apt-get update && sudo apt-get install -y $MISSING python3-dev
fi

echo "== 3. Creating the virtual environment in $ENV_DIR"
[ -d "$ENV_DIR" ] || $PY -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
python -m pip install --upgrade pip wheel setuptools

echo "== 4. Installing PyTorch with CUDA"
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124   # the paper used PyTorch 2.6.0 + CUDA 12.4; use cu128 for RTX 50-series GPUs

echo "== 5. Installing the other packages"
pip install -r "$PROJECT_DIR/requirements.txt"
pip install jupyterlab ipykernel ipywidgets nbconvert
pip install --no-deps facenet-pytorch==2.6.0

echo "== 6. Registering the Jupyter kernel 'Python (Project-3 venv)'"
python -m ipykernel install --user --name project3-venv --display-name "Python (Project-3 venv)"

echo "== 7. Creating project folders"
mkdir -p "$PROJECT_DIR/datasets" "$PROJECT_DIR/deepfake_experiments"
echo "Put (or link) the FakeAVCeleb release in $PROJECT_DIR/datasets/FakeAVCeleb_v1.2, or set FAKEAVCELEB_ROOT."

echo "== 8. Final check"
python - <<'EOF'
import torch, timm, cv2, librosa, facenet_pytorch, statsmodels, sklearn
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16); (x @ x).sum().item()
    print("GPU computation test: OK")
print("timm", timm.__version__, "| opencv", cv2.__version__, "| librosa", librosa.__version__)
EOF
echo
echo "Environment ready. Activate it in every new terminal with:"
echo "    source $ENV_DIR/bin/activate"
