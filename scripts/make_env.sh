#!/usr/bin/env bash
# Create the conda environment used for development: Python 3.11, PyTorch 2.6.0 built for
# CUDA 12.4 (runs on any driver >= 12.4), ffmpeg from conda-forge, and requirements.txt.
# Caches and temporary files follow HF_HOME, PIP_CACHE_DIR, TORCH_HOME, XDG_CACHE_HOME and
# TMPDIR from the paths file named by SIMDEX_PATHS, so nothing large lands on the system disk.
set -euo pipefail
ENV_NAME=${1:-simdex}
HERE="$(cd "$(dirname "$0")/.." && pwd)"
if [ -n "${SIMDEX_PATHS:-}" ]; then set -a; source "$SIMDEX_PATHS"; set +a; fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -n "$ENV_NAME" --override-channels -c conda-forge python=3.11 ffmpeg pip
conda activate "$ENV_NAME"
pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0 torchvision==0.21.0
pip install -r "$HERE/requirements.txt"
vars=()
for v in HF_HOME PIP_CACHE_DIR TORCH_HOME XDG_CACHE_HOME TMPDIR SIMDEX_PATHS; do
  if [ -n "${!v:-}" ]; then vars+=("$v=${!v}"); fi
done
if [ ${#vars[@]} -gt 0 ]; then conda env config vars set -n "$ENV_NAME" "${vars[@]}"; fi
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())"
ffmpeg -version | head -1
