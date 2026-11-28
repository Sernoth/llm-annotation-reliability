#!/usr/bin/env bash
# One-time environment setup on the Eden login node. Run from the repository root:
#   bash slurm/setup_env.sh
# Creates .venv inside the repository (home is shared with the compute nodes) and installs torch built
# for CUDA $TORCH_CUDA (default cu128: the stud-* RTX 6000 Blackwell nodes need CUDA >= 12.8).
# Override the interpreter or CUDA build if needed:  PYTHON=python3.12 TORCH_CUDA=cu130 bash slurm/setup_env.sh
set -euo pipefail
PYTHON=${PYTHON:-python3}
TORCH_CUDA=${TORCH_CUDA:-cu128}

"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 11), f"Python >= 3.11 needed (tested with 3.12), found {sys.version}"'
"$PYTHON" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"
pip install -r requirements.txt
python -c "import torch, transformers; print('torch', torch.__version__, '| CUDA build', torch.version.cuda, '| transformers', transformers.__version__)"
