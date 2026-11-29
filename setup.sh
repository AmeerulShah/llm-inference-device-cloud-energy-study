#!/bin/bash
# One-time setup, entirely inside the project folder.
source "$(dirname "$0")/env.sh"
cd "$LAB"
uv venv --managed-python -p 3.12 "$LAB/venv"
uv pip install -p "$LAB/venv/bin/python" mlx-lm==0.32.2 zeus-apple-silicon==1.1.0 huggingface_hub numpy pandas pyarrow xgboost scikit-learn scipy
echo SETUP_DONE
