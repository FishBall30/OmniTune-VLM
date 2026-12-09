#!/usr/bin/env bash
set -euo pipefail
# Run in a fresh Python 3.11 Linux venv. RTX 4090 profile; NOT RTX 50-series.
python -m pip install 'torch==2.6.0' 'torchvision==0.21.0' --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-train.txt
python -m pip check
python -m pip freeze > train-environment.lock.txt
