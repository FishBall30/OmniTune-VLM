#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m scripts.train configs/stage3_dpo.yaml "$@"
