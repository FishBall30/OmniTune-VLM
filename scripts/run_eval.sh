#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
eval_root="${VLMEVAL_ROOT:?Set VLMEVAL_ROOT to the pinned VLMEvalKit checkout}"
expected=62727b778d2d6a9e58a89264ce666493e912d455
actual="$(git -C "$eval_root" rev-parse HEAD)"
test "$actual" = "$expected" || { echo 'VLMEvalKit commit mismatch' >&2; exit 2; }
model="${1:?Usage: bash scripts/run_eval.sh REGISTERED_MODEL_NAME [DATASET_NAME]}"
dataset="${2:-POPE}"
# Upstream model must be registered/configured in vlmeval/config.py.
# Use --config instead for custom merged checkpoints; see docs/REPRODUCE.md.
python -m scripts.record_run --label "vlmeval_${model}_${dataset}" -- python "$eval_root/run.py" --model "$model" --data "$dataset" --work-dir artifacts/vlmeval --verbose
