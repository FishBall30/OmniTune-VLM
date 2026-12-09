#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
variant="${1:?Usage: bash scripts/export_sft.sh pure|balanced OUTPUT_DIRECTORY}"
output="${2:?Provide a fresh output directory}"
case "$variant" in pure|balanced) ;; *) echo 'Unknown mixture' >&2; exit 2 ;; esac
python -m scripts.export_model --base artifacts/stage1 --adapter "artifacts/stage2_${variant}" --output "$output"
