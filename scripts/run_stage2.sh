#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
variant="${1:?Usage: bash scripts/run_stage2.sh pure|balanced [training options]}"
shift
case "$variant" in pure|balanced) ;; *) echo 'Unknown mixture' >&2; exit 2 ;; esac
python -m scripts.train configs/stage2_sft.yaml --set "dataset=omnitune_${variant}" --set "output_dir=artifacts/stage2_${variant}" "$@"
