#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate mem_collect
export PYTHONPATH="$PWD/src"
export LEROBOT_SKIP_TRANSFORMERS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
exec python -u scripts/mem_collect.py "$@"
