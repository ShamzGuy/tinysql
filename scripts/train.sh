#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m mlx_lm.lora -c configs/lora.yaml
