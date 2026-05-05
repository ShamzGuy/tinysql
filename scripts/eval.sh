#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tinysql eval \
    --test-file data/processed/test.jsonl \
    --adapter adapters/tinysql \
    --n "${N:-500}" \
    --out results/eval.json \
    "$@"
