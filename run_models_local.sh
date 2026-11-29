#!/usr/bin/env bash
set -euo pipefail

# Configure the Ollama tags in config_local.yaml, then run:
#   bash run_models_local.sh --dataset all
# A small first run can use: --dataset semeval --limit 3 --prompts A_v1 --n-samples 1
# Repeating the same command resumes from per-response JSONL checkpoints.
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# Extra arguments are passed to each local runner, e.g. --dataset all --limit 3.
for model in bielik pllum gemma; do
  echo "=== Local Ollama model: $model"
  python3 src/run_inference_local.py --config config_local.yaml --model "$model" "$@"
done
