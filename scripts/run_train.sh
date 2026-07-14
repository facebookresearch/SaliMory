#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Example full training run. Assumes an OpenAI-compatible endpoint is already
# serving the generation/judge model (see scripts/serve_judge_vllm.sh).
#
# Run from the project root: bash scripts/run_train.sh

set -euo pipefail

python train.py \
    --agent-model-path meta-llama/Llama-3.2-1B-Instruct \
    --data-path data/sample_episodes.json \
    --api-base-url "${API_BASE_URL:-http://localhost:8000/v1}" \
    --api-key "${API_KEY:-EMPTY}" \
    --generation-model "${JUDGE_MODEL:-Qwen/Qwen2.5-7B-Instruct}" \
    --judge-model "${JUDGE_MODEL:-Qwen/Qwen2.5-7B-Instruct}" \
    --training-strategy ppo \
    --num-epochs 3 \
    --batch-size 4 \
    --output-dir runs \
    --run-name salimory_example
