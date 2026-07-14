#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Minimal end-to-end run on the sample dataset to verify that rollout, reward
# computation, the policy update, evaluation, and testing all work. Requires an
# OpenAI-compatible endpoint serving the generation/judge model.
#
# Run from the project root: bash scripts/run_smoke_test.sh

set -euo pipefail

API_BASE_URL="${API_BASE_URL:-http://localhost:8000/v1}"
API_KEY="${API_KEY:-EMPTY}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

echo "=== PPO smoke test (1 epoch, 1 step) ==="
python train.py \
    --agent-model-path meta-llama/Llama-3.2-1B-Instruct \
    --data-path data/sample_episodes.json \
    --api-base-url "${API_BASE_URL}" \
    --api-key "${API_KEY}" \
    --generation-model "${JUDGE_MODEL}" \
    --judge-model "${JUDGE_MODEL}" \
    --training-strategy ppo \
    --num-epochs 1 \
    --batch-size 1 \
    --exit-after 0 \
    --update-epochs 1 \
    --output-dir runs \
    --run-name smoke_ppo

echo "=== GRPO + contrastive smoke test (1 epoch, 1 step) ==="
python train.py \
    --agent-model-path meta-llama/Llama-3.2-1B-Instruct \
    --data-path data/sample_episodes.json \
    --api-base-url "${API_BASE_URL}" \
    --api-key "${API_KEY}" \
    --generation-model "${JUDGE_MODEL}" \
    --judge-model "${JUDGE_MODEL}" \
    --training-strategy grpo \
    --grpo-group-size 2 \
    --enable-contrastive-loss \
    --num-epochs 1 \
    --batch-size 1 \
    --exit-after 0 \
    --update-epochs 1 \
    --output-dir runs \
    --run-name smoke_grpo

echo "=== Smoke test complete ==="
