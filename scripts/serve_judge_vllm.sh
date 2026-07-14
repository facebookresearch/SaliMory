#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Launch a local OpenAI-compatible server (vLLM) to host the frozen response
# generator and the LLM judges. Requires `pip install vllm`.
#
# Usage: bash scripts/serve_judge_vllm.sh [MODEL] [PORT]

set -euo pipefail

MODEL="${1:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${2:-8000}"

echo "Serving ${MODEL} on http://localhost:${PORT}/v1 ..."
python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL}" \
    --port "${PORT}" \
    --dtype bfloat16 \
    --max-model-len 8192
