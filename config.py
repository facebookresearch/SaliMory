# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SaliMory: Memory-Augmented Personalized Chatbot Training"
    )

    # ---- Model Paths ----
    parser.add_argument(
        "--agent-model-path",
        type=str,
        default="meta-llama/Llama-3.2-1B-Instruct",
        help="HuggingFace model id or local path for the shared trainable LLM",
    )
    parser.add_argument(
        "--generation-model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Model name (as served by the endpoint) for the frozen generation LLM",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Model name (as served by the endpoint) for LLM-as-a-judge calls",
    )

    # ---- Frozen-LLM / Judge Endpoint (OpenAI-compatible) ----
    parser.add_argument(
        "--api-base-url",
        type=str,
        default="http://localhost:8000/v1",
        help="Base URL of the OpenAI-compatible endpoint for generation + judges",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default="EMPTY",
        help="API key for the OpenAI-compatible endpoint ('EMPTY' works for vLLM)",
    )
    parser.add_argument(
        "--api-timeout-sec",
        type=int,
        default=300,
        help="Per-request timeout (seconds) for endpoint calls",
    )
    parser.add_argument(
        "--no-guided-json",
        action="store_true",
        default=False,
        help="Disable guided-JSON decoding (for endpoints that do not support it)",
    )

    # ---- Data Paths ----
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/sample_episodes.json",
        help="Path to the training dataset (JSON)",
    )

    # ---- Data Split ----
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.6,
        help="Fraction of data for training",
    )
    parser.add_argument(
        "--eval-ratio",
        type=float,
        default=0.2,
        help="Fraction of data for evaluation",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Fraction of data for testing",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Random seed for reproducible data splits",
    )

    # ---- Training ----
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=3,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=1,
        help="Run evaluation every N epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Number of samples per training/eval batch",
    )

    # ---- Episode Truncation ----
    parser.add_argument(
        "--max-turns",
        type=int,
        default=80,
        help="Max turns per episode (truncate from start, keeping most recent). 0 = no limit.",
    )

    # ---- Early Exit ----
    parser.add_argument(
        "--exit-after",
        type=int,
        default=None,
        help="If set, exit training and eval loops early after this many steps (per epoch)",
    )

    # ---- Skip Test ----
    parser.add_argument(
        "--skip-test",
        action="store_true",
        default=False,
        help="If set, skip the test evaluation step after training",
    )

    # ---- Checkpointing / Resilience ----
    parser.add_argument(
        "--checkpoint-interval-min",
        type=float,
        default=30.0,
        help="Save a full training checkpoint at least every N minutes "
        "(<=40 recommended). Requires run_name to be set.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from the latest checkpoint in the run dir if one exists",
    )

    # ---- Output / Logging ----
    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs",
        help="Directory to save training logs and results",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Name for this run (auto-generated timestamp if not set)",
    )

    # ---- Model Precision ----
    parser.add_argument(
        "--model-dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "bfloat16", "float16"],
        help="Data type for the policy model (bfloat16 enables Flash Attention 2)",
    )

    # ---- Device ----
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for training",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=1,
        help="Number of GPUs to use. When >1, uses torch.multiprocessing.spawn for distributed training",
    )

    # ---- Training Stability ----
    parser.add_argument(
        "--baseline-decay",
        type=float,
        default=0.99,
        help="EMA decay for reward baseline (variance reduction)",
    )
    parser.add_argument(
        "--grad-clip-max-norm",
        type=float,
        default=1.0,
        help="Max gradient norm for gradient clipping",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.1,
        help="Fraction of total training steps for linear LR warmup",
    )

    # ---- Training Hyperparameters ----
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5,
        help="Learning rate for the shared model optimizer",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw_8bit",
        choices=["sgd", "adamw", "adamw_8bit"],
        help="Optimizer: 'sgd' (momentum, low memory), 'adamw' (adaptive, "
        "~2x optimizer-state memory — OK for small models), "
        "or 'adamw_8bit' (bitsandbytes; AdamW dynamics at ~SGD memory — default, "
        "memory-safe for large models).",
    )

    # ---- Training Strategy ----
    parser.add_argument(
        "--training-strategy",
        type=str,
        default="ppo",
        choices=["ppo", "grpo"],
        help="Training strategy: 'ppo' (single rollout + EMA baseline) or 'grpo' (group relative policy optimization)",
    )
    parser.add_argument(
        "--clip-epsilon",
        type=float,
        default=0.2,
        help="Clipping range for the surrogate objective (shared by PPO and GRPO)",
    )
    parser.add_argument(
        "--kl-coeff",
        type=float,
        default=0.08,
        help="KL penalty coefficient against reference model (shared by PPO and GRPO)",
    )
    parser.add_argument(
        "--update-epochs",
        type=int,
        default=4,
        help="Number of inner optimization epochs per training step (shared by PPO and GRPO)",
    )
    parser.add_argument(
        "--kl-target",
        type=float,
        default=1.5,
        help="KL divergence target for early stopping (stops at 1.5x this value)",
    )

    # ---- GRPO-specific ----
    parser.add_argument(
        "--grpo-group-size",
        type=int,
        default=3,
        help="Number of independent rollouts per episode for GRPO (default: 3)",
    )

    # ---- Contrastive Memory Refinement (DPO-style) ----
    parser.add_argument(
        "--enable-contrastive-loss",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable contrastive DPO loss over winner/loser booster divergence points",
    )
    parser.add_argument(
        "--contrastive-weight",
        type=float,
        default=0.1,
        help="Weight (lambda) for contrastive loss in combined objective (default: 0.1)",
    )
    parser.add_argument(
        "--contrastive-beta",
        type=float,
        default=0.1,
        help="Beta scaling for DPO log-prob margin (default: 0.1)",
    )
    parser.add_argument(
        "--contrastive-utilizer-weight",
        type=float,
        default=0.05,
        help="Weight (lambda_u) for utilizer contrastive loss (default: 0.05)",
    )
    parser.add_argument(
        "--contrastive-memory-sim-threshold",
        type=float,
        default=0.5,
        help="Jaccard similarity threshold for utilizer contrastive pair gating (default: 0.5)",
    )

    # ---- Batch Optimization ----
    parser.add_argument(
        "--update-batch-size",
        type=int,
        default=4,
        help="Maximum traces per forward pass during PPO/GRPO update phase (keep low for large models)",
    )
    parser.add_argument(
        "--booster-chunk-size",
        type=int,
        default=4,
        help="Number of salient turns to process together per booster chunk (multi-turn booster)",
    )
    parser.add_argument(
        "--enable-multi-turn-booster",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable multi-turn memory booster (batch multiple salient turns per generation call)",
    )

    # ---- Generation Parameters (Shared LLM Agent) ----
    parser.add_argument(
        "--agent-max-new-tokens",
        type=int,
        default=256,
        help="Max new tokens for Booster/Utilizer generation",
    )
    parser.add_argument(
        "--critic-max-new-tokens",
        type=int,
        default=16,
        help="Max new tokens for Critic generation (True/False)",
    )
    parser.add_argument(
        "--agent-temperature",
        type=float,
        default=0.5,
        help="Sampling temperature for agent generation",
    )
    parser.add_argument(
        "--agent-do-sample",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable sampling for agent generation",
    )
    parser.add_argument(
        "--generate-batch-size",
        type=int,
        default=4,
        help="Maximum prompts per model.generate() call for batch generation",
    )

    # ---- Generation Parameters (Frozen LLM completion) ----
    parser.add_argument(
        "--completion-max-tokens",
        type=int,
        default=512,
        help="Max tokens for frozen LLM completion calls",
    )
    parser.add_argument(
        "--completion-temperature",
        type=float,
        default=0.7,
        help="Temperature for frozen LLM completion calls",
    )
    parser.add_argument(
        "--completion-top-p",
        type=float,
        default=0.9,
        help="Top-p for frozen LLM completion calls",
    )
    parser.add_argument(
        "--completion-repetition-penalty",
        type=float,
        default=1.0,
        help="Repetition penalty for frozen LLM completion calls",
    )

    # ---- Saliency Judge ----
    parser.add_argument(
        "--saliency-judge-mode",
        type=str,
        default="auto",
        choices=["auto", "judge", "labels"],
        help="Critic reward mode: 'auto' (detect from data — use judge when no saliency labels), "
        "'judge' (always use LLM judge), 'labels' (always use precision/recall against ground-truth labels)",
    )

    # ---- Reward Weights ----
    parser.add_argument(
        "--reward-accuracy-weight",
        type=float,
        default=0.7,
        help="L1 sub-weight for response accuracy (unused in multiplicative mode, kept for backward compat)",
    )
    parser.add_argument(
        "--reward-personalization-weight",
        type=float,
        default=0.3,
        help="L1 scaling factor for personalization bonus in multiplicative formula: acc * (1 + w * p13n)",
    )
    parser.add_argument(
        "--reward-memory-penalty",
        type=float,
        default=0.3,
        help="L2 penalty weight for low-quality memories",
    )
    parser.add_argument(
        "--reward-memory-bonus",
        type=float,
        default=0.1,
        help="L2 bonus weight for high-quality memories",
    )
    parser.add_argument(
        "--reward-utilization-weight",
        type=float,
        default=0.15,
        help="L3 weight for utilization/profile quality",
    )
    parser.add_argument(
        "--reward-critic-weight",
        type=float,
        default=0.1,
        help="L3 weight for critic saliency accuracy (blended into L3)",
    )
    parser.add_argument(
        "--reward-critic-recall-weight",
        type=float,
        default=0.6,
        help="Recall weight in precision/recall blend for critic reward (1 - this = precision weight)",
    )

    return parser.parse_args()
