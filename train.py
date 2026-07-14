# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import asyncio
import copy
import gc
import json
import logging
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import random
import re
import socket
import time
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm

from config import parse_args
from utils.checkpoint import (
    get_checkpoint_path,
    load_full_checkpoint,
    PeriodicCheckpointer,
    save_full_checkpoint,
)
from utils.io_process import read_json, save_csv_rows
from utils.io_process_torch import load_checkpoint, save_checkpoint
from utils.llm_api import DEFAULT_API_KEY, DEFAULT_BASE_URL, init_llm_client
from utils.memory import Memory
from utils.rewards import RewardCalculator
from utils.shared_llm_agent import SharedLLMAgent
from utils.training_logger import TrainingLogger
from utils.utils import (
    _async_batch_auto_judge_memory_quality,
    _async_batch_auto_judge_response_quality,
    _async_batch_auto_judge_saliency_quality,
    _async_batch_auto_judge_utilization,
    _async_batch_generate_final_response,
    _async_p13n_three_step_judge,
    batch_generate_final_response,
    compute_ref_token_log_probs_batch,
    get_judge_parse_failure_summary,
    init_completion_params,
)

basic_logger = logging.getLogger(__name__)


# --- Distributed Training Helpers ---


def setup_distributed():
    """Initialize distributed training if launched via torchrun.

    Detects torchrun environment variables (RANK, LOCAL_RANK, WORLD_SIZE).
    When present, initializes NCCL process group and sets the CUDA device
    for this rank.

    Returns:
        (distributed, rank, world_size, device, local_rank) tuple.
    """
    if "RANK" not in os.environ:
        return False, 0, 1, "cuda" if torch.cuda.is_available() else "cpu", 0

    dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"

    if rank == 0:
        print(f"Distributed training initialized: {world_size} GPUs")

    return True, rank, world_size, device, local_rank


def cleanup_distributed():
    """Clean up distributed process group."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    """Check if this is the main (rank 0) process."""
    return not dist.is_initialized() or dist.get_rank() == 0


def broadcast_params(*models):
    """Broadcast model parameters from rank 0 to ensure all ranks start identically."""
    if not dist.is_initialized():
        return
    for model in models:
        for param in model.parameters():
            dist.broadcast(param.data, src=0)


def sync_gradients(model, world_size):
    """Average gradients across all ranks (replaces DDP's automatic gradient sync)."""
    if not dist.is_initialized():
        return
    for param in model.parameters():
        if param.grad is not None:
            dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
            param.grad.data /= world_size


def shard_data_for_rank(data, rank, world_size):
    """Balanced sharding: sort by turn count, deal round-robin across ranks.

    Sorts episodes by number of turns (descending), then assigns by
    index modulo world_size — rank 0 gets indices 0, 2, 4, ...;
    rank 1 gets indices 1, 3, 5, ... This naturally interleaves
    large and small episodes so each rank gets ~equal total turns.

    Drops remainder episodes so all ranks have the same count.
    """
    if world_size <= 1:
        return data

    n_per_rank = len(data) // world_size
    total_to_use = n_per_rank * world_size

    # Sort by turn count descending
    sorted_data = sorted(
        data[:total_to_use],
        key=lambda ep: len(ep["turns"]),
        reverse=True,
    )

    # Round-robin: rank gets every world_size-th episode
    return sorted_data[rank::world_size]


def clear_gpu_memory():
    """Force release GPU memory by clearing caches and running garbage collection."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --- Data Adapter ---


def prepare_episodes(raw_data, max_turns=40):
    """Convert raw data entries into episode dicts for training.

    Each raw data point has:
      - conversation: dict with session_N / session_N_date_time keys
      - qa: dict with question and answer
      - user_memory: ground-truth memory dict (may use 'user_fact' singular)
      - immediate_conversation (optional): List[Dict] or pre-formatted string

    Args:
        raw_data: List of raw data dicts.
        max_turns: Maximum number of turns per episode. Episodes exceeding
                   this are truncated to the last max_turns turns. Set to
                   None to disable truncation.

    Returns:
        List of episode dicts with keys: turns, question, answer,
        immediate_conversation, user_memory_ref.
    """
    episodes = []
    for item in raw_data:
        conversation = item.get("conversation", {})
        qa = item.get("qa", {})

        # Flatten turns from conversation sessions (sorted by session number)
        sessions = []
        for key in conversation:
            match = re.match(r"session_(\d+)$", key)
            if match:
                num = int(match.group(1))
                dt_key = f"session_{num}_date_time"
                date_time = conversation.get(dt_key, "")
                sessions.append((num, conversation[key], date_time))
        sessions.sort(key=lambda x: x[0])

        turns = []
        all_raw_turns = []
        for _sn, session_turns, date_time in sessions:
            for turn in session_turns:
                turns.append(
                    {
                        "utterance": turn["text"],
                        "label_salience": 1 if turn.get("saliency", False) else 0,
                        "date_time": date_time,
                    }
                )
                all_raw_turns.append(turn)

        # Format immediate_conversation: accept List[Dict] or string
        imm_conv = item.get(
            "immediate_conversation", qa.get("immediate_conversation", "")
        )
        if isinstance(imm_conv, list):

            def _format_imm_turn(t):
                # Support both {"speaker": ..., "text": ...} and {SpeakerName: Text}
                if "speaker" in t and "text" in t:
                    return f"{t['speaker']}: {t['text']}"
                # Single-entry dict: key is speaker name, value is text
                for speaker, text in t.items():
                    return f"{speaker}: {text}"
                return ""

            imm_conv = "\n".join(_format_imm_turn(t) for t in imm_conv)
        if not imm_conv and all_raw_turns:
            # Fallback: format the last 6 raw turns
            tail = all_raw_turns[-6:]
            imm_conv = "\n".join(
                f"{t.get('speaker', 'Unknown')}: {t.get('text', '')}" for t in tail
            )

        # Normalize user_memory keys (user_fact → user_facts)
        user_memory = dict(item.get("user_memory", {}))
        if "user_fact" in user_memory and "user_facts" not in user_memory:
            user_memory["user_facts"] = user_memory.pop("user_fact")

        # Truncate long episodes (keep most recent turns)
        if max_turns is not None and len(turns) > max_turns:
            turns = turns[-max_turns:]

        episodes.append(
            {
                "turns": turns,
                "question": qa.get("question", ""),
                "answer": str(qa.get("answer", "")),
                "category": qa.get("category", None),
                "immediate_conversation": imm_conv,
                "user_memory_ref": user_memory,
            }
        )

    return episodes


# --- Rollout ---


def rollout(
    batch,
    shared_agent,
    ref_model,
    generation_model,
    device,
    deterministic,
    enable_multi_turn_booster=False,
    booster_chunk_size=4,
):
    """Batched episode-based rollout for a batch of episodes using the shared LLM agent.

    Uses three-phase batched generation to minimize GPU forward passes:
    - Phase A: Batch ALL critic calls across ALL episodes.
    - Phase B: Turn-by-turn batched booster calls across episodes.
    - Phase C: Batch ALL utilizer calls across ALL episodes.

    After all episodes: batch generate responses via frozen LLM.

    Log-probs are captured directly during generation (no separate
    teacher-forcing pass).  Reference-model per-token log-probs are
    pre-computed once here so the update phase only needs the policy model.

    Args:
        batch: List of episode dicts (from prepare_episodes).
        shared_agent: SharedLLMAgent model.
        ref_model: Frozen reference model for KL pre-computation.
        generation_model: Frozen LLM model name for response generation.
        device: Torch device string.
        deterministic: If True, use no_grad for all agent calls (eval mode).

    Returns:
        (episode_results, episode_data) where episode_data contains
        (trace, old_log_prob, ref_token_log_prob) tuples for PPO/GRPO update.
    """
    num_episodes = len(batch)
    need_log_probs = not deterministic
    all_traces_flat = []  # (ep_idx, trace, old_log_prob) for deferred ref log-probs

    # ---- Phase A: Batch all critic calls ----
    print(
        f"  Phase A: Batched critic for {num_episodes} episodes...",
        flush=True,
    )

    # Flatten all turns with (ep_idx, turn_idx) tracking
    all_turns_flat = []  # list of turn dicts
    turn_indices = []  # list of (ep_idx, turn_idx)
    for ep_idx, episode in enumerate(batch):
        for t_idx, turn in enumerate(episode["turns"]):
            all_turns_flat.append(turn)
            turn_indices.append((ep_idx, t_idx))

    # Batch critic forward (log-probs captured during generation when needed)
    if deterministic:
        with torch.no_grad():
            critic_results_flat = shared_agent.critic_forward_batch(all_turns_flat)
    else:
        critic_results_flat = shared_agent.critic_forward_batch(
            all_turns_flat, return_log_probs=True
        )

    # Organize critic results per episode: critic_results[ep_idx][turn_idx]
    critic_results = [[None] * len(episode["turns"]) for episode in batch]
    for flat_idx, (ep_idx, t_idx) in enumerate(turn_indices):
        critic_results[ep_idx][t_idx] = critic_results_flat[flat_idx]

    # Extract old_log_probs from critic traces (ref log-probs deferred to end)
    if need_log_probs:
        for flat_idx, (ep_idx, _t_idx) in enumerate(turn_indices):
            _, critic_trace = critic_results_flat[flat_idx]
            all_traces_flat.append((ep_idx, critic_trace, critic_trace["old_log_prob"]))

    # Count salient turns per episode (from critic results)
    salient_turn_counts = [
        sum(
            1
            for t_idx in range(len(batch[ep_idx]["turns"]))
            if critic_results[ep_idx][t_idx][0]
        )
        for ep_idx in range(num_episodes)
    ]

    clear_gpu_memory()

    # ---- Phase B: Batched booster calls ----
    memory_envs = [Memory() for _ in batch]
    booster_traces_per_ep = [[] for _ in batch]

    if enable_multi_turn_booster:
        # --- Multi-turn booster: chunk salient turns per episode ---
        # Pre-compute salient turns per episode
        per_episode_salient = []
        for ep_idx, episode in enumerate(batch):
            salient = [
                turn
                for t_idx, turn in enumerate(episode["turns"])
                if critic_results[ep_idx][t_idx][0]
            ]
            per_episode_salient.append(salient)

        max_chunks = (
            max(
                (len(s) + booster_chunk_size - 1) // booster_chunk_size
                for s in per_episode_salient
                if s
            )
            if any(per_episode_salient)
            else 0
        )
        print(
            f"  Phase B: Multi-turn booster ({max_chunks} chunk steps, "
            f"chunk_size={booster_chunk_size}, {num_episodes} episodes)...",
            flush=True,
        )

        for chunk_idx in range(max_chunks):
            # Collect chunks for this chunk index across episodes
            chunk_items = []  # (ep_idx, memory_dict, chunk_turns)
            for ep_idx, salient in enumerate(per_episode_salient):
                start = chunk_idx * booster_chunk_size
                if start >= len(salient):
                    continue
                end = min(start + booster_chunk_size, len(salient))
                chunk_turns = salient[start:end]
                chunk_items.append(
                    (ep_idx, memory_envs[ep_idx].get_state(), chunk_turns)
                )

            if not chunk_items:
                continue

            # Batch generate across episodes
            batch_input = [(mem, turns) for _, mem, turns in chunk_items]
            if deterministic:
                with torch.no_grad():
                    chunk_results = shared_agent.booster_forward_chunk_batch(
                        batch_input
                    )
            else:
                chunk_results = shared_agent.booster_forward_chunk_batch(
                    batch_input, return_log_probs=True
                )

            for i, (ep_idx, _, _) in enumerate(chunk_items):
                updated_memory, chunk_trace = chunk_results[i]
                memory_envs[ep_idx].update_state(updated_memory)
                booster_traces_per_ep[ep_idx].append(chunk_trace)
                if need_log_probs:
                    all_traces_flat.append(
                        (ep_idx, chunk_trace, chunk_trace["old_log_prob"])
                    )
    else:
        # --- Original turn-by-turn booster (skip non-salient indices) ---
        salient_turn_indices = sorted(
            {
                t_idx
                for ep_idx in range(num_episodes)
                for t_idx in range(len(batch[ep_idx]["turns"]))
                if critic_results[ep_idx][t_idx][0]
            }
        )
        print(
            f"  Phase B: Turn-by-turn booster ({len(salient_turn_indices)} salient "
            f"turn steps, {num_episodes} episodes)...",
            flush=True,
        )

        for turn_idx in salient_turn_indices:
            booster_items = []
            booster_ep_indices = []

            for ep_idx, episode in enumerate(batch):
                if turn_idx >= len(episode["turns"]):
                    continue
                is_salient, _ = critic_results[ep_idx][turn_idx]
                if is_salient:
                    turn = episode["turns"][turn_idx]
                    booster_items.append(
                        (
                            memory_envs[ep_idx].get_state(),
                            turn["utterance"],
                            turn["date_time"],
                        )
                    )
                    booster_ep_indices.append(ep_idx)

            if not booster_items:
                continue

            if deterministic:
                with torch.no_grad():
                    booster_results = shared_agent.booster_forward_batch(booster_items)
            else:
                booster_results = shared_agent.booster_forward_batch(
                    booster_items, return_log_probs=True
                )

            for item_idx, ep_idx in enumerate(booster_ep_indices):
                updated_memory, booster_trace = booster_results[item_idx]
                memory_envs[ep_idx].update_state(updated_memory)
                booster_traces_per_ep[ep_idx].append(booster_trace)
                if need_log_probs:
                    all_traces_flat.append(
                        (ep_idx, booster_trace, booster_trace["old_log_prob"])
                    )

    clear_gpu_memory()

    # ---- Phase C: Batch all utilizer calls ----
    print(
        f"  Phase C: Batched utilizer for {num_episodes} episodes...",
        flush=True,
    )

    utilizer_items = [
        (memory_envs[ep_idx].get_state(), episode["question"])
        for ep_idx, episode in enumerate(batch)
    ]

    if deterministic:
        with torch.no_grad():
            utilizer_results = shared_agent.utilizer_forward_batch(utilizer_items)
    else:
        utilizer_results = shared_agent.utilizer_forward_batch(
            utilizer_items, return_log_probs=True
        )

    # Extract old_log_probs from utilizer traces (ref log-probs deferred)
    if need_log_probs:
        for ep_idx in range(num_episodes):
            _, utilizer_trace = utilizer_results[ep_idx]
            all_traces_flat.append(
                (ep_idx, utilizer_trace, utilizer_trace["old_log_prob"])
            )

    # ---- Deferred ref log-probs (single batched computation) ----
    if need_log_probs and all_traces_flat:
        ref_prompts = [t[1]["prompt"] for t in all_traces_flat]
        ref_outputs = [t[1]["raw_output"] for t in all_traces_flat]
        with torch.no_grad():
            all_ref_token_lps = compute_ref_token_log_probs_batch(
                ref_model,
                shared_agent.tokenizer,
                ref_prompts,
                ref_outputs,
                device,
            )
    else:
        all_ref_token_lps = [None] * len(all_traces_flat)

    # Build episode_data from flat traces
    episode_data = [[] for _ in batch]
    for idx, (ep_idx, trace, old_lp) in enumerate(all_traces_flat):
        episode_data[ep_idx].append((trace, old_lp, all_ref_token_lps[idx]))

    clear_gpu_memory()

    # ---- Assemble per-episode results ----
    episode_results = []
    ep_questions = []
    ep_user_profiles = []
    ep_conversations = []

    for ep_idx, episode in enumerate(batch):
        booster_traces = booster_traces_per_ep[ep_idx]
        user_profile, utilizer_trace = utilizer_results[ep_idx]

        ep_questions.append(episode["question"])
        ep_user_profiles.append(user_profile)
        ep_conversations.append(episode["immediate_conversation"])

        # Collect critic traces for this episode
        ep_critic_traces = [
            critic_results[ep_idx][t_idx][1] for t_idx in range(len(episode["turns"]))
        ]

        episode_results.append(
            {
                "critic_traces": ep_critic_traces,
                "booster_traces": booster_traces,
                "utilizer_trace": utilizer_trace,
                "user_profile": user_profile,
                "question": episode["question"],
                "ground_truth": episode["answer"],
                "category": episode.get("category", None),
                "immediate_conversation": episode["immediate_conversation"],
                "memory_state": memory_envs[ep_idx].get_state(),
                "user_memory_ref": episode.get("user_memory_ref", {}),
                "num_turns": len(episode["turns"]),
                "num_salient_turns": salient_turn_counts[ep_idx],
                "turns": episode["turns"],
                "final_response": None,
            }
        )

    # Batch response generation for all episodes (skipped in GPU-only mode)
    if generation_model is not None:
        print(
            f"  Generating final responses for {num_episodes} episodes...", flush=True
        )
        batch_responses = batch_generate_final_response(
            llm_model=generation_model,
            questions=ep_questions,
            user_profiles=ep_user_profiles,
            conversations=ep_conversations,
            batch_size=num_episodes,
        )
        print("  Final responses generated.", flush=True)
        for i in range(len(episode_results)):
            episode_results[i]["final_response"] = batch_responses[i]

    return episode_results, episode_data


# --- Rewards ---


def compute_rewards(
    episode_results,
    reward_calculator,
    judge_model,
    batch_size,
    device,
    generation_model=None,
    saliency_judge_mode="auto",
):
    """Compute 3-level rewards, optionally generating responses first.

    Level 1 (response quality): accuracy + personalization scores.
    Level 2 (memory quality): asymmetric penalty/bonus based on vagueness and factuality.
    Level 3 (utilization quality): profile quality for answering.

    When ``generation_model`` is provided and episodes lack ``final_response``,
    response generation runs concurrently with the memory and utilization
    judges (which don't depend on responses).  The response quality judge
    runs after responses arrive.

    When responses are already present, all three judges run concurrently
    (original behavior for eval/test).

    Returns:
        List of reward dicts (one per episode).
    """
    needs_responses = generation_model is not None and any(
        ep.get("final_response") is None for ep in episode_results
    )

    if needs_responses:
        print(
            f"  Generating responses + judging memory & utilization "
            f"({len(episode_results)} episodes, concurrent)...",
            flush=True,
        )
    else:
        print(
            f"  Judging memory + response + utilization quality "
            f"({len(episode_results)} episodes, concurrent)...",
            flush=True,
        )

    # Determine whether to use saliency judge or label-based critic reward
    use_saliency_judge = False
    if saliency_judge_mode == "judge":
        use_saliency_judge = True
    elif saliency_judge_mode == "auto":
        # Auto-detect: use judge when no ground-truth saliency labels exist
        has_any_label = any(
            turn.get("label_salience", 0) == 1
            for ep in episode_results
            for turn in ep.get("turns", [])
        )
        use_saliency_judge = not has_any_label

    async def _run_all():
        # Build the list of concurrent tasks
        concurrent_tasks = []

        if needs_responses:
            concurrent_tasks.append(
                _async_batch_generate_final_response(
                    llm_model=generation_model,
                    questions=[ep["question"] for ep in episode_results],
                    user_profiles=[ep["user_profile"] for ep in episode_results],
                    conversations=[
                        ep["immediate_conversation"] for ep in episode_results
                    ],
                    batch_size=batch_size,
                )
            )
        concurrent_tasks.append(
            _async_batch_auto_judge_memory_quality(
                episode_results,
                judge_model,
                batch_size=batch_size,
            )
        )
        concurrent_tasks.append(
            _async_batch_auto_judge_utilization(
                episode_results,
                judge_model,
                batch_size=batch_size,
            )
        )
        if use_saliency_judge:
            concurrent_tasks.append(
                _async_batch_auto_judge_saliency_quality(
                    episode_results,
                    judge_model,
                    batch_size=batch_size,
                )
            )

        if needs_responses:
            # concurrent_tasks order: [responses, memory, util, (saliency?)]
            results = await asyncio.gather(*concurrent_tasks)
            responses = results[0]
            memory_results = results[1]
            util_results = results[2]
            saliency_results = results[3] if use_saliency_judge else None

            # Fill in responses
            for i, resp in enumerate(responses):
                episode_results[i]["final_response"] = resp

            # Now run response quality judge (needs final_response)
            response_results = await _async_batch_auto_judge_response_quality(
                questions=[ep["question"] for ep in episode_results],
                memories=[ep["user_profile"] for ep in episode_results],
                conversations=[ep["immediate_conversation"] for ep in episode_results],
                responses=[ep["final_response"] for ep in episode_results],
                ground_truths=[ep["ground_truth"] for ep in episode_results],
                llm_model=judge_model,
                batch_size=batch_size,
            )
        else:
            # No response generation needed — also run response judge concurrently
            concurrent_tasks_with_response = [
                _async_batch_auto_judge_response_quality(
                    questions=[ep["question"] for ep in episode_results],
                    memories=[ep["user_profile"] for ep in episode_results],
                    conversations=[
                        ep["immediate_conversation"] for ep in episode_results
                    ],
                    responses=[ep["final_response"] for ep in episode_results],
                    ground_truths=[ep["ground_truth"] for ep in episode_results],
                    llm_model=judge_model,
                    batch_size=batch_size,
                ),
            ]
            # concurrent_tasks order: [memory, util, (saliency?)]
            # We re-gather with response judge added
            all_tasks = concurrent_tasks + concurrent_tasks_with_response
            results = await asyncio.gather(*all_tasks)
            memory_results = results[0]
            util_results = results[1]
            if use_saliency_judge:
                saliency_results = results[2]
                response_results = results[3]
            else:
                saliency_results = None
                response_results = results[2]

        return memory_results, response_results, util_results, saliency_results

    (
        memory_judge_results,
        batch_response_results,
        utilization_results,
        saliency_judge_results,
    ) = asyncio.run(_run_all())
    print("  All judge calls completed.", flush=True)

    # Assemble per-episode rewards
    episode_rewards = []
    for ep_idx, ep in enumerate(episode_results):
        q_result = batch_response_results[ep_idx]
        mem_result = memory_judge_results[ep_idx]
        util_result = utilization_results[ep_idx]

        # L1: Response quality (multiplicative: acc * (1 + w * p13n))
        l1 = reward_calculator.compute_response_reward(
            q_result["accuracy_score"],
            q_result["personalization_score"],
            q_result["personalization_applicable"],
        )

        # L2: Memory quality (neutral when no salient turns)
        if ep["num_salient_turns"] == 0:
            l2 = torch.tensor(0.0, dtype=torch.float32, device=device)
        else:
            l2 = reward_calculator.compute_memory_reward(
                mem_result["vague_rate"],
                mem_result["factuality_rate"],
            )

        # L3: Utilization quality + critic saliency reward
        l3_util = reward_calculator.compute_utilization_reward(
            util_result["utilization_score"],
        )

        # Critic saliency reward: judge-based or label-based
        if use_saliency_judge:
            saliency_score = saliency_judge_results[ep_idx]["saliency_quality_score"]
            l3_critic = reward_calculator.compute_critic_judge_reward(saliency_score)
            critic_score = saliency_score
        else:
            critic_predictions = [
                SharedLLMAgent._parse_saliency(trace["raw_output"])
                for trace in ep["critic_traces"]
            ]
            label_saliences = [turn["label_salience"] for turn in ep["turns"]]
            l3_critic = reward_calculator.compute_critic_reward(
                critic_predictions, label_saliences
            )
            critic_score = l3_critic.item() / max(reward_calculator.w_critic, 1e-8)

        l3 = l3_util + l3_critic

        total_reward = reward_calculator.aggregate_rewards(l1, l2, l3)

        episode_rewards.append(
            {
                "total_reward": total_reward,
                "l1_response": l1,
                "l2_memory": l2,
                "l3_utilization": l3,
                "accuracy_score": q_result["accuracy_score"],
                "personalization_score": q_result["personalization_score"],
                "personalization_applicable": q_result["personalization_applicable"],
                "vague_rate": mem_result["vague_rate"],
                "factuality_rate": mem_result["factuality_rate"],
                "utilization_score": util_result["utilization_score"],
                "critic_score": critic_score,
                "qa_correct": q_result["correctness"],
            }
        )

    return episode_rewards


def build_log(episode_result, reward_info, losses=None):
    """Assemble a log dict for a single episode.

    Args:
        episode_result: Episode dict from rollout.
        reward_info: Reward dict from compute_rewards.
        losses: Optional dict with ppo_loss, kl, clip_fraction values
                (included during training, omitted during eval).

    Returns:
        Log dict with reward, diagnostic, and optional loss fields.
    """
    log = {
        "total_reward": reward_info["total_reward"].item(),
        # L1 breakdown
        "accuracy_score": reward_info["accuracy_score"],
        "personalization_score": reward_info["personalization_score"],
        "l1_response_reward": reward_info["l1_response"].item(),
        # L2 breakdown
        "vague_rate": reward_info["vague_rate"],
        "factuality_rate": reward_info["factuality_rate"],
        "l2_memory_reward": reward_info["l2_memory"].item(),
        # L3 (utilization + critic saliency)
        "utilization_score": reward_info["utilization_score"],
        "critic_score": reward_info["critic_score"],
        "l3_utilization_reward": reward_info["l3_utilization"].item(),
        # Diagnostics
        "qa_correct": reward_info["qa_correct"],
        "personalization_applicable": 1
        if reward_info["personalization_applicable"]
        else 0,
        "category": episode_result.get("category", None),
        "num_turns": episode_result["num_turns"],
        "num_salient_turns": episode_result["num_salient_turns"],
    }
    if losses is not None:
        log["ppo_loss"] = losses["ppo_loss"]
        log["kl"] = losses["kl"]
        log["clip_fraction"] = losses["clip_fraction"]
        if "max_ratio" in losses:
            log["max_ratio"] = losses["max_ratio"]
        if "grad_norm" in losses:
            log["grad_norm"] = losses["grad_norm"]
        if "contrastive_loss" in losses:
            log["contrastive_loss"] = losses["contrastive_loss"]
        if "utilizer_contrastive_loss" in losses:
            log["utilizer_contrastive_loss"] = losses["utilizer_contrastive_loss"]
    log["error_bucket"] = categorize_error(reward_info)
    return log


# Error bucket thresholds
_ERROR_UTIL_THRESHOLD = 0.7
_ERROR_FACTUALITY_THRESHOLD = 0.7
_ERROR_VAGUE_THRESHOLD = 0.3


def categorize_error(reward_info):
    """Categorize the source of an incorrect response."""
    if reward_info["qa_correct"]:
        return "no_error"
    if reward_info["utilization_score"] >= _ERROR_UTIL_THRESHOLD:
        return "response_gen_error"
    if (
        reward_info["factuality_rate"] >= _ERROR_FACTUALITY_THRESHOLD
        and reward_info["vague_rate"] <= _ERROR_VAGUE_THRESHOLD
    ):
        return "profile_gen_error"
    return "memory_error"


def eval_step(
    batch,
    shared_agent,
    ref_model,
    reward_calculator,
    generation_model,
    judge_model,
    device="cuda",
    enable_multi_turn_booster=False,
    booster_chunk_size=4,
    saliency_judge_mode="auto",
):
    """Evaluation step for a batch of episodes.

    Same flow as training but:
    - Uses deterministic=True (no grad, critic-gated booster).
    - No gradient computation, no loss, no optimizer step.
    - 2-level reward computation only.
    """
    # Phase 1: Rollout (deterministic, no grad — ref_model unused but passed through)
    episode_results, _ = rollout(
        batch,
        shared_agent,
        ref_model,
        generation_model,
        device,
        deterministic=True,
        enable_multi_turn_booster=enable_multi_turn_booster,
        booster_chunk_size=booster_chunk_size,
    )

    # Phase 2: Rewards
    episode_rewards = compute_rewards(
        episode_results,
        reward_calculator,
        judge_model,
        len(batch),
        device,
        saliency_judge_mode=saliency_judge_mode,
    )

    # Build logs (no loss values for eval)
    batch_logs = [build_log(ep, er) for ep, er in zip(episode_results, episode_rewards)]

    clear_gpu_memory()

    return batch_logs, episode_results, episode_rewards


def split_data(data, train_ratio, eval_ratio, test_ratio, seed=42):
    """Split data into train, eval, test sets with a fixed random seed."""
    assert abs(train_ratio + eval_ratio + test_ratio - 1.0) < 1e-6, (
        f"Ratios must sum to 1.0, got {train_ratio + eval_ratio + test_ratio}"
    )
    rng = random.Random(seed)
    indices = list(range(len(data)))
    rng.shuffle(indices)

    n = len(data)
    n_train = int(n * train_ratio)
    n_eval = int(n * eval_ratio)

    train_idx = indices[:n_train]
    eval_idx = indices[n_train : n_train + n_eval]
    test_idx = indices[n_train + n_eval :]

    train_data = [data[i] for i in train_idx]
    eval_data = [data[i] for i in eval_idx]
    test_data = [data[i] for i in test_idx]
    return train_data, eval_data, test_data


# --- Main ---


def worker_main(rank, world_size, args, master_port=29500):
    """Main training logic for a single worker (GPU).

    Args:
        rank: The rank of this worker (0-indexed).
        world_size: Total number of workers/GPUs.
        args: Parsed command-line arguments.
        master_port: Port for the rendezvous server.
    """
    # 1. Setup distributed training
    if world_size > 1:
        os.environ["RANK"] = str(rank)
        os.environ["LOCAL_RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = str(master_port)
    # Default for optional config keys not present in older config dicts.
    if not hasattr(args, "saliency_judge_mode"):
        args.saliency_judge_mode = "auto"

    # Point all generation/judge calls at the configured OpenAI-compatible
    # endpoint. Runs in every spawned process, since each has its own module
    # instance of the client.
    init_llm_client(
        api_key=getattr(args, "api_key", DEFAULT_API_KEY),
        base_url=getattr(args, "api_base_url", DEFAULT_BASE_URL),
        timeout_sec=getattr(args, "api_timeout_sec", 300),
        use_guided_json=not getattr(args, "no_guided_json", False),
    )
    # Apply the frozen-LLM final-response generation params.
    init_completion_params(
        getattr(args, "completion_max_tokens", 512),
        getattr(args, "completion_temperature", 0.7),
        getattr(args, "completion_top_p", 0.9),
        getattr(args, "completion_repetition_penalty", 1.0),
    )

    basic_logger.info(f"Training with config: {args}")
    distributed, rank, world_size, device, local_rank = setup_distributed()
    if not distributed:
        device = (
            args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
        )

    # 2. Load and Split Data (convert raw data to episodes)
    raw_data = read_json(args.data_path)
    data = prepare_episodes(raw_data, max_turns=args.max_turns or None)
    if is_main_process():
        print(f"Loaded {len(raw_data)} raw data points → {len(data)} episodes")

    train_data, eval_data, test_data = split_data(
        data, args.train_ratio, args.eval_ratio, args.test_ratio, args.split_seed
    )
    if is_main_process():
        print(
            f"Data split: {len(train_data)} train, {len(eval_data)} eval, "
            f"{len(test_data)} test"
        )

    # Sharding is now done per-epoch (balanced, after shuffle) inside the
    # training loop so that different episodes go to different ranks each epoch.
    if distributed and is_main_process():
        print(
            f"Distributed: {world_size} GPUs, ~{len(train_data) // world_size} train "
            f"episodes/rank (from {len(train_data)} total, sharded per-epoch)"
        )

    # 3. Initialize Shared LLM Agent (replaces critic + booster + utilizer)
    basic_logger.info("Initializing shared LLM agent...")
    _dtype_map = {"float32": None, "bfloat16": torch.bfloat16, "float16": torch.float16}
    model_dtype = _dtype_map.get(getattr(args, "model_dtype", "bfloat16"))
    shared_agent = SharedLLMAgent(
        model_name_or_path=args.agent_model_path,
        device=device,
        max_new_tokens=args.agent_max_new_tokens,
        critic_max_new_tokens=args.critic_max_new_tokens,
        temperature=args.agent_temperature,
        do_sample=args.agent_do_sample,
        torch_dtype=model_dtype,
        generation_batch_size=args.generate_batch_size,
    )
    basic_logger.info("Shared LLM agent loaded")

    # Create frozen reference model (deep copy with fp16 to save memory)
    ref_model = copy.deepcopy(shared_agent.model)
    ref_model = ref_model.half()  # fp16 to halve memory cost
    for param in ref_model.parameters():
        param.requires_grad = False
    ref_model.eval()

    # Enable gradient checkpointing on policy model only
    if hasattr(shared_agent.model, "gradient_checkpointing_enable"):
        shared_agent.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        shared_agent.model.enable_input_require_grads()

    clear_gpu_memory()

    # Sync initial model parameters from rank 0
    if distributed:
        broadcast_params(shared_agent.model)

    # 4. Setup Optimizer (single optimizer for shared model)
    # SGD+momentum is the low-memory option; adamw is the adaptive alternative;
    # adamw_8bit (bitsandbytes) gives AdamW dynamics at ~SGD optimizer-state
    # memory and is the memory-safe default.
    optimizer_name = getattr(args, "optimizer", "adamw_8bit")
    if optimizer_name == "adamw_8bit":
        # bitsandbytes 8-bit AdamW: AdamW dynamics at ~SGD optimizer-state memory
        # (quantized m/v). Lazy import so the sgd/adamw paths never require bnb.
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(
            shared_agent.model.parameters(), lr=args.lr, weight_decay=1e-5
        )
    elif optimizer_name == "adamw":
        optimizer = optim.AdamW(
            shared_agent.model.parameters(),
            lr=args.lr,
            weight_decay=1e-5,
            foreach=True,
        )
    else:
        optimizer = optim.SGD(
            shared_agent.model.parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=1e-5,
            foreach=True,
        )
    basic_logger.info("Optimizer: %s (lr=%g)", optimizer_name, args.lr)

    # 5. Setup Reward Calculator and Baseline
    reward_weights = {
        "accuracy": args.reward_accuracy_weight,
        "personalization": args.reward_personalization_weight,
        "memory_penalty": args.reward_memory_penalty,
        "memory_bonus": args.reward_memory_bonus,
        "utilization": args.reward_utilization_weight,
        "critic": args.reward_critic_weight,
        "critic_recall": args.reward_critic_recall_weight,
    }
    reward_calc = RewardCalculator(weights=reward_weights, device=device)

    # Conditional baseline (PPO only)
    from utils.training_strategy import grpo_train_step, ppo_train_step, RewardBaseline

    reward_baseline = None
    if args.training_strategy == "ppo":
        reward_baseline = RewardBaseline(decay=args.baseline_decay)

    # 6. Setup Logger (rank 0 only)
    logger = None
    if is_main_process():
        logger = TrainingLogger(output_dir=args.output_dir, run_name=args.run_name)
        logger.save_config(args)

    # 7. Training Loop with Eval
    strategy = args.training_strategy
    if is_main_process():
        print(f"Starting {strategy.upper()} training...")
    basic_logger.info("Starting %s training...", strategy.upper())
    batch_size = args.batch_size
    best_qa_accuracy = -1.0
    start_epoch = 0

    # Compute LR scheduler parameters (use per-rank episode count)
    episodes_per_rank = (
        len(train_data) // world_size if distributed else len(train_data)
    )
    num_batches_per_epoch = (episodes_per_rank + batch_size - 1) // batch_size
    if args.exit_after is not None:
        num_batches_per_epoch = min(num_batches_per_epoch, args.exit_after + 1)
    total_steps = args.num_epochs * num_batches_per_epoch
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps))
    scheduler = SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
    )

    # --- Resume from latest full-state checkpoint (if one exists) ---
    # Checkpointing/resume needs a stable run dir, which requires run_name to be
    # set. Local runs without a run_name skip this and start fresh.
    checkpoint_path = get_checkpoint_path(
        args.output_dir, getattr(args, "run_name", None)
    )
    if getattr(args, "resume", True) and checkpoint_path is not None:
        resumed = load_full_checkpoint(
            checkpoint_path,
            shared_agent.model,
            optimizer,
            scheduler,
            device,
            rank,
        )
        if resumed is not None:
            start_epoch, best_qa_accuracy = resumed
            # All ranks loaded the same rank-0 file, but re-broadcast for safety.
            if distributed:
                broadcast_params(shared_agent.model)
            if is_main_process():
                print(
                    f"Resumed from epoch {start_epoch} "
                    f"(best qa_accuracy={best_qa_accuracy:.4f})"
                )

    # --- Periodic checkpointing ---
    periodic_ckpt = PeriodicCheckpointer(
        getattr(args, "checkpoint_interval_min", 30.0), time.time()
    )

    for epoch in range(start_epoch, args.num_epochs):
        # --- Train ---
        shared_agent.model.train()

        # Shuffle training data each epoch for better generalization
        # (deterministic seed — all ranks see the same order before sharding)
        epoch_rng = random.Random(args.split_seed + epoch)
        epoch_rng.shuffle(train_data)

        # Balanced shard for this epoch (sort by turns + round-robin)
        if distributed:
            epoch_train_data = shard_data_for_rank(train_data, rank, world_size)
        else:
            epoch_train_data = train_data

        epoch_train_logs = []
        num_batches = (len(epoch_train_data) + batch_size - 1) // batch_size
        if args.exit_after is not None:
            num_batches = min(num_batches, args.exit_after + 1)
        train_desc = f"Epoch {epoch + 1}/{args.num_epochs} [train]"
        if distributed:
            total_episodes = len(epoch_train_data) * world_size
            train_desc += f" ({len(epoch_train_data)} episodes/GPU, {total_episodes} total, {world_size} GPUs)"
        else:
            train_desc += f" ({len(epoch_train_data)} episodes)"
        batch_iter = iter(
            tqdm(
                range(num_batches),
                desc=train_desc,
                disable=not is_main_process(),
            )
        )
        step = 0
        while True:
            try:
                batch_idx = next(batch_iter)
            except StopIteration:
                break
            start = batch_idx * batch_size
            batch = epoch_train_data[start : start + batch_size]
            if strategy == "grpo":
                batch_logs = grpo_train_step(
                    batch,
                    shared_agent,
                    ref_model,
                    reward_calc,
                    optimizer,
                    args.generation_model,
                    args.judge_model,
                    device,
                    grad_clip_max_norm=args.grad_clip_max_norm,
                    clip_epsilon=args.clip_epsilon,
                    kl_coeff=args.kl_coeff,
                    update_epochs=args.update_epochs,
                    kl_target=args.kl_target,
                    group_size=args.grpo_group_size,
                    distributed=distributed,
                    world_size=world_size,
                    update_batch_size=args.update_batch_size,
                    enable_multi_turn_booster=args.enable_multi_turn_booster,
                    booster_chunk_size=args.booster_chunk_size,
                    enable_contrastive_loss=args.enable_contrastive_loss,
                    contrastive_weight=args.contrastive_weight,
                    contrastive_beta=args.contrastive_beta,
                    contrastive_utilizer_weight=args.contrastive_utilizer_weight,
                    contrastive_memory_sim_threshold=args.contrastive_memory_sim_threshold,
                    saliency_judge_mode=args.saliency_judge_mode,
                )
            else:  # ppo
                batch_logs = ppo_train_step(
                    batch,
                    shared_agent,
                    ref_model,
                    reward_calc,
                    optimizer,
                    args.generation_model,
                    args.judge_model,
                    device,
                    reward_baseline=reward_baseline,
                    grad_clip_max_norm=args.grad_clip_max_norm,
                    clip_epsilon=args.clip_epsilon,
                    kl_coeff=args.kl_coeff,
                    update_epochs=args.update_epochs,
                    kl_target=args.kl_target,
                    distributed=distributed,
                    world_size=world_size,
                    update_batch_size=args.update_batch_size,
                    enable_multi_turn_booster=args.enable_multi_turn_booster,
                    booster_chunk_size=args.booster_chunk_size,
                    saliency_judge_mode=args.saliency_judge_mode,
                )
            scheduler.step()
            if logger:
                for i, log in enumerate(batch_logs):
                    logger.log_step("train", epoch, start + i, log)
            epoch_train_logs.extend(batch_logs)

            # Periodic full-state checkpoint. A mid-epoch save resumes by
            # redoing the current epoch from its start (epochs reshuffle
            # deterministically), so at most one epoch of work is ever lost.
            if checkpoint_path is not None and periodic_ckpt.due(time.time()):
                save_full_checkpoint(
                    checkpoint_path,
                    shared_agent.model,
                    optimizer,
                    scheduler,
                    epoch,
                    best_qa_accuracy,
                    rank,
                )
                periodic_ckpt.mark(time.time())

            if args.exit_after is not None and batch_idx >= args.exit_after:
                break
            step += 1

        # Sync all ranks before eval phase
        if distributed:
            dist.barrier()

        clear_gpu_memory()

        # --- Eval (all ranks participate to avoid NCCL timeout) ---
        epoch_eval_logs = None
        if eval_data and (epoch + 1) % args.eval_every == 0:
            shared_agent.model.eval()

            # Shard eval data across ranks so each GPU processes a subset
            if distributed:
                rank_eval_data = shard_data_for_rank(eval_data, rank, world_size)
            else:
                rank_eval_data = eval_data

            local_eval_logs = []
            num_eval_batches = (len(rank_eval_data) + batch_size - 1) // batch_size
            if args.exit_after is not None:
                num_eval_batches = min(num_eval_batches, args.exit_after + 1)
            for batch_idx in tqdm(
                range(num_eval_batches),
                desc=f"Epoch {epoch + 1}/{args.num_epochs} [eval]",
                disable=not is_main_process(),
            ):
                start = batch_idx * batch_size
                batch = rank_eval_data[start : start + batch_size]
                batch_logs, _, _ = eval_step(
                    batch,
                    shared_agent,
                    ref_model,
                    reward_calc,
                    args.generation_model,
                    args.judge_model,
                    device,
                    enable_multi_turn_booster=args.enable_multi_turn_booster,
                    booster_chunk_size=args.booster_chunk_size,
                    saliency_judge_mode=args.saliency_judge_mode,
                )
                local_eval_logs.extend(batch_logs)
                if args.exit_after is not None and batch_idx >= args.exit_after:
                    break

            # Gather eval logs from all ranks to rank 0
            if distributed:
                all_eval_logs: list[list[dict[str, Any]]] = [None] * world_size  # type: ignore[list-item]
                dist.all_gather_object(all_eval_logs, local_eval_logs)
                if is_main_process():
                    epoch_eval_logs = []
                    for rank_logs in all_eval_logs:
                        epoch_eval_logs.extend(rank_logs)
            else:
                epoch_eval_logs = local_eval_logs

            # Replay per-step logging on rank 0
            if logger and epoch_eval_logs:
                for i, log in enumerate(epoch_eval_logs):
                    logger.log_step("eval", epoch, i, log)

        if logger:
            summaries = logger.end_epoch(epoch, epoch_train_logs, epoch_eval_logs)
            print(f"Epoch {epoch + 1} summary: {json.dumps(summaries, indent=2)}")
            basic_logger.info(
                f"Epoch {epoch + 1} summary: {json.dumps(summaries, indent=2)}"
            )

            # Save best checkpoint based on eval qa_accuracy
            if epoch_eval_logs is not None and "eval" in summaries:
                eval_qa_accuracy = summaries["eval"].get("qa_accuracy", 0.0)
                if eval_qa_accuracy > best_qa_accuracy:
                    best_qa_accuracy = eval_qa_accuracy
                    model_sd = shared_agent.model.state_dict()
                    checkpoint = {
                        "epoch": epoch,
                        "qa_accuracy": eval_qa_accuracy,
                        "model_state_dict": model_sd,
                    }
                    save_checkpoint(
                        f"{logger.run_dir}/best_checkpoint.pt", checkpoint
                    )
                    print(f"Saved best checkpoint (qa_accuracy={eval_qa_accuracy:.4f})")
                    basic_logger.info(
                        f"Saved best checkpoint (qa_accuracy={eval_qa_accuracy:.4f})"
                    )

        # End-of-epoch full-state checkpoint (resume at the next epoch).
        if checkpoint_path is not None:
            save_full_checkpoint(
                checkpoint_path,
                shared_agent.model,
                optimizer,
                scheduler,
                epoch + 1,
                best_qa_accuracy,
                rank,
            )
            periodic_ckpt.mark(time.time())
        # Keep ranks in lock-step: rank 0 may lag while writing the checkpoint.
        if distributed:
            dist.barrier()

    # Sync all ranks before the test step so non-rank-0 processes can exit
    # cleanly while rank 0 runs evaluation (which may take a long time).
    if distributed:
        dist.barrier()
        if not is_main_process():
            cleanup_distributed()
            return

    # 8. Test (rank 0 only)
    test_summary = None
    if test_data and not args.skip_test and is_main_process():
        if args.num_epochs == 0:
            # No training was performed — reload the base model from the
            # original path so we evaluate untrained (base) performance.
            base_agent = SharedLLMAgent(
                model_name_or_path=args.agent_model_path,
                device="cpu",
                max_new_tokens=args.agent_max_new_tokens,
                critic_max_new_tokens=args.critic_max_new_tokens,
                temperature=args.agent_temperature,
                do_sample=args.agent_do_sample,
                torch_dtype=model_dtype,
                generation_batch_size=args.generate_batch_size,
            )
            shared_agent.model.load_state_dict(base_agent.model.state_dict())
            del base_agent
            gc.collect()
            torch.cuda.empty_cache()
            print("Loaded base model (num_epochs=0, no training)")
            basic_logger.info("Loaded base model (num_epochs=0, no training)")
        else:
            # Load best checkpoint if available (OOM-safe: load to CPU first)
            best_ckpt_path = f"{logger.run_dir}/best_checkpoint.pt"
            try:
                ckpt = load_checkpoint(best_ckpt_path, map_location="cpu")
                shared_agent.model.load_state_dict(ckpt["model_state_dict"])
                best_epoch = ckpt["epoch"]
                best_acc = ckpt["qa_accuracy"]
                del ckpt
                gc.collect()
                torch.cuda.empty_cache()
                print(
                    f"Loaded best checkpoint (epoch={best_epoch}, qa_accuracy={best_acc:.4f})"
                )
                basic_logger.info(
                    f"Loaded best checkpoint (epoch={best_epoch}, qa_accuracy={best_acc:.4f})"
                )
            except Exception as e:
                print(f"No best checkpoint found, using last-epoch model: {e}")
                basic_logger.warning(
                    f"No best checkpoint found, using last-epoch model: {e}"
                )

        print("Running test evaluation...")
        basic_logger.info("Running test evaluation...")
        shared_agent.model.eval()

        test_logs = []
        test_episode_results = []
        test_episode_rewards = []
        num_test_batches = (len(test_data) + batch_size - 1) // batch_size
        if args.exit_after is not None:
            num_test_batches = min(num_test_batches, args.exit_after + 1)
        for batch_idx in tqdm(
            range(num_test_batches),
            desc="Test",
        ):
            start = batch_idx * batch_size
            batch = test_data[start : start + batch_size]
            batch_logs, ep_results, ep_rewards = eval_step(
                batch,
                shared_agent,
                ref_model,
                reward_calc,
                args.generation_model,
                args.judge_model,
                device,
                enable_multi_turn_booster=args.enable_multi_turn_booster,
                booster_chunk_size=args.booster_chunk_size,
                saliency_judge_mode=args.saliency_judge_mode,
            )
            for i, log in enumerate(batch_logs):
                logger.log_step("test", 0, start + i, log)
            test_logs.extend(batch_logs)
            test_episode_results.extend(ep_results)
            test_episode_rewards.extend(ep_rewards)
            if args.exit_after is not None and batch_idx >= args.exit_after:
                break

        # Run 3-step personalization judge on test episodes
        print("Running personalization judge on test episodes...")
        basic_logger.info("Running personalization judge on test episodes...")
        p13n_results = asyncio.run(
            _async_p13n_three_step_judge(
                test_episode_results,
                args.judge_model,
                batch_size=batch_size,
            )
        )
        print(f"Personalization judge complete: {len(p13n_results)} results")

        # Add p13n_category to test logs for summary aggregation
        for i, p13n in enumerate(p13n_results):
            if i < len(test_logs):
                test_logs[i]["p13n_category"] = p13n.get("category", "unknown")

        test_summary = logger.end_test(test_logs)
        print(f"Test results: {json.dumps(test_summary, indent=2)}")
        basic_logger.info(f"Test results: {json.dumps(test_summary, indent=2)}")

        # Save test QA results to CSV
        csv_rows = []
        for ep_idx, (ep, er) in enumerate(
            zip(test_episode_results, test_episode_rewards)
        ):
            mem = ep["memory_state"]
            judge_result = {
                "accuracy_score": er["accuracy_score"],
                "personalization_score": er["personalization_score"],
                "qa_correct": er["qa_correct"],
                "vague_rate": er["vague_rate"],
                "factuality_rate": er["factuality_rate"],
                "utilization_score": er["utilization_score"],
            }
            booster_output = " ".join(
                trace.get("raw_output", "") for trace in ep.get("booster_traces", [])
            )
            critic_output = " ".join(
                trace.get("raw_output", "") for trace in ep.get("critic_traces", [])
            )
            # P13n judge result as single JSON column
            p13n_result = (
                json.dumps(p13n_results[ep_idx]) if ep_idx < len(p13n_results) else "{}"
            )
            csv_rows.append(
                {
                    "question": ep["question"],
                    "generated_answer": ep["final_response"],
                    "golden_answer": ep["ground_truth"],
                    "user_profile": ep["user_profile"],
                    "working_memory": json.dumps(mem.get("working_memory", [])),
                    "user_preference": json.dumps(mem.get("user_preference", [])),
                    "user_fact": json.dumps(mem.get("user_facts", [])),
                    "immediate_conversation": ep["immediate_conversation"],
                    "judge_result": json.dumps(judge_result),
                    "error_bucket": categorize_error(er),
                    "booster_output": booster_output,
                    "critic_output": critic_output,
                    "p13n_result": p13n_result,
                }
            )
        if csv_rows:
            csv_fieldnames = [
                "question",
                "generated_answer",
                "golden_answer",
                "user_profile",
                "working_memory",
                "user_preference",
                "user_fact",
                "immediate_conversation",
                "judge_result",
                "error_bucket",
                "booster_output",
                "critic_output",
                "p13n_result",
            ]
            save_csv_rows(
                f"{logger.run_dir}/test_results.csv", csv_rows, csv_fieldnames
            )
            print(
                f"Saved {len(csv_rows)} test results to {logger.run_dir}/test_results.csv"
            )
            basic_logger.info(
                f"Saved {len(csv_rows)} test results to {logger.run_dir}/test_results.csv"
            )

    # 9. Save all logs
    if logger:
        logger.save_final()
    if is_main_process():
        basic_logger.info("Judge parse failures: %s", get_judge_parse_failure_summary())
        print("Training complete.")

    cleanup_distributed()


def _find_free_port():
    """Find a free port on localhost by briefly binding a socket."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _spawn_worker(rank, world_size, master_port, args):
    """Wrapper for mp.spawn which passes rank as first positional arg."""
    worker_main(rank, world_size, args, master_port=master_port)


def train(config: dict[str, Any]) -> dict[str, Any]:
    """Main training entry point.

    Args:
        config: Dictionary of training configuration. Keys correspond to
                argparse argument names (with hyphens converted to underscores).
                See config.parse_args() for available keys and defaults.

    Returns:
        Dictionary containing run_dir.
    """
    args = argparse.Namespace(**config)
    num_gpus = getattr(args, "num_gpus", 1)

    if num_gpus > 1:
        port = _find_free_port()
        mp.spawn(
            _spawn_worker,
            args=(num_gpus, port, args),
            nprocs=num_gpus,
            join=True,
        )
    else:
        worker_main(0, 1, args)

    return {
        "run_dir": getattr(args, "output_dir", None),
    }


if __name__ == "__main__":
    args = parse_args()
    num_gpus = args.num_gpus

    if num_gpus > 1:
        port = _find_free_port()
        mp.spawn(
            _spawn_worker,
            args=(num_gpus, port, args),
            nprocs=num_gpus,
            join=True,
        )
    else:
        worker_main(0, 1, args)
