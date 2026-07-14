# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging

import torch
import torch.distributed as dist

from utils.utils import compute_policy_log_probs_with_cached_kl_batch


def _compute_sequence_log_probs_batch(
    policy_model, tokenizer, prompts, outputs, device
):
    """Compute sequence-level log probs without KL (for contrastive loss).

    Returns a list of scalar log-prob tensors (with grad), one per sequence.
    """
    if not prompts:
        return []

    full_texts = [p + o for p, o in zip(prompts, outputs)]
    prompt_token_lens = [
        tokenizer(p, return_tensors="pt")["input_ids"].shape[1] for p in prompts
    ]

    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        inputs = tokenizer(full_texts, return_tensors="pt", padding=True).to(device)
    finally:
        tokenizer.padding_side = original_padding_side

    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    policy_outputs = policy_model(**inputs)
    policy_logits = policy_outputs.logits
    del policy_outputs

    results = []
    for i in range(len(prompts)):
        pad_len = (attention_mask[i] == 0).sum().item()
        prompt_start = pad_len + prompt_token_lens[i]

        shift_logits = policy_logits[i, prompt_start - 1 : -1, :].contiguous()
        shift_labels = input_ids[i, prompt_start:].contiguous()

        if shift_logits.shape[0] == 0:
            results.append(torch.tensor(0.0, device=device, requires_grad=True))
            continue

        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        policy_loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
        )
        log_prob = -policy_loss.sum()
        results.append(log_prob)

    del policy_logits, inputs
    return results


def _import_train():
    """Lazy import to break the circular dependency (train <-> training_strategy).

    Deferred to call time so importing this module does not require ``train`` to
    be fully loaded yet.
    """
    from train import (
        build_log,
        clear_gpu_memory,
        compute_rewards,
        rollout,
        sync_gradients,
    )

    return build_log, clear_gpu_memory, compute_rewards, rollout, sync_gradients


basic_logger = logging.getLogger(__name__)


def _memory_jaccard(m1: dict, m2: dict) -> float:
    """Jaccard similarity between two memory states (set of entry strings)."""
    entries1 = set(
        m1.get("user_facts", [])
        + m1.get("user_preference", [])
        + m1.get("working_memory", [])
    )
    entries2 = set(
        m2.get("user_facts", [])
        + m2.get("user_preference", [])
        + m2.get("working_memory", [])
    )
    if not entries1 and not entries2:
        return 1.0
    union = entries1 | entries2
    if not union:
        return 1.0
    return len(entries1 & entries2) / len(union)


class RewardBaseline:
    """Exponential moving average baseline for variance reduction (PPO only)."""

    def __init__(self, decay: float = 0.99) -> None:
        self.decay = decay
        self.value: float | None = None

    def update(self, reward: float | torch.Tensor) -> float:
        """Update baseline with a new reward value and return the advantage."""
        r = reward.item() if isinstance(reward, torch.Tensor) else reward
        if self.value is None:
            self.value = r
        else:
            self.value = self.decay * self.value + (1 - self.decay) * r
        return r - self.value


def ppo_train_step(
    batch: list,
    shared_agent: object,
    ref_model: object,
    reward_calculator: object,
    optimizer: object,
    generation_model: str,
    judge_model: str,
    device: str = "cuda",
    reward_baseline: RewardBaseline | None = None,
    grad_clip_max_norm: float = 1.0,
    clip_epsilon: float = 0.2,
    kl_coeff: float = 0.01,
    update_epochs: int = 4,
    kl_target: float = 0.01,
    distributed: bool = False,
    world_size: int = 1,
    update_batch_size: int = 16,
    enable_multi_turn_booster: bool = False,
    booster_chunk_size: int = 4,
    saliency_judge_mode: str = "auto",
) -> list[dict]:
    """Execute one PPO training step for a batch of episodes.

    Phase 1: rollout() — collect episode_data with old_log_probs
    Phase 2: compute_rewards() — 3-level rewards
    Phase 3: Multi-epoch clipped update with KL penalty
    """
    build_log, clear_gpu_memory, compute_rewards, rollout, sync_gradients = (
        _import_train()
    )
    rank_str = f"[Rank {dist.get_rank()}]" if distributed else ""

    # Phase 1: Rollout (GPU-only, response generation deferred)
    print(f"{rank_str} Phase 1/3: Rollout ({len(batch)} episodes)...", flush=True)
    episode_results, episode_data = rollout(
        batch,
        shared_agent,
        ref_model,
        None,
        device,
        deterministic=False,
        enable_multi_turn_booster=enable_multi_turn_booster,
        booster_chunk_size=booster_chunk_size,
    )

    # Offload ref model to CPU during reward phase (GPU idle on API calls)
    ref_model.to("cpu")
    torch.cuda.empty_cache()

    # Phase 2: Rewards (response gen overlaps with memory + util judges)
    print(f"{rank_str} Phase 2/3: Rewards (LLM API calls)...", flush=True)
    episode_rewards = compute_rewards(
        episode_results,
        reward_calculator,
        judge_model,
        len(batch),
        device,
        generation_model=generation_model,
        saliency_judge_mode=saliency_judge_mode,
    )

    # Barrier: wait for all ranks to finish rollout + rewards (variable-latency
    # API calls) before entering the update loop. Without this, the fast rank
    # would hit the NaN-guard all_reduce while the slow rank is still waiting on
    # API responses, causing an NCCL timeout.
    print(f"{rank_str} Waiting at barrier for all ranks...", flush=True)
    if distributed:
        dist.barrier()

    # Phase 3: PPO Update (multi-epoch)
    # Ref model stays on CPU — update phase uses pre-cached ref log probs,
    # not the ref model itself. Restored after update to keep state clean.
    print(f"{rank_str} Phase 3/3: PPO update ({update_epochs} epochs)...", flush=True)
    policy_model = shared_agent.model
    tokenizer = shared_agent.tokenizer

    # Compute advantages ONCE before update epochs (not inside the loop)
    episode_advantages = []
    for _ep_data, er in zip(episode_data, episode_rewards):
        raw_reward = er["total_reward"].detach()
        if reward_baseline is not None:
            adv = reward_baseline.update(raw_reward)
            episode_advantages.append(
                torch.tensor(adv, device=device, dtype=torch.float32)
            )
        else:
            episode_advantages.append(raw_reward)

    # Normalize advantages across the batch (zero-mean, unit-variance)
    if len(episode_advantages) > 1:
        adv_t = torch.stack(episode_advantages)
        adv_mean = adv_t.mean()
        adv_std = adv_t.std()
        if adv_std > 1e-8:
            episode_advantages = [(a - adv_mean) / adv_std for a in episode_advantages]

    all_ppo_losses = []
    all_kl_values = []
    all_clip_fractions = []
    all_max_ratios = []
    all_grad_norms = []

    for _ppo_epoch in range(update_epochs):
        optimizer.zero_grad()

        # Count total actions upfront for correct gradient scaling.
        total_actions = sum(len(ep_data) for ep_data in episode_data)

        accumulated_loss = 0.0  # scalar for logging (no graph)
        epoch_kl_sum = 0.0
        epoch_clip_count = 0
        epoch_total_count = 0
        epoch_max_ratio = 0.0
        has_nonfinite = False

        # Flatten all traces with their corresponding advantages
        all_traces = []
        all_old_lps = []
        all_ref_token_lps = []
        all_advantages = []
        for ep_idx, (ep_data, _er) in enumerate(zip(episode_data, episode_rewards)):
            advantage_tensor = episode_advantages[ep_idx]
            for trace, old_lp, ref_token_lp in ep_data:
                all_traces.append(trace)
                all_old_lps.append(old_lp)
                all_ref_token_lps.append(ref_token_lp)
                all_advantages.append(advantage_tensor)

        # Process in batches
        for batch_start in range(0, len(all_traces), update_batch_size):
            batch_end = min(batch_start + update_batch_size, len(all_traces))
            batch_traces = all_traces[batch_start:batch_end]
            batch_old_lps = all_old_lps[batch_start:batch_end]
            batch_ref_lps = all_ref_token_lps[batch_start:batch_end]
            batch_advs = all_advantages[batch_start:batch_end]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                batch_results = compute_policy_log_probs_with_cached_kl_batch(
                    policy_model,
                    tokenizer,
                    [t["prompt"] for t in batch_traces],
                    [t["raw_output"] for t in batch_traces],
                    batch_ref_lps,
                    device,
                )

            # Accumulate losses within the sub-batch before calling backward,
            # because all results share one autograd graph from the batched
            # forward pass.
            batch_scaled_loss = torch.tensor(0.0, device=device)
            for i, (new_lp, kl) in enumerate(batch_results):
                new_lp = new_lp.float()
                kl = kl.float()
                old_lp = batch_old_lps[i]
                advantage_tensor = batch_advs[i]

                # Length-normalized importance ratio: old_lp/new_lp are summed
                # over the generated sequence, so exp(new-old) is length-biased
                # (long traces saturate the clamp, zeroing their gradient). Divide
                # the summed log-ratio by the token count → per-token-average
                # ratio, on the same scale for short critic and long booster
                # traces. KL is already a per-token mean, so it is unaffected.
                n_tok = max(batch_ref_lps[i].numel(), 1)
                log_ratio = torch.clamp((new_lp - old_lp) / n_tok, -2.0, 2.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * advantage_tensor
                surr2 = (
                    torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
                    * advantage_tensor
                )
                action_loss = -torch.min(surr1, surr2) + kl_coeff * kl

                if torch.isfinite(action_loss):
                    batch_scaled_loss = batch_scaled_loss + action_loss / total_actions
                    accumulated_loss += action_loss.item()
                else:
                    has_nonfinite = True

                epoch_kl_sum += kl.item()
                ratio_val = ratio.item()
                epoch_max_ratio = max(epoch_max_ratio, ratio_val)
                clipped = (
                    ((ratio < 1.0 - clip_epsilon) | (ratio > 1.0 + clip_epsilon))
                    .float()
                    .item()
                )
                epoch_clip_count += clipped
                epoch_total_count += 1

            if batch_scaled_loss.requires_grad:
                batch_scaled_loss.backward()

        mean_loss = accumulated_loss / max(total_actions, 1)

        # NaN guard — skip optimizer step if any non-finite loss detected
        if distributed:
            has_nan = torch.tensor(
                [1.0 if has_nonfinite else 0.0],
                device=device,
            )
            dist.all_reduce(has_nan, op=dist.ReduceOp.MAX)
            skip_step = has_nan.item() > 0.5
        else:
            skip_step = has_nonfinite

        if skip_step:
            basic_logger.warning(
                "Non-finite PPO loss detected, skipping optimizer step",
            )
            optimizer.zero_grad()  # discard accumulated gradients
            all_ppo_losses.append(float("nan"))
            all_kl_values.append(epoch_kl_sum / max(epoch_total_count, 1))
            all_clip_fractions.append(epoch_clip_count / max(epoch_total_count, 1))
            all_max_ratios.append(epoch_max_ratio)
            clear_gpu_memory()
            continue

        # Sync gradients across ranks
        if distributed:
            sync_gradients(policy_model, world_size)

        grad_norm = torch.nn.utils.clip_grad_norm_(
            policy_model.parameters(), max_norm=grad_clip_max_norm
        )
        all_grad_norms.append(float(grad_norm))
        optimizer.step()

        epoch_mean_kl = epoch_kl_sum / max(epoch_total_count, 1)
        all_ppo_losses.append(mean_loss)
        all_kl_values.append(epoch_mean_kl)
        all_clip_fractions.append(epoch_clip_count / max(epoch_total_count, 1))
        all_max_ratios.append(epoch_max_ratio)

        clear_gpu_memory()

        # KL early stopping — break if mean KL exceeds 1.5x target
        if distributed:
            should_break = torch.tensor(
                [1.0 if epoch_mean_kl > 1.5 * kl_target else 0.0],
                device=device,
            )
            dist.all_reduce(should_break, op=dist.ReduceOp.MAX)
            do_break = should_break.item() > 0.5
        else:
            do_break = epoch_mean_kl > 1.5 * kl_target

        if do_break:
            basic_logger.warning(
                "KL early stopping at PPO epoch %d/%d: mean_kl=%.6f > %.6f (1.5 * %.4f)",
                _ppo_epoch + 1,
                update_epochs,
                epoch_mean_kl,
                1.5 * kl_target,
                kl_target,
            )
            break

    # Average metrics across PPO epochs
    valid_losses = [v for v in all_ppo_losses if v == v]  # filter NaN
    avg_ppo_loss = sum(valid_losses) / max(len(valid_losses), 1)
    avg_kl = sum(all_kl_values) / max(len(all_kl_values), 1)
    avg_clip_fraction = sum(all_clip_fractions) / max(len(all_clip_fractions), 1)
    max_ratio = max(all_max_ratios) if all_max_ratios else 0.0
    avg_grad_norm = sum(all_grad_norms) / max(len(all_grad_norms), 1)

    basic_logger.info(
        "PPO step: avg_loss=%.4f, avg_kl=%.6f, avg_clip=%.3f, max_ratio=%.3f, epochs_run=%d/%d",
        avg_ppo_loss,
        avg_kl,
        avg_clip_fraction,
        max_ratio,
        len(all_ppo_losses),
        update_epochs,
    )

    # Build logs
    batch_logs = []
    for _ep_idx, (ep, er) in enumerate(zip(episode_results, episode_rewards)):
        batch_logs.append(
            build_log(
                ep,
                er,
                losses={
                    "ppo_loss": avg_ppo_loss,
                    "kl": avg_kl,
                    "clip_fraction": avg_clip_fraction,
                    "max_ratio": max_ratio,
                    "grad_norm": avg_grad_norm,
                },
            )
        )

    # Restore ref model to GPU for next training step's rollout
    ref_model.to(device)

    clear_gpu_memory()
    return batch_logs


def grpo_train_step(
    batch: list,
    shared_agent: object,
    ref_model: object,
    reward_calculator: object,
    optimizer: object,
    generation_model: str,
    judge_model: str,
    device: str = "cuda",
    grad_clip_max_norm: float = 1.0,
    clip_epsilon: float = 0.2,
    kl_coeff: float = 0.01,
    update_epochs: int = 4,
    kl_target: float = 0.01,
    group_size: int = 4,
    distributed: bool = False,
    world_size: int = 1,
    update_batch_size: int = 16,
    enable_multi_turn_booster: bool = False,
    booster_chunk_size: int = 4,
    enable_contrastive_loss: bool = False,
    contrastive_weight: float = 0.1,
    contrastive_beta: float = 0.1,
    contrastive_utilizer_weight: float = 0.05,
    contrastive_memory_sim_threshold: float = 0.5,
    saliency_judge_mode: str = "auto",
) -> list[dict]:
    """Execute one GRPO training step for a batch of episodes.

    GRPO (Group Relative Policy Optimization) generates G independent rollouts
    per episode, computes rewards for each, and normalizes advantages *within
    each group*. No reward baseline needed.

    Phase 1: G grouped rollouts
    Phase 2: Batch reward computation
    Phase 3: Group-normalized advantages
    Phase 4: Multi-epoch clipped update with KL penalty
    """
    build_log, clear_gpu_memory, compute_rewards, rollout, sync_gradients = (
        _import_train()
    )
    rank_str = f"[Rank {dist.get_rank()}]" if distributed else ""
    batch_size = len(batch)

    # Phase 1: G grouped rollouts
    print(
        f"{rank_str} Phase 1/4: {group_size} grouped rollouts ({batch_size} episodes)...",
        flush=True,
    )
    group_results = []  # group_results[g] = list of episode_results (len batch_size)
    group_data = []  # group_data[g] = list of episode_data (len batch_size)

    for g in range(group_size):
        print(f"{rank_str}   Rollout {g + 1}/{group_size}...", flush=True)
        episode_results_g, episode_data_g = rollout(
            batch,
            shared_agent,
            ref_model,
            None,
            device,
            deterministic=False,
            enable_multi_turn_booster=enable_multi_turn_booster,
            booster_chunk_size=booster_chunk_size,
        )
        group_results.append(episode_results_g)
        group_data.append(episode_data_g)

    # Offload ref model to CPU during reward phase (GPU idle on API calls)
    ref_model.to("cpu")
    torch.cuda.empty_cache()

    # Phase 2: Batch reward computation (response gen overlaps with memory + util judges)
    # Flatten all G * batch_size episode results into a single list
    print(
        f"{rank_str} Phase 2/4: Rewards ({group_size * batch_size} total rollouts)...",
        flush=True,
    )
    flat_results = []
    for g in range(group_size):
        flat_results.extend(group_results[g])

    flat_rewards = compute_rewards(
        flat_results,
        reward_calculator,
        judge_model,
        batch_size,
        device,
        generation_model=generation_model,
        saliency_judge_mode=saliency_judge_mode,
    )

    # Reshape back to [G][batch_size]
    group_rewards = []
    for g in range(group_size):
        start = g * batch_size
        group_rewards.append(flat_rewards[start : start + batch_size])

    # Barrier: wait for all ranks before entering the update loop
    print(f"{rank_str} Waiting at barrier for all ranks...", flush=True)
    if distributed:
        dist.barrier()

    # Phase 3: Group-normalized advantages
    print(f"{rank_str} Phase 3/4: Group-normalized advantages...", flush=True)
    # episode_advantages[g][ep_idx] = normalized advantage for rollout g of episode ep_idx
    episode_advantages = [[None] * batch_size for _ in range(group_size)]

    for ep_idx in range(batch_size):
        # Gather rewards across G rollouts for this episode
        ep_group_rewards = torch.stack(
            [
                group_rewards[g][ep_idx]["total_reward"].detach()
                for g in range(group_size)
            ]
        )
        group_mean = ep_group_rewards.mean()
        group_std = ep_group_rewards.std()

        for g in range(group_size):
            if group_std > 1e-8:
                adv = (ep_group_rewards[g] - group_mean) / group_std
            else:
                adv = ep_group_rewards[g] - group_mean
            episode_advantages[g][ep_idx] = adv.to(device)

    # Phase 3.5: Extract reward-decomposed contrastive pairs (if enabled)
    # Booster pairs: winner/loser by L2 (memory quality), gap-weighted
    # Utilizer pairs: winner/loser by L3 utilization, memory-similarity gated
    contrastive_pairs = []  # list of (prompt, pref_out, dispref_out, l2_gap)
    utilizer_pairs = []  # list of (prompt, pref_out, dispref_out, util_gap)
    if enable_contrastive_loss and group_size >= 2:
        for ep_idx in range(batch_size):
            # --- Booster contrastive: winner by L2 (memory quality) ---
            ep_l2 = [
                group_rewards[g][ep_idx]["l2_memory"].item() for g in range(group_size)
            ]
            b_winner = max(range(group_size), key=lambda g: ep_l2[g])
            b_loser = min(range(group_size), key=lambda g: ep_l2[g])

            if b_winner != b_loser:
                l2_gap = abs(ep_l2[b_winner] - ep_l2[b_loser])
                winner_traces = group_results[b_winner][ep_idx].get(
                    "booster_traces", []
                )
                loser_traces = group_results[b_loser][ep_idx].get("booster_traces", [])

                loser_by_utt = {}
                for t in loser_traces:
                    utt = t.get("utterance", "")
                    if utt:
                        loser_by_utt[utt] = t

                for w_trace in winner_traces:
                    utt = w_trace.get("utterance", "")
                    prompt = w_trace.get("prompt", "")
                    if utt and prompt and utt in loser_by_utt:
                        l_trace = loser_by_utt[utt]
                        w_out = w_trace.get("raw_output", "")
                        l_out = l_trace.get("raw_output", "")
                        if w_out and l_out and w_out != l_out:
                            contrastive_pairs.append((prompt, w_out, l_out, l2_gap))

            # --- Utilizer contrastive: winner by L3 utilization, memory-gated ---
            if contrastive_utilizer_weight > 0:
                ep_util = [
                    group_rewards[g][ep_idx]["utilization_score"]
                    for g in range(group_size)
                ]
                u_winner = max(range(group_size), key=lambda g: ep_util[g])
                u_loser = min(range(group_size), key=lambda g: ep_util[g])

                if u_winner != u_loser:
                    m_winner = group_results[u_winner][ep_idx].get("memory_state", {})
                    m_loser = group_results[u_loser][ep_idx].get("memory_state", {})
                    sim = _memory_jaccard(m_winner, m_loser)

                    if sim > contrastive_memory_sim_threshold:
                        w_trace = group_results[u_winner][ep_idx]["utilizer_trace"]
                        l_trace = group_results[u_loser][ep_idx]["utilizer_trace"]
                        w_out = w_trace.get("raw_output", "")
                        l_out = l_trace.get("raw_output", "")
                        prompt = w_trace.get("prompt", "")

                        if w_out and l_out and w_out != l_out and prompt:
                            util_gap = abs(ep_util[u_winner] - ep_util[u_loser])
                            utilizer_pairs.append((prompt, w_out, l_out, util_gap))

        if contrastive_pairs:
            basic_logger.info(
                "Booster contrastive pairs: %d (beta=%.3f, weight=%.3f)",
                len(contrastive_pairs),
                contrastive_beta,
                contrastive_weight,
            )
        if utilizer_pairs:
            basic_logger.info(
                "Utilizer contrastive pairs: %d (beta=%.3f, weight=%.3f)",
                len(utilizer_pairs),
                contrastive_beta,
                contrastive_utilizer_weight,
            )

    # Phase 4: Multi-epoch clipped update
    # Ref model stays on CPU — update phase uses pre-cached ref log probs,
    # not the ref model itself. Restored after update to keep state clean.
    print(f"{rank_str} Phase 4/4: GRPO update ({update_epochs} epochs)...", flush=True)
    policy_model = shared_agent.model
    tokenizer = shared_agent.tokenizer

    all_losses = []
    all_kl_values = []
    all_clip_fractions = []
    all_max_ratios = []
    all_grad_norms = []

    for _epoch in range(update_epochs):
        optimizer.zero_grad()

        # Count total actions across all G rollouts
        total_actions = sum(
            len(group_data[g][ep_idx])
            for g in range(group_size)
            for ep_idx in range(batch_size)
        )

        accumulated_loss = 0.0
        epoch_kl_sum = 0.0
        epoch_clip_count = 0
        epoch_total_count = 0
        epoch_max_ratio = 0.0
        has_nonfinite = False

        # Flatten all traces with their corresponding advantages
        all_traces = []
        all_old_lps = []
        all_ref_token_lps = []
        all_advantages = []
        for g in range(group_size):
            for ep_idx in range(batch_size):
                advantage_tensor = episode_advantages[g][ep_idx]
                ep_data = group_data[g][ep_idx]
                for trace, old_lp, ref_token_lp in ep_data:
                    all_traces.append(trace)
                    all_old_lps.append(old_lp)
                    all_ref_token_lps.append(ref_token_lp)
                    all_advantages.append(advantage_tensor)

        # Process in batches
        for batch_start in range(0, len(all_traces), update_batch_size):
            batch_end = min(batch_start + update_batch_size, len(all_traces))
            batch_traces = all_traces[batch_start:batch_end]
            batch_old_lps = all_old_lps[batch_start:batch_end]
            batch_ref_lps = all_ref_token_lps[batch_start:batch_end]
            batch_advs = all_advantages[batch_start:batch_end]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                batch_results = compute_policy_log_probs_with_cached_kl_batch(
                    policy_model,
                    tokenizer,
                    [t["prompt"] for t in batch_traces],
                    [t["raw_output"] for t in batch_traces],
                    batch_ref_lps,
                    device,
                )

            # Accumulate losses within the sub-batch before calling backward,
            # because all results share one autograd graph from the batched
            # forward pass.
            batch_scaled_loss = torch.tensor(0.0, device=device)
            for i, (new_lp, kl) in enumerate(batch_results):
                new_lp = new_lp.float()
                kl = kl.float()
                old_lp = batch_old_lps[i]
                advantage_tensor = batch_advs[i]

                # Length-normalized importance ratio: old_lp/new_lp are summed
                # over the generated sequence, so exp(new-old) is length-biased
                # (long traces saturate the clamp, zeroing their gradient). Divide
                # the summed log-ratio by the token count → per-token-average
                # ratio, on the same scale for short critic and long booster
                # traces. KL is already a per-token mean, so it is unaffected.
                n_tok = max(batch_ref_lps[i].numel(), 1)
                log_ratio = torch.clamp((new_lp - old_lp) / n_tok, -2.0, 2.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * advantage_tensor
                surr2 = (
                    torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
                    * advantage_tensor
                )
                action_loss = -torch.min(surr1, surr2) + kl_coeff * kl

                if torch.isfinite(action_loss):
                    batch_scaled_loss = batch_scaled_loss + action_loss / total_actions
                    accumulated_loss += action_loss.item()
                else:
                    has_nonfinite = True

                epoch_kl_sum += kl.item()
                ratio_val = ratio.item()
                epoch_max_ratio = max(epoch_max_ratio, ratio_val)
                clipped = (
                    ((ratio < 1.0 - clip_epsilon) | (ratio > 1.0 + clip_epsilon))
                    .float()
                    .item()
                )
                epoch_clip_count += clipped
                epoch_total_count += 1

            if batch_scaled_loss.requires_grad:
                batch_scaled_loss.backward()

        # Booster contrastive DPO loss (gap-weighted, winner by L2)
        accumulated_contrastive_loss = 0.0
        if contrastive_pairs and enable_contrastive_loss:
            n_pairs = len(contrastive_pairs)
            for pair_start in range(0, n_pairs, update_batch_size):
                pair_end = min(pair_start + update_batch_size, n_pairs)
                pair_batch = contrastive_pairs[pair_start:pair_end]
                pair_prompts = [p for p, _, _, _ in pair_batch]
                pair_preferred = [w for _, w, _, _ in pair_batch]
                pair_dispreferred = [l for _, _, l, _ in pair_batch]
                pair_gaps = [g for _, _, _, g in pair_batch]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pref_log_probs = _compute_sequence_log_probs_batch(
                        policy_model,
                        tokenizer,
                        pair_prompts,
                        pair_preferred,
                        device,
                    )
                    dispref_log_probs = _compute_sequence_log_probs_batch(
                        policy_model,
                        tokenizer,
                        pair_prompts,
                        pair_dispreferred,
                        device,
                    )

                pair_dpo_loss = torch.tensor(0.0, device=device)
                for j in range(len(pair_batch)):
                    log_pi_pref = pref_log_probs[j].float()
                    log_pi_dispref = dispref_log_probs[j].float()
                    margin = contrastive_beta * (log_pi_pref - log_pi_dispref)
                    dpo_j = -torch.nn.functional.logsigmoid(margin)
                    if torch.isfinite(dpo_j):
                        pair_dpo_loss = pair_dpo_loss + pair_gaps[j] * dpo_j / n_pairs
                        accumulated_contrastive_loss += dpo_j.item()
                    else:
                        has_nonfinite = True

                scaled_contrastive = contrastive_weight * pair_dpo_loss
                if scaled_contrastive.requires_grad:
                    scaled_contrastive.backward()

        # Utilizer contrastive DPO loss (gap-weighted, winner by L3, memory-gated)
        accumulated_utilizer_loss = 0.0
        if utilizer_pairs and contrastive_utilizer_weight > 0:
            n_util_pairs = len(utilizer_pairs)
            for pair_start in range(0, n_util_pairs, update_batch_size):
                pair_end = min(pair_start + update_batch_size, n_util_pairs)
                pair_batch = utilizer_pairs[pair_start:pair_end]
                pair_prompts = [p for p, _, _, _ in pair_batch]
                pair_preferred = [w for _, w, _, _ in pair_batch]
                pair_dispreferred = [l for _, _, l, _ in pair_batch]
                pair_gaps = [g for _, _, _, g in pair_batch]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pref_log_probs = _compute_sequence_log_probs_batch(
                        policy_model,
                        tokenizer,
                        pair_prompts,
                        pair_preferred,
                        device,
                    )
                    dispref_log_probs = _compute_sequence_log_probs_batch(
                        policy_model,
                        tokenizer,
                        pair_prompts,
                        pair_dispreferred,
                        device,
                    )

                pair_dpo_loss = torch.tensor(0.0, device=device)
                for j in range(len(pair_batch)):
                    log_pi_pref = pref_log_probs[j].float()
                    log_pi_dispref = dispref_log_probs[j].float()
                    margin = contrastive_beta * (log_pi_pref - log_pi_dispref)
                    dpo_j = -torch.nn.functional.logsigmoid(margin)
                    if torch.isfinite(dpo_j):
                        pair_dpo_loss = (
                            pair_dpo_loss + pair_gaps[j] * dpo_j / n_util_pairs
                        )
                        accumulated_utilizer_loss += dpo_j.item()
                    else:
                        has_nonfinite = True

                scaled_util = contrastive_utilizer_weight * pair_dpo_loss
                if scaled_util.requires_grad:
                    scaled_util.backward()

        mean_loss = accumulated_loss / max(total_actions, 1)
        mean_contrastive_loss = (
            accumulated_contrastive_loss / max(len(contrastive_pairs), 1)
            if contrastive_pairs and enable_contrastive_loss
            else 0.0
        )
        mean_utilizer_contrastive_loss = (
            accumulated_utilizer_loss / max(len(utilizer_pairs), 1)
            if utilizer_pairs and contrastive_utilizer_weight > 0
            else 0.0
        )

        # NaN guard
        if distributed:
            has_nan = torch.tensor(
                [1.0 if has_nonfinite else 0.0],
                device=device,
            )
            dist.all_reduce(has_nan, op=dist.ReduceOp.MAX)
            skip_step = has_nan.item() > 0.5
        else:
            skip_step = has_nonfinite

        if skip_step:
            basic_logger.warning(
                "Non-finite GRPO loss detected, skipping optimizer step",
            )
            optimizer.zero_grad()
            all_losses.append(float("nan"))
            all_kl_values.append(epoch_kl_sum / max(epoch_total_count, 1))
            all_clip_fractions.append(epoch_clip_count / max(epoch_total_count, 1))
            all_max_ratios.append(epoch_max_ratio)
            clear_gpu_memory()
            continue

        # Sync gradients across ranks
        if distributed:
            sync_gradients(policy_model, world_size)

        grad_norm = torch.nn.utils.clip_grad_norm_(
            policy_model.parameters(), max_norm=grad_clip_max_norm
        )
        all_grad_norms.append(float(grad_norm))
        optimizer.step()

        epoch_mean_kl = epoch_kl_sum / max(epoch_total_count, 1)
        all_losses.append(mean_loss)
        all_kl_values.append(epoch_mean_kl)
        all_clip_fractions.append(epoch_clip_count / max(epoch_total_count, 1))
        all_max_ratios.append(epoch_max_ratio)

        clear_gpu_memory()

        # KL early stopping
        if distributed:
            should_break = torch.tensor(
                [1.0 if epoch_mean_kl > 1.5 * kl_target else 0.0],
                device=device,
            )
            dist.all_reduce(should_break, op=dist.ReduceOp.MAX)
            do_break = should_break.item() > 0.5
        else:
            do_break = epoch_mean_kl > 1.5 * kl_target

        if do_break:
            basic_logger.warning(
                "KL early stopping at GRPO epoch %d/%d: mean_kl=%.6f > %.6f (1.5 * %.4f)",
                _epoch + 1,
                update_epochs,
                epoch_mean_kl,
                1.5 * kl_target,
                kl_target,
            )
            break

    # Average metrics across epochs
    valid_losses = [v for v in all_losses if v == v]  # filter NaN
    avg_loss = sum(valid_losses) / max(len(valid_losses), 1)
    avg_kl = sum(all_kl_values) / max(len(all_kl_values), 1)
    avg_clip_fraction = sum(all_clip_fractions) / max(len(all_clip_fractions), 1)
    max_ratio = max(all_max_ratios) if all_max_ratios else 0.0
    avg_grad_norm = sum(all_grad_norms) / max(len(all_grad_norms), 1)

    basic_logger.info(
        "GRPO step: avg_loss=%.4f, avg_kl=%.6f, avg_clip=%.3f, max_ratio=%.3f, "
        "booster_contrastive=%.4f, utilizer_contrastive=%.4f, epochs_run=%d/%d, group_size=%d",
        avg_loss,
        avg_kl,
        avg_clip_fraction,
        max_ratio,
        mean_contrastive_loss,
        mean_utilizer_contrastive_loss,
        len(all_losses),
        update_epochs,
        group_size,
    )

    # Build logs — one per episode, using mean metrics across G rollouts
    batch_logs = []
    for ep_idx in range(batch_size):
        # Use the first rollout's episode_result as the representative result,
        # but average reward info across the group
        ep_result = group_results[0][ep_idx]

        # Average reward info across rollouts for this episode
        mean_total_reward = torch.stack(
            [group_rewards[g][ep_idx]["total_reward"] for g in range(group_size)]
        ).mean()
        mean_l1 = torch.stack(
            [group_rewards[g][ep_idx]["l1_response"] for g in range(group_size)]
        ).mean()
        mean_l2 = torch.stack(
            [group_rewards[g][ep_idx]["l2_memory"] for g in range(group_size)]
        ).mean()
        mean_l3 = torch.stack(
            [group_rewards[g][ep_idx]["l3_utilization"] for g in range(group_size)]
        ).mean()
        mean_accuracy = (
            sum(group_rewards[g][ep_idx]["accuracy_score"] for g in range(group_size))
            / group_size
        )
        mean_personalization = (
            sum(
                group_rewards[g][ep_idx]["personalization_score"]
                for g in range(group_size)
            )
            / group_size
        )
        mean_vague_rate = (
            sum(group_rewards[g][ep_idx]["vague_rate"] for g in range(group_size))
            / group_size
        )
        mean_factuality_rate = (
            sum(group_rewards[g][ep_idx]["factuality_rate"] for g in range(group_size))
            / group_size
        )
        mean_utilization = (
            sum(
                group_rewards[g][ep_idx]["utilization_score"] for g in range(group_size)
            )
            / group_size
        )
        mean_critic_score = (
            sum(group_rewards[g][ep_idx]["critic_score"] for g in range(group_size))
            / group_size
        )
        # Use majority vote for correctness
        qa_correct_count = sum(
            1 for g in range(group_size) if group_rewards[g][ep_idx]["qa_correct"]
        )
        qa_correct = qa_correct_count > group_size / 2

        mean_reward_info = {
            "total_reward": mean_total_reward,
            "l1_response": mean_l1,
            "l2_memory": mean_l2,
            "l3_utilization": mean_l3,
            "accuracy_score": mean_accuracy,
            "personalization_score": mean_personalization,
            "personalization_applicable": group_rewards[0][ep_idx][
                "personalization_applicable"
            ],
            "vague_rate": mean_vague_rate,
            "factuality_rate": mean_factuality_rate,
            "utilization_score": mean_utilization,
            "critic_score": mean_critic_score,
            "qa_correct": qa_correct,
        }

        losses_dict = {
            "ppo_loss": avg_loss,
            "kl": avg_kl,
            "clip_fraction": avg_clip_fraction,
            "max_ratio": max_ratio,
            "grad_norm": avg_grad_norm,
        }
        if enable_contrastive_loss:
            losses_dict["contrastive_loss"] = mean_contrastive_loss
            losses_dict["utilizer_contrastive_loss"] = mean_utilizer_contrastive_loss
        log = build_log(
            ep_result,
            mean_reward_info,
            losses=losses_dict,
        )
        log["group_size"] = group_size
        batch_logs.append(log)

    # Restore ref model to GPU for next training step's rollout
    ref_model.to(device)

    clear_gpu_memory()
    return batch_logs
