# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import logging

import torch

from utils.llm_api import batch_completion
from utils.prompts import (
    GENERATION_INSTRUCT,
    GENERATION_INSTRUCT_json_schema,
    MEMORY_QUALITY_INSTRUCT,
    MEMORY_QUALITY_INSTRUCT_json_schema,
    P13N_DETECTION_INSTRUCT,
    P13N_DETECTION_json_schema,
    P13N_QUALITY_INSTRUCT,
    P13N_QUALITY_json_schema,
    P13N_SIGNAL_INSTRUCT,
    P13N_SIGNAL_json_schema,
    Response_Assessment,
    Response_Assessment_json_schema,
    SALIENCY_QUALITY_INSTRUCT,
    SALIENCY_QUALITY_INSTRUCT_json_schema,
    UTILIZATION_QUALITY_INSTRUCT,
    UTILIZATION_QUALITY_INSTRUCT_json_schema,
)

_judge_logger = logging.getLogger(__name__)
_judge_parse_failures = {
    "booster_vague": 0,
    "response_quality": 0,
}


# Generation params for the frozen-LLM *final response* only. Judges
# intentionally stay deterministic (temperature=0) for stable scoring, so these
# are applied solely in the response-generation helpers below. Set per-run via
# init_completion_params().
_COMPLETION_PARAMS: dict[str, float] = {
    "max_tokens": 512,
    "temperature": 0.0,
    "top_p": 0.9,
    "repetition_penalty": 1.0,
}


def init_completion_params(
    max_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
) -> None:
    """Set the frozen-LLM final-response generation params from config."""
    _COMPLETION_PARAMS["max_tokens"] = max_tokens
    _COMPLETION_PARAMS["temperature"] = temperature
    _COMPLETION_PARAMS["top_p"] = top_p
    _COMPLETION_PARAMS["repetition_penalty"] = repetition_penalty


def batch_generate_final_response(
    llm_model, questions, user_profiles, conversations, batch_size=4
):
    """
    Batch version of generate_final_response.
    Generates final responses for multiple QA samples concurrently via batch_completion.

    Returns: list of response strings.
    """
    import asyncio

    prompts = [
        GENERATION_INSTRUCT.format(memory=up, conversation=conv, question=q)
        for q, up, conv in zip(questions, user_profiles, conversations)
    ]
    return asyncio.run(
        batch_completion(
            prompts={
                "Task": prompts,
                "Task_model": llm_model,
                "Task_json_schema": GENERATION_INSTRUCT_json_schema,
            },
            batch_size=batch_size,
            max_tokens=_COMPLETION_PARAMS["max_tokens"],
            temperature=_COMPLETION_PARAMS["temperature"],
            top_p=_COMPLETION_PARAMS["top_p"],
            repetition_penalty=_COMPLETION_PARAMS["repetition_penalty"],
        )
    )


async def _async_batch_generate_final_response(
    llm_model, questions, user_profiles, conversations, batch_size=4
):
    """Async version of batch_generate_final_response.

    Can be used inside an asyncio.gather() without nesting asyncio.run().

    Returns: list of response strings.
    """
    prompts = [
        GENERATION_INSTRUCT.format(memory=up, conversation=conv, question=q)
        for q, up, conv in zip(questions, user_profiles, conversations)
    ]
    return await batch_completion(
        prompts={
            "Task": prompts,
            "Task_model": llm_model,
            "Task_json_schema": GENERATION_INSTRUCT_json_schema,
        },
        batch_size=batch_size,
        max_tokens=_COMPLETION_PARAMS["max_tokens"],
        temperature=_COMPLETION_PARAMS["temperature"],
        top_p=_COMPLETION_PARAMS["top_p"],
        repetition_penalty=_COMPLETION_PARAMS["repetition_penalty"],
    )


async def _async_batch_auto_judge_memory_quality(
    episode_results, llm_model, batch_size=32
):
    """Async core for batch_auto_judge_memory_quality."""
    prompts = []
    for ep in episode_results:
        utterances = "\n".join(f"- {t['utterance']}" for t in ep.get("turns", []))
        memory = json.dumps(ep.get("memory_state", {}))
        prompts.append(
            MEMORY_QUALITY_INSTRUCT.format(utterances=utterances, memory=memory)
        )

    raw_results = await batch_completion(
        prompts={
            "Task": prompts,
            "Task_model": llm_model,
            "Task_json_schema": MEMORY_QUALITY_INSTRUCT_json_schema,
        },
        batch_size=batch_size,
    )

    results = []
    for res in raw_results:
        try:
            parsed = json.loads(res)
            vague_rate = float(parsed["vague_rate"])
            vague_rate = max(0.0, min(1.0, vague_rate))
            factuality_rate = float(parsed["factuality_rate"])
            factuality_rate = max(0.0, min(1.0, factuality_rate))
        except (json.JSONDecodeError, KeyError, ValueError):
            vague_rate = 0.0
            factuality_rate = 1.0
            _judge_parse_failures["booster_vague"] += 1
            _judge_logger.warning(
                "Failed to parse memory quality judge result (total failures: %d): %s",
                _judge_parse_failures["booster_vague"],
                res[:200],
            )
        results.append({"vague_rate": vague_rate, "factuality_rate": factuality_rate})

    return results


async def _async_batch_auto_judge_response_quality(
    questions,
    memories,
    conversations,
    responses,
    ground_truths,
    llm_model,
    batch_size=32,
):
    """Async core for batch_auto_judge_response_quality."""
    prompts = [
        Response_Assessment.format(
            memory=m, question=q, conversation=c, response=r, label=gt
        )
        for q, m, c, r, gt in zip(
            questions, memories, conversations, responses, ground_truths
        )
    ]
    raw_results = await batch_completion(
        prompts={
            "Task": prompts,
            "Task_model": llm_model,
            "Task_json_schema": Response_Assessment_json_schema,
        },
        batch_size=batch_size,
    )

    parsed = []
    for res in raw_results:
        try:
            p = json.loads(res)
            accuracy_score = float(p["accuracy_score"])
            accuracy_score = max(0.0, min(1.0, accuracy_score))

            raw_p13n = p.get("personalization_score", "n/a")
            if isinstance(raw_p13n, str) and raw_p13n.strip().lower() == "n/a":
                personalization_score = 0.0
                personalization_applicable = False
            else:
                personalization_score = max(0.0, min(1.0, float(raw_p13n)))
                personalization_applicable = True

            parsed.append(
                {
                    "accuracy_score": accuracy_score,
                    "personalization_score": personalization_score,
                    "personalization_applicable": personalization_applicable,
                    "correctness": p.get("correctness", False),
                }
            )
        except (json.JSONDecodeError, KeyError, ValueError):
            _judge_parse_failures["response_quality"] += 1
            _judge_logger.warning(
                "Failed to parse response quality judge result (total failures: %d): %s",
                _judge_parse_failures["response_quality"],
                res[:200],
            )
            parsed.append(
                {
                    "accuracy_score": 0.0,
                    "personalization_score": 0.0,
                    "personalization_applicable": False,
                    "correctness": False,
                }
            )
    return parsed


async def _async_batch_auto_judge_utilization(
    episode_results, llm_model, batch_size=32
):
    """Async core for batch_auto_judge_utilization."""
    prompts = []
    for ep in episode_results:
        prompts.append(
            UTILIZATION_QUALITY_INSTRUCT.format(
                question=ep.get("question", ""),
                user_profile=ep.get("user_profile", ""),
                memory_state=json.dumps(ep.get("memory_state", {})),
                conversation=ep.get("immediate_conversation", ""),
                ground_truth=ep.get("ground_truth", ""),
            )
        )

    raw_results = await batch_completion(
        prompts={
            "Task": prompts,
            "Task_model": llm_model,
            "Task_json_schema": UTILIZATION_QUALITY_INSTRUCT_json_schema,
        },
        batch_size=batch_size,
    )

    results = []
    for res in raw_results:
        try:
            score = float(json.loads(res)["utilization_score"])
            score = max(0.0, min(1.0, score))
        except (json.JSONDecodeError, KeyError, ValueError):
            score = 0.0
            _judge_logger.warning(
                "Failed to parse utilization judge result: %s",
                res[:200],
            )
        results.append({"utilization_score": score})

    return results


async def _async_batch_auto_judge_saliency_quality(
    episode_results, llm_model, batch_size=32
):
    """Async judge for critic saliency quality when ground-truth labels are unavailable.

    Evaluates how well the critic identified salient (worth-remembering) turns
    by presenting all turns with the critic's True/False predictions to an LLM judge.

    Returns:
        List of dicts with 'saliency_quality_score' (float 0-1) per episode.
    """
    prompts = []
    for ep in episode_results:
        from utils.shared_llm_agent import SharedLLMAgent

        turns = ep.get("turns", [])
        critic_traces = ep.get("critic_traces", [])
        lines = []
        for i, (turn, trace) in enumerate(zip(turns, critic_traces)):
            prediction = SharedLLMAgent._parse_saliency(trace.get("raw_output", ""))
            lines.append(
                f"{i + 1}. [{turn.get('date_time', '')}] "
                f'"{turn["utterance"]}" → Critic prediction: {prediction}'
            )
        turns_with_predictions = "\n".join(lines)
        prompts.append(
            SALIENCY_QUALITY_INSTRUCT.format(
                turns_with_predictions=turns_with_predictions
            )
        )

    raw_results = await batch_completion(
        prompts={
            "Task": prompts,
            "Task_model": llm_model,
            "Task_json_schema": SALIENCY_QUALITY_INSTRUCT_json_schema,
        },
        batch_size=batch_size,
    )

    results = []
    for res in raw_results:
        try:
            score = float(json.loads(res)["saliency_quality_score"])
            score = max(0.0, min(1.0, score))
        except (json.JSONDecodeError, KeyError, ValueError):
            score = 0.5  # neutral default when parse fails
            _judge_logger.warning(
                "Failed to parse saliency judge result: %s",
                res[:200],
            )
        results.append({"saliency_quality_score": score})

    return results


def _classify_p13n_quality(task2_parsed: dict) -> str:
    """Classify personalization quality from Task 2 output into Good/Basic/Bad."""
    if_rich = task2_parsed.get("Step1_decision", False)
    if_adds_value = task2_parsed.get("Step2_decision", False)
    if_style = task2_parsed.get("Step3_decision", True)
    if_relevant = task2_parsed.get("Step4_decision", True)
    if_quality = task2_parsed.get("Step5_decision", True)

    good_response = if_relevant and if_style and if_quality

    if if_rich and if_adds_value:
        return "Good" if good_response else "Bad"
    else:
        return "Basic" if good_response else "Bad"


def _parse_p13n_json(response: str) -> dict | None:
    """Parse JSON from judge response, handling True/False case differences."""
    cleaned = response.strip().replace("True", "true").replace("False", "false")
    # Find the outermost JSON object by matching balanced braces
    start = cleaned.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(cleaned)):
        if cleaned[i] == "{":
            depth += 1
        elif cleaned[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(cleaned[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _format_p13n_memories(ep: dict) -> str:
    """Format episode memory state for p13n judge prompts."""
    mem = ep.get("memory_state", {})
    parts = [f"{k}: {json.dumps(v)}" for k, v in mem.items() if v]
    return "\n".join(parts) if parts else "No memories available."


def _build_p13n_prompt_inputs(episode_results: list) -> list[dict]:
    """Build prompt input dicts for the p13n judge from episode results."""
    return [
        {
            "memories": _format_p13n_memories(ep),
            "conversation": ep.get("immediate_conversation", ""),
            "question": ep.get("question", ""),
            "response": ep.get("final_response", ""),
        }
        for ep in episode_results
    ]


async def _run_p13n_task(
    prompt_template: str,
    json_schema: str,
    prompt_inputs: list[dict],
    indices: list[int],
    llm_model: str,
    batch_size: int,
) -> dict[int, dict | None]:
    """Run a single p13n judge task on a subset of episodes."""
    prompts = [prompt_template.format(**prompt_inputs[i]) for i in indices]
    if not prompts:
        return {}
    raw = await batch_completion(
        prompts={
            "Task": prompts,
            "Task_model": llm_model,
            "Task_json_schema": json_schema,
        },
        batch_size=batch_size,
    )
    return {idx: _parse_p13n_json(r) for idx, r in zip(indices, raw)}


def _assemble_p13n_result(
    t1_parsed: dict | None,
    t1_decision: bool,
    task2_parsed_map: dict[int, dict | None],
    task3_parsed_map: dict[int, dict | None],
    idx: int,
) -> dict:
    """Assemble a single episode's p13n result from task outputs."""
    t1 = t1_parsed or {}
    result = {
        "task1_decision": t1_decision,
        "task1_reason": t1.get("decision_reason", ""),
        "task2_quality": None,
        "task2_step1_reason": None,
        "task3_decision": None,
        "task3_reason": None,
    }
    if t1_decision:
        t2 = task2_parsed_map.get(idx, {}) or {}
        quality = _classify_p13n_quality(t2)
        result["task2_quality"] = quality
        result["task2_step1_reason"] = t2.get("Step1_reason", "")
        quality_to_category = {
            "Good": "good_personalized",
            "Basic": "basic_personalized",
        }
        result["category"] = quality_to_category.get(quality, "bad_personalized")
    else:
        t3 = task3_parsed_map.get(idx, {}) or {}
        t3_decision = t3.get("decision", False)
        result["task3_decision"] = t3_decision
        result["task3_reason"] = t3.get("decision_reason", "")
        result["category"] = (
            "unpersonalized-underuse" if t3_decision else "unpersonalized"
        )
    return result


async def _async_p13n_three_step_judge(
    episode_results: list,
    llm_model: str,
    batch_size: int = 32,
) -> list[dict]:
    """Three-step personalization judge for test evaluation.

    Task 1: Detect if response is personalized (True/False)
    Task 2: If personalized, evaluate quality (Good/Basic/Bad)
    Task 3: If not personalized, detect if signals existed (underuse)

    Returns list of dicts with 'category' and per-task details.
    Final categories: good_personalized, basic_personalized, bad_personalized,
                      unpersonalized, unpersonalized-underuse
    """
    prompt_inputs = _build_p13n_prompt_inputs(episode_results)
    all_indices = list(range(len(episode_results)))

    # Task 1: P13n Detection
    task1_map = await _run_p13n_task(
        P13N_DETECTION_INSTRUCT,
        P13N_DETECTION_json_schema,
        prompt_inputs,
        all_indices,
        llm_model,
        batch_size,
    )
    task1_decisions = [
        bool(task1_map.get(i, {}) and task1_map[i].get("decision") is True)
        for i in all_indices
    ]

    # Task 2: Quality (personalized episodes only)
    task2_map = await _run_p13n_task(
        P13N_QUALITY_INSTRUCT,
        P13N_QUALITY_json_schema,
        prompt_inputs,
        [i for i, d in enumerate(task1_decisions) if d],
        llm_model,
        batch_size,
    )

    # Task 3: Signal Detection (unpersonalized episodes only)
    task3_map = await _run_p13n_task(
        P13N_SIGNAL_INSTRUCT,
        P13N_SIGNAL_json_schema,
        prompt_inputs,
        [i for i, d in enumerate(task1_decisions) if not d],
        llm_model,
        batch_size,
    )

    return [
        _assemble_p13n_result(
            task1_map.get(i),
            task1_decisions[i],
            task2_map,
            task3_map,
            i,
        )
        for i in all_indices
    ]


def compute_ref_token_log_probs_batch(
    ref_model, tokenizer, prompts, generated_texts, device, max_batch_size=4
):
    """Compute per-token reference log-probs for generated spans (batched).

    Runs teacher-forcing forward passes through the frozen reference model in
    sub-batches of ``max_batch_size`` to avoid OOM, and returns per-token
    log-probs for each generated span.  These are cached during rollout and
    reused across PPO/GRPO update epochs so that the reference model does not
    need to be on GPU during the update phase.

    Args:
        ref_model: Frozen reference LLM (no grad).
        tokenizer: Shared tokenizer.
        prompts: List of prompt strings.
        generated_texts: List of generated output strings.
        device: Torch device string.
        max_batch_size: Maximum number of sequences per forward pass.

    Returns:
        List of 1-D tensors, one per sequence.  Each tensor has length equal
        to the number of generated tokens and contains the token-level
        log-probabilities under the reference model.
    """
    if not prompts:
        return []

    ref_token_lps = []

    for chunk_start in range(0, len(prompts), max_batch_size):
        chunk_end = min(chunk_start + max_batch_size, len(prompts))
        chunk_prompts = prompts[chunk_start:chunk_end]
        chunk_gen_texts = generated_texts[chunk_start:chunk_end]

        full_texts = [p + g for p, g in zip(chunk_prompts, chunk_gen_texts)]
        prompt_token_lens = [
            tokenizer(p, return_tensors="pt")["input_ids"].shape[1]
            for p in chunk_prompts
        ]

        original_padding_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        try:
            inputs = tokenizer(full_texts, return_tensors="pt", padding=True).to(device)
        finally:
            tokenizer.padding_side = original_padding_side

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        with torch.no_grad():
            outputs = ref_model(**inputs)
            logits = outputs.logits
            del outputs

        for i in range(len(chunk_prompts)):
            pad_len = (attention_mask[i] == 0).sum().item()
            prompt_start = pad_len + prompt_token_lens[i]

            shift_logits = logits[i, prompt_start - 1 : -1, :].contiguous()
            shift_labels = input_ids[i, prompt_start:].contiguous()

            if shift_logits.shape[0] == 0:
                ref_token_lps.append(torch.zeros(0, device=device))
                continue

            log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
            token_log_probs = log_probs.gather(1, shift_labels.unsqueeze(-1)).squeeze(
                -1
            )
            ref_token_lps.append(token_log_probs.detach())
            del log_probs

        del logits, inputs

    return ref_token_lps


def compute_policy_log_probs_with_cached_kl_batch(
    policy_model, tokenizer, prompts, generated_texts, cached_ref_token_lps, device
):
    """Batched version of compute_policy_log_probs_with_cached_kl.

    Processes multiple (prompt, generated_text) pairs in a single padded forward
    pass through the policy model, improving GPU utilization vs. one-at-a-time.

    Args:
        policy_model: The trainable LLM.
        tokenizer: Shared tokenizer.
        prompts: List of prompt strings.
        generated_texts: List of generated output strings.
        cached_ref_token_lps: List of 1-D tensors of per-token reference log-probs.
        device: Torch device string.

    Returns:
        List of (log_prob, kl_div) tuples, one per sequence.
    """
    if not prompts:
        return []

    full_texts = [p + g for p, g in zip(prompts, generated_texts)]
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

    # Policy forward (with grad)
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
            results.append(
                (
                    torch.tensor(0.0, device=device, requires_grad=True),
                    torch.tensor(0.0, device=device),
                )
            )
            continue

        # Log-prob under policy
        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        policy_loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
        )
        log_prob = -policy_loss.sum()

        # KL divergence using cached reference log-probs
        policy_log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
        token_indices = shift_labels.view(-1).unsqueeze(-1)
        policy_token_lp = (
            policy_log_probs.view(-1, policy_log_probs.size(-1))
            .gather(1, token_indices)
            .squeeze(-1)
        )
        del policy_log_probs, token_indices

        ref_lp = cached_ref_token_lps[i].to(device=device, dtype=policy_token_lp.dtype)
        n_policy = policy_token_lp.shape[0]
        n_ref = ref_lp.shape[0]
        if n_policy != n_ref:
            min_len = min(n_policy, n_ref)
            policy_token_lp = policy_token_lp[:min_len]
            ref_lp = ref_lp[:min_len]

        if policy_token_lp.shape[0] == 0:
            results.append(
                (
                    torch.tensor(0.0, device=device, requires_grad=True),
                    torch.tensor(0.0, device=device),
                )
            )
            continue

        log_ratio = policy_token_lp - ref_lp
        log_ratio = torch.clamp(log_ratio, -10.0, 10.0)
        kl_per_token = torch.exp(log_ratio) - 1 - log_ratio
        kl_div = kl_per_token.mean()
        del policy_token_lp, ref_lp, kl_per_token

        results.append((log_prob, kl_div))

    del policy_logits, inputs
    return results


def get_judge_parse_failure_summary():
    """Return judge parse failure counts for logging."""
    return dict(_judge_parse_failures)
