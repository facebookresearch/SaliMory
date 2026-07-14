# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import re

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.prompts import (
    booster_batch_instruct,
    booster_instruct,
    critic_instruct,
    utilizer_instruct,
)


# Map booster decision to memory dict key
_DECISION_TO_KEY = {
    "fact": "user_facts",
    "preference": "user_preference",
    "working_memory": "working_memory",
}


class SharedLLMAgent(nn.Module):
    """Unified LLM agent for critic, booster, and utilizer roles.

    Uses a single shared LLM (e.g. Llama-3.2-1B-Instruct) conditioned on
    role-specific prompts. Replaces the separate CriticAgent (MLP),
    MemoryBooster, and MemoryUtilizer modules.
    """

    def __init__(
        self,
        model_name_or_path: str,
        device: str = "cuda",
        max_new_tokens: int = 256,
        critic_max_new_tokens: int = 8,
        temperature: float = 0.5,
        do_sample: bool = True,
        torch_dtype: torch.dtype | None = None,
        generation_batch_size: int = 32,
    ):
        super().__init__()
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.critic_max_new_tokens = critic_max_new_tokens
        self.temperature = temperature
        self.do_sample = do_sample
        self.generation_batch_size = generation_batch_size

        # Load the trainable LLM once. ``model_name_or_path`` can be a
        # HuggingFace Hub id (e.g. "meta-llama/Llama-3.2-1B-Instruct") or a
        # local directory.
        model_kwargs = {}
        if torch_dtype is not None:
            model_kwargs["torch_dtype"] = torch_dtype

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, attn_implementation="sdpa", **model_kwargs
        )
        self.model.to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            padding=True,
            truncation="max_length",
            return_tensor="pt",
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    # --- Core generation ---

    def generate_text(self, prompt: str, max_new_tokens: int | None = None) -> str:
        """Generate text from a prompt (no_grad)."""
        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        # Gradient checkpointing interferes with KV cache during generation,
        # causing shape mismatches in attention. Disable it for inference.
        gc_was_enabled = getattr(self.model, "is_gradient_checkpointing", False)
        if gc_was_enabled:
            self.model.gradient_checkpointing_disable()

        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=self.do_sample,
                    temperature=self.temperature,
                    pad_token_id=self.tokenizer.pad_token_id,
                    renormalize_logits=True,
                )
        finally:
            if gc_was_enabled:
                self.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )

        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if generated_text.startswith(prompt):
            generated_text = generated_text[len(prompt) :]

        del inputs, outputs
        return generated_text

    def generate_text_batch(
        self,
        prompts: list[str],
        max_new_tokens: int | None = None,
        max_batch_size: int | None = None,
        return_log_probs: bool = False,
    ) -> list[str] | tuple[list[str], list[torch.Tensor]]:
        """Generate text for a batch of prompts in a single model.generate() call.

        Uses left-padding for correct causal LM batch generation and sub-batch
        chunking to avoid OOM on very large batches.

        Args:
            prompts: List of prompt strings.
            max_new_tokens: Override for self.max_new_tokens.
            max_batch_size: Maximum prompts per model.generate() call.
            return_log_probs: If True, also return per-sequence log-prob
                scalars computed from the raw (unprocessed) logits captured
                during generation, eliminating the need for a separate
                teacher-forcing forward pass.

        Returns:
            List of generated strings when ``return_log_probs`` is False.
            Tuple of (texts, log_probs) when True, where log_probs is a
            list of detached scalar tensors.
        """
        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens
        if max_batch_size is None:
            max_batch_size = self.generation_batch_size
        if not prompts:
            return ([], []) if return_log_probs else []

        all_results: list[str] = []
        all_log_probs: list[torch.Tensor] = []
        original_padding_side = self.tokenizer.padding_side

        # Left-padding required for batch generation with causal LMs so that
        # generated tokens align on the right.
        self.tokenizer.padding_side = "left"

        # Gradient checkpointing interferes with KV cache during generation,
        # causing shape mismatches in attention. Disable it for inference.
        gc_was_enabled = getattr(self.model, "is_gradient_checkpointing", False)
        if gc_was_enabled:
            self.model.gradient_checkpointing_disable()

        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id

        try:
            for i in range(0, len(prompts), max_batch_size):
                chunk = prompts[i : i + max_batch_size]
                inputs = self.tokenizer(chunk, return_tensors="pt", padding=True).to(
                    self.device
                )
                input_len = inputs["input_ids"].shape[1]

                generate_kwargs = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": self.do_sample,
                    "temperature": self.temperature,
                    "pad_token_id": pad_id,
                    "renormalize_logits": True,
                }
                if return_log_probs:
                    generate_kwargs["output_logits"] = True
                    generate_kwargs["return_dict_in_generate"] = True

                with torch.no_grad():
                    outputs = self.model.generate(**inputs, **generate_kwargs)

                if return_log_probs:
                    sequences = outputs.sequences
                    raw_logits = outputs.logits  # tuple of (batch, vocab)
                    num_gen_steps = len(raw_logits)

                    for j in range(len(chunk)):
                        gen_ids = sequences[j, input_len:]
                        # Find actual generation length (exclude EOS/pad)
                        actual_len = min(num_gen_steps, gen_ids.shape[0])
                        for t in range(actual_len):
                            tok = gen_ids[t].item()
                            if (eos_id is not None and tok == eos_id) or (
                                pad_id is not None and tok == pad_id
                            ):
                                actual_len = t
                                break

                        # Sum log-probs from raw (unprocessed) logits
                        if actual_len > 0:
                            step_lps = []
                            for t in range(actual_len):
                                log_p = torch.nn.functional.log_softmax(
                                    raw_logits[t][j], dim=-1
                                )
                                step_lps.append(log_p[gen_ids[t]])
                            log_prob_sum = torch.stack(step_lps).sum()
                        else:
                            log_prob_sum = torch.tensor(0.0, device=self.device)
                        all_log_probs.append(log_prob_sum.detach())

                    del raw_logits

                    for j, prompt in enumerate(chunk):
                        text = self.tokenizer.decode(
                            sequences[j], skip_special_tokens=True
                        )
                        if text.startswith(prompt):
                            text = text[len(prompt) :]
                        all_results.append(text)

                    del inputs, outputs, sequences
                else:
                    for j, prompt in enumerate(chunk):
                        text = self.tokenizer.decode(
                            outputs[j], skip_special_tokens=True
                        )
                        if text.startswith(prompt):
                            text = text[len(prompt) :]
                        all_results.append(text)

                    del inputs, outputs
        finally:
            if gc_was_enabled:
                self.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            self.tokenizer.padding_side = original_padding_side

        if return_log_probs:
            return all_results, all_log_probs
        return all_results

    # --- Role-specific forwards ---

    def critic_forward(self, utterance: str, date_time: str) -> tuple[bool, dict]:
        """Determine saliency of an utterance.

        Returns:
            (is_salient, trace_dict) where trace_dict contains role, prompt,
            and raw_output for log-prob recomputation.
        """
        prompt = critic_instruct.format(
            date_time=date_time,
            user_query=utterance,
        )

        raw_output = self.generate_text(
            prompt, max_new_tokens=self.critic_max_new_tokens
        )
        is_salient = self._parse_saliency(raw_output)

        trace = {
            "role": "critic",
            "prompt": prompt,
            "raw_output": raw_output,
        }
        return is_salient, trace

    def booster_forward(
        self, memory: dict, utterance: str, date_time: str
    ) -> tuple[dict, dict]:
        """Update memory based on an utterance.

        Returns:
            (updated_memory, trace_dict)
        """
        prompt = booster_instruct.format(
            date_time=date_time,
            user_query=utterance,
            memory=json.dumps(memory),
        )

        raw_output = self.generate_text(prompt)

        updated_memory = {k: list(v) for k, v in memory.items()}
        fields = self._extract_booster_fields(raw_output)

        decision = fields.get("decision", "").strip().lower().replace(" ", "_")
        value = fields.get("value", "").strip()
        operation = fields.get("operation", "add").strip().lower()

        # Fallback: if regex extracted nothing, store utterance as working_memory
        if not decision or not value:
            decision = "working_memory"
            value = f"{date_time}: {utterance}" if date_time else utterance
            operation = "add"

        target_key = _DECISION_TO_KEY.get(decision)
        if target_key and value:
            self._apply_operation(updated_memory, target_key, value, operation)

        trace = {
            "role": "booster",
            "prompt": prompt,
            "raw_output": raw_output,
            "parsed_fields": fields,
            "decision": decision,
            "value": value,
            "operation": operation,
            "utterance": utterance,
        }
        return updated_memory, trace

    def utilizer_forward(self, memory: dict, question: str) -> tuple[str, dict]:
        """Generate a user profile from memory relevant to the question.

        Returns:
            (user_profile, trace_dict)
        """
        user_facts = memory.get("user_facts", [])
        working_mem = memory.get("working_memory", [])

        prompt = utilizer_instruct.format(
            question=question,
            user_facts=json.dumps(user_facts),
            working_memory=json.dumps(working_mem),
        )

        raw_output = self.generate_text(prompt)

        user_profile = self._extract_profile(raw_output)
        if not user_profile:
            user_profile = raw_output.strip()

        trace = {
            "role": "utilizer",
            "prompt": prompt,
            "raw_output": raw_output,
            "final_profile": user_profile,
        }
        return user_profile, trace

    # --- Batch role-specific forwards ---

    def critic_forward_batch(
        self, turns: list[dict], return_log_probs: bool = False
    ) -> list[tuple[bool, dict]]:
        """Batch critic: assess saliency for multiple turns at once.

        Args:
            turns: list of dicts with 'utterance' and 'date_time' keys.
            return_log_probs: If True, capture log-probs during generation
                and include them in the trace dict as ``old_log_prob``.

        Returns:
            list of (is_salient, trace) tuples.
        """
        prompts = [
            critic_instruct.format(date_time=t["date_time"], user_query=t["utterance"])
            for t in turns
        ]
        if return_log_probs:
            raw_outputs, log_probs = self.generate_text_batch(
                prompts,
                max_new_tokens=self.critic_max_new_tokens,
                return_log_probs=True,
            )
        else:
            raw_outputs = self.generate_text_batch(
                prompts, max_new_tokens=self.critic_max_new_tokens
            )
            log_probs = [None] * len(prompts)

        results = []
        for idx, (prompt, raw_output) in enumerate(zip(prompts, raw_outputs)):
            is_salient = self._parse_saliency(raw_output)
            trace = {"role": "critic", "prompt": prompt, "raw_output": raw_output}
            if return_log_probs:
                trace["old_log_prob"] = log_probs[idx]
            results.append((is_salient, trace))
        return results

    def booster_forward_batch(
        self,
        items: list[tuple[dict, str, str]],
        return_log_probs: bool = False,
    ) -> list[tuple[dict, dict]]:
        """Batch booster: update memory for multiple (memory, utterance, date_time) items.

        Args:
            items: list of (memory_dict, utterance, date_time) tuples.
            return_log_probs: If True, capture log-probs during generation
                and include them in the trace dict as ``old_log_prob``.

        Returns:
            list of (updated_memory, trace) tuples.
        """
        prompts = [
            booster_instruct.format(
                date_time=dt, user_query=utt, memory=json.dumps(mem)
            )
            for mem, utt, dt in items
        ]
        if return_log_probs:
            raw_outputs, log_probs = self.generate_text_batch(
                prompts, return_log_probs=True
            )
        else:
            raw_outputs = self.generate_text_batch(prompts)
            log_probs = [None] * len(prompts)

        results = []
        for idx, ((mem, utt, dt), prompt, raw_output) in enumerate(
            zip(items, prompts, raw_outputs)
        ):
            updated_memory = {k: list(v) for k, v in mem.items()}
            fields = self._extract_booster_fields(raw_output)

            decision = fields.get("decision", "").strip().lower().replace(" ", "_")
            value = fields.get("value", "").strip()
            operation = fields.get("operation", "add").strip().lower()

            if not decision or not value:
                decision = "working_memory"
                value = f"{dt}: {utt}" if dt else utt
                operation = "add"

            target_key = _DECISION_TO_KEY.get(decision)
            if target_key and value:
                self._apply_operation(updated_memory, target_key, value, operation)

            trace = {
                "role": "booster",
                "prompt": prompt,
                "raw_output": raw_output,
                "parsed_fields": fields,
                "decision": decision,
                "value": value,
                "operation": operation,
                "utterance": utt,
            }
            if return_log_probs:
                trace["old_log_prob"] = log_probs[idx]
            results.append((updated_memory, trace))
        return results

    def utilizer_forward_batch(
        self,
        items: list[tuple[dict, str]],
        return_log_probs: bool = False,
    ) -> list[tuple[str, dict]]:
        """Batch utilizer: generate profiles for multiple (memory, question) items.

        Args:
            items: list of (memory_dict, question) tuples.
            return_log_probs: If True, capture log-probs during generation
                and include them in the trace dict as ``old_log_prob``.

        Returns:
            list of (user_profile, trace) tuples.
        """
        prompts = [
            utilizer_instruct.format(
                question=q,
                user_facts=json.dumps(mem.get("user_facts", [])),
                working_memory=json.dumps(mem.get("working_memory", [])),
            )
            for mem, q in items
        ]
        if return_log_probs:
            raw_outputs, log_probs = self.generate_text_batch(
                prompts, return_log_probs=True
            )
        else:
            raw_outputs = self.generate_text_batch(prompts)
            log_probs = [None] * len(prompts)

        results = []
        for idx, ((_mem, _q), prompt, raw_output) in enumerate(
            zip(items, prompts, raw_outputs)
        ):
            user_profile = self._extract_profile(raw_output)
            if not user_profile:
                user_profile = raw_output.strip()

            trace = {
                "role": "utilizer",
                "prompt": prompt,
                "raw_output": raw_output,
                "final_profile": user_profile,
            }
            if return_log_probs:
                trace["old_log_prob"] = log_probs[idx]
            results.append((user_profile, trace))
        return results

    # --- Parsing helpers ---

    @staticmethod
    def _parse_saliency(text: str) -> bool:
        """Parse critic output to determine saliency (True/False).

        Defaults to True (salient) for empty or ambiguous outputs so that
        information is not silently dropped — the booster can still decide
        not to store anything.
        """
        cleaned = text.strip().lower()
        if not cleaned:
            return True
        has_true = "true" in cleaned
        has_false = "false" in cleaned
        if has_true != has_false:
            return has_true
        # Both or neither — check for yes/no
        if re.search(r"\byes\b", cleaned):
            return True
        if re.search(r"\bno\b", cleaned):
            return False
        # Ambiguous — default to salient to avoid losing information
        return True

    @staticmethod
    def _extract_booster_fields(text: str) -> dict:
        """Extract decision/value/operation fields from plaintext LLM output."""
        first_block = re.split(r"\n\s*\n|\n## |\n```", text, maxsplit=1)[0]
        fields = {}
        for key in ("decision", "value", "operation"):
            match = re.search(
                rf"{key}\s*(?:\([^)]*\))?\s*:\s*(.+)", first_block, re.IGNORECASE
            )
            if match:
                raw = match.group(1)
                raw = re.split(
                    r"\s*[;,\n]\s*(?:decision|value|operation)\b",
                    raw,
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )[0]
                fields[key] = raw.strip().rstrip(".").strip('"').strip("*")
        return fields

    @staticmethod
    def _extract_booster_fields_batch(text: str, num_entries: int) -> list[dict]:
        """Extract decision/value/operation fields for multiple numbered entries."""
        lines = text.strip().split("\n")
        entries: list[str] = []
        current: list[str] = []
        for line in lines:
            stripped = line.strip()
            if re.match(r"\d+[\.\)]\s", stripped):
                if current:
                    entries.append(" ".join(current))
                current = [stripped]
            elif current:
                current.append(stripped)
        if current:
            entries.append(" ".join(current))

        results: list[dict] = []
        for i in range(num_entries):
            if i < len(entries):
                fields = SharedLLMAgent._extract_booster_fields(entries[i])
                results.append(fields)
            else:
                results.append({})
        return results

    def booster_forward_chunk_batch(
        self,
        items: list[tuple[dict, list[dict]]],
        return_log_probs: bool = False,
    ) -> list[tuple[dict, dict]]:
        """Batch process multiple multi-utterance booster chunks.

        Args:
            items: list of (memory_dict, chunk_turns) where chunk_turns is
                a list of dicts with 'utterance' and 'date_time' keys.
            return_log_probs: If True, capture log-probs during generation.

        Returns:
            list of (updated_memory, chunk_trace) tuples.
        """
        prompts = []
        for memory_dict, chunk_turns in items:
            user_queries = "\n".join(
                f"{i + 1}. {t['date_time']}: {t['utterance']}"
                for i, t in enumerate(chunk_turns)
            )
            output_template = "\n".join(
                f"{i + 1}. decision: (Your answer). value: (Your answer). operation: (Your answer)."
                for i in range(len(chunk_turns))
            )
            prompt = booster_batch_instruct.format(
                user_queries=user_queries,
                memory=json.dumps(memory_dict),
                output_template=output_template,
            )
            prompts.append(prompt)

        max_chunk_len = max(len(turns) for _, turns in items)
        max_tokens = max(self.max_new_tokens, 64 * max_chunk_len)

        if return_log_probs:
            raw_outputs, log_probs = self.generate_text_batch(
                prompts,
                max_new_tokens=max_tokens,
                return_log_probs=True,
            )
        else:
            raw_outputs = self.generate_text_batch(
                prompts,
                max_new_tokens=max_tokens,
            )
            log_probs = [None] * len(prompts)

        results = []
        for idx, ((memory_dict, chunk_turns), prompt, raw_output) in enumerate(
            zip(items, prompts, raw_outputs)
        ):
            fields_list = self._extract_booster_fields_batch(
                raw_output, len(chunk_turns)
            )
            updated_memory = {k: list(v) for k, v in memory_dict.items()}

            per_turn_details = []
            for _i, (turn, fields) in enumerate(zip(chunk_turns, fields_list)):
                decision = fields.get("decision", "").strip().lower().replace(" ", "_")
                value = fields.get("value", "").strip()
                operation = fields.get("operation", "add").strip().lower()

                if not decision or not value:
                    decision = "working_memory"
                    value = (
                        f"{turn['date_time']}: {turn['utterance']}"
                        if turn["date_time"]
                        else turn["utterance"]
                    )
                    operation = "add"

                target_key = _DECISION_TO_KEY.get(decision)
                if target_key and value:
                    self._apply_operation(updated_memory, target_key, value, operation)

                per_turn_details.append(
                    {
                        "decision": decision,
                        "value": value,
                        "operation": operation,
                        "utterance": turn["utterance"],
                    }
                )

            trace = {
                "role": "booster",
                "prompt": prompt,
                "raw_output": raw_output,
                "per_turn_details": per_turn_details,
                "num_turns": len(chunk_turns),
            }
            if return_log_probs:
                trace["old_log_prob"] = log_probs[idx]

            results.append((updated_memory, trace))

        return results

    @staticmethod
    def _apply_operation(
        memory_dict: dict, target_key: str, value: str, operation: str
    ) -> None:
        """Modify the target memory list in-place.

        For "add": appends the value.
        For "update": finds the most similar existing entry and replaces it,
                      or appends if the list is empty.
        """
        target_list = memory_dict[target_key]

        if operation == "update" and target_list:
            best_idx = 0
            best_score = 0.0
            value_words = set(value.lower().split())
            for i, entry in enumerate(target_list):
                entry_words = set(entry.lower().split())
                if not value_words or not entry_words:
                    continue
                overlap = len(value_words & entry_words) / max(
                    len(value_words | entry_words), 1
                )
                if overlap > best_score:
                    best_score = overlap
                    best_idx = i
            target_list[best_idx] = value
        else:
            target_list.append(value)

    @staticmethod
    def _extract_profile(text: str) -> str:
        """Extract user_profile value from plaintext LLM output."""
        stripped = text.strip()
        match = re.match(r'user_profile\s*:\s*"?(.+)', stripped, re.IGNORECASE)
        if match:
            return SharedLLMAgent._clean_profile(match.group(1).split("\n")[0])
        cleaned = re.sub(r"^#{1,4}\s*\w+:?\s*\n+", "", stripped).strip()
        match = re.match(r'user_profile\s*:\s*"?(.+)', cleaned, re.IGNORECASE)
        if match:
            return SharedLLMAgent._clean_profile(match.group(1).split("\n")[0])
        first_para = re.split(r"\n\s*\n|\n## |\n###|\n```", cleaned, maxsplit=1)[0]
        return SharedLLMAgent._clean_profile(first_para)

    @staticmethod
    def _clean_profile(text: str) -> str:
        """Strip quotes, trailing XML-like tags, and whitespace."""
        text = text.strip().strip('"')
        text = re.split(r'\s*"?\s*<\/?[\w_]+', text, maxsplit=1)[0]
        text = re.sub(r'\s*"?\s*\/[\w_]+>?\s*$', "", text)
        return text.strip().rstrip('"')
