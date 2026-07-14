# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""OpenAI-compatible async client for the frozen response generator and judges.

The frozen large LLM (response generation) and all LLM-as-a-judge calls go
through any OpenAI-compatible chat-completions endpoint — a local vLLM / SGLang /
TGI server, or a hosted service. This module owns a single module-level
``AsyncOpenAI`` client (repointed via :func:`init_llm_client`) so every judge and
generation helper picks up the configured endpoint at call time.

Structured (JSON) outputs are requested with vLLM-style guided decoding
(``extra_body={"guided_json": <schema>}``) so the judge parsers receive
schema-conformant JSON. Set :func:`set_guided_json` to ``False`` for endpoints
that do not support guided decoding.
"""

import asyncio
import json
import logging
from typing import Dict, List, Optional, Union

import tenacity
from openai import AsyncOpenAI

_logger = logging.getLogger(__name__)

# Sensible open-source defaults: a locally hosted vLLM server. ``api_key`` is a
# placeholder ("EMPTY") — vLLM ignores it — so no secret ever lives in source.
DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_API_KEY = "EMPTY"
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_TIMEOUT_SEC = 300

# Whether to request guided-JSON decoding (vLLM extension). Disable for strict
# OpenAI endpoints that reject the ``guided_json`` extra body field.
_use_guided_json = True

# Fail-fast guard: a bad/unreachable endpoint makes every completion fail, and
# ``try_catch_completion`` swallows those into "error!" strings that downstream
# parsers turn into floor rewards — so training silently runs with no learning
# signal. Trip after a short run of consecutive failures so a misconfigured
# endpoint aborts the job within the first judge batch instead of after hours of
# wasted GPU time. The counter resets on any success, so transient flakiness
# (which tenacity already retries) does not trip it.
_consecutive_api_failures = 0
_MAX_CONSECUTIVE_API_FAILURES = 8


class LLMAPIError(RuntimeError):
    """Raised when the LLM endpoint returns many consecutive failures."""


def _create_client(
    api_key: str, base_url: str, timeout_sec: int = DEFAULT_TIMEOUT_SEC
) -> AsyncOpenAI:
    # max_retries=0: tenacity in completion() owns retry/backoff so we don't
    # stack two retry layers.
    return AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=float(timeout_sec),
        max_retries=0,
    )


# Module-level client. Repointed by init_llm_client() in each worker process.
client: AsyncOpenAI = _create_client(DEFAULT_API_KEY, DEFAULT_BASE_URL)


def init_llm_client(
    api_key: str = DEFAULT_API_KEY,
    base_url: str = DEFAULT_BASE_URL,
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
    use_guided_json: bool = True,
) -> None:
    """(Re)initialize the module-level OpenAI-compatible client from config.

    Every judge/generation helper references the module-level ``client`` at call
    time, so reassigning it here repoints all subsequent calls. Call once per
    process (e.g. in ``worker_main``) before any rollout/reward computation.
    """
    global client, _use_guided_json
    client = _create_client(api_key, base_url, timeout_sec)
    _use_guided_json = use_guided_json


def set_guided_json(enabled: bool) -> None:
    """Toggle guided-JSON decoding (vLLM extension) for structured outputs."""
    global _use_guided_json
    _use_guided_json = enabled


def _check_api_health(results: List[str]) -> None:
    """Abort fast on a run of consecutive API errors (e.g. bad endpoint/key)."""
    global _consecutive_api_failures
    for r in results:
        if isinstance(r, str) and r.startswith("error!"):
            _consecutive_api_failures += 1
            if _consecutive_api_failures >= _MAX_CONSECUTIVE_API_FAILURES:
                raise LLMAPIError(
                    f"{_consecutive_api_failures} consecutive LLM API failures — "
                    "check the endpoint (--api-base-url), model name, and API key "
                    f"(--api-key). Last error: {r[:200]}"
                )
        else:
            _consecutive_api_failures = 0


@tenacity.retry(
    wait=tenacity.wait_exponential(multiplier=1, min=2, max=10),
    stop=tenacity.stop_after_attempt(50),
)
async def completion(
    prompt: str,
    model: str = DEFAULT_MODEL,
    json_schema: Optional[str] = None,
    max_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
) -> str:
    """Return a single chat completion from the configured endpoint.

    :param prompt: The user prompt.
    :param model: Model name served by the endpoint.
    :param json_schema: Optional JSON-schema string for guided decoding.
    :param max_tokens: Maximum number of tokens to generate.
    :param temperature: Sampling temperature.
    :param top_p: Nucleus sampling top-p.
    :param repetition_penalty: Repetition penalty (vLLM extension).
    :return: The completion text.
    """
    extra_body: dict = {}
    if json_schema and _use_guided_json:
        try:
            extra_body["guided_json"] = json.loads(json_schema)
        except (json.JSONDecodeError, TypeError):
            _logger.warning("Invalid json_schema; sending request without guided JSON")
    if repetition_penalty and repetition_penalty != 1.0:
        extra_body["repetition_penalty"] = repetition_penalty

    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        extra_body=extra_body or None,
    )
    content = response.choices[0].message.content or ""
    return content.strip()


async def batch_completion(
    prompts: Dict[str, Union[List[str], str]],
    max_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    batch_size: int = 32,
) -> List[str]:
    """Run a list of task prompts concurrently and return their completions.

    :param prompts: Dict with keys ``Task`` (list of prompt strings),
        ``Task_model`` (model name), and ``Task_json_schema`` (optional schema).
    :param max_tokens: Maximum tokens per completion.
    :param temperature: Sampling temperature.
    :param top_p: Nucleus sampling top-p.
    :param repetition_penalty: Repetition penalty (vLLM extension).
    :param batch_size: Number of concurrent requests per wave.
    :return: List of completion strings (failures become ``"error! ..."``).
    """

    async def try_catch_completion(
        prompt: str, model: str, json_schema: Optional[str]
    ) -> str:
        try:
            return await completion(
                prompt=prompt,
                model=model,
                json_schema=json_schema,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
        except Exception as e:
            return f"error! {e}"

    task_prompts = prompts.get("Task", [])
    model = prompts.get("Task_model", DEFAULT_MODEL)
    schema = prompts.get("Task_json_schema")

    task_results: List[str] = []
    total = len(task_prompts)
    for i in range(0, total, batch_size):
        task_batch = task_prompts[i : i + batch_size]
        print(
            f"  LLM API: processing {i + 1}-{min(i + batch_size, total)}/{total}...",
            flush=True,
        )
        task_batch_results = await asyncio.gather(
            *[
                try_catch_completion(task_prompt, model, schema)
                for task_prompt in task_batch
            ]
        )
        task_results.extend(task_batch_results)
        _check_api_health(task_batch_results)

    return task_results
