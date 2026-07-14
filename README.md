# SaliMory

**Sali**ency + Me**mory** — an open-source reinforcement-learning trainer that
teaches a small LLM to build and use per-user memories across multi-turn
conversations, so that a larger frozen LLM can produce personalized responses.

A single trainable "shared agent" plays three roles: a **critic** decides which
utterances are worth remembering, a **booster** writes memories, and a
**utilizer** summarizes memories into a user profile. A frozen large LLM then
answers the question using that profile. The whole pipeline is optimized with
PPO or GRPO, where the reward comes from LLM-as-a-judge evaluations.

## Overview

```
User conversation (multi-turn)
        │
        ▼
   Critic  ── "worth remembering?" ──▶ salient turns
        │
        ▼
   Booster ── writes ──▶ Memory store {user_facts, user_preference, working_memory}
        │
        ▼
   Utilizer ── summarizes ──▶ user_profile
        │
        ▼
   Frozen large LLM ── answers using user_profile + conversation ──▶ response
        │
        ▼
   LLM judges ── score accuracy / personalization / memory / utilization ──▶ reward
```

All three roles share **one** trainable model. The frozen response generator and
the judges are large models accessed through any **OpenAI-compatible API**
endpoint (e.g. a local [vLLM](https://github.com/vllm-project/vllm) server, or a
hosted service). The trainable agent is loaded and fine-tuned locally with
[HuggingFace Transformers](https://github.com/huggingface/transformers).

### Reward (3 levels)

- **L1 — Response quality** (dominant, multiplicative): `accuracy * (1 + w * personalization)`.
- **L2 — Memory quality** (asymmetric): `factuality * (1 - vague_rate)`, penalizing bad memories more than it rewards good ones.
- **L3 — Utilization + Critic**: profile usefulness plus a recall-weighted saliency score (from ground-truth labels when available, otherwise an LLM judge).

### Training strategies

- **PPO**: single rollout per episode with an EMA reward baseline.
- **GRPO**: G independent rollouts per episode with group-normalized advantages, plus an optional reward-decomposed contrastive (DPO-style) loss for the booster and utilizer.

## Project structure

```
SaliMory-Open/
├── config.py               # All command-line arguments and defaults
├── train.py                # Main entry point: training loop, rollout, reward, eval, test
├── requirements.txt        # Open-source dependencies
│
├── scripts/
│   ├── serve_judge_vllm.sh # Launch a local OpenAI-compatible judge/generator server (vLLM)
│   ├── run_train.sh        # Example full training run
│   └── run_smoke_test.sh   # Minimal end-to-end run on the sample dataset
│
├── data/
│   └── sample_episodes.json # Tiny synthetic dataset in the training format
│
└── utils/
    ├── llm_api.py          # OpenAI-compatible async client (frozen generation + judges)
    ├── utils.py            # Response generation, LLM judges, reference/policy log-prob & KL math
    ├── shared_llm_agent.py # The trainable LLM (critic / booster / utilizer roles)
    ├── memory.py           # Memory store data structure
    ├── rewards.py          # 3-level reward calculator
    ├── prompts.py          # Prompt templates and JSON schemas for roles and judges
    ├── training_strategy.py # PPO and GRPO update steps
    ├── training_logger.py  # TensorBoard + JSON logging
    ├── io_process.py       # Local JSON / CSV I/O
    ├── io_process_torch.py # Local checkpoint save / load
    ├── checkpoint.py       # Full training-state checkpointing and resume
    └── tests/              # Unit tests
```

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies (all open-source):
- `torch >= 2.1`, `transformers >= 4.44`, `accelerate >= 0.30`
- `bitsandbytes >= 0.43` (8-bit AdamW optimizer)
- `openai >= 1.40` (client for the frozen generation / judge endpoint)
- `tenacity`, `tqdm`, `tensorboard`, `huggingface_hub`

To self-host the frozen generation / judge model on your own GPU, also install
`vllm` (optional).

## Usage

### 1. Start an OpenAI-compatible endpoint for the frozen model + judges

Any OpenAI-compatible server works. To host one locally with vLLM:

```bash
bash scripts/serve_judge_vllm.sh   # serves e.g. Qwen/Qwen2.5-7B-Instruct on :8000
```

This exposes `http://localhost:8000/v1`. Use a larger, stronger model for the
best reward quality.

### 2. Run training

```bash
python train.py \
    --agent-model-path meta-llama/Llama-3.2-1B-Instruct \
    --data-path data/sample_episodes.json \
    --api-base-url http://localhost:8000/v1 \
    --api-key EMPTY \
    --generation-model Qwen/Qwen2.5-7B-Instruct \
    --judge-model Qwen/Qwen2.5-7B-Instruct \
    --training-strategy ppo \
    --num-epochs 3 \
    --output-dir runs
```

Switch to GRPO with the contrastive loss:

```bash
python train.py --training-strategy grpo --grpo-group-size 3 \
    --enable-contrastive-loss  ...
```

Run `python train.py --help` for the full list of arguments (reward weights,
KL/clip settings, batch sizes, multi-GPU, checkpointing, etc.).

### Quick smoke test

```bash
bash scripts/run_smoke_test.sh
```

Runs a single short PPO step (and a GRPO step) on the sample dataset to verify
that rollout, reward computation, the policy update, evaluation, and testing all
work end-to-end.

## Data format

Training data is a JSON list. Each entry is a multi-session conversation with a
QA pair:

```json
{
  "conversation": {
    "session_1": [{"speaker": "User", "text": "...", "saliency": true}],
    "session_1_date_time": "2026-03-08 13:05:00"
  },
  "qa": {"question": "...", "answer": "...", "category": 6},
  "user_memory": {},
  "immediate_conversation": [{"speaker": "User", "text": "..."}]
}
```

`saliency` labels are optional; when absent, the critic reward falls back to an
LLM saliency judge (see `--saliency-judge-mode`). See
`data/sample_episodes.json` for a complete example.

## Citation

If you use SaliMory in your research, please cite our paper:
https://arxiv.org/abs/2606.04120

```bibtex
@misc{zhang2026salimory,
  title         = {SaliMory: Orchestrating Cognitive Memory for Conversational Agents},
  author        = {Zhang, Kai and Zhang, Xinyuan and Jiang, Hongda and Kuo, Shiun-Zu and Yun, Hyokun and Ahmed, Ejaz and Oraby, Shereen and Li, Ziyun and Sharma, Sanat and Lee, Ann and Aly, Ahmed A. and Kumar, Anuj and Hamid, Raffay and Dong, Xin Luna},
  year          = {2026},
  eprint        = {2606.04120},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2606.04120},
  url           = {https://arxiv.org/abs/2606.04120}
}

## License

SaliMory-Open is licensed under CC BY-NC 4.0. See the [LICENSE](LICENSE) file.
