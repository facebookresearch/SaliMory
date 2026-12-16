# LoCoMo-P13n

**LoCoMo-P13n** is a personalization extension of the
[LoCoMo](https://github.com/snap-research/locomo) benchmark for long-term
conversational memory. It adds two new question categories —
**recommendation** and **implicit personalization** — that cannot be answered
by recalling conversation content alone: the agent must use what it remembers
about the user (facts, preferences, and ongoing context) to produce a
personalized response.

Existing memory benchmarks such as LoCoMo and LongMemEval primarily test
whether an agent can *retrieve* past information. LoCoMo-P13n additionally
tests whether an agent can *use* memory the way a good assistant should —
e.g., recommending an activity the user would enjoy after a long day, given
their hobbies and constraints mentioned across earlier sessions, without the
user ever stating the request in those terms.

LoCoMo-P13n was introduced in
[SaliMory: Orchestrating Cognitive Memory for Conversational Agents](https://arxiv.org/abs/2606.04120).

## Files

- **`training_format_data_p13n_recomm_convid.json`** — **the dataset used in
  the paper.** 2,637 episodes in training format (see below). Start here.
- `training_format_data_p13n_recomm.json` — the same training episodes
  exported without conversation IDs.
- `locomo10_recommqa_saliency_fpn_labeled.json` — a raw, conversation-level
  variant: the full LoCoMo conversations with per-turn saliency and memory-type
  (fact / preference / working-memory) labels, QA pairs, and user-memory
  annotations.
- `reformatted_data_user_oriented.json` — a raw, user-oriented variant of the
  above, organized per user with their fact, preference, and working-memory
  annotations.

The raw variants are provided for readers who want to explore the underlying
conversations and annotations or build their own episode format.

## What is in the data

Each example in the paper dataset is an **episode**: one target user, the
sessions of their multi-session conversation history that contain the evidence
for the question, a question–answer pair, and annotations describing what is
worth remembering.

The dataset keeps LoCoMo's original four QA categories and adds our two
personalization categories (Category 5, adversarial/unanswerable, is excluded
following prior work):

| Category | Type | # QA pairs | Share |
|---|---|---:|---:|
| 1 | Multi-hop | 282 | 10.7% |
| 2 | Temporal | 321 | 12.2% |
| 3 | Open-domain | 96 | 3.6% |
| 4 | Single-hop | 830 | 31.5% |
| 6 | **Recommendation** † | 603 | 22.9% |
| 7 | **Implicit personalization** † | 505 | 19.2% |
| | **Total** | **2,637** | |

† Our contributed annotations. The two personalization categories contribute
1,108 QA pairs, 42% of the dataset.

Example personalization questions:

- *Recommendation (Cat. 6):* "What can Melanie do after a long day?" →
  "She can do some painting to relax, express her feelings and be creative."
- *Implicit personalization (Cat. 7):* "What techniques can Melanie use to
  improve her paintings?" → an answer tailored to her painting hobby and
  experience level, inferred from earlier sessions.

## How the data was curated

1. **Base conversations.** We start from LoCoMo's long, multi-session
   conversations, which span natural temporal gaps between sessions.
2. **Semi-automatic generation.** The personalization QA pairs (Cat. 6–7)
   were generated with Llama-3.2-70B following a 4-step strategy:
   (1) extract relevant information about the user from the conversations,
   (2) identify conversation reference points (evidence turns),
   (3) aggregate related information across sessions, and
   (4) compose questions that — rather than directly querying conversation
   content — use the extracted signals to elicit a personalized or
   recommended response.
3. **Manual review.** A linguistic expert with a data-science background
   manually reviewed the generated LoCoMo-P13n data.
4. **Memory annotations.** Every turn in the conversation history is labeled
   for **saliency** (worth remembering or not) and classified into one of
   four memory types — `fact`, `preference`, `working_memory`, or `na` —
   each with a short natural-language justification
   (`classification_reason`). Each episode also carries a `user_memory`
   summary split into `user_fact` and `user_preference` lists.

## Statistics

| Statistic | Value |
|---|---:|
| Episodes (QA pairs) | 2,637 |
| Conversations / speakers | 10 / 18 |
| Original LoCoMo QA (Cat. 1–4) | 1,529 |
| P13n extension QA (Cat. 6–7) | 1,108 |
| Train / eval / test split | 60 / 20 / 20% |
| Conversation turns (history) | 50,579 |
| Avg. history turns per episode | 19.2 |
| Salient turns | 17,051 (33.7%) |
| Avg. question length | 10.7 words |
| Avg. answer length | 11.2 words |

Turn-level memory-type distribution over the 50,579 history turns:
`na` 30,500 (60.3%), `working_memory` 12,407 (24.5%),
`preference` 4,413 (8.7%), `fact` 3,259 (6.4%).

## File format

The paper dataset is a single JSON list of episodes:

```json
{
  "user": "Melanie",
  "conv_id": "conv-26",
  "conversation": {
    "session_1": [
      {
        "speaker": "Melanie",
        "dia_id": "D1:2",
        "text": "Hey Caroline! Good to see you! ...",
        "saliency": false,
        "fpn_classification": "na",
        "classification_reason": "The query is a casual greeting ...",
        "session_date_time": "1:56 pm on 8 May, 2023"
      }
    ],
    "session_5": [ "..." ]
  },
  "qa": {
    "question": "What can Melanie do after a long day?",
    "answer": "She can do some painting to relax, ...",
    "evidence": "['D1:16', 'D5:4', 'D5:6']",
    "category": 6
  },
  "user_memory": {
    "user_fact": ["plays violin", "..."],
    "user_preference": ["I love painting as a way to express feelings, ..."]
  },
  "immediate_conversation": [
    {"Caroline": "Since we last spoke, some big things have happened. ..."},
    {"Melanie": "Wow, Caroline, sounds like the parade was an awesome experience! ..."}
  ]
}
```

Field notes:

- `conversation` contains the sessions that hold the QA evidence turns
  (referenced by `dia_id`, e.g. `D5:4` = session 5, turn 4), with turns from
  the target user. `qa.evidence` lists the supporting `dia_id`s.
- `immediate_conversation` gives the most recent exchange (both speakers)
  leading into the question, as `{speaker: text}` turns.
- `saliency` and `fpn_classification` are per-turn memory annotations;
  `classification_reason` explains each label.
- `user_memory` is a reference summary of the user's facts and preferences,
  useful as supervision or for analysis; it is not required at inference time.

## Usage

The paper dataset is in the training format consumed by this repository:

```bash
python train.py --data-path data/training_format_data_p13n_recomm_convid.json ...
```

See the main [README](../README.md) for training instructions.

## License and citation

LoCoMo-P13n is released under CC BY-NC 4.0, consistent with this repository.
The underlying conversations come from LoCoMo; please also respect the
original dataset's terms.

If you use LoCoMo-P13n, please cite SaliMory and the original LoCoMo paper:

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

@inproceedings{maharana2024evaluating,
  title     = {Evaluating Very Long-Term Conversational Memory of LLM Agents},
  author    = {Maharana, Adyasha and Lee, Dong-Ho and Tulyakov, Sergey and Bansal, Mohit and Barbieri, Francesco and Fang, Yuwei},
  booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2024}
}
```
