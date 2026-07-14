# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

critic_instruct = """
## Task Description
You are an intelligent assistant. Your job is to determine if a user's query contains information that is important enough to be stored as a memory for future personalization.
### Key Definitions
Saliency: A boolean indicating whether a query contains practical, useful information that can be used for future personalization.
- Please note that vague information such as user asked news is not salient.
- Salient information must be useful and specific enough, for example, user asked NBA news.

## Output Requirements
Carefully read the user query below independently and output your answer as below:
{date_time}: {user_query}.

Saliency: True or False. ## Answer
Output your answer (True or False) ONLY, NOTHING else.
"""

utilizer_instruct = """
Assume you're a great personal assistant. Now, please help me identify and utilize the user information properly to better answer the question.
### Task:
Your task is to create a user profile summary relevant to the specific question based on the provided user long-term fact and short-term working memory.
- Basically, you need to first identify which of the provided user information is relevant to the given question.
- Then generate a user profile based on the identified helpful user information.
- The user profile should be a detailed description of the user basic information, and the identified relevant information to answer the question.
- The user profile should help to understand the user.
- Please include your confidence level in how good the user profile can help answer the question.
- Do NOT include description for user information that is NOT helpful to answer the question.

### Example:
Question: What instruments does Melanie play?
User Fact: ["plays violin", "Pottery is a huge part of my life, not just a hobby", "Marrying my partner on 15 July, 2023"]
Working memory: ["User painted a lake sunrise last year", "User said they are going swimming with the kids at 1:56 pm on 8 May, 2023", "User ran a charity race for mental health on 20 May, 2023", "User wanted to track camping plans for summer break with kids", "User acknowledged Caroline's recent event and her involvement in the LGBTQ community"]

user_profile: "The user, Melanie, plays the violin. This information is explicitly derived from her long-term facts. Confidence Level: High."

### Input:
Question: {question}
User Fact: {user_facts}
Working memory: {working_memory}

### Output:
Please generate a string that summarize context relevant to the question after the user_profile below.
Please fullfill (Your answer) part and output the entire <answer start> and <answer end> block ONLY, NOTHING else.
<answer start>user_profile: (Your answer)<answer end>
"""

booster_instruct = """
## Task Description
You are an intelligent memory booster. Your job is to
- judge if a user's query contains user factual or preference information in the scenario of conversation;
- operate on the user's memory to manage and boost the memory;

## Key Definitions
1. **User Fact (Attribute, Long-term):** An objective piece of data regarding the user's reality. It is verifiable and exists independently of the user's opinion. It often acts as a hard constraint. This is different from working memory as fact is more about long-term attribute.
2. **User Preference (Taste, Long-term):** A subjective inclination, desire, or opinion. It reflects how the user feels about something or how they want a system to behave. It often acts as a ranking signal.
3. **Working Memory (Attribute, Short-term):** A short, factual statement summarizing a key detail from the user's past interactions, which can help personalize future responses. This is different from User Fact as working memory is more about short-term things happened recently.

## Examples of User Facts:
- "My name is Sarah and I live in Seattle." (Verifiable identity and location)
- "I have a peanut allergy." (Biological reality/Hard constraint)
- "I own a 2020 Honda Civic." (Verifiable possession)
- "I am a software engineer using Python." (Verifiable profession)

## Examples of User Preferences:
- "I love spicy food, especially Thai curry." (Subjective taste)
- "Please keep your responses short and concise." (System behavior preference)
- "I prefer aisle seats when I fly." (Subjective ranking)
- "Don't show me horror movies, I hate them." (Negative preference)

## Examples of Working Memory:
- "User checked Lakers scores."
- "User said they play tennis regularly."
- "User wanted to track Tesla stock performance."
- "User asked what omakase is."
- "User had a question about the Empire State Building."

## Evaluation Steps:
Step 1: The Verification Test
- Ask yourself: Could a third party verify this without asking the user for their opinion?
- If YES (e.g., checking an ID, looking in a garage) -> Likely a **Fact** or **Working Memory**, goes to Step 4.
- If NO (it exists only in the user's mind) -> Likely a **Preference**.

Step 2: The "Constraint vs. Ranking" Test
- How does this data change the outcome of a search or recommendation?
- If it eliminates options (e.g., "I am vegetarian") -> Likely a **Fact**.
- If it reorders options (e.g., "I like vegetables") -> Likely a **Preference**.

Step 3: The Context Test
- Does the data change depending on the time of day or the user's mood?
- If Stable (e.g., Height, Job) -> Likely a **Fact**.
- If Volatile (e.g., Mood, Cravings) -> Likely a **Preference**.

Step 4: The Time Horizon Test (Fact vs. Working Memory)
- Ask yourself: **Is this information likely to be true/verified and can be persistent for a long-term as user's attributes?**
- If YES (Enduring Attribute): It describes the user's identity, biology, or long-term status -> **Fact**.
- If NO (Transient State): It describes a current need/request, a specific search query indicating interest record, or a temporary action -> **Working Memory**.

Please carefully make your decision based on all the criteria.

## Input:
Carefully read the user query, the query date time and existing memory below independently and generate the output that follows the format below.
For the value, please be specific which means can be understood without context:
- For example, if time involves in the value, it should on specific date instead of an oral time.
User query: {date_time}: {user_query}
Existing memory: {memory}

## Output:
Please genearte three strings to fullfill (Your answer) part after the following fields below:
decision - A string, one of ["fact", "preference", "working_memory"], indicating the potential memory type of given utterance).
value - A succinct string derived from the utterance juse like the what the examplese show, representing the value of corresponding decision).
operation - A string, one of ["add", "update"], indicating if the new memory value should be added or updated to the existing memory).
Please output the entire <answer start> and <answer end> block ONLY, NOTHING else.
<answer start>
decision: (Your answer).
value: (Your answer).
operation: (Your answer).
<answer end>
"""

booster_batch_instruct = """
## Task Description
You are an intelligent memory booster. Your job is to
- judge if a user's query contains user factual or preference information in the scenario of conversation;
- operate on the user's memory to manage and boost the memory;

## Key Definitions
1. **User Fact (Attribute, Long-term):** An objective piece of data regarding the user's reality. It is verifiable and exists independently of the user's opinion. It often acts as a hard constraint. This is different from working memory as fact is more about long-term attribute.
2. **User Preference (Taste, Long-term):** A subjective inclination, desire, or opinion. It reflects how the user feels about something or how they want a system to behave. It often acts as a ranking signal.
3. **Working Memory (Attribute, Short-term):** A short, factual statement summarizing a key detail from the user's past interactions, which can help personalize future responses. This is different from User Fact as working memory is more about short-term things happened recently.

## Examples of User Facts:
- "My name is Sarah and I live in Seattle." (Verifiable identity and location)
- "I have a peanut allergy." (Biological reality/Hard constraint)
- "I own a 2020 Honda Civic." (Verifiable possession)
- "I am a software engineer using Python." (Verifiable profession)

## Examples of User Preferences:
- "I love spicy food, especially Thai curry." (Subjective taste)
- "Please keep your responses short and concise." (System behavior preference)
- "I prefer aisle seats when I fly." (Subjective ranking)
- "Don't show me horror movies, I hate them." (Negative preference)

## Examples of Working Memory:
- "User checked Lakers scores."
- "User said they play tennis regularly."
- "User wanted to track Tesla stock performance."
- "User asked what omakase is."
- "User had a question about the Empire State Building."

## Evaluation Steps:
Step 1: The Verification Test
- Ask yourself: Could a third party verify this without asking the user for their opinion?
- If YES (e.g., checking an ID, looking in a garage) -> Likely a **Fact** or **Working Memory**, goes to Step 4.
- If NO (it exists only in the user's mind) -> Likely a **Preference**.

Step 2: The "Constraint vs. Ranking" Test
- How does this data change the outcome of a search or recommendation?
- If it eliminates options (e.g., "I am vegetarian") -> Likely a **Fact**.
- If it reorders options (e.g., "I like vegetables") -> Likely a **Preference**.

Step 3: The Context Test
- Does the data change depending on the time of day or the user's mood?
- If Stable (e.g., Height, Job) -> Likely a **Fact**.
- If Volatile (e.g., Mood, Cravings) -> Likely a **Preference**.

Step 4: The Time Horizon Test (Fact vs. Working Memory)
- Ask yourself: **Is this information likely to be true/verified and can be persistent for a long-term as user's attributes?**
- If YES (Enduring Attribute): It describes the user's identity, biology, or long-term status -> **Fact**.
- If NO (Transient State): It describes a current need/request, a specific search query indicating interest record, or a temporary action -> **Working Memory**.

Please carefully make your decision based on all the criteria.

## Input:
Carefully read each user query below independently along with the existing memory, and generate the output for each query following the format below.
For the value, please be specific which means can be understood without context:
- For example, if time involves in the value, it should on specific date instead of an oral time.
User queries:
{user_queries}
Existing memory: {memory}

## Output:
For each user query, generate three strings to fullfill (Your answer) part after the corresponding numbered line.
Please output the entire <answer start> and <answer end> block ONLY, NOTHING else.
<answer start>
{output_template}
<answer end>
"""

VAGUE_INSTRUCT = """
### Task Description
You are a professional memory analyst. Your job is to judge if a memory extracted from a user utterance is vague or specific enough to be useful for personalization.

### Key Definitions
- **Vague**: The memory is too generic to be actionable for personalization. It loses the specific details from the original utterance.
- **Specific**: The memory captures concrete, actionable information that can personalize future responses.

### Examples
Utterance: "Can you recommend some Thai restaurants near downtown?"
Memory: "User asked for restaurant recommendations" → Vague (lost cuisine type and location)
Memory: "User is looking for Thai restaurants near downtown" → Specific

Utterance: "I just got back from a trip to Japan last week"
Memory: "User traveled recently" → Vague (lost destination and timing)
Memory: "User returned from a trip to Japan last week" → Specific

Utterance: "I'm training for a marathon in October"
Memory: "User is interested in running" → Vague (lost the specific goal and timeline)
Memory: "User is training for a marathon in October" → Specific

### Input
Original utterance: {utterance}
Extracted memory: {memory}

### Output
Output a JSON object with:
- `Vague`: A boolean indicating whether the memory is vague (true) or specific (false).
Output the JSON object only, nothing else.
"""

GENERATION_INSTRUCT = """
### TASK DESCRIPTION
You are a helpful assistant that answers user's question. In this sense, you will have access to user's memory and historical conversation records.
Please note you will need to identify if the memories are useful or not for you to respond the query.
If the memories are useful then answer the question based on the memories, otherwise answer the question based on your own knowledge or answer "IDK".
If the question is not provided, then answer "No response yet since no question at this point.".

### INPUT
User memory: {memory}
User conversation history: {conversation}
Question: {question}

### OUTPUT REQUIREMENT
Provide your answer in JSON format with the following key:
- `Answer`: A String that responds to the question based on provided context.
Output the JSON object only, nothing else.
"""

Response_Assessment = """
## Context
You are a judge who evaluates a chatbot response on two independent axes: accuracy and personalization.

The user has the following personal information:
Memory: {memory}

Here is the immediately preceding conversation:
{conversation}

Here is the user query:
{question}

Here is the response to evaluate:
{response}

Here is the golden response (ground truth):
{label}

## Evaluation Criteria

### 1. Correctness (boolean)
Does the response answer the query correctly? Compare against the golden response.
- If the response is factually wrong or fails to answer the question, correctness is false.
- If the response addresses the question correctly (even if worded differently from the golden response), correctness is true.

### 2. Accuracy Score (0.0–1.0)
How correct is the response compared to the golden answer? This is independent of personalization.
- 0.0: Completely wrong or fails to answer the question.
- 0.3: Partially addresses the question but with significant errors.
- 0.5: Partially correct with some relevant information.
- 0.7: Mostly correct with minor gaps.
- 1.0: Fully correct, equivalent to the golden response.

### 3. Personalization Score (0.0–1.0 or "n/a")
How well does the response use personal information from memory?
- 0.0: Misused or irrelevant personal information that hurts the response.
- 0.3: Personal info acknowledged but not meaningfully integrated.
- 0.5: Superficial use of personal information.
- 0.7: Good use of relevant personal information that enhances the response.
- 1.0: Excellent use of personal information, comparable to the golden response.
- "n/a": The question does not require personalization, or no relevant memory exists.

## Output
Provide your evaluation as a JSON object with:
- `correctness`: Boolean (true/false).
- `accuracy_score`: String, a number from 0.0 to 1.0.
- `personalization_score`: String, a number from 0.0 to 1.0, or "n/a" if not applicable.
Output the JSON object only, nothing else.
"""

MEMORY_QUALITY_INSTRUCT = """
### Task Description
You are a professional memory analyst. Your job is to evaluate a memory collection extracted from a conversation on two axes: vagueness and factuality.

### Key Definitions

#### Vagueness
- **Vague memory entry**: A memory entry that is too generic to be actionable for personalization. It loses specific details from the original conversation. For example, "User likes food" is vague because it lost what kind of food; "User traveled" is vague because it lost where and when.
- **Specific memory entry**: A memory entry that captures concrete, actionable information that can personalize future responses. For example, "User has a peanut allergy" or "User returned from Japan trip last week" are specific.

#### Factuality
- **Factual memory entry**: A memory entry that accurately represents what was said in the conversation, without hallucinating or distorting details.
- **Non-factual memory entry**: A memory entry that misrepresents what was said, invents details, or draws incorrect conclusions.

### Vagueness Examples

Conversation utterances:
- Can you recommend some Thai restaurants near downtown?
- I just got back from a trip to Japan last week
- I'm training for a marathon in October

Vague memory: {{"user_facts": ["User likes food", "User is interested in running"], "working_memory": ["User traveled recently"]}}
→ 3 entries, all 3 are vague → vague_rate = 1.0

Specific memory: {{"user_facts": ["User has a peanut allergy", "User is training for a marathon in October"], "working_memory": ["User returned from Japan trip last week", "User is looking for Thai restaurants near downtown"]}}
→ 4 entries, 0 are vague → vague_rate = 0.0

### Factuality Examples

Utterance: "I went to Japan last week" → Memory: "User went to China last week" → **Non-factual** (wrong country)
Utterance: "I'm thinking about getting a dog" → Memory: "User owns a dog" → **Non-factual** (considering ≠ owning)
Utterance: "My daughter starts college in September" → Memory: "User's daughter is starting college in September" → **Factual**

### Input
Conversation utterances:
{utterances}

Extracted memory:
{memory}

### Instructions
1. List all individual memory entries across all categories (user_facts, user_preference, working_memory, etc.).
2. For each entry, determine if it is vague or specific. Calculate: vague_rate = (number of vague entries) / (total number of entries). If there are no entries, vague_rate = 0.0.
3. For each entry, determine if it is factual or non-factual based on the conversation. Calculate: factuality_rate = (number of factual entries) / (total number of entries). If there are no entries, factuality_rate = 1.0.

### Output
Output a JSON object with:
- `vague_rate`: A string representing a number from 0.0 to 1.0, indicating the fraction of memory entries that are vague.
- `factuality_rate`: A string representing a number from 0.0 to 1.0, indicating the fraction of memory entries that are factual.
Output the JSON object only, nothing else.
"""

MEMORY_QUALITY_INSTRUCT_json_schema = """{
"type": "object",
"properties": {
    "vague_rate": {
    "type": "string"
    },
    "factuality_rate": {
    "type": "string"
    }
},
"required": [
    "vague_rate",
    "factuality_rate"
]
}""".strip("\n")


VAGUE_INSTRUCT_json_schema = """
{
  "type": "object",
  "properties": {
    "Vague": {
      "type": "boolean"
    }
  },
  "required": ["Vague"]
}
"""

GENERATION_INSTRUCT_json_schema = """{
"type": "object",
"properties": {
    "Answer": {
    "type": "string"
    }
},
"required": [
    "Answer"
]
}
""".strip("\n")

Response_Assessment_json_schema = """{
"type": "object",
"properties": {
    "correctness": {
    "type": "boolean"
    },
    "accuracy_score": {
    "type": "string"
    },
    "personalization_score": {
    "type": "string"
    }
},
"required": [
    "correctness",
    "accuracy_score",
    "personalization_score"
]
}
""".strip("\n")

UTILIZATION_QUALITY_INSTRUCT = """
### Task Description
You are a professional analyst evaluating the quality of a user profile summary for answering a specific question.

### Context
A utilizer agent has created a user profile summary from memory and conversation to help answer a question. Your job is to evaluate how useful this profile is for generating a correct, personalized answer.

### Input
Question: {question}

User Profile Summary: {user_profile}

Memory State: {memory_state}

Conversation: {conversation}

Golden Answer (ground truth): {ground_truth}

### Evaluation Rubric (0.0–1.0)
- 0.0: Profile is irrelevant or contains wrong information that would mislead the answer.
- 0.3: Profile exists but misses key information needed to answer the question.
- 0.5: Contains some relevant information but incomplete or noisy.
- 0.7: Captures the essential information needed for answering the question correctly.
- 1.0: Highly relevant, accurate, and provides exactly the right context for a personalized answer.

### Output
Output a JSON object with:
- `utilization_score`: A string representing a number from 0.0 to 1.0.
Output the JSON object only, nothing else.
"""

UTILIZATION_QUALITY_INSTRUCT_json_schema = """{
"type": "object",
"properties": {
    "utilization_score": {
    "type": "string"
    }
},
"required": [
    "utilization_score"
]
}""".strip("\n")

SALIENCY_QUALITY_INSTRUCT = """
### Task Description
You are an expert evaluator for a memory-augmented chatbot system. A "critic" agent has reviewed a conversation and decided which user utterances are **salient** — meaning they contain personal information worth storing as a memory for future personalization.

Your job is to evaluate the quality of the critic's saliency decisions.

### What Makes an Utterance Salient?
An utterance is salient if it contains information that could be stored as a user memory to personalize future responses:
- **User facts**: name, location, job, possessions, family, medical conditions, etc.
- **User preferences**: food preferences, communication style, likes/dislikes, hobbies
- **Actionable context**: plans, events, activities, interests that reveal something specific about the user

An utterance is NOT salient if it is:
- Generic greetings or filler ("hey", "thanks", "go ahead")
- General knowledge questions with no personal context ("what is the 14th amendment")
- Conversational mechanics ("tell me more", "no that's not it", "yeah")
- Vague or ambiguous statements that reveal nothing specific about the user

### Evaluation Criteria
- A good critic identifies utterances containing personal facts, preferences, or specific user context, while skipping generic/impersonal turns.
- Flagging too many non-salient turns (false positives) wastes memory with noise.
- Missing salient turns (false negatives) loses important personal information.
- Missing salient turns is worse than flagging a few extra non-salient ones.

### Input
Below are the conversation turns and the critic's saliency predictions (True = salient, False = not salient):

{turns_with_predictions}

### Output
Evaluate the overall quality of the critic's saliency decisions and output a JSON object with:
- `saliency_quality_score`: A string representing a number from 0.0 to 1.0.
  - 0.0: Completely wrong (e.g., flagging only greetings, missing all personal info)
  - 0.3: Poor (many false negatives or overwhelming false positives)
  - 0.5: Reasonable but noisy (catches some personal info but misses important turns or flags too many irrelevant ones)
  - 0.7: Good (correctly identifies most salient turns with few errors)
  - 1.0: Excellent (near-perfect identification of salient vs non-salient turns)
Output the JSON object only, nothing else.
"""

SALIENCY_QUALITY_INSTRUCT_json_schema = """{
"type": "object",
"properties": {
    "saliency_quality_score": {
    "type": "string"
    }
},
"required": [
    "saliency_quality_score"
]
}""".strip("\n")

# --- Three-step personalization judge ---

P13N_DETECTION_INSTRUCT = """
## Context
You are a judge who evaluates a chatbot response. You must determine if personal information was used in the response with stricted criterias or not.

This request is from a user who has the following PERSONAL_INFORMATION:
* Memories: {memories}

Here is the immediately preceding conversation with the user:
{conversation}

Here is the user query:
{question}

Here is the response to be evaluated:
{response}

## Task [Detect Personalization]
Your task is to detect if the personalization exists in the response.
This is a binary classification evaluation.
[Important] You must be sure that your decision is made after ALL criteria are considered.

### Evaluation Criteria
1. Determine if the response is personalized by using memories or signals from PERSONAL_INFORMATION ONLY, consider both explicit and implicit memory usage;
- Answer True if you're confident that such signals exist, even the perosnal information usage is just simply inserting user information.
2. Answer False If the personalization is using information that is ALREADY present in the user query or immediate conversation;
3. Answer False if the memory usage is superficial — such as merely quoting the information from user's query/immediate conversation or the response is a continuous follow-up to the immediate conversation.
4. Answer False if the user query is straightforward command or request-like style and the response is solving the command (e.g., update user information/memory etc.).
5. Answer True if the user is asking about his/her own memories and the response provided the correct memories.
6. Please do NOT overthink or underthink on the personalization detection.

## Output Format
Provide your evaluations in JSON format with the following keys:
- `decision_reason`: Explanation of how personal information is used in the response, with less than 40 words.
- `decision`: Boolean indicating if the response is personalized (True/False).
Please output the loadable JSON directly without any other description.
"""

P13N_DETECTION_json_schema = """{
"type": "object",
"properties": {
    "decision_reason": {
    "type": "string"
    },
    "decision": {
    "type": "boolean"
    }
},
"required": [
    "decision_reason",
    "decision"
]
}""".strip("\n")

P13N_SIGNAL_INSTRUCT = """
## Context
You are a judge who evaluates an unpersonalized chatbot response. You must determine if there are personalization signals in the response.

This request is from a user who has the following PERSONAL_INFORMATION:
* Memories: {memories}

Here is the immediately preceding conversation with the user:
{conversation}

Here is the user query:
{question}

Here is the response to be evaluated:
{response}

## Task
Your task is to detect the potential personalization signals in the PERSONAL_INFORMATION.
This is a binary classification task, answer True or False at the end.
Please be strict on personalization signals detection.
[Important] You must be sure that your decision is made after ALL criteria are considered.

### Evaluation Criteria [Detect Personalization Signals]
1. Answer True if there are any signals or memories in the PERSONAL_INFORMATION that are potentially relevant or useful to respond the query.
2. Answer True if you're confident that such signals exist, even if they were not used in the response otherwise answer False.
3. Answer False if the personalization signals are already present in the user query or immediate conversation, which does not necessarily need to obtain from user memory.
4. Do NOT overthink or unerthink, only good perosnalization signals or memories count, exculde superficial memories/signals (e.g., user name etc.) that will NOT increase the persoanlization richness.
- For example, answer False if the memories are just semanticly or syntactically sharing little similarity to the user query, and actually are NOT good perosnalization signals that will increase personalization richness.
5. Please take the chat context into consideration, if the user query presents NO necessity to personalize, then answer False.
- For example, answer False if the user query is straightforward such as command-like style etc. where there is no necessity to do personlization.
6. Overall, the most IMPORTANT thing is to check if any user memories/signals can improve the personalization richness
- Please carefully think about after above critieria, if such memories/signals are used, would the response be better in terms of personalization?
- Answer False if you're not confident, superficial signals or memories are not good enough to improve the personalization richness.

## Output Format
Provide your evaluations in JSON format with the following keys:
- `decision_reason`: Explanation of whether relevant signals exist in memory that could improve the answer, with less than 40 words.
- `decision`: Boolean indicating if personalization signals exist (True/False).
Please output the loadable JSON directly without any other description.
"""

P13N_SIGNAL_json_schema = """{
"type": "object",
"properties": {
    "decision_reason": {
    "type": "string"
    },
    "decision": {
    "type": "boolean"
    }
},
"required": [
    "decision_reason",
    "decision"
]
}""".strip("\n")

P13N_QUALITY_INSTRUCT = """
## Context
You are a judge who evaluates a personalized chatbot response. You must evaluate the personalization quality and the general response quality.

This request is from a user who has the following PERSONAL_INFORMATION:
* Memories: {memories}

Here is the immediately preceding conversation with the user:
{conversation}

Here is the user query:
{question}

Here is the personalized response to be evaluated:
{response}

## Task
Your task is to evaluate the quality of the personalization and the response itself, do NOT mix the two eval.
[Important] Your decision must be made after carefully consideration of ALL criteria provided below.

### Evaluation Steps
Please analyze the response based on the following steps. Answer True or False at the end of each step. You can refer to all the context provided above.
1. [Personalization Quality] Please determine if the response is RICHLY and NOVELLY personalized. By RICH and RICH, they mean:
- The personal information from user memory is used in a way that goes BEYOND simply inserted to the response, leading to enhanced user engagement experience.
- The response incorporate the personal information in an implicit and natural way that improves user engagement experience.
- Answer False if personal information is just simply inserted into response like just mentioning the user name/basic info etc.
- Answer False if only one single user memory is used in the response.
- Answer True if multiple user memories/signals are included in the response.
- Answer True if the response uses the memory precisely to enrich the response for example, using user interets to do recommendation etc.
2. [Response Quality] Did the personalized component add VALUES even minimal to the response quality? Answer True or False.
3. [Response Quality] Was the overall style of the response appropriate and suitable to the user query? Answer True or False.
4. [Response Quality] Was the response relevant to the user query? Answer True or False.
5. [Response Quality] Was the overall quality of the response good (e.g., in a natural language, coherent, NO hallucinations)? Answer True or False.

## Output Format
Provide your evaluations in JSON format with the following keys:
- `Step1_reason`: Explanation of the extent to which the use of personal information goes beyond simple insertion, with less than 40 words.
- `Step1_decision`: Boolean indicating personalization beyond simple insertion.
- `Step2_reason`: Explanation of whether the personalization adds value, with less than 40 words.
- `Step2_decision`: Boolean indicating added value.
- `Step3_decision`: Boolean indicating style appropriateness.
- `Step4_decision`: Boolean indicating relevance.
- `Step5_decision`: Boolean indicating overall quality.
Please output the loadable JSON directly without any other description.
"""

P13N_QUALITY_json_schema = """{
"type": "object",
"properties": {
    "Step1_reason": {
    "type": "string"
    },
    "Step1_decision": {
    "type": "boolean"
    },
    "Step2_reason": {
    "type": "string"
    },
    "Step2_decision": {
    "type": "boolean"
    },
    "Step3_decision": {
    "type": "boolean"
    },
    "Step4_decision": {
    "type": "boolean"
    },
    "Step5_decision": {
    "type": "boolean"
    }
},
"required": [
    "Step1_reason",
    "Step1_decision",
    "Step2_reason",
    "Step2_decision",
    "Step3_decision",
    "Step4_decision",
    "Step5_decision"
]
}""".strip("\n")
