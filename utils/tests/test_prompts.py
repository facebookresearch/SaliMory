# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import unittest

from utils.prompts import (
    booster_instruct,
    GENERATION_INSTRUCT,
    MEMORY_QUALITY_INSTRUCT,
    Response_Assessment,
    UTILIZATION_QUALITY_INSTRUCT,
    utilizer_instruct,
    VAGUE_INSTRUCT,
)


class PromptsTest(unittest.TestCase):
    def test_booster_instruct_format(self):
        result = booster_instruct.format(
            date_time="2024-01-15 10:30:00",
            user_query="I love pizza",
            memory="[]",
        )
        self.assertIn("User query: 2024-01-15 10:30:00: I love pizza", result)
        self.assertIn("Existing memory: []", result)

    def test_booster_instruct_format_with_special_characters(self):
        result = booster_instruct.format(
            date_time="2024-01-15 10:30:00",
            user_query='He said "hello" to me',
            memory='["fact1", "fact2"]',
        )
        self.assertIn('He said "hello" to me', result)
        self.assertIn("Existing memory:", result)

    def test_utilizer_instruct_format(self):
        result = utilizer_instruct.format(
            question="What should I eat?",
            user_facts='["likes pizza"]',
            working_memory='["vegetarian"]',
        )
        self.assertIn("What should I eat?", result)
        self.assertIn("User Fact: ", result)
        self.assertIn("Working memory: ", result)

    def test_vague_instruct_format(self):
        result = VAGUE_INSTRUCT.format(
            utterance="Can you help me find something?",
            memory="User asked for help",
        )
        self.assertIn("User asked for help", result)
        self.assertIn("Can you help me find something?", result)
        self.assertIn("Vague", result)

    def test_generation_instruct_format(self):
        result = GENERATION_INSTRUCT.format(
            memory="User likes coffee",
            conversation="Hello, how are you?",
            question="What drink should I order?",
        )
        self.assertIn("User memory: User likes coffee", result)
        self.assertIn("User conversation history: Hello, how are you?", result)
        self.assertIn("Question: What drink should I order?", result)

    def test_response_assessment_format(self):
        result = Response_Assessment.format(
            memory="User is vegetarian",
            conversation="Previous chat",
            question="What to eat?",
            response="Try a salad",
            label="Salad is good",
        )
        self.assertIn("Memory: User is vegetarian", result)
        self.assertIn("response to evaluate", result)
        self.assertIn("accuracy_score", result)
        self.assertIn("personalization_score", result)

    def test_memory_quality_instruct_format(self):
        result = MEMORY_QUALITY_INSTRUCT.format(
            utterances="- I love Thai food\n- I live in Seattle",
            memory='{"user_facts": ["User likes food"], "working_memory": []}',
        )
        self.assertIn("I love Thai food", result)
        self.assertIn("User likes food", result)
        self.assertIn("vague_rate", result)
        self.assertIn("factuality_rate", result)
        self.assertIn("Factuality", result)

    def test_utilization_quality_instruct_format(self):
        result = UTILIZATION_QUALITY_INSTRUCT.format(
            question="What is my favorite food?",
            user_profile="User likes Thai food and lives in Seattle.",
            memory_state='{"user_facts": ["User likes Thai food"]}',
            conversation="User: I love Thai food.",
            ground_truth="Thai food",
        )
        self.assertIn("What is my favorite food?", result)
        self.assertIn("User likes Thai food and lives in Seattle.", result)
        self.assertIn("utilization_score", result)


if __name__ == "__main__":
    unittest.main()
