# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import unittest

from utils.memory import Memory


class MemoryTest(unittest.TestCase):
    def test_initial_state_empty(self):
        mem = Memory()
        state = mem.get_state()
        self.assertEqual(state["user_facts"], [])
        self.assertEqual(state["user_preference"], [])
        self.assertEqual(state["working_memory"], [])

    def test_update_state_replaces_keys(self):
        mem = Memory()
        mem.update_state({"user_facts": ["lives in Seattle"]})
        self.assertEqual(mem.get_state()["user_facts"], ["lives in Seattle"])
        # Untouched keys stay empty
        self.assertEqual(mem.get_state()["working_memory"], [])

    def test_update_state_partial(self):
        mem = Memory()
        mem.update_state({"working_memory": ["checked scores"]})
        mem.update_state({"user_preference": ["likes spicy food"]})
        self.assertEqual(mem.get_state()["working_memory"], ["checked scores"])
        self.assertEqual(mem.get_state()["user_preference"], ["likes spicy food"])

    def test_reset(self):
        mem = Memory()
        mem.update_state({"user_facts": ["fact"]})
        mem.reset()
        self.assertEqual(mem.get_state()["user_facts"], [])

    def test_add_working_memory(self):
        mem = Memory()
        mem.add_working_memory("User asked about the weather")
        self.assertIn("User asked about the weather", mem.get_state()["working_memory"])


class ApplyOperationTest(unittest.TestCase):
    """Tests for SharedLLMAgent._apply_operation (memory add/update semantics)."""

    def _apply(self, memory_dict, key, value, op):
        # Imported lazily so the test module for Memory does not require torch
        # unless this test class runs.
        from utils.shared_llm_agent import SharedLLMAgent

        SharedLLMAgent._apply_operation(memory_dict, key, value, op)

    def test_add_appends(self):
        mem = {"user_facts": ["lives in Seattle"]}
        self._apply(mem, "user_facts", "has a peanut allergy", "add")
        self.assertEqual(
            mem["user_facts"], ["lives in Seattle", "has a peanut allergy"]
        )

    def test_update_replaces_most_similar(self):
        mem = {"user_facts": ["lives in Seattle", "owns a Honda Civic"]}
        self._apply(mem, "user_facts", "owns a Honda Accord", "update")
        # The most word-overlapping entry ("owns a Honda Civic") is replaced.
        self.assertIn("owns a Honda Accord", mem["user_facts"])
        self.assertIn("lives in Seattle", mem["user_facts"])
        self.assertNotIn("owns a Honda Civic", mem["user_facts"])

    def test_update_on_empty_appends(self):
        mem = {"user_facts": []}
        self._apply(mem, "user_facts", "new fact", "update")
        self.assertEqual(mem["user_facts"], ["new fact"])


if __name__ == "__main__":
    unittest.main()
