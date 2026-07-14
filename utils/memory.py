# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json


class Memory:
    """
    Central Memory Store.

    Maintains the state of:
    1. User Facts (Long-term)
    2. User Preferences (Long-term)
    3. Working Memory (Short-term/Contextual)

    Designed to be serializable for LLM prompting and mutable by the SharedLLMAgent.
    """

    def __init__(self):
        # Initialize empty state
        self.state = {"user_facts": [], "user_preference": [], "working_memory": []}

    def reset(self):
        """Resets memory state. Call this at the start of a new RL episode."""
        self.state = {"user_facts": [], "user_preference": [], "working_memory": []}

    def get_state(self) -> dict:
        """
        Returns the raw dictionary state.
        Used as input for the SharedLLMAgent (booster and utilizer roles).
        """
        return self.state

    def update_state(self, new_state: dict):
        """
        Updates the internal state with the output from the booster role.

        Args:
            new_state (dict): The modified memory dictionary returned by the booster.
        """
        # We perform a shallow copy update to ensure structure integrity
        if "user_facts" in new_state:
            self.state["user_facts"] = new_state["user_facts"]

        if "user_preference" in new_state:
            self.state["user_preference"] = new_state["user_preference"]

        if "working_memory" in new_state:
            self.state["working_memory"] = new_state["working_memory"]

    def add_working_memory(self, text: str):
        """
        Helper to append immediate conversation turns to working memory
        (if not handled explicitly by the Salience agent).
        """
        self.state["working_memory"].append(text)

    def to_json(self) -> str:
        """Returns a JSON string representation of the memory (for logging/debugging)."""
        return json.dumps(self.state, indent=2)

    def get_working_memory_str(self) -> str:
        """
        Formats working memory as a single string context for the final LLM Responder.
        """
        if not self.state["working_memory"]:
            return ""
        return "\n".join([f"- {item}" for item in self.state["working_memory"]])

    def get_long_term_memory_str(self) -> str:
        """
        Formats facts and preferences for display or fallback context.
        """
        facts = "\n".join([f"- {f}" for f in self.state["user_facts"]])
        prefs = "\n".join([f"- {p}" for p in self.state["user_preference"]])
        return f"Facts:\n{facts}\n\nPreferences:\n{prefs}"
