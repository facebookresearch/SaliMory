# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch


class RewardCalculator:
    """
    Calculates and aggregates rewards for the RL framework.

    Components (3-level):
    1. Response Quality Reward (L1): accuracy * (1 + w * personalization) — multiplicative (dominant signal).
    2. Memory Quality Reward (L2): asymmetric penalty/bonus based on vagueness and factuality.
    3. Utilization + Critic Reward (L3): profile quality + recall-weighted critic saliency (bridging signal).
    """

    def __init__(self, weights: dict = None, device: str = "cuda"):
        self.device = device

        weights = weights or {}
        self.w_accuracy = weights.get("accuracy", 0.7)
        self.w_personalization = weights.get("personalization", 0.3)
        self.w_memory_penalty = weights.get("memory_penalty", 0.3)
        self.w_memory_bonus = weights.get("memory_bonus", 0.1)
        self.w_utilization = weights.get("utilization", 0.15)
        self.w_critic = weights.get("critic", 0.1)
        self.w_critic_recall = weights.get("critic_recall", 0.6)

    def compute_response_reward(
        self,
        accuracy_score: float,
        personalization_score: float,
        personalization_applicable: bool,
    ) -> torch.Tensor:
        """Level 1: multiplicative accuracy × personalization bonus.

        Personalization acts as a bonus multiplier gated by accuracy:
            score = accuracy * (1 + w_personalization * personalization)
        When accuracy is 0, the reward is 0 regardless of personalization.
        When personalization is not applicable, uses accuracy only.

        Args:
            accuracy_score: 0.0–1.0 accuracy score from judge.
            personalization_score: 0.0–1.0 personalization score from judge.
            personalization_applicable: whether personalization was applicable.

        Returns:
            Scalar tensor in [0.0, 1 + w_personalization].
        """
        if personalization_applicable:
            score = accuracy_score * (
                1.0 + self.w_personalization * personalization_score
            )
        else:
            score = accuracy_score
        return torch.tensor(score, dtype=torch.float32, device=self.device)

    def compute_memory_reward(
        self, vague_rate: float, factuality_rate: float
    ) -> torch.Tensor:
        """Level 2: asymmetric quality reward.

        quality = factuality_rate * (1 - vague_rate)  ∈ [0, 1]
        reward = -w_penalty * (1 - quality) + w_bonus * quality
        Range: [-w_penalty, +w_bonus] = [-0.3, +0.1]

        Args:
            vague_rate: 0.0–1.0 fraction of vague entries.
            factuality_rate: 0.0–1.0 fraction of factual entries.

        Returns:
            Scalar tensor in [-w_penalty, +w_bonus].
        """
        quality = factuality_rate * (1.0 - vague_rate)
        reward = (
            -self.w_memory_penalty * (1.0 - quality) + self.w_memory_bonus * quality
        )
        return torch.tensor(reward, dtype=torch.float32, device=self.device)

    def compute_utilization_reward(self, utilization_score: float) -> torch.Tensor:
        """Level 3: profile quality reward.

        reward = w_utilization * score
        Range: [0, +w_utilization]

        Args:
            utilization_score: 0.0–1.0 utilization score from judge.

        Returns:
            Scalar tensor in [0.0, w_utilization].
        """
        reward = self.w_utilization * utilization_score
        return torch.tensor(reward, dtype=torch.float32, device=self.device)

    def compute_critic_reward(
        self,
        critic_predictions: list[bool],
        label_saliences: list[int],
    ) -> torch.Tensor:
        """Recall-weighted critic saliency reward.

        Compares the critic's predicted saliency against ground-truth labels
        using a weighted blend of precision and recall.

        Args:
            critic_predictions: list of predicted saliency booleans.
            label_saliences: list of ground-truth labels (0 or 1).

        Returns:
            Scalar tensor in [0.0, w_critic].
        """
        tp = fp = fn = 0
        for pred, label in zip(critic_predictions, label_saliences):
            if pred and label == 1:
                tp += 1
            elif pred and label == 0:
                fp += 1
            elif not pred and label == 1:
                fn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        w_recall = self.w_critic_recall
        critic_score = (1.0 - w_recall) * precision + w_recall * recall
        reward = self.w_critic * critic_score
        return torch.tensor(reward, dtype=torch.float32, device=self.device)

    def compute_critic_judge_reward(
        self, saliency_quality_score: float
    ) -> torch.Tensor:
        """Judge-based critic reward for data without ground-truth saliency labels.

        Uses an LLM judge score directly instead of precision/recall against labels.
        Same weight and range as compute_critic_reward() so reward magnitudes
        are comparable across datasets.

        Args:
            saliency_quality_score: 0.0-1.0 score from the saliency quality judge.

        Returns:
            Scalar tensor in [0.0, w_critic].
        """
        reward = self.w_critic * saliency_quality_score
        return torch.tensor(reward, dtype=torch.float32, device=self.device)

    def aggregate_rewards(
        self,
        l1: torch.Tensor,
        l2: torch.Tensor,
        l3: torch.Tensor,
    ) -> torch.Tensor:
        """Sum all three levels."""
        return l1 + l2 + l3
