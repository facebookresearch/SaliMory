# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import unittest

from utils.rewards import RewardCalculator


class RewardCalculatorTest(unittest.TestCase):
    def setUp(self):
        self.calc = RewardCalculator(device="cpu")

    def test_response_reward_multiplicative(self):
        # acc * (1 + w_p13n * p13n) with default w_p13n = 0.3
        reward = self.calc.compute_response_reward(1.0, 1.0, True)
        self.assertAlmostEqual(reward.item(), 1.3, places=5)

    def test_response_reward_not_applicable(self):
        reward = self.calc.compute_response_reward(0.7, 0.9, False)
        self.assertAlmostEqual(reward.item(), 0.7, places=5)

    def test_response_reward_zero_accuracy_gates_p13n(self):
        reward = self.calc.compute_response_reward(0.0, 1.0, True)
        self.assertAlmostEqual(reward.item(), 0.0, places=5)

    def test_memory_reward_perfect_quality(self):
        # quality = 1.0 -> reward = w_bonus = 0.1
        reward = self.calc.compute_memory_reward(vague_rate=0.0, factuality_rate=1.0)
        self.assertAlmostEqual(reward.item(), 0.1, places=5)

    def test_memory_reward_worst_quality(self):
        # quality = 0.0 -> reward = -w_penalty = -0.3
        reward = self.calc.compute_memory_reward(vague_rate=1.0, factuality_rate=1.0)
        self.assertAlmostEqual(reward.item(), -0.3, places=5)

    def test_utilization_reward(self):
        reward = self.calc.compute_utilization_reward(1.0)
        self.assertAlmostEqual(reward.item(), 0.15, places=5)

    def test_critic_reward_perfect(self):
        # perfect precision + recall -> w_critic = 0.1
        preds = [True, False, True]
        labels = [1, 0, 1]
        reward = self.calc.compute_critic_reward(preds, labels)
        self.assertAlmostEqual(reward.item(), 0.1, places=5)

    def test_critic_reward_recall_weighted(self):
        # 1 true positive, 1 false negative: precision=1.0, recall=0.5
        # score = 0.4 * 1.0 + 0.6 * 0.5 = 0.7 -> reward = 0.1 * 0.7 = 0.07
        preds = [True, False]
        labels = [1, 1]
        reward = self.calc.compute_critic_reward(preds, labels)
        self.assertAlmostEqual(reward.item(), 0.07, places=5)

    def test_aggregate_rewards(self):
        l1 = self.calc.compute_response_reward(1.0, 0.0, True)
        l2 = self.calc.compute_memory_reward(0.0, 1.0)
        l3 = self.calc.compute_utilization_reward(1.0)
        total = self.calc.aggregate_rewards(l1, l2, l3)
        self.assertAlmostEqual(total.item(), 1.0 + 0.1 + 0.15, places=5)


if __name__ == "__main__":
    unittest.main()
