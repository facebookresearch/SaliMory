# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import time
from typing import Any

from torch.utils.tensorboard import SummaryWriter

from utils.io_process import make_directory, path_exists, save_json


class TrainingLogger:
    """Records per-step metrics during training and evaluation, then saves to disk."""

    def __init__(self, output_dir: str, run_name: str | None = None) -> None:
        if run_name is None:
            run_name = time.strftime("%Y%m%d_%H%M%S")
        self.run_dir = f"{output_dir}/{run_name}"
        if not path_exists(self.run_dir):
            make_directory(self.run_dir)
        self.run_name = run_name

        # Per-epoch accumulators
        self.train_logs: list[dict[str, Any]] = []
        self.eval_logs: list[dict[str, Any]] = []
        self.test_logs: list[dict[str, Any]] = []

        # Epoch-level summaries
        self.epoch_summaries: list[dict[str, Any]] = []

        # Config snapshot
        self.config: dict[str, Any] = {}

        # Global step counter for TensorBoard (incremented per step across epochs)
        self.global_step: dict[str, int] = {
            "train": 0,
            "eval": 0,
            "test": 0,
        }

        self.tb_writer = SummaryWriter(log_dir=self.run_dir)

    def save_config(self, args: Any) -> None:
        self.config = vars(args) if hasattr(args, "__dict__") else dict(args)
        save_json(
            f"{self.run_dir}/config.json",
            self.config,
        )

    def log_step(
        self,
        phase: str,
        epoch: int,
        step: int,
        metrics: dict[str, Any],
    ) -> None:
        entry = {"phase": phase, "epoch": epoch, "step": step, **metrics}
        if phase == "train":
            self.train_logs.append(entry)
        elif phase == "eval":
            self.eval_logs.append(entry)
        elif phase == "test":
            self.test_logs.append(entry)

        # Write per-step scalars to TensorBoard
        metrics_to_include = {
            "kl",
            "num_turns",
            "ppo_loss",
            "clip_fraction",
            "total_reward",
            "l2_memory_reward",
            "l1_response_reward",
            "l3_utilization_reward",
        }
        for key, value in metrics.items():
            if key in metrics_to_include and isinstance(value, (int, float)):
                self.tb_writer.add_scalar(
                    f"{phase}/{key}_each_step", value, self.global_step.get(phase, step)
                )
        self.global_step[phase] = self.global_step.get(phase, 0) + 1
        self.tb_writer.flush()

    def compute_epoch_summary(
        self,
        phase: str,
        epoch: int,
        step_logs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Aggregate step-level metrics into an epoch summary."""
        if not step_logs:
            return {"phase": phase, "epoch": epoch}

        # Collect numeric keys (exclude non-numeric fields)
        exclude = {"phase", "epoch", "step", "category"}
        numeric_keys = [
            k
            for k in step_logs[0]
            if k not in exclude and isinstance(step_logs[0][k], (int, float))
        ]

        summary: dict[str, Any] = {"phase": phase, "epoch": epoch}
        n = len(step_logs)

        for key in numeric_keys:
            values = [s[key] for s in step_logs]
            summary[f"avg_{key}"] = sum(values) / n
            self.tb_writer.add_scalar(f"{phase}/avg_{key}", summary[f"avg_{key}"], epoch)

        # QA accuracy: fraction of samples where correctness is True
        correct_count = sum(1 for s in step_logs if s.get("qa_correct"))
        summary["qa_accuracy"] = correct_count / n
        self.tb_writer.add_scalar(f"{phase}/qa_accuracy", summary["qa_accuracy"], epoch)

        # Personalization metrics (only over applicable samples)
        p13n_samples = [s for s in step_logs if s.get("personalization_applicable")]
        if p13n_samples:
            p13n_scores = [s["personalization_score"] for s in p13n_samples]
            summary["p13n_score_applicable_avg"] = sum(p13n_scores) / len(p13n_samples)
            summary["p13n_applicable_count"] = len(p13n_samples)
        else:
            summary["p13n_score_applicable_avg"] = 0.0
            summary["p13n_applicable_count"] = 0
        self.tb_writer.add_scalar(
            f"{phase}/p13n_score_applicable_avg",
            summary["p13n_score_applicable_avg"],
            epoch,
        )
        self.tb_writer.add_scalar(
            f"{phase}/p13n_applicable_count",
            summary["p13n_applicable_count"],
            epoch,
        )

        # Error bucket distribution
        error_buckets = [s.get("error_bucket", "no_error") for s in step_logs]
        for bucket in [
            "no_error",
            "memory_error",
            "profile_gen_error",
            "response_gen_error",
        ]:
            count = error_buckets.count(bucket)
            summary[f"error_{bucket}_count"] = count
            summary[f"error_{bucket}_rate"] = count / n
            self.tb_writer.add_scalar(f"{phase}/error_{bucket}_rate", count / n, epoch)

        # P13n category distribution (test phase only, when p13n_category is present)
        p13n_categories = [
            s.get("p13n_category") for s in step_logs if "p13n_category" in s
        ]
        if p13n_categories:
            n_p13n = len(p13n_categories)
            for bucket in [
                "good_personalized",
                "basic_personalized",
                "bad_personalized",
                "unpersonalized",
                "unpersonalized-underuse",
            ]:
                count = p13n_categories.count(bucket)
                summary[f"p13n_{bucket}_count"] = count
                summary[f"p13n_{bucket}_rate"] = count / n_p13n
                self.tb_writer.add_scalar(
                    f"{phase}/p13n_{bucket}_rate", count / n_p13n, epoch
                )

        summary["total_samples"] = n
        self.tb_writer.add_scalar(f"{phase}/total_samples", n, epoch)
        return summary

    def end_epoch(
        self,
        epoch: int,
        train_steps: list[dict[str, Any]],
        eval_steps: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Compute summaries and save epoch data."""
        train_summary = self.compute_epoch_summary("train", epoch, train_steps)
        summaries = {"train": train_summary}

        if eval_steps:
            eval_summary = self.compute_epoch_summary("eval", epoch, eval_steps)
            summaries["eval"] = eval_summary

        self.epoch_summaries.append(summaries)

        # Save incrementally
        self._save_epoch_data(epoch, train_steps, eval_steps)
        self._save_summaries()

        return summaries

    def end_test(
        self,
        test_steps: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Compute test summary and save."""
        test_summary = self.compute_epoch_summary("test", 0, test_steps)
        save_json(
            f"{self.run_dir}/test_results.json",
            {"summary": test_summary, "steps": test_steps},
        )
        return test_summary

    def _save_epoch_data(
        self,
        epoch: int,
        train_steps: list[dict[str, Any]],
        eval_steps: list[dict[str, Any]] | None,
    ) -> None:
        save_json(
            f"{self.run_dir}/epoch_{epoch}_train.json",
            {"steps": train_steps},
        )
        if eval_steps:
            save_json(
                f"{self.run_dir}/epoch_{epoch}_eval.json",
                {"steps": eval_steps},
            )

    def _save_summaries(self) -> None:
        save_json(
            f"{self.run_dir}/summaries.json",
            {"epochs": self.epoch_summaries},
        )
        self.tb_writer.flush()

    def save_final(self) -> None:
        """Save all accumulated logs at the end of training."""
        save_json(
            f"{self.run_dir}/all_train_logs.json",
            {"steps": self.train_logs},
        )
        if self.eval_logs:
            save_json(
                f"{self.run_dir}/all_eval_logs.json",
                {"steps": self.eval_logs},
            )
        self._save_summaries()
        print(f"All logs saved to {self.run_dir}")
