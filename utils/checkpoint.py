# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Full training-state checkpointing and resume helpers.

Saves complete training state (policy model + optimizer + LR scheduler + epoch
+ best metric) to a stable path so a crashed job can resume instead of
restarting from scratch.
"""

import logging

import torch

from utils.io_process import path_exists
from utils.io_process_torch import load_checkpoint, save_checkpoint

basic_logger = logging.getLogger(__name__)

CHECKPOINT_FILENAME = "latest_checkpoint.pt"


def get_checkpoint_path(output_dir: str, run_name: str | None) -> str | None:
    """Return the stable latest-checkpoint path, or None if run_name is unset.

    A stable path (independent of wall-clock time) is required so that a retry of
    the same run resolves the same file and resumes. Runs without a run_name get
    None — checkpointing/resume is disabled there.
    """
    if not run_name:
        return None
    return f"{output_dir}/{run_name}/{CHECKPOINT_FILENAME}"


def save_full_checkpoint(
    path: str | None,
    model: object,
    optimizer: object,
    scheduler: object,
    resume_epoch: int,
    best_qa_accuracy: float,
    world_rank: int,
) -> None:
    """Save complete training state. No-op unless ``world_rank == 0``.

    ``resume_epoch`` is the epoch index training should resume *at* — the next
    epoch to run for an end-of-epoch save, or the current epoch for a mid-epoch
    save (which resumes by redoing that epoch from its start). Model/optimizer
    state is identical across ranks (manual gradient all-reduce keeps them in
    lock-step), so a single rank-0 save is sufficient.
    """
    if world_rank != 0 or not path:
        return
    try:
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "resume_epoch": resume_epoch,
            "best_qa_accuracy": best_qa_accuracy,
        }
        save_checkpoint(path, checkpoint)
        basic_logger.info(
            "Saved training checkpoint (resume_epoch=%d, best_qa=%.4f) to %s",
            resume_epoch,
            best_qa_accuracy,
            path,
        )
    except Exception as e:  # noqa: BLE001 — a failed save must not kill training
        basic_logger.warning("Failed to save checkpoint to %s: %s", path, e)


def load_full_checkpoint(
    path: str | None,
    model: object,
    optimizer: object,
    scheduler: object,
    device: str,
    world_rank: int,
) -> tuple[int, float] | None:
    """Restore training state from ``path`` if it exists.

    Loaded on every rank (the file is identical across ranks since it was saved
    by rank 0) so all ranks resume with identical model/optimizer state. A
    missing, corrupt, or incompatible checkpoint returns None (start fresh)
    rather than crashing the job.

    Returns:
        (start_epoch, best_qa_accuracy) if a checkpoint was loaded, else None.
    """
    if not path or not path_exists(path):
        return None
    try:
        ckpt = load_checkpoint(path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        # Move optimizer state tensors (e.g. momentum buffers) onto the active
        # device — load_state_dict leaves them where they were saved.
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["resume_epoch"])
        best_qa_accuracy = float(ckpt.get("best_qa_accuracy", -1.0))
    except Exception as e:  # noqa: BLE001 — fall back to a fresh start on any error
        basic_logger.warning(
            "Failed to load checkpoint %s (%s); starting from scratch", path, e
        )
        return None
    basic_logger.info(
        "Resumed from checkpoint %s (start_epoch=%d, best_qa=%.4f)",
        path,
        start_epoch,
        best_qa_accuracy,
    )
    return start_epoch, best_qa_accuracy


class PeriodicCheckpointer:
    """Time-based gate: returns due() True at most once per ``interval_min``."""

    def __init__(self, interval_min: float, start_time: float) -> None:
        self.interval_sec: float = interval_min * 60.0
        self.last_save: float = start_time

    def due(self, now: float) -> bool:
        return (now - self.last_save) >= self.interval_sec

    def mark(self, now: float) -> None:
        self.last_save = now
