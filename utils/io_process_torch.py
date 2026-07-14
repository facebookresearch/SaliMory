# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Local checkpoint save/load helpers."""

import os

import torch


def save_checkpoint(path: str, state_dict: dict) -> None:
    """Save a checkpoint dict to a local path, creating parent directories."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as f:
        torch.save(state_dict, f)


def load_checkpoint(path: str, map_location: str = "cpu") -> dict:
    """Load a checkpoint dict from a local path."""
    with open(path, "rb") as f:
        checkpoint = torch.load(f, map_location=map_location, weights_only=True)
    return checkpoint
