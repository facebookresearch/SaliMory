# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Local filesystem I/O helpers for JSON and CSV."""

import csv
import json
import os
from typing import Any, Dict, List


def read_json(path: str) -> Any:
    """Read a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_json_lines(path: str) -> List[Any]:
    """Read a JSON-lines file (one JSON object per line)."""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save_json(path: str, data: Dict[Any, Any]) -> None:
    """Write a dict/list to a JSON file, creating parent directories."""
    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
        f.write("\n")


def save_csv_rows(path: str, rows: List[dict], fieldnames: List[str]) -> None:
    """Write a list of dict rows to a CSV file, creating parent directories."""
    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_directory(path: str) -> None:
    """Create a directory (and parents), ignoring if it already exists."""
    os.makedirs(path, exist_ok=True)


def path_exists(path: str) -> bool:
    """Return whether a path exists on the local filesystem."""
    return os.path.exists(path)


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
