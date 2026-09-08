"""
Utilities for saving and aggregating experiment results.

This module only handles:
- JSON persistence
- result directory management
- summary aggregation

It does NOT contain:
- model logic
- training logic
- evaluation logic
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def ensure_result_dir(path: str | Path) -> Path:
    """
    Create result directory if it does not exist.
    """
    result_path = Path(path)
    result_path.mkdir(parents=True, exist_ok=True)
    return result_path


def save_json(data: dict[str, Any], path: str | Path) -> None:
    """
    Save dictionary as readable JSON.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )


def save_seed_result(
    experiment_name: str,
    seed: int,
    results: dict[str, Any],
    output_dir: str | Path,
) -> Path:
    """
    Save one complete seed result.
    """

    output_dir = ensure_result_dir(output_dir)

    payload = {
        "experiment": experiment_name,
        "seed": seed,
        "results": results,
    }

    output_file = output_dir / f"seed_{seed}.json"

    save_json(payload, output_file)

    return output_file


def save_summary(
    experiment_name: str,
    all_results: list[dict[str, Any]],
    output_dir: str | Path,
) -> Path:
    """
    Save complete experiment summary.
    """

    output_dir = ensure_result_dir(output_dir)

    payload = {
        "experiment": experiment_name,
        "num_runs": len(all_results),
        "results": all_results,
    }

    output_file = output_dir / "summary.json"

    save_json(payload, output_file)

    return output_file


def mean_std(values: list[float]) -> tuple[float, float]:
    """
    Calculate mean and standard deviation.
    """

    arr = np.asarray(values, dtype=float)

    return (
        float(arr.mean()),
        float(arr.std()),
    )
