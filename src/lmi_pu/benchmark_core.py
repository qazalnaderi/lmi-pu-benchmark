"""Shared, leakage-controlled data and feature pipeline for LMI benchmarks.

All compared methods must receive the same pair IDs and representations.
Only their TRAINING objective / U-handling strategy should change.

This module does not sample negatives, fit a classifier, select checkpoints,
or calculate evaluation metrics. Keep those operations separate.

The implementation is designed to match the established multi-view nnPU
reference experiment: LS/MS TruncatedSVD(32), training-positive-only ML
TruncatedSVD(16), pair concatenation, and 64-hidden-unit MLP.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
import random

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
import torch
from torch import nn


DEFAULT_SEEDS = (42, 123, 2026)
SIM_EMBED_DIM = 32
ML_EMBED_DIM = 16
HIDDEN_DIM = 64
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
SPLIT_NAMES = (
    "pos_train", "pos_val", "pos_test",
    "unl_train", "unl_val", "unl_test",
)


@dataclass(frozen=True)
class BenchmarkFeatures:
    """Output of a deterministic per-seed data/feature construction."""
    X: np.ndarray  # row i corresponds to ML.ravel(order='C')[i]
    splits: dict[str, np.ndarray]
    ml_train_only: np.ndarray


def set_seed(seed: int) -> None:
    """Seed the same RNG families used in the existing nnPU script."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _check_matrices(ml: np.ndarray, ls: np.ndarray, ms: np.ndarray) -> None:
    if ml.ndim != 2 or ls.ndim != 2 or ms.ndim != 2:
        raise ValueError("ML, LS, MS must be 2-D arrays")
    n_mi, n_lnc = ml.shape
    if ls.shape != (n_lnc, n_lnc) or ms.shape != (n_mi, n_mi):
        raise ValueError(
            f"Incompatible shapes: ML={ml.shape}, LS={ls.shape}, MS={ms.shape}"
        )
    if not np.isfinite(ml).all() or not np.isfinite(ls).all() or not np.isfinite(ms).all():
        raise ValueError("Matrices must contain finite values")
    if not np.isin(ml, (0, 1)).all():
        raise ValueError("ML must contain only 0 (unlabeled) and 1 (known positive)")


def load_matrices(root: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read original SPMLMI matrices; never fabricate or relabel U as negative.

    ``root`` must be a directory with the three files directly inside it.
    This makes the input dataset unambiguous across all methods.
    """
    root = Path(root)
    names = ("ML_matrix.txt", "LS.txt", "MS.txt")
    paths = [root / name for name in names]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required matrix files: {missing}")
    ml, ls, ms = (np.loadtxt(p) for p in paths)
    _check_matrices(ml, ls, ms)
    return ml, ls, ms


def split_pair_indices(
    ml: np.ndarray,
    seed: int,
    train_fraction: float = TRAIN_FRACTION,
    val_fraction: float = VAL_FRACTION,
    test_fraction: float = TEST_FRACTION,
) -> dict[str, np.ndarray]:
    """Deterministically partition ALL observed P and U pair indices.

    Uses the identical two-step train_test_split protocol as the existing
    multi-view nnPU reference script, independently for P and U.
    All indices refer to ML.ravel(order='C'); no pairs are discarded.
    """
    if ml.ndim != 2 or not np.isin(ml, (0, 1)).all():
        raise ValueError("ML must be a two-dimensional binary matrix")
    if min(train_fraction, val_fraction, test_fraction) <= 0 or not np.isclose(
        train_fraction + val_fraction + test_fraction, 1.0
    ):
        raise ValueError("Fractions must be positive and sum to 1")

    flat = ml.ravel(order="C")
    positive = np.flatnonzero(flat == 1)
    unlabeled = np.flatnonzero(flat == 0)
    if not len(positive) or not len(unlabeled):
        raise ValueError("Need both known positives and unlabeled pairs")

    def split_one(indices: np.ndarray):
        train, tmp = train_test_split(
            indices, train_size=train_fraction, random_state=seed, shuffle=True
        )
        val, test = train_test_split(
            tmp,
            train_size=val_fraction / (val_fraction + test_fraction),
            random_state=seed,
            shuffle=True,
        )
        return train, val, test

    p_train, p_val, p_test = split_one(positive)
    u_train, u_val, u_test = split_one(unlabeled)
    splits = dict(
        pos_train=p_train, pos_val=p_val, pos_test=p_test,
        unl_train=u_train, unl_val=u_val, unl_test=u_test,
    )
    validate_splits(ml, splits)
    return splits


def validate_splits(ml: np.ndarray, splits: Mapping[str, np.ndarray]) -> None:
    """Ensure each pair belongs to precisely one split, with correct P/U type."""
    flat = ml.ravel(order="C")
    missing = set(SPLIT_NAMES) - set(splits)
    if missing:
        raise ValueError(f"Missing split groups: {sorted(missing)}")
    concatenated = []
    for name in SPLIT_NAMES:
        idx = np.asarray(splits[name])
        if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer):
            raise ValueError(f"{name}: indices must be a one-dimensional integer array")
        if (idx < 0).any() or (idx >= flat.size).any():
            raise ValueError(f"{name}: out-of-range indices")
        expected = 1 if name.startswith("pos_") else 0
        if not np.all(flat[idx] == expected):
            raise ValueError(f"{name}: P/U labels do not match ML")
        concatenated.append(idx)
    all_idx = np.concatenate(concatenated)
    if all_idx.size != flat.size or np.unique(all_idx).size != flat.size:
        raise ValueError("Splits must cover each candidate pair once, without overlap")


def build_similarity_views(
    ls: np.ndarray,
    ms: np.ndarray,
    embed_dim: int = SIM_EMBED_DIM,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (miRNA similarity embedding, lncRNA similarity embedding)."""
    if embed_dim < 1 or ls.ndim != 2 or ms.ndim != 2:
        raise ValueError("Bad similarity matrices or embedding dimension")
    n_lnc, n_mi = ls.shape[0], ms.shape[0]
    if ls.shape != (n_lnc, n_lnc) or ms.shape != (n_mi, n_mi):
        raise ValueError("LS/MS matrices must be square")
    if min(n_lnc, n_mi) < 2:
        raise ValueError("At least two RNAs of each type are required for SVD")
    lnc_dim = min(embed_dim, n_lnc - 1)
    mi_dim = min(embed_dim, n_mi - 1)
    lnc_sim = TruncatedSVD(n_components=lnc_dim, random_state=0).fit_transform(ls)
    mi_sim = TruncatedSVD(n_components=mi_dim, random_state=0).fit_transform(ms)
    return mi_sim, lnc_sim


def build_ml_train_only(
    ml: np.ndarray,
    splits: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Write only TRAINING-positive edges into the feature interaction view."""
    validate_splits(ml, splits)
    train = np.zeros(ml.shape, dtype=np.float64, order="C")
    flat = train.ravel(order="C")
    flat[splits["pos_train"]] = 1.0
    if not (flat[splits["pos_train"]] == 1.0).all():
        raise AssertionError("Missing train positives")
    if (flat[splits["pos_val"]] != 0).any() or (flat[splits["pos_test"]] != 0).any():
        raise AssertionError("Held-out positives leaked into train-only ML view")
    if flat.sum() != len(splits["pos_train"]):
        raise AssertionError("Unexpected edges in training interaction matrix")
    return train


def build_ml_view(
    ml_train_only: np.ndarray,
    embed_dim: int = ML_EMBED_DIM,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (miRNA ML embedding U*S, lncRNA ML embedding V)."""
    if embed_dim < 1 or ml_train_only.ndim != 2 or min(ml_train_only.shape) < 2:
        raise ValueError("ML view requires a 2-D matrix with both sizes >= 2")
    n_mi, n_lnc = ml_train_only.shape
    k = max(1, min(embed_dim, n_mi - 1, n_lnc - 1))
    svd = TruncatedSVD(n_components=k, random_state=0)
    mi_ml = svd.fit_transform(ml_train_only)
    lnc_ml = svd.components_.T
    return mi_ml, lnc_ml


def build_pair_features(
    mi_sim: np.ndarray,
    lnc_sim: np.ndarray,
    mi_ml: np.ndarray,
    lnc_ml: np.ndarray,
) -> np.ndarray:
    """Identical four-block concatenation / C-order row indexing as reference."""
    if mi_sim.shape[0] != mi_ml.shape[0] or lnc_sim.shape[0] != lnc_ml.shape[0]:
        raise ValueError("Mismatch between similarity and ML node embeddings")
    mi_full = np.concatenate([mi_sim, mi_ml], axis=1)
    lnc_full = np.concatenate([lnc_sim, lnc_ml], axis=1)
    n_mi, n_lnc = mi_full.shape[0], lnc_full.shape[0]
    mi_repeated = np.repeat(mi_full, n_lnc, axis=0)
    lnc_tiled = np.tile(lnc_full, (n_mi, 1))
    return np.concatenate([mi_repeated, lnc_tiled], axis=1).astype(np.float32)


def prepare_seed_features(
    ml: np.ndarray,
    ls: np.ndarray,
    ms: np.ndarray,
    seed: int,
    sim_dim: int = SIM_EMBED_DIM,
    ml_dim: int = ML_EMBED_DIM,
) -> BenchmarkFeatures:
    """Prepare reproducible shared features and splits for one random seed.

    Calling this independently for nnPU / random-negative / reliable-negative
    / hard-negative with the same seed produces matching features and indices.
    For efficient multi-method runs, it can instead be called once per seed
    and the returned arrays passed to every method.
    """
    _check_matrices(ml, ls, ms)
    splits = split_pair_indices(ml, seed)
    mi_sim, lnc_sim = build_similarity_views(ls, ms, embed_dim=sim_dim)
    ml_train_only = build_ml_train_only(ml, splits)
    mi_ml, lnc_ml = build_ml_view(ml_train_only, embed_dim=ml_dim)
    features = build_pair_features(mi_sim, lnc_sim, mi_ml, lnc_ml)
    if features.shape[0] != ml.size:
        raise AssertionError("Feature/pair count mismatch")
    return BenchmarkFeatures(X=features, splits=splits, ml_train_only=ml_train_only)


class PairClassifier(nn.Module):
    """Same linear-ReLU-linear pair classifier as multi-view nnPU reference."""

    def __init__(self, in_dim: int, hidden: int = HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def make_model(in_dim: int, seed: int, device: torch.device | str) -> PairClassifier:
    """Seed and build the reference architecture on a caller-supplied device."""
    set_seed(seed)
    return PairClassifier(in_dim=in_dim).to(device)
