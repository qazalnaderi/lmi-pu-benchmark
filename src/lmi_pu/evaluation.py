"""Evaluation utilities for Positive-Unlabeled (PU) LMI prediction.

Primary evaluation is open-world ranking evaluation: held-out experimentally
validated positives are ranked together with unlabeled candidate pairs. The
unlabeled set is *not* interpreted as ground-truth negatives.

Legacy ``proxy_aupr`` and ``proxy_auroc`` are also provided only to support
comparison with prior closed-world LMI literature. For those two metrics alone,
unlabeled examples are temporarily assigned label 0. They are proxy metrics,
not ground-truth negative evaluation.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

import numpy as np


DEFAULT_KS: tuple[int, ...] = (10, 50, 100, 500)

PROXY_METRIC_NOTE = (
    "Legacy closed-world proxy only: unlabeled (U) candidates are temporarily "
    "assigned label 0 for comparison with prior LMI literature. These values "
    "must not be interpreted as evaluation against ground-truth negatives."
)


def _to_1d_finite_scores(scores: Any, name: str) -> np.ndarray:
    """Convert common array/tensor-like inputs to a finite 1-D float array."""
    value = scores

    # Support torch-like tensors without introducing torch as a dependency.
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy") and not isinstance(value, np.ndarray):
        value = value.numpy()

    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1-D sequence of scores")
    if array.size == 0:
        raise ValueError(f"{name} must contain at least one score")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite scores")
    return array


def _average_descending_ranks(scores: np.ndarray) -> np.ndarray:
    """Return 1-based descending ranks, assigning average rank to score ties."""
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)

    start = 0
    while start < scores.size:
        end = start + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1

        # Positions start+1 through end (inclusive in 1-based rank notation).
        average_rank = ((start + 1) + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end

    return ranks


def _tie_aware_recall_at_k(
    scores: np.ndarray,
    is_positive: np.ndarray,
    k: int,
    n_positive: int,
) -> float:
    """Compute Recall@K with unbiased fractional credit at a tied cutoff.

    If K cuts through a group of exactly tied scores, the metric uses the
    expected number of positives retrieved under random tie-breaking. This
    avoids favoring either P or U merely because of concatenation order.
    """
    cutoff_score = np.partition(scores, scores.size - k)[scores.size - k]
    above = scores > cutoff_score
    tied = scores == cutoff_score

    n_above = int(np.count_nonzero(above))
    slots_at_cutoff = k - n_above
    positives_above = float(np.count_nonzero(is_positive & above))

    tied_count = int(np.count_nonzero(tied))
    tied_positives = float(np.count_nonzero(is_positive & tied))
    expected_tied_positives = slots_at_cutoff * tied_positives / tied_count

    return float((positives_above + expected_tied_positives) / n_positive)


def evaluate_pu_ranking(
    positive_scores: Any,
    unlabeled_scores: Any,
    ks: Sequence[int] = DEFAULT_KS,
) -> dict[str, float]:
    """Evaluate held-out known positives against an unlabeled candidate pool.

    Parameters
    ----------
    positive_scores:
        Predicted interaction scores for held-out experimentally known positive
        lncRNA-miRNA pairs. Higher scores must mean stronger predicted
        interaction.
    unlabeled_scores:
        Predicted interaction scores for candidate unlabeled pairs. These are
        not assumed to be ground-truth negatives.
    ks:
        Requested cutoffs for Recall@K. A cutoff is returned only when
        ``1 <= K <= len(positive_scores) + len(unlabeled_scores)``.

    Returns
    -------
    dict
        JSON-safe ranking metrics. Percentile rank is scaled so 100 is best
        and 0 is worst. Exact score ties receive their average rank.
    """
    positives = _to_1d_finite_scores(positive_scores, "positive_scores")
    unlabeled = _to_1d_finite_scores(unlabeled_scores, "unlabeled_scores")

    scores = np.concatenate((positives, unlabeled))
    is_positive = np.concatenate(
        (
            np.ones(positives.size, dtype=bool),
            np.zeros(unlabeled.size, dtype=bool),
        )
    )

    metrics: dict[str, float] = {}
    for raw_k in ks:
        if isinstance(raw_k, bool) or not isinstance(raw_k, (int, np.integer)):
            raise ValueError("Each K must be an integer")
        k = int(raw_k)
        if 1 <= k <= scores.size:
            metrics[f"recall_at_{k}"] = _tie_aware_recall_at_k(
                scores=scores,
                is_positive=is_positive,
                k=k,
                n_positive=positives.size,
            )

    ranks = _average_descending_ranks(scores)
    positive_ranks = ranks[: positives.size]

    if scores.size == 1:
        positive_percentiles = np.array([100.0], dtype=np.float64)
    else:
        positive_percentiles = 100.0 * (
            (scores.size - positive_ranks) / (scores.size - 1)
        )

    metrics["mean_positive_percentile_rank"] = float(
        np.mean(positive_percentiles)
    )
    metrics["median_positive_percentile_rank"] = float(
        np.median(positive_percentiles)
    )
    return metrics


def _proxy_average_precision(scores: np.ndarray, is_positive: np.ndarray) -> float:
    """Average precision after assigning U label 0, with ties grouped."""
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_positive = is_positive[order]
    n_positive = int(np.count_nonzero(sorted_positive))

    cumulative_positive = 0
    cumulative_total = 0
    average_precision = 0.0

    start = 0
    while start < scores.size:
        end = start + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1

        group_positive = int(np.count_nonzero(sorted_positive[start:end]))
        group_total = end - start
        cumulative_positive += group_positive
        cumulative_total += group_total

        if group_positive:
            precision = cumulative_positive / cumulative_total
            recall_increment = group_positive / n_positive
            average_precision += precision * recall_increment

        start = end

    return float(average_precision)


def _proxy_auroc(scores: np.ndarray, is_positive: np.ndarray) -> float:
    """AUROC after assigning U label 0, using average ranks for score ties."""
    n_positive = int(np.count_nonzero(is_positive))
    n_unlabeled = scores.size - n_positive

    descending_ranks = _average_descending_ranks(scores)
    ascending_ranks = scores.size + 1.0 - descending_ranks
    positive_rank_sum = float(np.sum(ascending_ranks[is_positive]))

    mann_whitney_u = positive_rank_sum - n_positive * (n_positive + 1) / 2.0
    return float(mann_whitney_u / (n_positive * n_unlabeled))


def compute_legacy_proxy_metrics(
    positive_scores: Any,
    unlabeled_scores: Any,
) -> dict[str, float | str]:
    """Compute closed-world proxy AUPR/AUROC for literature comparison only.

    For these two metrics only, P is assigned label 1 and U is temporarily
    assigned label 0. U must not be described or interpreted as confirmed
    negatives.
    """
    positives = _to_1d_finite_scores(positive_scores, "positive_scores")
    unlabeled = _to_1d_finite_scores(unlabeled_scores, "unlabeled_scores")

    scores = np.concatenate((positives, unlabeled))
    is_positive = np.concatenate(
        (
            np.ones(positives.size, dtype=bool),
            np.zeros(unlabeled.size, dtype=bool),
        )
    )

    return {
        "proxy_aupr": _proxy_average_precision(scores, is_positive),
        "proxy_auroc": _proxy_auroc(scores, is_positive),
        "note": PROXY_METRIC_NOTE,
    }


def evaluate_pu_scores(
    positive_scores: Any,
    unlabeled_scores: Any,
    ks: Sequence[int] = DEFAULT_KS,
) -> dict[str, Any]:
    """Return PU ranking metrics plus explicitly labeled legacy proxy metrics."""
    positives = _to_1d_finite_scores(positive_scores, "positive_scores")
    unlabeled = _to_1d_finite_scores(unlabeled_scores, "unlabeled_scores")

    return {
        "n_positive": int(positives.size),
        "n_unlabeled": int(unlabeled.size),
        "n_candidates": int(positives.size + unlabeled.size),
        "ranking_metrics": evaluate_pu_ranking(positives, unlabeled, ks=ks),
        "legacy_proxy_metrics": compute_legacy_proxy_metrics(positives, unlabeled),
    }


def run_sanity_test() -> dict[str, Any]:
    """Run a tiny synthetic check in which every known positive ranks above U."""
    positive_scores = np.array([1.00, 0.99, 0.98, 0.97, 0.96], dtype=np.float64)
    unlabeled_scores = np.linspace(0.90, 0.00, 600, dtype=np.float64)

    result = evaluate_pu_scores(positive_scores, unlabeled_scores)
    ranking = result["ranking_metrics"]
    proxy = result["legacy_proxy_metrics"]

    for k in DEFAULT_KS:
        assert ranking[f"recall_at_{k}"] == 1.0
    assert ranking["mean_positive_percentile_rank"] > 99.0
    assert ranking["median_positive_percentile_rank"] > 99.0
    assert proxy["proxy_aupr"] == 1.0
    assert proxy["proxy_auroc"] == 1.0

    return result


if __name__ == "__main__":
    print(json.dumps(run_sanity_test(), indent=2, sort_keys=True))
