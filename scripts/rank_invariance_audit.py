"""Compare established neural logits with direct SVD on pair-wise val_report."""

import argparse
from copy import deepcopy
from functools import partial
import os

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr
import torch

from lmi_pu.benchmark_core import DEFAULT_SEEDS

if __package__:
    from . import nnpu_interaction_feature_ablation as views
    from . import nnpu_svd_fusion as base
else:
    import nnpu_interaction_feature_ablation as views
    import nnpu_svd_fusion as base


VIEWS = ("svd_scalar", "products_only", "concat")
SAMPLE = 200_000
TOP_K = (100, 500, 1000)


def sample_comparisons(n, seed):
    """Uniform distinct unordered candidate comparisons without replacement."""
    ends = np.cumsum(np.arange(1, n, dtype=np.int64))
    total = int(ends[-1])
    index = np.random.default_rng(seed).choice(total, min(SAMPLE, total), replace=False)
    j = np.searchsorted(ends, index, side="right") + 1
    return index - j * (j - 1) // 2, j


def inversions(reference, scores, sample):
    i, j = sample
    a, b = np.sign(reference[i] - reference[j]), np.sign(scores[i] - scores[j])
    tied = (a == 0) | (b == 0)
    count = int(np.count_nonzero(a * b < 0))
    eligible = len(i) - int(tied.sum())
    return {
        "sample": len(i), "inversions": count,
        "inversions_pct_eligible": 100 * count / eligible if eligible else np.nan,
        "excluded_ties": int(tied.sum()),
        "new_ties_in_sample": int(np.count_nonzero((a != 0) & (b == 0))),
        "broken_ties_in_sample": int(np.count_nonzero((a == 0) & (b != 0))),
    }


def monotonicity(reference, scores):
    order = np.argsort(reference, kind="stable")
    x, y = reference[order], scores[order]
    starts = np.r_[0, np.flatnonzero(x[1:] != x[:-1]) + 1]
    low = np.minimum.reduceat(y, starts)
    high = np.maximum.reduceat(y, starts)
    spread = float(np.max(high - low))
    reversal = float(max(0, np.max(np.maximum.accumulate(high)[:-1] - low[1:], initial=0)))
    tolerance = 8 * np.finfo(np.float32).eps * max(1, float(np.max(np.abs(y))))
    return {
        "exact_strict": bool(spread == 0 and (high[:-1] < low[1:]).all()),
        "strict_compatible_with_tolerance": bool(spread <= tolerance and reversal <= tolerance),
        "equal_svd_logit_spread": spread, "largest_order_reversal": reversal, "tolerance": tolerance,
    }


def rank_diagnostics(reference, scores, ids, n_positive, sample):
    _, counts = np.unique(scores, return_counts=True)
    tied_groups = counts[counts > 1]
    tied_outputs = int(tied_groups.sum())
    result = {"unique": len(counts), "tied_groups": len(tied_groups),
              "tied_outputs": tied_outputs, "tied_outputs_pct": 100 * tied_outputs / len(scores),
              **inversions(reference, scores, sample), **monotonicity(reference, scores)}
    for group, part in (("all", slice(None)), ("P", slice(0, n_positive)),
                        ("U", slice(n_positive, None))):
        x, y = reference[part], scores[part]
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            rho = tau = np.nan
        else:
            rho, tau = spearmanr(x, y).statistic, kendalltau(x, y, variant="b").statistic
        result[f"Spearman {group}"], result[f"Kendall tau-b {group}"] = rho, tau
    ref_order, model_order = (np.lexsort((ids, -values)) for values in (reference, scores))
    for k in TOP_K:
        actual = min(k, len(ids))
        result[f"Top {k} overlap"] = len(np.intersect1d(ref_order[:actual], model_order[:actual]))
        result[f"Top {k} denominator"] = actual
    return result


def precision_diagnostics(logits, double_logits, sample):
    raw = logits.numpy().astype(np.float64)
    result = {}
    for label, values in (("sigmoid32", logits.sigmoid().numpy().astype(np.float64)),
                          ("sigmoid64", logits.double().sigmoid().numpy()),
                          ("forward64", double_logits.numpy())):
        details = inversions(raw, values, sample)
        result[label] = {
            "changed_midranks": int(np.count_nonzero(rankdata(raw) != rankdata(values))),
            "saturated_0_or_1": int(np.count_nonzero((values == 0) | (values == 1)))
            if label.startswith("sigmoid") else 0,
            **details,
        }
    return result


def run_seed(ml, seed, epochs, smoke, device):
    train, tune, report, mi, lnc, mi32, lnc32 = views.prepare_seed(ml, seed, device)
    if smoke:
        train = train[0][:2048], train[1][:4096]
    fitted = {}
    for view in VIEWS:
        features = partial(views.pair_features, mi=mi32, lnc=lnc32, device=device, view=view)
        for method in views.legacy.METHODS:
            print(f"Seed {seed} | fit {method} {view}")
            model, epoch, _ = base.train(method, train, tune, features, seed, epochs, device)
            fitted[method, view] = model, epoch, features
    ids = np.concatenate(report)
    n_p = len(report[0])
    sample = sample_comparisons(len(ids), seed)
    if not smoke:
        assert len(sample[0]) >= 100_000
    reference = base.svd_scores(ids, mi, lnc)
    result = {}
    for name, scores, epoch, precision in (
        ("SVD", reference, None, {"SVD cast to float32": inversions(
            reference, reference.astype(np.float32), sample)}),
    ):
        result[name] = {"epoch": epoch, **views.legacy.metrics(scores[:n_p], scores[n_p:]),
                        **rank_diagnostics(reference, scores, ids, n_p, sample), "precision": precision}
    for (method, view), (model, epoch, features) in fitted.items():
        logits = base.predict_logits(model, ids, features)
        # Reevaluate the same weights and already-quantized inputs in float64.
        double = base.predict_logits(deepcopy(model).double(), ids,
                                     lambda batch: features(batch).double())
        scores = logits.numpy().astype(np.float64)
        name = f"{method} {view}"
        result[name] = {"epoch": epoch, **views.legacy.metrics(scores[:n_p], scores[n_p:]),
                        **rank_diagnostics(reference, scores, ids, n_p, sample),
                        "precision": precision_diagnostics(logits, double, sample)}
    for name, row in result.items():
        print(f"Seed {seed} | {name} | {row}")
    return result


def summarize(results):
    for name in results[0]:
        for key, value in results[0][name].items():
            if value is not None and key != "precision":
                values = np.array([row[name][key] for row in results], dtype=float)
                print(f"{name} | {key}={values.mean():.9g} +/- {values.std():.9g}")


def self_test():
    x = np.arange(701, dtype=float)
    sample = sample_comparisons(len(x), 42)
    i, j = sample
    assert len(i) == SAMPLE and (i < j).all()
    assert np.unique(j * (j - 1) // 2 + i).size == SAMPLE
    np.testing.assert_array_equal(sample, sample_comparisons(len(x), 42))
    for y, expected in ((3 * x + 2, 1), (-3 * x + 2, -1)):
        result = rank_diagnostics(x, y, x.astype(int), 200, sample)
        np.testing.assert_allclose([result["Spearman all"], result["Kendall tau-b all"]], expected)
        assert result["inversions"] == (0 if expected == 1 else SAMPLE)
        assert result["exact_strict"] == (expected == 1)
    assert rank_diagnostics(x, np.floor(x / 10), x.astype(int), 200, sample)["excluded_ties"] > 0
    print("Synthetic tests passed: increasing, decreasing, ties, and deterministic unique sampling.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--all-seeds", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    self_test()
    if args.smoke:
        print("SYNTHETIC SMOKE ONLY")
        ml = (np.random.default_rng(941).random((80, 100)) < 0.12).astype(float)
    else:
        ml = np.loadtxt(base.DATA_PATH)
    seeds = DEFAULT_SEEDS[:1] if args.smoke else DEFAULT_SEEDS
    print(f"device={device}; Top-k breaks ties by ascending flat pair ID")
    summarize([run_seed(ml, seed, 1 if args.smoke else base.EPOCHS, args.smoke, device)
               for seed in seeds])


if __name__ == "__main__":
    main()