"""Five-fold scalar SVD self-inclusion audit for the existing SPMLMI benchmark."""

import argparse
from dataclasses import dataclass
import os
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import wasserstein_distance
import torch

from lmi_pu.benchmark_core import DEFAULT_SEEDS, build_ml_view, split_pair_indices
from lmi_pu.evaluation import compute_legacy_proxy_metrics

if __package__:
    from . import nnpu_bilinear_ablation as legacy
    from . import nnpu_svd_fusion as base
else:
    import nnpu_bilinear_ablation as legacy
    import nnpu_svd_fusion as base


FOLDS = 5
RANK = 16


@dataclass
class ScoreAudit:
    full: np.ndarray
    oof: np.ndarray
    matched: np.ndarray
    fold_id: np.ndarray
    full_view: tuple
    fold_tune: list


def fit_positive_edges(shape, ids, allowed):
    """Only IDs on the original training-positive allowlist may enter any fit."""
    if not allowed[ids].all() or np.unique(ids).size != len(ids):
        raise AssertionError("Invalid SVD fit IDs")
    matrix = np.zeros(shape, dtype=np.float64, order="C")
    matrix.ravel()[ids] = 1.0
    view = build_ml_view(matrix, embed_dim=RANK)
    for embedding, size in zip(view, shape):
        if embedding.shape != (size, RANK) or not np.isfinite(embedding).all():
            raise ValueError("Expected finite rank-16 embeddings")
    return view


def score_audit(shape, train, tune, seed):
    p, u = train
    size = int(np.prod(shape))
    train_ids = np.concatenate(train)
    tune_ids = np.concatenate(tune)
    if min(len(p), len(u)) < FOLDS:
        raise ValueError("Five folds require at least five P and five U pairs")
    if np.unique(train_ids).size != len(train_ids) or np.intersect1d(train_ids, tune_ids).size:
        raise AssertionError("Training pair IDs must be unique and disjoint from tuning")

    allowed = np.zeros(size, dtype=bool)
    allowed[p] = True
    full_view = fit_positive_edges(shape, p, allowed)
    full, oof, matched = (np.full(size, np.nan) for _ in range(3))
    full[train_ids] = base.svd_scores(train_ids, *full_view)
    full[tune_ids] = base.svd_scores(tune_ids, *full_view)
    fold_id = np.full(size, -1, dtype=np.int8)
    rng = np.random.default_rng(seed)
    p_folds, u_folds = (np.array_split(rng.permutation(ids), FOLDS) for ids in train)
    fold_tune = []

    for fold, (held_p, held_u) in enumerate(zip(p_folds, u_folds)):
        held = np.concatenate((held_p, held_u))
        keep = p[~np.isin(p, held_p)]
        if (np.intersect1d(keep, held).size or len(keep) + len(held_p) != len(p)
                or (fold_id[held] != -1).any()):
            raise AssertionError("Fold exclusion or exactly-once assignment failed")
        oof_view = fit_positive_edges(shape, keep, allowed)
        oof[held] = base.svd_scores(held, *oof_view)
        fold_id[held] = fold
        fold_tune.append(base.svd_scores(tune_ids, *oof_view))

        # Equal-size inclusion control. Replace random donor positives with held P.
        donors = rng.choice(keep, size=len(held_p), replace=False)
        include = np.concatenate((keep[~np.isin(keep, donors)], held_p))
        if len(include) != len(keep) or not np.isin(held_p, include).all():
            raise AssertionError("Matched-size control failed")
        matched_view = fit_positive_edges(shape, include, allowed)
        matched[held] = base.svd_scores(held, *matched_view)
        print(f"  fold {fold + 1}: fit P={len(keep)}, held P/U={len(held_p)}/{len(held_u)}")

    assigned = np.flatnonzero(fold_id >= 0)
    np.testing.assert_array_equal(assigned, np.sort(train_ids))
    if not np.isfinite(oof[train_ids]).all() or not np.isfinite(matched[train_ids]).all():
        raise ValueError("Every training pair needs one finite score per arm")
    return ScoreAudit(full, oof, matched, fold_id, full_view, fold_tune)


def describe(label, scores):
    q05, q25, median, q75, q95 = np.quantile(scores, (0.05, 0.25, 0.5, 0.75, 0.95))
    legacy.print_metrics(label, {
        "mean": scores.mean(), "median": median, "SD": scores.std(),
        "q05": q05, "q25": q25, "q75": q75, "q95": q95,
    })


def separation(label, p, u):
    proxy = compute_legacy_proxy_metrics(p, u)
    gap = float(p.mean() - u.mean())
    legacy.print_metrics(label, {
        "P-U mean gap": gap, "Proxy AUPR": proxy["proxy_aupr"], "Proxy AUROC": proxy["proxy_auroc"],
    })
    return gap


def diagnostics(audit, train, tune):
    p, u = train
    vp, vu = tune
    gaps = {}
    for label, scores in (("Train full", audit.full), ("Train OOF", audit.oof),
                          ("Train matched-size included", audit.matched)):
        describe(f"{label} P", scores[p])
        describe(f"{label} U", scores[u])
        gaps[label] = separation(label, scores[p], scores[u])
    describe("val_tune full P", audit.full[vp])
    describe("val_tune full U", audit.full[vu])
    val_gap = separation("val_tune full", audit.full[vp], audit.full[vu])

    summary = {}
    for ids, group, val_ids in ((p, "P", vp), (u, "U", vu)):
        full_oof = audit.full[ids] - audit.oof[ids]
        included_oof = audit.matched[ids] - audit.oof[ids]
        describe(f"paired Train full - OOF {group}", full_oof)
        describe(f"paired Train matched-size included - OOF {group}", included_oof)
        distance = wasserstein_distance(audit.oof[ids], audit.full[val_ids])
        mean_diff = audit.oof[ids].mean() - audit.full[val_ids].mean()
        legacy.print_metrics(f"Train OOF vs val_tune full {group}", {
            "mean difference": mean_diff, "Wasserstein distance": distance,
        }, signed=True)
        summary[f"Train full - OOF {group}"] = {"Mean score delta": full_oof.mean()}
        summary[f"Train matched-size included - OOF {group}"] = {
            "Mean score delta": included_oof.mean(),
        }
        summary[f"Train OOF vs val_tune full {group}"] = {
            "Mean score delta": mean_diff, "Wasserstein distance": distance,
        }

    # The same external tuning pairs are absent from all five 80% fits and the 100% fit.
    val_ids = np.concatenate(tune)
    val_full = audit.full[val_ids]
    val_proxy = compute_legacy_proxy_metrics(audit.full[vp], audit.full[vu])
    size_rows = []
    for fold, reduced in enumerate(audit.fold_tune, 1):
        delta = val_full - reduced
        proxy = compute_legacy_proxy_metrics(reduced[:len(vp)], reduced[len(vp):])
        row = {
            "P mean score delta": delta[:len(vp)].mean(),
            "U mean score delta": delta[len(vp):].mean(),
            "Proxy AUPR delta": val_proxy["proxy_aupr"] - proxy["proxy_aupr"],
            "Proxy AUROC delta": val_proxy["proxy_auroc"] - proxy["proxy_auroc"],
        }
        size_rows.append(row)
        legacy.print_metrics(f"paired val_tune full - 80% fit {fold}", row, signed=True)
    summary["val_tune full - 80% fit (fold mean)"] = {
        key: np.mean([row[key] for row in size_rows]) for key in size_rows[0]
    }
    closure = abs(gaps["Train full"] - val_gap) - abs(gaps["Train OOF"] - val_gap)
    summary["Train P-U gap distance to val_tune"] = {"Reduction in absolute distance": closure}
    return summary, closure


def scalar_features(scores, device):
    """One raw scalar in the first of 96 columns. NaN marks unavailable IDs."""
    values = scores.astype(np.float32)

    def features(ids):
        selected = values[ids]
        if not np.isfinite(selected).all():
            raise ValueError("Unavailable or non-finite scalar feature")
        x = np.zeros((len(ids), 96), dtype=np.float32)
        x[:, 0] = selected
        return torch.from_numpy(x).to(device)

    return features


def run_seed(ml, seed, epochs, smoke, device):
    splits = split_pair_indices(ml, seed=seed)
    train = splits["pos_train"], splits["unl_train"]
    tune, report = base.validation_halves(splits, seed)
    print(f"\nSeed {seed} | Train P/U={tuple(map(len, train))} | "
          f"val_tune P/U={tuple(map(len, tune))} | val_report P/U={tuple(map(len, report))}")
    audit = score_audit(ml.shape, train, tune, seed)
    diag, closure = diagnostics(audit, train, tune)

    tune_ids = np.concatenate(tune)
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(audit.oof)), np.sort(np.concatenate(train)))
    audit.oof[tune_ids] = audit.full[tune_ids]
    fit_pairs = (train[0][:2048], train[1][:4096]) if smoke else train
    fitted = {}
    for arm, scores in (("full", audit.full), ("oof", audit.oof)):
        features = scalar_features(scores, device)
        for method in legacy.METHODS:
            print(f"  fit {method} {arm}")
            fitted[method, arm] = base.train(method, fit_pairs, tune, features, seed, epochs, device)

    # Report IDs are scored only after all four checkpoints are fixed.
    report_scores = tuple(base.svd_scores(ids, *audit.full_view) for ids in report)
    table = np.full(ml.size, np.nan)
    for ids, scores, label in zip(report, report_scores, ("P", "U")):
        table[ids] = scores
        describe(f"val_report full {label}", scores)
    separation("val_report full", *report_scores)
    features = scalar_features(table, device)
    results = {"Direct SVD": legacy.metrics(*report_scores)}
    for (method, arm), (model, epoch, correction) in fitted.items():
        result = legacy.metrics(*(base.predict_logits(model, ids, features) for ids in report))
        result["Epoch"] = epoch
        if method == "nnPU":
            result["Correction rate (%)"] = 100.0 * correction
        results[f"{method} {arm}"] = result
    for label, result in results.items():
        legacy.print_metrics(f"val_report {label}", result)

    deltas = {}
    for method in legacy.METHODS:
        oof, full = results[f"{method} oof"], results[f"{method} full"]
        deltas[f"{method} OOF - full"] = {
            ("Correction rate (pp)" if key == "Correction rate (%)" else key): oof[key] - full[key]
            for key in full
        }
        for arm in ("full", "oof"):
            label = f"{method} {arm}"
            deltas[f"{label} - Direct SVD"] = {
                key: results[label][key] - results["Direct SVD"][key] for key in legacy.METRICS
            }
    for label, delta in deltas.items():
        legacy.print_metrics(f"paired {label}", delta, signed=True)
    return results, deltas, diag, closure


def synthetic_matrix():
    rng = np.random.default_rng(941)
    return (rng.random((80, 100)) < 0.12).astype(np.float64)


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ml = synthetic_matrix()
        cls.splits = split_pair_indices(cls.ml, seed=42)
        cls.train = cls.splits["pos_train"], cls.splits["unl_train"]
        cls.tune, cls.report = base.validation_halves(cls.splits, 42)

    def audited_scores(self):
        with patch("builtins.print"):
            return score_audit(self.ml.shape, self.train, self.tune, 42)

    def test_fold_coverage_and_exact_fit_contents(self):
        matrices = []
        original_fit = build_ml_view

        def record(matrix, embed_dim):
            matrices.append(np.flatnonzero(matrix))
            return original_fit(matrix, embed_dim=embed_dim)

        # Patch this function's global even when the script runs as __main__.
        with patch.dict(fit_positive_edges.__globals__, {"build_ml_view": record}), patch("builtins.print"):
            result = score_audit(self.ml.shape, self.train, self.tune, 42)
        p, u = self.train
        ids = np.concatenate(self.train)
        np.testing.assert_array_equal(np.flatnonzero(np.isfinite(result.oof)), np.sort(ids))
        self.assertTrue(np.isfinite(result.matched[ids]).all())
        self.assertEqual(len(matrices), 1 + 2 * FOLDS)
        np.testing.assert_array_equal(matrices[0], np.sort(p))
        forbidden = np.r_[self.splits["pos_val"], self.splits["pos_test"]]
        for fit in matrices:
            self.assertEqual(np.intersect1d(fit, forbidden).size, 0)
        for fold in range(FOLDS):
            keep, matched = matrices[1 + 2 * fold:3 + 2 * fold]
            held_p = p[result.fold_id[p] == fold]
            held_u = u[result.fold_id[u] == fold]
            self.assertGreater(len(held_p), 0)
            self.assertGreater(len(held_u), 0)
            self.assertEqual(np.intersect1d(keep, np.r_[held_p, held_u]).size, 0)
            np.testing.assert_array_equal(keep, np.sort(p[result.fold_id[p] != fold]))
            self.assertEqual(len(keep), len(matched))
            self.assertTrue(np.isin(held_p, matched).all())
            matrix = np.zeros_like(self.ml)
            matrix.ravel()[keep] = 1.0
            held = np.r_[held_p, held_u]
            mi, lnc = build_ml_view(matrix, embed_dim=RANK)
            np.testing.assert_array_equal(result.oof[held], base.svd_scores(held, mi, lnc))

    def test_c_order_scalar_and_rotation_invariance(self):
        rng = np.random.default_rng(9)
        mi, lnc = rng.normal(size=(4, 3)), rng.normal(size=(7, 3))
        ids = np.array([0, 6, 7, 16, 27])
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        expected = (mi @ lnc.T).ravel(order="C")[ids]
        np.testing.assert_allclose(base.svd_scores(ids, mi, lnc), expected, atol=1e-14)
        np.testing.assert_allclose(base.svd_scores(ids, mi @ rotation, lnc @ rotation), expected, atol=1e-14)

    def test_deterministic_raw_features_and_pool_guard(self):
        first, second = self.audited_scores(), self.audited_scores()
        for key in ("full", "oof", "matched", "fold_id"):
            np.testing.assert_array_equal(getattr(first, key), getattr(second, key))
        for a, b in zip(first.fold_tune, second.fold_tune):
            np.testing.assert_array_equal(a, b)
        ids = self.train[0][:12]
        features = scalar_features(first.oof, torch.device("cpu"))
        x = features(ids).numpy()
        self.assertEqual(x.shape, (len(ids), 96))
        np.testing.assert_array_equal(x[:, 0], first.oof[ids].astype(np.float32))
        self.assertTrue(np.isfinite(x).all())
        self.assertFalse(x[:, 1:].any())
        with self.assertRaises(ValueError):
            features(self.report[0][:1])
        with self.assertRaises(ValueError):
            features(self.splits["pos_test"][:1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Run synthetic audit unit tests")
    mode.add_argument("--smoke", action="store_true", help="Synthetic dataset, one seed and one epoch")
    mode.add_argument("--all-seeds", action="store_true", help="SPMLMI, three seeds and 15 epochs")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if args.self_test:
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(AuditTests)
        )
        raise SystemExit(0 if result.wasSuccessful() else 1)

    if args.smoke:
        print("SYNTHETIC SMOKE ONLY. Metrics are integration checks.")
        ml, seeds, epochs = synthetic_matrix(), DEFAULT_SEEDS[:1], 1
    else:
        if not base.DATA_PATH.is_file():
            parser.error(f"Missing ML matrix: {base.DATA_PATH.resolve()}")
        ml, seeds, epochs = np.loadtxt(base.DATA_PATH), DEFAULT_SEEDS, base.EPOCHS
        if ml.shape != (262, 3150) or not np.isin(ml, (0, 1)).all() or np.count_nonzero(ml) != 39366:
            raise ValueError("Expected the binary SPMLMI matrix with 39,366 observed positives")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"ML={ml.shape} | seeds={seeds} | epochs={epochs} | device={device} | prior={base.PRIOR}")
    print("Raw scalar dot products; no scaling or alignment. Tuning and reporting are separate.")
    results, deltas, diag, closure = zip(*(run_seed(ml, seed, epochs, args.smoke, device) for seed in seeds))
    legacy.summarize(results, "val_report metrics")
    legacy.summarize(deltas, "Paired val_report differences", signed=True)
    legacy.summarize(diag, "Distribution contrasts", signed=True)
    for method in legacy.METHODS:
        ap = [row[f"{method} OOF - full"]["Proxy AUPR"] for row in deltas]
        print(f"{method}: (P-U gap-distance reduction, paired report AUPR delta) by seed "
              + ", ".join(f"{seed}=({gap:+.6f}, {delta:+.6f})" for seed, gap, delta in zip(seeds, closure, ap)))
    print("Equal-size swaps also change donor edges. OOF fits are smaller than the full Validation fit.")
    print("Train/Validation P-U gap alignment has no guaranteed direction of effect on ranking.")


if __name__ == "__main__":
    main()