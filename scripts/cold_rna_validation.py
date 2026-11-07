"""Cold-lncRNA and cold-miRNA evaluation inside the original SPMLMI split."""

import argparse
from functools import partial
import os

import numpy as np
import torch

from lmi_pu.benchmark_core import DEFAULT_SEEDS, build_ml_view, build_similarity_views, load_matrices, split_pair_indices
from lmi_pu.evaluation import evaluate_pu_scores

if __package__:
    from . import nnpu_interaction_feature_ablation as views
    from . import nnpu_svd_fusion as base
else:
    import nnpu_interaction_feature_ablation as views
    import nnpu_svd_fusion as base


SCENARIOS = {"cold-lncRNA": 1, "cold-miRNA": 0}
VIEWS = ("concat", "products_only", "similarity_only")
KS = (100, 500)


def cold_split(shape, splits, seed, axis):
    def entity(ids):
        return divmod(ids, shape[1])[axis]

    original_train = splits["pos_train"], splits["unl_train"]
    eligible = np.unique(entity(original_train[0]))
    count = min(round(0.20 * shape[axis]), len(eligible) - 1)
    if count < 1:
        raise ValueError("Too few train-positive RNA entities for a cold split")
    rng = np.random.default_rng(np.random.SeedSequence([seed, axis]))
    held = np.sort(rng.choice(eligible, count, replace=False))
    train = tuple(ids[~np.isin(entity(ids), held)] for ids in original_train)
    matrix = np.zeros(shape, dtype=np.float64)
    matrix.ravel()[train[0]] = 1
    degrees = matrix.sum(axis=1), matrix.sum(axis=0)
    original_tune, original_report = base.validation_halves(splits, seed)
    tune = tuple(ids[(degrees[0][ids // shape[1]] > 0) & (degrees[1][ids % shape[1]] > 0)]
                 for ids in original_tune)
    report = tuple(ids[np.isin(entity(ids), held)] for ids in original_report)

    np.testing.assert_array_equal(np.flatnonzero(matrix), np.sort(train[0]))
    assert not degrees[axis][held].any()
    assert all(not np.isin(entity(ids), held).any() for ids in (*train, *tune))
    assert all(np.isin(entity(ids), held).all() for ids in report)
    assert np.unique(np.concatenate((*train, *tune, *report))).size == sum(
        map(len, (*train, *tune, *report)))
    return held, train, tune, report, matrix, degrees


def ml_view(matrix, degrees):
    embeddings = build_ml_view(matrix, embed_dim=16)
    residuals = []
    for degree, embedding in zip(degrees, embeddings):
        if embedding.shape != (len(degree), 16) or not np.isfinite(embedding).all():
            raise ValueError("Expected finite rank-16 ML embeddings")
        zero = degree == 0
        residual = float(np.max(np.abs(embedding[zero]), initial=0))
        assert residual <= 1e-10, "Unexpected signal in structurally zero ML embeddings"
        residuals.append(residual)
        # Remove only floating-point residue from structurally zero rows/columns.
        embedding[zero] = 0
    return embeddings, residuals


def similarity_features(ids, mi_sim, lnc_sim, device):
    i, j = divmod(ids, len(lnc_sim))
    x = np.zeros((len(ids), 96), dtype=np.float32)
    x[:, :32], x[:, 48:80] = mi_sim[i], lnc_sim[j]
    return torch.from_numpy(x).to(device)


def metrics(p, u):
    n = len(p) + len(u)
    labels = ("Proxy AUPR", "Proxy AUROC", "Mean positive percentile rank",
              *(f"Recall@{k}" for k in KS))
    if not len(p) or not len(u):
        return {key: np.nan for key in labels}
    raw = evaluate_pu_scores(p, u, ks=tuple(min(k, n) for k in KS))
    proxy, ranking = raw["legacy_proxy_metrics"], raw["ranking_metrics"]
    return {"Proxy AUPR": proxy["proxy_aupr"], "Proxy AUROC": proxy["proxy_auroc"],
            "Mean positive percentile rank": ranking["mean_positive_percentile_rank"],
            **{f"Recall@{k}": ranking[f"recall_at_{min(k, n)}"] for k in KS}}


def score_cold(model, view, ids, features, shape, axis):
    if view == "products_only":
        # Every candidate has the same zero feature vector.
        one = base.predict_logits(model, ids[:1], features).item()
        return np.full(len(ids), one)
    if view == "concat":
        # Identical opposite-side entities have identical cold inputs.
        opposite = divmod(ids, shape[1])[1 - axis]
        _, first, inverse = np.unique(opposite, return_index=True, return_inverse=True)
        return base.predict_logits(model, ids[first], features).numpy()[inverse]
    return base.predict_logits(model, ids, features).numpy()


def run_seed(ml, sim, seed, scenario, epochs, smoke, device):
    axis = SCENARIOS[scenario]
    splits = split_pair_indices(ml, seed)
    held, train, tune, report, matrix, degrees = cold_split(ml.shape, splits, seed, axis)
    (mi, lnc), residuals = ml_view(matrix, degrees)
    mi32, lnc32 = mi.astype(np.float32), lnc.astype(np.float32)
    if smoke:
        train = train[0][:2048], train[1][:4096]
    n_p, n_u = map(len, report)
    n = n_p + n_u
    metadata = {"held": len(held), "train_P": int(matrix.sum()), "fit_P": len(train[0]),
                "fit_U": len(train[1]), "tune_P": len(tune[0]), "tune_U": len(tune[1]),
                "report_P": n_p, "report_U": n_u, "candidates": n,
                "prevalence": n_p / n if n else np.nan}
    for k in KS:
        metadata[f"effective_k_{k}"] = min(k, n)
        metadata[f"max_recall_{k}"] = min(k, n_p) / n_p if n_p else np.nan
    print(f"{scenario} seed {seed} | {metadata}")
    print(f"  zero-degree ML rows/cols: {tuple(int((d == 0).sum()) for d in degrees)}; "
          f"max isolated pre-zero residuals={residuals}; held-side zero vectors={len(held)}")
    results = {}
    if not n_p or not n_u:
        print("  Missing a reporting class; proxy comparison undefined.")
        return metadata, results
    if min(n_p, n_u) < 10:
        print("  Fewer than ten candidates in a reporting class; metrics are unstable.")
    ids = np.concatenate(report)
    if min(map(len, (*train, *tune))) == 0:
        print("  Missing a training or tuning class; skipping neural fitting.")
    else:
        fitted = {}
        for view in VIEWS:
            features = (partial(similarity_features, mi_sim=sim[0], lnc_sim=sim[1], device=device)
                        if view == "similarity_only" else
                        partial(views.pair_features, mi=mi32, lnc=lnc32, device=device, view=view))
            for method in views.legacy.METHODS:
                print(f"  fit {method} {view}")
                fitted[method, view] = (*base.train(method, train, tune, features, seed, epochs, device),
                                        features)

        for start in range(0, len(ids), base.SCORE_BATCH):
            batch = ids[start:start + base.SCORE_BATCH]
            product = views.pair_features(batch, mi32, lnc32, device, view="products_only")
            concat = views.pair_features(batch, mi32, lnc32, device, view="concat")
            assert not torch.count_nonzero(product).item()
            block = slice(32, 48) if axis == 0 else slice(80, 96)
            assert not torch.count_nonzero(concat[:, block]).item()
        print("  Cold products are all zero; concat can use only the opposite RNA.")
        for (method, view), (model, epoch, correction, features) in fitted.items():
            score = score_cold(model, view, ids, features, ml.shape, axis)
            row = metrics(score[:n_p], score[n_p:])
            row.update(epoch=epoch, unique_scores=int(np.unique(score).size))
            if method == "nnPU":
                row["correction_pct"] = 100 * correction
            results[f"{method} {view}"] = row

    direct = base.svd_scores(ids, mi, lnc)
    assert not np.count_nonzero(direct)
    baseline = metrics(direct[:n_p], direct[n_p:])
    baseline["unique_scores"] = 1
    results = {"Direct SVD / prevalence": baseline, **results}
    for name, row in results.items():
        paired = {f"paired {key} vs SVD": value - baseline[key]
                  for key, value in row.items() if key in baseline and key != "unique_scores"}
        print(f"{scenario} seed {seed} | {name} | {row} | {paired}")
        if row["unique_scores"] == 1:
            print("  Constant ranking: AUPR is observed prevalence, AUROC is 0.5, "
                  "and recall is the random tie-breaking expectation.")
    return metadata, results


def summarize(rows, scenario):
    print(f"{scenario} summary, mean +/- population SD over evaluable seeds")
    names = dict.fromkeys(name for _, results in rows for name in results)
    for name in names:
        paired_rows = [(r[name], r["Direct SVD / prevalence"]) for _, r in rows if name in r]
        values, _ = zip(*paired_rows)
        for key in values[0]:
            data = np.array([row[key] for row in values])
            text = f"{scenario} | {name} | {key}={data.mean():.8g} +/- {data.std():.8g}; n={len(data)}"
            if key in ("Proxy AUPR", "Proxy AUROC", "Mean positive percentile rank",
                       "Recall@100", "Recall@500"):
                delta = np.array([x[key] - y[key] for x, y in paired_rows])
                text += f"; paired vs SVD={delta.mean():+.8g} +/- {delta.std():.8g}"
            print(text)


def self_test():
    rng = np.random.default_rng(941)
    ml = (rng.random((80, 100)) < 0.12).astype(float)
    splits = split_pair_indices(ml, 42)
    for axis in SCENARIOS.values():
        held, train, tune, report, matrix, degrees = cold_split(ml.shape, splits, 42, axis)
        np.testing.assert_array_equal(held, cold_split(ml.shape, splits, 42, axis)[0])
        assert set(held).issubset(set(divmod(splits["pos_train"], ml.shape[1])[axis]))
        assert not np.intersect1d(np.r_[*train, *tune, *report], np.r_[splits["pos_test"], splits["unl_test"]]).size
        for actual, previous in zip(report, base.validation_halves(splits, 42)[1]):
            np.testing.assert_array_equal(actual, previous[np.isin(divmod(previous, ml.shape[1])[axis], held)])
        (mi, lnc), _ = ml_view(matrix, degrees)
        assert not base.svd_scores(np.concatenate(report), mi, lnc).any()
    values = metrics(np.zeros(3), np.zeros(7))
    assert values["Proxy AUPR"] == 0.3 and values["Proxy AUROC"] == 0.5
    assert values["Recall@100"] == 1.0
    assert np.isnan(metrics(np.zeros(0), np.zeros(2))["Proxy AUROC"])
    print("Synthetic tests passed: both holdout axes, deterministic boundaries, zero SVD, "
          "constant scores, and missing-class behavior.")
    return ml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--all-seeds", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ml = self_test()
    if args.smoke:
        print("SYNTHETIC SMOKE ONLY")
        rng = np.random.default_rng(17)
        a, b = (rng.normal(size=(n, 40)) for n in ml.shape)
        ls, ms = b @ b.T, a @ a.T
    else:
        ml, ls, ms = load_matrices(base.DATA_PATH.parent)
    for name, matrix in (("LS", ls), ("MS", ms)):
        print(f"{name} shape={matrix.shape}; max asymmetry={np.max(np.abs(matrix - matrix.T)):.4g}; "
              f"diag range=[{matrix.diagonal().min():.4g}, {matrix.diagonal().max():.4g}]")
    print("Published LS/MS use expression similarities on IDs matched to the interaction cohort. "
          "Numeric files have positional axes and do not independently certify identifier order "
          "or feature provenance. Their full-cohort projection is transductive.")
    sim = build_similarity_views(ls, ms)
    if any(x.shape[1] != 32 or not np.isfinite(x).all() for x in sim):
        raise ValueError("Expected finite 32D similarity embeddings")
    seeds = DEFAULT_SEEDS[:1] if args.smoke else DEFAULT_SEEDS
    print(f"device={device}; historical pair-wise direct SVD AUPR=0.794468 "
          "(different candidate pool and prevalence)")
    for scenario in SCENARIOS:
        summarize([run_seed(ml, sim, seed, scenario, 1 if args.smoke else base.EPOCHS,
                            args.smoke, device) for seed in seeds], scenario)


if __name__ == "__main__":
    main()