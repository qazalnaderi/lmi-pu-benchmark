"""Compare concatenated ML embeddings with explicit products for RN and nnPU."""

import argparse
from functools import partial
import os

import numpy as np
import torch

from lmi_pu.benchmark_core import (
    DEFAULT_SEEDS,
    build_ml_train_only,
    build_ml_view,
    split_pair_indices,
)
from lmi_pu.evaluation import evaluate_pu_scores

if __package__:
    from . import nnpu_svd_fusion as base
else:
    import nnpu_svd_fusion as base


METHODS = ("RN", "nnPU")
VIEWS = ("concat", "products")
METRICS = tuple(base.METRICS)


def pair_features(ids, mi_ml, lnc_ml, device, *, products):
    x = base.ml_features(ids, mi_ml, lnc_ml, device)
    if products:
        # Use 16 previously zero columns. The original ML blocks stay intact.
        x[:, :16] = x[:, 32:48] * x[:, 80:96]
    return x


def metrics(p, u):
    raw = evaluate_pu_scores(p, u, ks=(500,))
    return {name: raw[section][key] for name, (section, key) in base.METRICS.items()}


def print_metrics(label, values, *, signed=False):
    fmt = "+.6f" if signed else ".6f"
    print(f"  {label} | " + " | ".join(f"{name}={value:{fmt}}" for name, value in values.items()))


def run_seed(ml, seed, epochs, smoke, device):
    splits = split_pair_indices(ml, seed=seed)
    train_ml = build_ml_train_only(ml, splits)
    flat = train_ml.ravel(order="C")
    assert np.array_equal(np.flatnonzero(flat), np.sort(splits["pos_train"]))
    assert not flat[splits["pos_val"]].any() and not flat[splits["pos_test"]].any()
    mi, lnc = build_ml_view(train_ml, embed_dim=16)
    if mi.shape != (ml.shape[0], 16) or lnc.shape != (ml.shape[1], 16):
        raise ValueError("Expected rank-16 ML embeddings for both RNA types")
    mi_f32, lnc_f32 = mi.astype(np.float32), lnc.astype(np.float32)
    if not all(np.isfinite(x).all() for x in (mi, lnc, mi_f32, lnc_f32)):
        raise ValueError("Non-finite ML embeddings")

    tune, report = base.validation_halves(splits, seed)
    if sum(map(len, report)) < 500:
        raise ValueError("val_report needs at least 500 candidates for Recall@500")
    train = splits["pos_train"], splits["unl_train"]
    if smoke:
        train = train[0][:2048], train[1][:4096]

    print(f"\nSeed {seed} | train P/U={tuple(map(len, train))} | "
          f"val_tune P/U={tuple(map(len, tune))} | val_report P/U={tuple(map(len, report))}")
    fitted = {}
    for view in VIEWS:
        features = partial(pair_features, mi_ml=mi_f32, lnc_ml=lnc_f32,
                           device=device, products=view == "products")
        for method in METHODS:
            print(f"  fit {method} {view}")
            model, epoch, correction = base.train(method, train, tune, features, seed, epochs, device)
            fitted[method, view] = model, features, epoch, correction

    # Score the same reporting pairs only after selecting all four checkpoints.
    svd = metrics(*(base.svd_scores(ids, mi, lnc) for ids in report))
    print_metrics("val_report SVD", svd)
    results = {"SVD": svd}
    for (method, view), (model, features, epoch, correction) in fitted.items():
        label = f"{method} {view}"
        scores = metrics(*(base.predict_logits(model, ids, features) for ids in report))
        if method == "nnPU":
            scores["Correction rate (%)"] = 100.0 * correction
        results[label] = scores
        print_metrics(f"val_report {label} (epoch {epoch})", scores)

    deltas = {}
    for method in METHODS:
        plain, augmented = results[f"{method} concat"], results[f"{method} products"]
        delta = {name: augmented[name] - plain[name] for name in METRICS}
        if method == "nnPU":
            delta["Correction rate (pp)"] = augmented["Correction rate (%)"] - plain["Correction rate (%)"]
        deltas[f"{method} products - concat"] = delta

    for label, scores in results.items():
        if label != "SVD":
            deltas[f"{label} - SVD"] = {"Proxy AUPR": scores["Proxy AUPR"] - svd["Proxy AUPR"]}
    for label, values in deltas.items():
        print_metrics(f"paired {label}", values, signed=True)
    return results, deltas


def summarize(rows, label, *, signed=False):
    print(f"\n{label} over {len(rows)} seed(s) | mean +/- population SD")
    for name, metrics_by_name in rows[0].items():
        for metric in metrics_by_name:
            values = np.array([row[name][metric] for row in rows], dtype=float)
            fmt = "+.6f" if signed else ".6f"
            print(f"  {name} | {metric}={values.mean():{fmt}} +/- {values.std():.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Seed 42, one epoch, reduced training pool")
    mode.add_argument("--all-seeds", action="store_true", help="Seeds 42, 123, 2026, 15 epochs each")
    args = parser.parse_args()

    if not base.DATA_PATH.is_file():
        parser.exit(1, f"Missing ML matrix: {base.DATA_PATH.resolve()}\nRun from the repository root.\n")
    ml = np.loadtxt(base.DATA_PATH)
    if ml.ndim != 2 or not np.isfinite(ml).all() or not np.isin(ml, (0, 1)).all():
        raise ValueError("ML must be a finite two-dimensional binary matrix")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = DEFAULT_SEEDS if args.all_seeds else DEFAULT_SEEDS[:1]
    epochs = 1 if args.smoke else base.EPOCHS
    print(f"ML={ml.shape} | seeds={seeds} | epochs={epochs} | device={device} | prior={base.PRIOR}")
    print("Same 96->64->1 MLP, with or without 16 element-wise products.")
    print("Validation only. Checkpoints use val_tune, ranking uses val_report and raw neural logits.")
    print("Training positives contribute to their own SVD features. Proxy metrics temporarily code U as 0.")
    if args.smoke:
        print("SMOKE ONLY: shortened training for integration checks.")
    results, deltas = zip(*(run_seed(ml, seed, epochs, args.smoke, device) for seed in seeds))
    summarize(results, "val_report metrics")
    summarize(deltas, "Paired val_report differences", signed=True)


if __name__ == "__main__":
    main()