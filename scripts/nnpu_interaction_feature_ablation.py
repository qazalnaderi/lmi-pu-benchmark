"""Compare four fixed SVD-derived feature views for RN and nnPU on Validation."""

import argparse
from functools import partial
import os

import numpy as np
import torch
from torch import nn

from lmi_pu.benchmark_core import DEFAULT_SEEDS, build_ml_train_only, build_ml_view, split_pair_indices

if __package__:
    from . import nnpu_bilinear_ablation as legacy
    from . import nnpu_svd_fusion as base
else:
    import nnpu_bilinear_ablation as legacy
    import nnpu_svd_fusion as base


VIEWS = ("concat", "products_only", "concat_products", "svd_scalar")
CONTRASTS = (
    ("concat_products", "concat"),
    ("products_only", "concat"),
    ("concat_products", "products_only"),
    ("products_only", "svd_scalar"),
    ("svd_scalar", "concat"),
)


def pair_features(ids, mi, lnc, device, *, view):
    if view not in VIEWS:
        raise ValueError(f"Unknown feature view: {view}")
    x = legacy.pair_features(ids, mi, lnc, device, products=view != "concat")
    if view in ("products_only", "svd_scalar"):
        x[:, 16:] = 0
    if view == "svd_scalar":
        dot = x[:, :16].sum(dim=1)
        x[:, :16] = 0
        x[:, 0] = dot
    return x


def check_architecture(model):
    layers = tuple(model.net.children())
    assert tuple(map(type, layers)) == (nn.Linear, nn.ReLU, nn.Linear)
    first, _, last = layers
    assert (first.in_features, first.out_features, last.in_features, last.out_features) == (96, 64, 64, 1)
    assert first.bias is not None and last.bias is not None


def check_features(ids, mi, lnc, device):
    concat, products, combined, scalar = (
        pair_features(ids, mi, lnc, device, view=view) for view in VIEWS
    )
    for got, add_products in ((concat, False), (combined, True)):
        expected = legacy.pair_features(ids, mi, lnc, device, products=add_products)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)

    rows, cols = divmod(ids, len(lnc))
    expected_products = torch.from_numpy(mi[rows]).to(device) * torch.from_numpy(lnc[cols]).to(device)
    torch.testing.assert_close(products[:, :16], expected_products, rtol=0, atol=0)
    torch.testing.assert_close(combined[:, :16], expected_products, rtol=0, atol=0)
    torch.testing.assert_close(scalar[:, 0], expected_products.sum(dim=1), rtol=1e-6, atol=1e-7)
    assert torch.count_nonzero(products[:, 16:]).item() == 0
    assert torch.count_nonzero(scalar[:, 1:]).item() == 0
    for x in (concat, products, combined, scalar):
        assert x.shape == (len(ids), 96)
        assert torch.isfinite(x).all().item()


def prepare_seed(ml, seed, device):
    splits = split_pair_indices(ml, seed=seed)
    train = splits["pos_train"], splits["unl_train"]
    tune, report = base.validation_halves(splits, seed)
    train_ml = build_ml_train_only(ml, splits)
    flat = train_ml.ravel(order="C")

    # Check exact pair IDs and order against the previous experiment's entry points.
    reference = legacy.split_pair_indices(ml, seed=seed)
    ref_tune, ref_report = legacy.base.validation_halves(reference, seed)
    ref_train = reference["pos_train"], reference["unl_train"]
    for actual, expected in zip((*train, *tune, *report), (*ref_train, *ref_tune, *ref_report)):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.flatnonzero(flat), np.sort(ref_train[0]))
    assert not flat[reference["pos_val"]].any()
    assert not flat[reference["pos_test"]].any()
    if sum(map(len, report)) < 500:
        raise ValueError("val_report needs at least 500 candidates for Recall@500")

    mi, lnc = build_ml_view(train_ml, embed_dim=16)
    assert mi.shape == (ml.shape[0], 16) and lnc.shape == (ml.shape[1], 16)
    mi32, lnc32 = mi.astype(np.float32), lnc.astype(np.float32)
    if not all(np.isfinite(x).all() for x in (mi, lnc, mi32, lnc32)):
        raise ValueError("Non-finite ML embeddings")
    # Sample from training and tuning only. Reporting features wait until fitting ends.
    probe = np.concatenate([ids[:128] for ids in (*train, *tune)])
    check_features(probe, mi32, lnc32, device)
    check_architecture(base.make_model(in_dim=96, seed=seed, device=device))
    print(f"Seed {seed} preflight passed: split IDs, training-only SVD, features, and MLP")
    return train, tune, report, mi, lnc, mi32, lnc32


def run_seed(seed, prepared, epochs, smoke, device):
    train, tune, report, mi, lnc, mi32, lnc32 = prepared
    if smoke:
        train = train[0][:2048], train[1][:4096]
    print(f"\nSeed {seed} | train P/U={tuple(map(len, train))} | "
          f"val_tune P/U={tuple(map(len, tune))} | val_report P/U={tuple(map(len, report))}")

    fitted = {}
    for view in VIEWS:
        features = partial(pair_features, mi=mi32, lnc=lnc32, device=device, view=view)
        for method in legacy.METHODS:
            print(f"  fit {method} {view}")
            model, epoch, correction = base.train(method, train, tune, features, seed, epochs, device)
            check_architecture(model)
            fitted[method, view] = model, features, epoch, correction

    svd = legacy.metrics(*(base.svd_scores(ids, mi, lnc) for ids in report))
    results = {"SVD": svd}
    legacy.print_metrics("val_report SVD", svd)
    for (method, view), (model, features, epoch, correction) in fitted.items():
        label = f"{method} {view}"
        scores = legacy.metrics(*(base.predict_logits(model, ids, features) for ids in report))
        if method == "nnPU":
            scores["Correction rate (%)"] = 100.0 * correction
        results[label] = scores
        legacy.print_metrics(f"val_report {label} (epoch {epoch})", scores)

    deltas = {}
    for method in legacy.METHODS:
        for left, right in CONTRASTS:
            a, b = results[f"{method} {left}"], results[f"{method} {right}"]
            delta = {metric: a[metric] - b[metric] for metric in legacy.METRICS}
            if method == "nnPU":
                delta["Correction rate (pp)"] = a["Correction rate (%)"] - b["Correction rate (%)"]
            deltas[f"{method} {left} - {right}"] = delta
        for view in VIEWS:
            name = f"{method} {view}"
            deltas[f"{name} - SVD"] = {
                metric: results[name][metric] - svd[metric] for metric in legacy.METRICS
            }
    for label, values in deltas.items():
        legacy.print_metrics(f"paired {label}", values, signed=True)
    return results, deltas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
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
    seeds = DEFAULT_SEEDS[:1] if args.smoke else DEFAULT_SEEDS
    epochs = 1 if args.smoke else base.EPOCHS
    print(f"ML={ml.shape} | seeds={seeds} | epochs={epochs} | device={device} | prior={base.PRIOR}")
    print("Checkpoints use val_tune. All fixed comparisons use raw logits on val_report.")
    print("Train positives contribute to their own SVD features. U is coded as 0 only for proxy metrics or RN BCE.")
    if args.smoke:
        print("SMOKE ONLY: shortened training for integration checks.")
    prepared = [prepare_seed(ml, seed, device) for seed in seeds]
    results, deltas = zip(*(run_seed(seed, data, epochs, args.smoke, device)
                            for seed, data in zip(seeds, prepared)))
    legacy.summarize(results, "val_report metrics")
    legacy.summarize(deltas, "Paired val_report differences", signed=True)


if __name__ == "__main__":
    main()