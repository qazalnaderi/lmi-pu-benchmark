"""Exploratory validation-only fusion of direct SVD and ML-only nnPU scores."""

import argparse
import itertools
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from lmi_pu.benchmark_core import (
    DEFAULT_SEEDS,
    build_ml_train_only,
    build_ml_view,
    make_model,
    split_pair_indices,
)
from lmi_pu.evaluation import compute_legacy_proxy_metrics, evaluate_pu_scores
from lmi_pu.pu_loss import nnpu_risk


DATA_PATH = Path("data/raw/spmlmi/data.part1/data/ML_matrix.txt")
BATCH_SIZE = 1024
SCORE_BATCH = 4096
EPOCHS = 15
PRIOR = 0.05
ALPHAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
TARGET = 0.01
METRICS = {
    "Proxy AUPR": ("legacy_proxy_metrics", "proxy_aupr"),
    "Proxy AUROC": ("legacy_proxy_metrics", "proxy_auroc"),
    "Recall@500": ("ranking_metrics", "recall_at_500"),
    "Mean positive percentile rank": (
        "ranking_metrics", "mean_positive_percentile_rank"
    ),
}
METHODS = ("SVD", "nnPU ML-only", "RN ML-only", "Fusion")


def validation_halves(splits, seed):
    """Divide the original P and U pools independently, with no dropped pairs."""
    rng = np.random.default_rng(seed)
    tune, report = [], []
    for key in ("pos_val", "unl_val"):
        pool = rng.permutation(splits[key])
        half = len(pool) // 2
        assert half > 0 and len(np.unique(pool)) == len(pool), key
        tune.append(pool[:half])
        report.append(pool[half:])
    assert not np.intersect1d(np.concatenate(tune), np.concatenate(report)).size
    return tuple(tune), tuple(report)


def ml_features(ids, mi_ml, lnc_ml, device):
    rows, cols = divmod(ids, len(lnc_ml))
    # Same block order and float32 inputs as the ML-view ablation after masking.
    x = np.zeros((len(ids), 96), dtype=np.float32)
    x[:, 32:48] = mi_ml[rows]
    x[:, 80:96] = lnc_ml[cols]
    return torch.from_numpy(x).to(device)


def svd_scores(ids, mi_ml, lnc_ml):
    scores = np.empty(len(ids), dtype=np.float64)
    for start in range(0, len(ids), SCORE_BATCH):
        batch = slice(start, start + SCORE_BATCH)
        rows, cols = divmod(ids[batch], len(lnc_ml))
        scores[batch] = np.einsum(
            "ij,ij->i", mi_ml[rows], lnc_ml[cols], optimize=True
        )
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite direct SVD scores")
    return scores


@torch.no_grad()
def predict_logits(model, ids, features):
    model.eval()
    logits = torch.cat([
        model(features(ids[start:start + SCORE_BATCH])).reshape(-1).cpu()
        for start in range(0, len(ids), SCORE_BATCH)
    ])
    if not torch.isfinite(logits).all().item():
        raise ValueError("Non-finite model logits")
    return logits


def balanced_bce(p, u):
    p_loss = F.binary_cross_entropy_with_logits(p, torch.ones_like(p))
    u_loss = F.binary_cross_entropy_with_logits(u, torch.zeros_like(u))
    return 0.5 * (p_loss + u_loss)


def checkpoint_loss(p, u, method):
    if method == "nnPU":
        positive = PRIOR * F.softplus(-p).mean()
        negative = F.softplus(u).mean() - PRIOR * F.softplus(p).mean()
        return (positive + negative.clamp_min(0.0)).item()

    # Match the controlled RN validation reduction across 4096-pair chunks.
    means = []
    for logits, target in ((p, 1.0), (u, 0.0)):
        total = sum(
            F.binary_cross_entropy_with_logits(
                chunk, torch.full_like(chunk, target), reduction="sum"
            ).item()
            for chunk in logits.split(SCORE_BATCH)
        )
        means.append(total / len(logits))
    return 0.5 * sum(means)


def train(method, train_pairs, tune_pairs, features, seed, epochs, device):
    model = make_model(in_dim=96, seed=seed, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    # Shuffling pair IDs yields the same batches as shuffling feature rows.
    p_loader, u_loader = (
        DataLoader(
            TensorDataset(torch.from_numpy(ids)),
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=torch.Generator().manual_seed(loader_seed),
        )
        for ids, loader_seed in zip(train_pairs, (seed + 1, seed))
    )
    best_loss, best_epoch, best_state = math.inf, 0, None
    corrections = updates = 0
    for epoch in range(1, epochs + 1):
        model.train()
        p_iter = itertools.cycle(p_loader)
        for (u_ids,) in u_loader:
            (p_ids,) = next(p_iter)
            optimizer.zero_grad()
            p = model(features(p_ids.numpy()))
            u = model(features(u_ids.numpy()))
            if method == "nnPU":
                loss, negative = nnpu_risk(p, u, class_prior=PRIOR, beta=0.0, gamma=1.0)
                corrections += int(negative.item() < 0.0)
            else:
                loss = balanced_bce(p, u)
            if not math.isfinite(loss.item()):
                raise ValueError(f"{method} produced a non-finite training loss")
            loss.backward()
            optimizer.step()
            updates += 1

        p, u = (predict_logits(model, ids, features) for ids in tune_pairs)
        loss = checkpoint_loss(p, u, method)
        if not math.isfinite(loss):
            raise ValueError(f"{method} produced a non-finite val_tune loss")
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch in (1, 5, 10, epochs):
            print(f"  {method} epoch {epoch:2d}/{epochs} | val_tune loss={loss:.6f}")

    assert best_state is not None
    model.load_state_dict(best_state)
    print(f"  {method} selected epoch={best_epoch} | val_tune loss={best_loss:.6f}")
    return model, best_epoch, corrections / updates


def fit_scale(train_u_scores):
    scores = np.asarray(train_u_scores, dtype=np.float64)
    mean, std = float(scores.mean()), float(scores.std())
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0.0:
        raise ValueError("Training U scores need finite mean and nonzero finite std")
    return mean, std


def fuse(alpha, svd, nnpu, svd_scale, nnpu_scale):
    # At the endpoints use the equivalent raw ranking, preserving exact ties.
    if alpha == 0.0:
        return svd
    if alpha == 1.0:
        return nnpu
    svd_z = (svd - svd_scale[0]) / svd_scale[1]
    nnpu_z = (nnpu - nnpu_scale[0]) / nnpu_scale[1]
    scores = (1.0 - alpha) * svd_z + alpha * nnpu_z
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite fusion scores")
    return scores


def run_seed(ml, seed, epochs, smoke, device):
    splits = split_pair_indices(ml, seed=seed)
    ml_train = build_ml_train_only(ml, splits)
    flat = ml_train.ravel(order="C")
    assert np.array_equal(np.flatnonzero(flat), np.sort(splits["pos_train"]))
    assert not flat[splits["pos_val"]].any()
    assert not flat[splits["pos_test"]].any()
    mi_ml, lnc_ml = build_ml_view(ml_train, embed_dim=16)
    if not all(x.shape == (n, 16) for x, n in zip((mi_ml, lnc_ml), ml.shape)):
        raise ValueError("Expected rank-16 ML embeddings for both RNA types")

    mi_f32, lnc_f32 = mi_ml.astype(np.float32), lnc_ml.astype(np.float32)
    if not all(np.isfinite(x).all() for x in (mi_ml, lnc_ml, mi_f32, lnc_f32)):
        raise ValueError("Non-finite ML embeddings or float32 features")

    def features(ids):
        return ml_features(ids, mi_f32, lnc_f32, device)

    def svd(ids):
        return svd_scores(ids, mi_ml, lnc_ml)

    def probabilities(model, ids):
        return predict_logits(model, ids, features).sigmoid().numpy().astype(np.float64)

    tune, report = validation_halves(splits, seed)
    train_u = splits["unl_train"]
    train_pairs = (splits["pos_train"], train_u)
    if smoke:
        train_pairs = (train_pairs[0][:2048], train_u[:4096])
    print(
        f"\nSeed {seed} | P/U counts "
        f"train={tuple(map(len, train_pairs))} "
        f"val_tune={tuple(map(len, tune))} val_report={tuple(map(len, report))}"
    )
    nnpu, nnpu_epoch, correction_rate = train(
        "nnPU", train_pairs, tune, features, seed, epochs, device
    )
    rn, rn_epoch, _ = train("RN", train_pairs, tune, features, seed, epochs, device)
    print(f"  nnPU correction rate (all training updates)={correction_rate:.4%}")

    # Always fit from the original training U pool, even in the smoke run.
    svd_scale = fit_scale(svd(train_u))
    nnpu_scale = fit_scale(probabilities(nnpu, train_u))
    tune_svd = tuple(map(svd, tune))
    tune_nnpu = tuple(probabilities(nnpu, ids) for ids in tune)

    def fused_pair(alpha, svd_pair, nnpu_pair):
        return tuple(
            fuse(alpha, s, n, svd_scale, nnpu_scale)
            for s, n in zip(svd_pair, nnpu_pair)
        )

    tune_ap = {}
    for alpha in ALPHAS:
        p, u = fused_pair(alpha, tune_svd, tune_nnpu)
        tune_ap[alpha] = compute_legacy_proxy_metrics(p, u)["proxy_aupr"]
    # The grid is ordered, so a tie favors the smaller nnPU weight.
    alpha = max(ALPHAS, key=tune_ap.__getitem__)
    print("  val_tune Proxy AUPR " + " | ".join(f"{a:g}={v:.6f}" for a, v in tune_ap.items()))
    print(f"  selected alpha={alpha:g}")

    # Reporting starts after both checkpoints, scales, and alpha are fixed.
    report_svd = tuple(map(svd, report))
    report_nnpu = tuple(probabilities(nnpu, ids) for ids in report)
    report_rn = tuple(probabilities(rn, ids) for ids in report)
    report_fusion = fused_pair(alpha, report_svd, report_nnpu)
    results = {}
    for name, scores in zip(METHODS, (report_svd, report_nnpu, report_rn, report_fusion)):
        raw = evaluate_pu_scores(*scores, ks=(500,))
        metrics = {label: raw[section][key] for label, (section, key) in METRICS.items()}
        results[name] = metrics
        print(f"  val_report {name:12} | " + " | ".join(
            f"{label}={value:.6f}" for label, value in metrics.items()
        ))

    for baseline in ("SVD", "RN ML-only"):
        delta = results["Fusion"]["Proxy AUPR"] - results[baseline]["Proxy AUPR"]
        results[f"Fusion - {baseline}"] = delta
        print(f"  paired val_report Proxy AUPR, Fusion - {baseline}: {delta:+.6f}")
    results.update(alpha=alpha, nnpu_epoch=nnpu_epoch, rn_epoch=rn_epoch,
                   correction_rate=correction_rate)
    return results


def summarize(results, smoke):
    def show(label, values):
        values = np.asarray(values, dtype=np.float64)
        print(f"  {label}: {values.mean():.6f} +/- {values.std(ddof=0):.6f}")

    print(f"\nval_report summary over {len(results)} seed(s), mean +/- population SD")
    for method in METHODS:
        for metric in METRICS:
            show(f"{method} {metric}", [r[method][metric] for r in results])
    for key in ("alpha", "nnpu_epoch", "rn_epoch", "correction_rate",
                "Fusion - SVD", "Fusion - RN ML-only"):
        show(key, [r[key] for r in results])

    if not smoke:
        deltas = np.array([r["Fusion - SVD"] for r in results])
        hit = "YES" if deltas.mean() >= TARGET else "NO"
        print(f"  Mean paired val_report gain over SVD >= +{TARGET:.2f}: {hit}")
        print(f"  Seeds individually meeting that gain: {sum(deltas >= TARGET)}/{len(deltas)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true", help="Seed 42, one epoch, reduced training batches")
    modes.add_argument("--all-seeds", action="store_true", help="All three seeds, 15 epochs each")
    args = parser.parse_args()

    if not DATA_PATH.is_file():
        parser.exit(1, f"Missing ML matrix: {DATA_PATH.resolve()}\nRun from the repository root.\n")
    ml = np.loadtxt(DATA_PATH)
    if ml.ndim != 2 or not np.isfinite(ml).all() or not np.isin(ml, (0, 1)).all():
        raise ValueError("ML must be a finite, two-dimensional binary matrix")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = DEFAULT_SEEDS if args.all_seeds else DEFAULT_SEEDS[:1]
    epochs = 1 if args.smoke else EPOCHS
    print(f"ML={ml.shape} | seeds={seeds} | epochs={epochs} | device={device}")
    print("ML-only 96D inputs | SVD rank 16 | nnPU prior=0.05")
    print("Exploratory validation only. Test pairs are never scored.")
    if args.smoke:
        print("SMOKE ONLY: shortened training. Metrics are for integration checks.")
    results = [run_seed(ml, seed, epochs, args.smoke, device) for seed in seeds]
    summarize(results, args.smoke)
    print("Proxy AUPR/AUROC temporarily code U as 0. U remains biologically unlabeled.")


if __name__ == "__main__":
    main()