
"""Controlled ML-view ablation for RN and nnPU.

Compare full 96D features against the same 96D features with
the two train-derived ML embedding blocks set to zero.

- Same model architecture and initialization per seed.
- Same pair splits and training settings.
- Checkpoints selected by method-specific Validation loss.
- Validation metrics only; Test is never accessed for scoring.
- Existing benchmark files/results are not modified.

Run:
    python scripts/ml_view_ablation.py --smoke
    python scripts/ml_view_ablation.py
    python scripts/ml_view_ablation.py --all-seeds
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from lmi_pu.benchmark_core import (
    DEFAULT_SEEDS,
    build_ml_train_only,
    build_ml_view,
    build_pair_features,
    build_similarity_views,
    load_matrices,
    make_model,
    set_seed,
    split_pair_indices,
)
from lmi_pu.evaluation import evaluate_pu_scores
from lmi_pu.pu_loss import nnpu_risk


DATA_DIR = Path("data/raw/spmlmi/data.part1/data")

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 1024
EPOCHS = 15
LR = 1e-3
WEIGHT_DECAY = 1e-5

PRIOR = 0.05
KS = (10, 50, 100, 500)

METHODS = ("rn", "nnpu")
VIEWS = ("full", "no_ml", "ml_only")

def make_mask(view, feature_dim):
    """Keep all models at the same 96-dimensional input size."""

    assert feature_dim == 96, feature_dim

    mask = torch.ones(
        feature_dim,
        dtype=torch.float32,
        device=DEVICE,
    )

    if view == "no_ml":
        # Remove train-derived ML features:
        # miRNA ML = columns 32:48
        # lncRNA ML = columns 80:96
        mask[32:48] = 0.0
        mask[80:96] = 0.0

    elif view == "ml_only":
        # Remove similarity-derived features:
        # miRNA MS = columns 0:32
        # lncRNA LS = columns 48:80
        mask[0:32] = 0.0
        mask[48:80] = 0.0

    elif view != "full":
        raise ValueError(view)

    return mask

@torch.no_grad()
def get_logits(model, features, mask):
    model.eval()
    outputs = []

    for start in range(0, len(features), 4096):
        batch = torch.from_numpy(
            features[start:start + 4096]
        ).to(DEVICE)

        logits = model(batch * mask)

        outputs.append(
            logits.reshape(-1).detach().cpu()
        )

    return torch.cat(outputs)


def evaluate_validation(
    model,
    positive_features,
    unlabeled_features,
    mask,
    method,
):
    p = get_logits(
        model,
        positive_features,
        mask,
    )

    u = get_logits(
        model,
        unlabeled_features,
        mask,
    )

    if method == "nnpu":
        positive_risk = (
            PRIOR * F.softplus(-p).mean()
        )

        negative_risk = (
            F.softplus(u).mean()
            - PRIOR * F.softplus(p).mean()
        )

        # Correct non-negative PU risk for checkpoint choice.
        val_loss = (
            positive_risk
            + negative_risk.clamp_min(0.0)
        )

    elif method == "rn":
        # Balanced BCE, as in the controlled RN benchmark.
        val_loss = (
            0.5 * F.softplus(-p).mean()
            + 0.5 * F.softplus(u).mean()
        )

    else:
        raise ValueError(method)

    metrics = evaluate_pu_scores(
        positive_scores=torch.sigmoid(p).numpy(),
        unlabeled_scores=torch.sigmoid(u).numpy(),
        ks=KS,
    )

    ranking = metrics["ranking_metrics"]
    proxy = metrics["legacy_proxy_metrics"]

    return {
        "loss": float(val_loss.item()),
        "ap": float(proxy["proxy_aupr"]),
        "auroc": float(proxy["proxy_auroc"]),
        "recall500": float(
            ranking["recall_at_500"]
        ),
        "mean_pct": float(
            ranking["mean_positive_percentile_rank"]
        ),
    }


def train_one(
    features,
    splits,
    seed,
    method,
    view,
    epochs,
):
    set_seed(seed)

    model = make_model(
        in_dim=features.shape[1],
        seed=seed,
        device=DEVICE,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    mask = make_mask(
        view,
        features.shape[1],
    )

    pos_train = features[
        splits["pos_train"]
    ]

    unl_train = features[
        splits["unl_train"]
    ]

    pos_val = features[
        splits["pos_val"]
    ]

    unl_val = features[
        splits["unl_val"]
    ]

    pos_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(pos_train)
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(
            seed + 1
        ),
    )

    unl_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(unl_train)
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(
            seed
        ),
    )

    best = None
    best_epoch = None
    correction_count = 0
    update_count = 0

    for epoch in range(1, epochs + 1):
        model.train()

        # Preserve the original batch-cycling approach.
        pos_iter = itertools.cycle(pos_loader)

        for (unl_batch,) in unl_loader:
            (pos_batch,) = next(pos_iter)

            pos_batch = pos_batch.to(DEVICE)
            unl_batch = unl_batch.to(DEVICE)

            optimizer.zero_grad()

            pos_logits = model(
                pos_batch * mask
            )

            unl_logits = model(
                unl_batch * mask
            )

            if method == "nnpu":
                loss, negative_risk = nnpu_risk(
                    pos_logits,
                    unl_logits,
                    class_prior=PRIOR,
                    beta=0.0,
                    gamma=1.0,
                )

                if negative_risk.item() < 0:
                    correction_count += 1

            else:
                loss = (
                    0.5
                    * F.softplus(-pos_logits).mean()
                    + 0.5
                    * F.softplus(unl_logits).mean()
                )

            loss.backward()
            optimizer.step()

            update_count += 1

        val = evaluate_validation(
            model,
            pos_val,
            unl_val,
            mask,
            method,
        )

        if (
            best is None
            or val["loss"] < best["loss"]
        ):
            best = val.copy()
            best_epoch = epoch

        if epoch in (1, 5, 10, epochs):
            print(
                f"    epoch={epoch:2d} | "
                f"val_loss={val['loss']:.5f} | "
                f"val_AP={val['ap']:.4f} | "
                f"val_AUROC={val['auroc']:.4f}"
            )

    best["epoch"] = best_epoch
    best["updates"] = update_count

    if method == "nnpu":
        best["correction_rate"] = (
            correction_count / update_count
        )

    return best


def run_seed(
    ml,
    mi_sim,
    lnc_sim,
    seed,
    epochs,
    smoke,
):
    print("\n" + "=" * 65)
    print(f"SEED {seed}")
    print("=" * 65)

    splits = split_pair_indices(
        ml,
        seed=seed,
    )

    train_ml = build_ml_train_only(
        ml,
        splits,
    )

    mi_ml, lnc_ml = build_ml_view(
        train_ml
    )

    features = build_pair_features(
        mi_sim,
        lnc_sim,
        mi_ml,
        lnc_ml,
    )

    assert features.shape == (
        ml.size,
        96,
    ), features.shape

    if smoke:
        # Small TRAIN subset for a fast integration test only.
        # Validation remains intact.
        splits = dict(splits)

        splits["pos_train"] = (
            splits["pos_train"][:2048]
        )

        splits["unl_train"] = (
            splits["unl_train"][:4096]
        )

        print(
            "SMOKE ONLY: shortened training pools; "
            "not a scientific result."
        )

    results = {}

    for method in METHODS:
        for view in VIEWS:
            print(
                f"\n  method={method}, "
                f"view={view}"
            )

            result = train_one(
                features,
                splits,
                seed,
                method,
                view,
                epochs,
            )

            results[(method, view)] = result

            print(
                f"    SELECTED epoch="
                f"{result['epoch']} | "
                f"AP={result['ap']:.4f} | "
                f"AUROC={result['auroc']:.4f} | "
                f"R@500={result['recall500']:.4f} | "
                f"mean_pct={result['mean_pct']:.2f}"
            )

            if method == "nnpu":
                print(
                    "    correction_rate="
                    f"{result['correction_rate']:.1%}"
                )

    return results


def print_summary(all_results):
    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    def values(method, view, metric):
        return np.asarray(
            [
                r[(method, view)][metric]
                for r in all_results
            ],
            dtype=float,
        )

    for method in METHODS:
        for view in VIEWS:
            ap = values(
                method, view, "ap"
            )

            auc = values(
                method, view, "auroc"
            )

            recall = values(
                method, view, "recall500"
            )

            print(
                f"{method:4s} | "
                f"{view:5s} | "
                f"AP={ap.mean():.4f} "
                f"+/- {ap.std():.4f} | "
                f"AUROC={auc.mean():.4f} | "
                f"R@500={recall.mean():.4f}"
            )

        full = values(
            method, "full", "ap"
        )

        no_ml = values(
            method, "no_ml", "ap"
        )

        delta = no_ml - full

        print(
            f"  {method} paired AP delta "
            f"(no_ml - full): "
            f"{delta.mean():+.4f} "
            f"+/- {delta.std():.4f}"
        )

    rn_full = values(
        "rn", "full", "ap"
    )

    rn_no_ml = values(
        "rn", "no_ml", "ap"
    )

    pu_full = values(
        "nnpu", "full", "ap"
    )

    pu_no_ml = values(
        "nnpu", "no_ml", "ap"
    )

    full_gap = rn_full - pu_full
    no_ml_gap = rn_no_ml - pu_no_ml

    print(
        "\nRN - nnPU AP gap with ML: "
        f"{full_gap.mean():.4f}"
    )

    print(
        "RN - nnPU AP gap without ML: "
        f"{no_ml_gap.mean():.4f}"
    )

    print(
        "Gap change (no_ml - full): "
        f"{(no_ml_gap - full_gap).mean():+.4f}"
    )

    print(
        "\nValidation only. "
        "U labels are not verified negatives."
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    parser.add_argument(
        "--all-seeds",
        action="store_true",
    )

    args = parser.parse_args()

    if args.smoke:
        seeds = (42,)
        epochs = 1
    elif args.all_seeds:
        seeds = tuple(DEFAULT_SEEDS)
        epochs = EPOCHS
    else:
        seeds = (42,)
        epochs = EPOCHS

    print(
        "ML VIEW ABLATION — VALIDATION ONLY"
    )

    print(
        f"seeds={seeds}, epochs={epochs}, "
        f"device={DEVICE}"
    )

    print(
        "ML blocks: features[32:48] "
        "and features[80:96]"
    )

    print(
        "nnPU prior=0.05, original cycling, "
        "same 96D architecture."
    )

    ml, ls, ms = load_matrices(
        DATA_DIR
    )

    mi_sim, lnc_sim = build_similarity_views(
        ls,
        ms,
    )

    results = []

    for seed in seeds:
        result = run_seed(
            ml,
            mi_sim,
            lnc_sim,
            seed,
            epochs,
            args.smoke,
        )

        results.append(result)

    print_summary(results)


if __name__ == "__main__":
    main()
