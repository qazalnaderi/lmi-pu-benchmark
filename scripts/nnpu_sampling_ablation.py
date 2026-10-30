
"""Compare cached Positive cycling with fresh reshuffling.

Methods: nnPU and full-U Random Negative.
Validation only: no Test scoring, no existing files overwritten.

Usage:
    python scripts/nnpu_sampling_ablation.py --smoke
    python scripts/nnpu_sampling_ablation.py
    python scripts/nnpu_sampling_ablation.py --all-seeds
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
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PRIOR = 0.05
EPOCHS = 15
BATCH_SIZE = 1024
LR = 1e-3
WEIGHT_DECAY = 1e-5

METHODS = ("nnpu", "rn")
SAMPLERS = ("cycle", "reshuffle")


def make_loader(features, seed):
    dataset = TensorDataset(torch.from_numpy(features))

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )


@torch.no_grad()
def predict(model, features):
    model.eval()
    chunks = []

    for i in range(0, len(features), 4096):
        xb = torch.from_numpy(
            features[i:i + 4096]
        ).to(DEVICE)

        chunks.append(
            model(xb).detach().cpu().reshape(-1)
        )

    return torch.cat(chunks)


def validate(model, pos_val, unl_val, method):
    p = predict(model, pos_val)
    u = predict(model, unl_val)

    if method == "nnpu":
        a = PRIOR * F.softplus(-p).mean()
        b = (
            F.softplus(u).mean()
            - PRIOR * F.softplus(p).mean()
        )

        # Correct nnPU risk for checkpoint selection.
        selection_loss = a + b.clamp_min(0.0)

    else:
        selection_loss = (
            0.5 * F.softplus(-p).mean()
            + 0.5 * F.softplus(u).mean()
        )

    metrics = evaluate_pu_scores(
        positive_scores=torch.sigmoid(p).numpy(),
        unlabeled_scores=torch.sigmoid(u).numpy(),
        ks=(10, 50, 100, 500),
    )

    ranking = metrics["ranking_metrics"]
    proxy = metrics["legacy_proxy_metrics"]

    return {
        "val_loss": float(selection_loss.item()),
        "val_ap": float(proxy["proxy_aupr"]),
        "val_auroc": float(proxy["proxy_auroc"]),
        "val_r500": float(ranking["recall_at_500"]),
        "val_mean_pct": float(
            ranking["mean_positive_percentile_rank"]
        ),
    }


def train_one(X, splits, seed, method, sampler, epochs):
    set_seed(seed)

    model = make_model(
        in_dim=X.shape[1],
        seed=seed,
        device=DEVICE,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    pos_loader = make_loader(
        X[splits["pos_train"]],
        seed + 1,
    )

    unl_loader = make_loader(
        X[splits["unl_train"]],
        seed,
    )

    pos_val = X[splits["pos_val"]]
    unl_val = X[splits["unl_val"]]

    best = None
    best_epoch = None
    corrections = 0
    updates = 0

    for epoch in range(1, epochs + 1):
        model.train()

        if sampler == "cycle":
            pos_iter = itertools.cycle(pos_loader)
        else:
            pos_iter = iter(pos_loader)

        for (unl_batch,) in unl_loader:
            if sampler == "cycle":
                (pos_batch,) = next(pos_iter)
            else:
                try:
                    (pos_batch,) = next(pos_iter)
                except StopIteration:
                    # New DataLoader pass => fresh shuffle.
                    pos_iter = iter(pos_loader)
                    (pos_batch,) = next(pos_iter)

            pos_batch = pos_batch.to(DEVICE)
            unl_batch = unl_batch.to(DEVICE)

            optimizer.zero_grad()

            p_logits = model(pos_batch)
            u_logits = model(unl_batch)

            if method == "nnpu":
                objective, negative_risk = nnpu_risk(
                    p_logits,
                    u_logits,
                    class_prior=PRIOR,
                    beta=0.0,
                    gamma=1.0,
                )

                corrections += int(
                    negative_risk.item() < 0
                )
            else:
                objective = (
                    0.5 * F.softplus(-p_logits).mean()
                    + 0.5 * F.softplus(u_logits).mean()
                )

            objective.backward()
            optimizer.step()
            updates += 1

        val = validate(
            model,
            pos_val,
            unl_val,
            method,
        )

        if best is None or val["val_loss"] < best["val_loss"]:
            best = val.copy()
            best_epoch = epoch

        if epoch in (1, 5, 10, epochs):
            print(
                f"    epoch={epoch:2d} | "
                f"val_loss={val['val_loss']:.5f} | "
                f"val_AP={val['val_ap']:.4f} | "
                f"val_AUROC={val['val_auroc']:.4f} | "
                f"R@500={val['val_r500']:.4f}"
            )

    best["best_epoch"] = best_epoch
    best["updates"] = updates
    best["correction_rate"] = (
        corrections / updates
        if method == "nnpu"
        else None
    )

    return best


def run_seed(ML, mi_sim, lnc_sim, seed, epochs):
    print("\n" + "=" * 65)
    print(f"SEED {seed}")
    print("=" * 65)

    splits = split_pair_indices(ML, seed=seed)

    train_ml = build_ml_train_only(
        ML,
        splits,
    )

    mi_ml, lnc_ml = build_ml_view(train_ml)

    X = build_pair_features(
        mi_sim,
        lnc_sim,
        mi_ml,
        lnc_ml,
    )

    assert X.shape == (ML.size, 96)

    results = {}

    for method in METHODS:
        for sampler in SAMPLERS:
            print(
                f"\n  Method={method}, sampler={sampler}"
            )

            result = train_one(
                X,
                splits,
                seed,
                method,
                sampler,
                epochs,
            )

            results[(method, sampler)] = result

            print(
                f"    SELECTED epoch={result['best_epoch']} | "
                f"val_AP={result['val_ap']:.4f} | "
                f"val_AUROC={result['val_auroc']:.4f} | "
                f"mean_pct={result['val_mean_pct']:.2f} | "
                f"updates={result['updates']}"
            )

            if method == "nnpu":
                print(
                    f"    correction_rate="
                    f"{result['correction_rate']:.1%}"
                )

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--all-seeds", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        seeds = (42,)
        epochs = 2
    elif args.all_seeds:
        seeds = tuple(DEFAULT_SEEDS)
        epochs = EPOCHS
    else:
        seeds = (42,)
        epochs = EPOCHS

    print("POSITIVE SAMPLING ABLATION — VALIDATION ONLY")
    print(
        f"seeds={seeds}, epochs={epochs}, "
        f"prior={PRIOR}, device={DEVICE}"
    )
    print("Only Positive batch cycling differs.")
    print("Test is not evaluated.")

    ML, LS, MS = load_matrices(DATA_DIR)

    mi_sim, lnc_sim = build_similarity_views(
        LS,
        MS,
    )

    all_results = [
        run_seed(
            ML,
            mi_sim,
            lnc_sim,
            seed,
            epochs,
        )
        for seed in seeds
    ]

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    for method in METHODS:
        for sampler in SAMPLERS:
            rows = [
                result[(method, sampler)]
                for result in all_results
            ]

            ap = np.array([
                r["val_ap"] for r in rows
            ])

            auc = np.array([
                r["val_auroc"] for r in rows
            ])

            pct = np.array([
                r["val_mean_pct"] for r in rows
            ])

            print(
                f"{method:4s} | {sampler:9s} | "
                f"AP={ap.mean():.4f} +/- {ap.std():.4f} | "
                f"AUROC={auc.mean():.4f} +/- {auc.std():.4f} | "
                f"mean_pct={pct.mean():.2f} +/- {pct.std():.2f}"
            )

        cycle_ap = np.array([
            r[(method, "cycle")]["val_ap"]
            for r in all_results
        ])

        fresh_ap = np.array([
            r[(method, "reshuffle")]["val_ap"]
            for r in all_results
        ])

        delta = fresh_ap - cycle_ap

        print(
            f"  {method} paired AP delta "
            f"(reshuffle - cycle): "
            f"{delta.mean():+.4f} +/- {delta.std():.4f}"
        )

    print(
        "\nExploratory Validation-only experiment. "
        "No Test data used."
    )


if __name__ == "__main__":
    main()
