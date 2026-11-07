
"""Validation-only sensitivity analysis for nnPU class prior.

Same splits, 96-D features, MLP, 15 epochs and nnPU training
objective as the existing controlled benchmark.

No Test evaluation. No existing result files overwritten.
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

PRIORS = (0.005, 0.01, 0.02, 0.03, 0.05)

EPOCHS = 15
BATCH_SIZE = 1024
LR = 1e-3
WEIGHT_DECAY = 1e-5
KS = (10, 50, 100, 500)


@torch.no_grad()
def predict_logits(model, features, batch_size=4096):
    model.eval()
    chunks = []

    for start in range(0, len(features), batch_size):
        xb = torch.from_numpy(
            features[start:start + batch_size]
        ).to(DEVICE)

        chunks.append(
            model(xb).detach().cpu().reshape(-1)
        )

    return torch.cat(chunks)


def validate(model, x_pos, x_unl, prior):
    p = predict_logits(model, x_pos)
    u = predict_logits(model, x_unl)

    # Correct non-negative PU risk for validation.
    a = prior * F.softplus(-p).mean()

    b = (
        F.softplus(u).mean()
        - prior * F.softplus(p).mean()
    )

    correct_risk = a + b.clamp_min(0.0)

    # Match probability-based evaluation of original benchmark.
    metrics = evaluate_pu_scores(
        positive_scores=torch.sigmoid(p).numpy(),
        unlabeled_scores=torch.sigmoid(u).numpy(),
        ks=KS,
    )

    ranking = metrics["ranking_metrics"]
    proxy = metrics["legacy_proxy_metrics"]

    return {
        "risk": float(correct_risk.item()),
        "positive_risk": float(a.item()),
        "negative_risk": float(b.item()),
        "recall_500": float(ranking["recall_at_500"]),
        "mean_percentile": float(
            ranking["mean_positive_percentile_rank"]
        ),
        "proxy_ap": float(proxy["proxy_aupr"]),
        "proxy_auc": float(proxy["proxy_auroc"]),
    }


def train_one(x, splits, seed, prior, epochs):
    # Same initialization for all candidate priors.
    set_seed(seed)

    model = make_model(
        in_dim=x.shape[1],
        seed=seed,
        device=DEVICE,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    p_data = TensorDataset(
        torch.from_numpy(x[splits["pos_train"]])
    )

    u_data = TensorDataset(
        torch.from_numpy(x[splits["unl_train"]])
    )

    p_loader = DataLoader(
        p_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed + 1),
    )

    u_loader = DataLoader(
        u_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    x_pval = x[splits["pos_val"]]
    x_uval = x[splits["unl_val"]]

    best = None
    best_epoch = None

    total_corrected = 0
    total_batches = 0

    for epoch in range(1, epochs + 1):
        model.train()

        # Intentionally unchanged from the existing nnPU baseline.
        p_iter = itertools.cycle(p_loader)

        corrected = 0
        batches = 0

        for (ux,) in u_loader:
            (px,) = next(p_iter)

            px = px.to(DEVICE)
            ux = ux.to(DEVICE)

            optimizer.zero_grad()

            objective, negative_risk = nnpu_risk(
                model(px),
                model(ux),
                class_prior=prior,
                beta=0.0,
                gamma=1.0,
            )

            objective.backward()
            optimizer.step()

            corrected += int(
                negative_risk.item() < 0.0
            )

            batches += 1

        # Evaluate Validation only after this epoch.
        v = validate(
            model,
            x_pval,
            x_uval,
            prior,
        )

        # Select checkpoint by correct nnPU validation risk.
        if best is None or v["risk"] < best["risk"]:
            best = v.copy()
            best_epoch = epoch

        total_corrected += corrected
        total_batches += batches

        if epoch in (1, 5, 10, epochs):
            print(
                f"    epoch {epoch:2d}/{epochs} | "
                f"val_risk={v['risk']:.6f} | "
                f"val_B={v['negative_risk']:+.6f} | "
                f"corrected={corrected / batches:.1%} | "
                f"val_AP={v['proxy_ap']:.4f} | "
                f"val_R@500={v['recall_500']:.4f}"
            )

    best["epoch"] = best_epoch
    best["correction_rate"] = (
        total_corrected / total_batches
    )

    return best


def run_seed(ml, mi_sim, lnc_sim, seed, priors, epochs):
    print("\n" + "=" * 66)
    print(f"SEED {seed}, epochs={epochs}")
    print("=" * 66)

    splits = split_pair_indices(
        ml,
        seed=seed,
    )

    # Interaction-derived features use training positives only.
    train_ml = build_ml_train_only(
        ml,
        splits,
    )

    mi_ml, lnc_ml = build_ml_view(train_ml)

    x = build_pair_features(
        mi_sim,
        lnc_sim,
        mi_ml,
        lnc_ml,
    )

    assert x.shape == (ml.size, 96), x.shape

    results = {}

    for prior in priors:
        print(f"\n  prior={prior:g}")

        result = train_one(
            x,
            splits,
            seed,
            prior,
            epochs,
        )

        results[prior] = result

        print(
            f"    SELECTED val checkpoint "
            f"epoch={result['epoch']} | "
            f"R@500={result['recall_500']:.4f} | "
            f"mean_pct={result['mean_percentile']:.2f} | "
            f"proxy_AP={result['proxy_ap']:.4f} | "
            f"proxy_AUROC={result['proxy_auc']:.4f} | "
            f"correction_all={result['correction_rate']:.1%}"
        )

    return results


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
        priors = (0.01, 0.05)
        epochs = 2
    else:
        seeds = (
            tuple(DEFAULT_SEEDS)
            if args.all_seeds
            else (42,)
        )
        priors = PRIORS
        epochs = EPOCHS

    print("nnPU PRIOR SENSITIVITY — VALIDATION ONLY")

    print(
        f"seeds={seeds}, priors={priors}, "
        f"epochs={epochs}, device={DEVICE}"
    )

    print(
        "No Test scoring; "
        "no existing results are overwritten."
    )

    print(
        "Do not compare nnPU risk numerically "
        "across different priors."
    )

    ml, ls, ms = load_matrices(DATA_DIR)

    mi_sim, lnc_sim = build_similarity_views(
        ls,
        ms,
    )

    all_results = [
        run_seed(
            ml,
            mi_sim,
            lnc_sim,
            seed,
            priors,
            epochs,
        )
        for seed in seeds
    ]

    print("\n" + "=" * 66)
    print("VALIDATION SUMMARY")
    print("=" * 66)

    for prior in priors:

        def avg(key):
            values = np.array(
                [
                    result[prior][key]
                    for result in all_results
                ],
                dtype=float,
            )

            return (
                f"{values.mean():.4f} "
                f"+/- {values.std():.4f}"
            )

        print(
            f"prior={prior:g} | "
            f"val_AP={avg('proxy_ap')} | "
            f"val_AUROC={avg('proxy_auc')} | "
            f"val_R@500={avg('recall_500')} | "
            f"val_mean_pct={avg('mean_percentile')} | "
            f"correction={avg('correction_rate')}"
        )

    print(
        "\nExploratory analysis only; "
        "Test was not evaluated."
    )

    print(
        "U is unlabeled; "
        "Validation AP/AUROC are proxy metrics."
    )


if __name__ == "__main__":
    main()
