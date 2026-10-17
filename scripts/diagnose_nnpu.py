"""Diagnostic nnPU experiment.

Uses the same training procedure as multiview_nnpu.py.
Only adds measurements.

Default:
    seed = 42
    prior = 0.05
    epochs = 15

No test-set evaluation.
No result files are overwritten.
"""

import argparse
import itertools
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from lmi_pu.benchmark_core import (
    build_similarity_views,
    build_ml_train_only,
    build_ml_view,
    build_pair_features,
    load_matrices,
    make_model,
    set_seed,
    split_pair_indices,
)

from lmi_pu.evaluation import evaluate_pu_scores
from lmi_pu.pu_loss import nnpu_risk


DATA_DIR = Path("data/raw/spmlmi/data.part1/data")

BATCH_SIZE = 1024
LR = 1e-3
WEIGHT_DECAY = 1e-5

NNPU_BETA = 0.0
NNPU_GAMMA = 1.0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def risk_terms(pos_logits, unl_logits, prior):
    """Decompose nnPU risk without changing its implementation."""

    positive_risk = (
        prior * F.softplus(-pos_logits).mean()
    )

    negative_risk = (
        F.softplus(unl_logits).mean()
        - prior * F.softplus(pos_logits).mean()
    )

    return positive_risk, negative_risk


@torch.no_grad()
def predict_logits(model, X, batch_size=4096):

    model.eval()
    outputs = []

    for i in range(0, len(X), batch_size):

        x = torch.from_numpy(
            X[i:i + batch_size]
        ).to(DEVICE)

        outputs.append(
            model(x).cpu()
        )

    return torch.cat(outputs)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--prior",
        type=float,
        default=0.05,
    )

    args = parser.parse_args()

    seed = args.seed
    prior = args.prior
    epochs = args.epochs

    if epochs < 1 or not 0.0 < prior < 1.0:
        parser.error("Invalid epochs or prior")

    print("=" * 65)
    print("nnPU DIAGNOSTIC EXPERIMENT")
    print("=" * 65)

    print(
        f"seed={seed}, prior={prior}, "
        f"epochs={epochs}, device={DEVICE}"
    )

    print("Only Train/Validation; Test is not used.")

    # --------------------------------------------------------
    # Shared data and features
    # --------------------------------------------------------

    ML, LS, MS = load_matrices(DATA_DIR)

    set_seed(seed)

    splits = split_pair_indices(
        ML,
        seed=seed,
    )

    mi_sim, lnc_sim = build_similarity_views(
        LS,
        MS,
    )

    ML_train_only = build_ml_train_only(
        ML,
        splits,
    )

    mi_ml, lnc_ml = build_ml_view(
        ML_train_only
    )

    X = build_pair_features(
        mi_sim,
        lnc_sim,
        mi_ml,
        lnc_ml,
    )

    assert X.shape == (ML.size, 96)

    X_pos_train = X[splits["pos_train"]]
    X_unl_train = X[splits["unl_train"]]

    X_pos_val = X[splits["pos_val"]]
    X_unl_val = X[splits["unl_val"]]

    print(f"Features: {X.shape}")

    print(
        f"Train: P={len(X_pos_train)}, "
        f"U={len(X_unl_train)}"
    )

    print(
        f"Validation: P={len(X_pos_val)}, "
        f"U={len(X_unl_val)}"
    )

    # --------------------------------------------------------
    # Same model, optimizer and batch construction as nnPU
    # --------------------------------------------------------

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

    pos_dataset = TensorDataset(
        torch.from_numpy(X_pos_train)
    )

    unl_dataset = TensorDataset(
        torch.from_numpy(X_unl_train)
    )

    gen_u = torch.Generator().manual_seed(seed)
    gen_p = torch.Generator().manual_seed(seed + 1)

    unl_loader = DataLoader(
        unl_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=gen_u,
    )

    pos_loader = DataLoader(
        pos_dataset,
        batch_size=min(len(pos_dataset), BATCH_SIZE),
        shuffle=True,
        generator=gen_p,
    )

    best_risk = float("inf")
    best_risk_epoch = 0

    best_recall = -1.0
    best_recall_epoch = 0

    all_corrected = 0
    all_batches = 0

    # --------------------------------------------------------
    # Training and diagnostics
    # --------------------------------------------------------

    for epoch in range(1, epochs + 1):

        model.train()

        # Intentionally identical to existing nnPU training.
        pos_iter = itertools.cycle(pos_loader)

        positive_risk_total = 0.0
        negative_risk_total = 0.0

        corrected_batches = 0
        batch_count = 0

        for (unl_xb,) in unl_loader:

            (pos_xb,) = next(pos_iter)

            pos_xb = pos_xb.to(DEVICE)
            unl_xb = unl_xb.to(DEVICE)

            optimizer.zero_grad()

            pos_logits = model(pos_xb)
            unl_logits = model(unl_xb)

            # Original nnPU objective: unchanged.
            objective, negative_risk = nnpu_risk(
                pos_logits,
                unl_logits,
                class_prior=prior,
                beta=NNPU_BETA,
                gamma=NNPU_GAMMA,
            )

            # Measurements only; no impact on gradients.
            with torch.no_grad():

                positive_risk, _ = risk_terms(
                    pos_logits,
                    unl_logits,
                    prior,
                )

                positive_risk_total += (
                    positive_risk.item()
                )

                negative_risk_total += (
                    negative_risk.item()
                )

                if negative_risk.item() < -NNPU_BETA:
                    corrected_batches += 1

            objective.backward()
            optimizer.step()

            batch_count += 1

        # ----------------------------------------------------
        # Validation: complete P/U pool, no Test examples
        # ----------------------------------------------------

        pos_val_logits = predict_logits(
            model,
            X_pos_val,
        )

        unl_val_logits = predict_logits(
            model,
            X_unl_val,
        )

        val_objective, val_negative_risk = nnpu_risk(
            pos_val_logits,
            unl_val_logits,
            class_prior=prior,
            beta=NNPU_BETA,
            gamma=NNPU_GAMMA,
        )

        with torch.no_grad():

            val_positive_risk, _ = risk_terms(
                pos_val_logits,
                unl_val_logits,
                prior,
            )

            val_metrics = evaluate_pu_scores(
                positive_scores=torch.sigmoid(
                    pos_val_logits
                ).numpy(),
                unlabeled_scores=torch.sigmoid(
                    unl_val_logits
                ).numpy(),
                ks=(10, 50, 100, 500),
            )

        ranking = val_metrics["ranking_metrics"]

        proxy = val_metrics[
            "legacy_proxy_metrics"
        ]

        recall_500 = ranking["recall_at_500"]

        mean_rank = ranking[
            "mean_positive_percentile_rank"
        ]

        val_risk = val_objective.item()

        correction_percent = (
            100.0 * corrected_batches / batch_count
        )

        if val_risk < best_risk:
            best_risk = val_risk
            best_risk_epoch = epoch

        if recall_500 > best_recall:
            best_recall = recall_500
            best_recall_epoch = epoch

        all_corrected += corrected_batches
        all_batches += batch_count

        print(f"\nEpoch {epoch}/{epochs}")

        print(
            f"  train_positive_risk: "
            f"{positive_risk_total / batch_count:.6f}"
        )

        print(
            f"  train_negative_risk: "
            f"{negative_risk_total / batch_count:.6f}"
        )

        print(
            f"  correction_active: "
            f"{corrected_batches}/{batch_count} "
            f"({correction_percent:.2f}%)"
        )

        print(
            f"  val_positive_risk: "
            f"{val_positive_risk.item():.6f}"
        )

        print(
            f"  val_negative_risk: "
            f"{val_negative_risk.item():.6f}"
        )

        print(
            f"  val_nnpu_risk: {val_risk:.6f}"
        )

        print(
            f"  val_Recall@500: {recall_500:.4f}"
        )

        print(
            f"  val_mean_positive_percentile_rank: "
            f"{mean_rank:.4f}"
        )

        print(
            f"  val_proxy_AUPR: "
            f"{proxy['proxy_aupr']:.4f}"
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 65)

    print(
        f"Correction active in "
        f"{all_corrected}/{all_batches} batches "
        f"({100 * all_corrected / all_batches:.2f}%)"
    )

    print(
        f"Best validation PU risk: "
        f"epoch {best_risk_epoch}, "
        f"risk={best_risk:.6f}"
    )

    print(
        f"Highest validation Recall@500: "
        f"epoch {best_recall_epoch}, "
        f"recall={best_recall:.4f}"
    )

    print(
        "Diagnostic only: "
        "no checkpoint rule was changed."
    )


if __name__ == "__main__":
    main()