"""Controlled Random Negative baseline for lncRNA-miRNA PU prediction.

Uses the same:
- Dataset and P/U train/validation/test splits
- 96-dimensional features
- MLP architecture
- Batch sizes and optimizer
- Validation and test candidate pools

as multiview_nnpu.py.

Difference:
Random Negative temporarily treats unlabeled training pairs as
pseudo-negatives and uses balanced binary cross-entropy.

U does NOT mean verified biological negative.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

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
from lmi_pu.result_utils import save_seed_result, save_summary


# ============================================================
# Configuration
# ============================================================

DATA_DIR = Path("data/raw/spmlmi/data.part1/data")
OUTPUT_DIR = Path("results/random_negative_controlled")

SEEDS = list(DEFAULT_SEEDS)

BATCH_SIZE = 1024
EPOCHS = 15
LR = 1e-3
WEIGHT_DECAY = 1e-5

EVALUATION_KS = (10, 50, 100, 500)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# Prediction and evaluation
# ============================================================

@torch.no_grad()
def predict_proba(model, X, batch_size=4096):
    model.eval()
    outputs = []

    for i in range(0, len(X), batch_size):
        x = torch.from_numpy(
            X[i:i + batch_size]
        ).to(DEVICE)

        logits = model(x)
        probabilities = torch.sigmoid(logits)

        outputs.append(probabilities.cpu().numpy())

    return np.concatenate(outputs)


def evaluate(model, X, splits, part):
    positive_indices = splits[f"pos_{part}"]
    unlabeled_indices = splits[f"unl_{part}"]

    positive_scores = predict_proba(
        model,
        X[positive_indices],
    )

    unlabeled_scores = predict_proba(
        model,
        X[unlabeled_indices],
    )

    return evaluate_pu_scores(
        positive_scores=positive_scores,
        unlabeled_scores=unlabeled_scores,
        ks=EVALUATION_KS,
    )


# ============================================================
# Validation objective
# ============================================================

@torch.no_grad()
def mean_bce(model, X, target, batch_size=4096):
    model.eval()
    total_loss = 0.0

    for i in range(0, len(X), batch_size):
        x = torch.from_numpy(
            X[i:i + batch_size]
        ).to(DEVICE)

        logits = model(x)

        labels = torch.full_like(
            logits,
            float(target),
        )

        loss = F.binary_cross_entropy_with_logits(
            logits,
            labels,
            reduction="sum",
        )

        total_loss += loss.item()

    return total_loss / len(X)


def validation_balanced_bce(model, X, splits):
    """
    Select checkpoint using the fixed validation P/U pool.

    Validation U is provisionally treated as negative for
    this RN objective, not as verified ground truth.
    """

    positive_loss = mean_bce(
        model,
        X[splits["pos_val"]],
        target=1,
    )

    unlabeled_loss = mean_bce(
        model,
        X[splits["unl_val"]],
        target=0,
    )

    return 0.5 * (
        positive_loss + unlabeled_loss
    )


# ============================================================
# Random Negative training
# ============================================================

def train_random_negative(X, splits, seed, epochs):

    # Same model and initialization as nnPU.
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

    # Training examples only.
    positive_train = X[splits["pos_train"]]
    unlabeled_train = X[splits["unl_train"]]

    positive_dataset = TensorDataset(
        torch.from_numpy(positive_train)
    )

    unlabeled_dataset = TensorDataset(
        torch.from_numpy(unlabeled_train)
    )

    generator_u = torch.Generator().manual_seed(seed)
    generator_p = torch.Generator().manual_seed(seed + 1)

    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator_u,
    )

    positive_loader = DataLoader(
        positive_dataset,
        batch_size=min(
            len(positive_dataset),
            BATCH_SIZE,
        ),
        shuffle=True,
        generator=generator_p,
    )

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0

    steps_per_epoch = len(unlabeled_loader)

    for epoch in tqdm(
        range(1, epochs + 1),
        desc=f"RN seed={seed}",
        leave=False,
    ):

        model.train()

        # Same positive-batch cycling as nnPU.
        positive_iterator = itertools.cycle(
            positive_loader
        )

        running_loss = 0.0

        # Traverse all unlabeled training examples per epoch.
        for (unlabeled_batch,) in unlabeled_loader:

            (positive_batch,) = next(
                positive_iterator
            )

            positive_batch = positive_batch.to(DEVICE)
            unlabeled_batch = unlabeled_batch.to(DEVICE)

            optimizer.zero_grad()

            positive_logits = model(positive_batch)
            unlabeled_logits = model(unlabeled_batch)

            # Positive = 1
            positive_labels = torch.ones_like(
                positive_logits
            )

            # Unlabeled = provisional pseudo-negative.
            unlabeled_labels = torch.zeros_like(
                unlabeled_logits
            )

            positive_loss = (
                F.binary_cross_entropy_with_logits(
                    positive_logits,
                    positive_labels,
                )
            )

            unlabeled_loss = (
                F.binary_cross_entropy_with_logits(
                    unlabeled_logits,
                    unlabeled_labels,
                )
            )

            # Balanced group-level BCE.
            loss = 0.5 * (
                positive_loss + unlabeled_loss
            )

            loss.backward()
            optimizer.step()

            running_loss += loss.detach().item()

        val_loss = validation_balanced_bce(
            model,
            X,
            splits,
        )

        # Checkpoint selection: validation loss only.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        if (
            epoch == 1
            or epoch % 5 == 0
            or epoch == epochs
        ):
            print(
                f"  epoch {epoch:2d}"
                f" | train_BCE="
                f"{running_loss / steps_per_epoch:.5f}"
                f" | val_balanced_BCE={val_loss:.5f}"
            )

    assert best_state is not None

    model.load_state_dict(best_state)

    return (
        model,
        best_val_loss,
        best_epoch,
        steps_per_epoch,
    )


# ============================================================
# One seed
# ============================================================

def run_one_seed(
    ML,
    mi_similarity,
    lnc_similarity,
    seed,
    epochs,
):

    print("\n" + "=" * 60)
    print(f"Controlled Random Negative | seed={seed}")
    print("=" * 60)

    set_seed(seed)

    # EXACT shared split used by nnPU.
    splits = split_pair_indices(
        ML,
        seed=seed,
    )

    # Use ONLY positive training interactions
    # when constructing ML-derived features.
    ML_train_only = build_ml_train_only(
        ML,
        splits,
    )

    flat_train = ML_train_only.ravel(order="C")

    assert flat_train[
        splits["pos_val"]
    ].sum() == 0

    assert flat_train[
        splits["pos_test"]
    ].sum() == 0

    # Shared SVD interaction embeddings.
    mi_ml, lnc_ml = build_ml_view(
        ML_train_only
    )

    # Shared 96-dimensional features.
    X = build_pair_features(
        mi_similarity,
        lnc_similarity,
        mi_ml,
        lnc_ml,
    )

    assert X.shape == (ML.size, 96), X.shape

    print(f"[features] X shape: {X.shape}")

    print(
        f"[train] Positive={len(splits['pos_train'])}, "
        f"Unlabeled={len(splits['unl_train'])}"
    )

    print(
        f"[test] Positive={len(splits['pos_test'])}, "
        f"Unlabeled={len(splits['unl_test'])}"
    )

    model, best_val, best_epoch, steps = (
        train_random_negative(
            X,
            splits,
            seed,
            epochs,
        )
    )

    validation_metrics = evaluate(
        model,
        X,
        splits,
        "val",
    )

    test_metrics = evaluate(
        model,
        X,
        splits,
        "test",
    )

    ranking = test_metrics["ranking_metrics"]
    proxy = test_metrics["legacy_proxy_metrics"]

    print(
        f"\n[RN seed={seed}] "
        f"best_epoch={best_epoch}, "
        f"val_BCE={best_val:.5f}"
    )

    print(
        f"  Recall@500: "
        f"{ranking['recall_at_500']:.4f}"
    )

    print(
        f"  mean_positive_percentile_rank: "
        f"{ranking['mean_positive_percentile_rank']:.4f}"
    )

    print(
        f"  proxy_AUPR: "
        f"{proxy['proxy_aupr']:.4f}"
    )

    print(
        f"  proxy_AUROC: "
        f"{proxy['proxy_auroc']:.4f}"
    )

    return {
        "random_negative": {
            "val_balanced_bce": best_val,
            "best_epoch": best_epoch,
            "steps_per_epoch": steps,
            "unl_train_pool_size": len(
                splits["unl_train"]
            ),
            "val_metrics": validation_metrics,
            "test_metrics": test_metrics,
        }
    }


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run seed 42 for 2 epochs only",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=SEEDS,
    )

    args = parser.parse_args()

    # Smoke run has a separate output directory.
    if args.smoke:
        seeds = [42]
        epochs = 2
        output_dir = OUTPUT_DIR / "smoke"
    else:
        seeds = args.seeds
        epochs = args.epochs
        output_dir = OUTPUT_DIR

    if epochs < 1 or not seeds:
        parser.error(
            "Epochs must be positive and seeds nonempty"
        )

    print("=" * 60)
    print("Controlled Random Negative Baseline")
    print("=" * 60)

    print(
        f"[config] seeds={seeds}, "
        f"epochs={epochs}, device={DEVICE}"
    )

    print(f"[data] {DATA_DIR.resolve()}")

    ML, LS, MS = load_matrices(DATA_DIR)

    mi_similarity, lnc_similarity = (
        build_similarity_views(
            LS,
            MS,
        )
    )

    all_results = []

    for seed in seeds:

        seed_result = run_one_seed(
            ML,
            mi_similarity,
            lnc_similarity,
            seed,
            epochs,
        )

        all_results.append(seed_result)

        save_seed_result(
            experiment_name="random_negative_controlled",
            seed=seed,
            results=seed_result,
            output_dir=str(output_dir),
        )

    print("\n" + "=" * 60)

    print(
        f"FINAL RESULTS "
        f"(mean +/- std over {len(seeds)} seeds)"
    )

    print("=" * 60)

    metrics_to_report = (
        ("ranking_metrics", "recall_at_500"),
        (
            "ranking_metrics",
            "mean_positive_percentile_rank",
        ),
        ("legacy_proxy_metrics", "proxy_aupr"),
        ("legacy_proxy_metrics", "proxy_auroc"),
    )

    for section, metric in metrics_to_report:

        values = np.array([
            result["random_negative"][
                "test_metrics"
            ][section][metric]
            for result in all_results
        ], dtype=float)

        print(
            f"  {metric}: "
            f"{values.mean():.4f} +/- "
            f"{values.std():.4f}"
        )

    save_summary(
        experiment_name="random_negative_controlled",
        all_results=all_results,
        output_dir=str(output_dir),
    )

    print(f"\n[results] saved to {output_dir}")


if __name__ == "__main__":
    main()