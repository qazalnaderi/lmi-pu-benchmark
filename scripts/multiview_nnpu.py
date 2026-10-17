"""
scripts/multiview_nnpu.py

Clean experiment: Multi-view features + nnPU ONLY.

Goal: test whether high AUPR obtained from adding the ML interaction matrix
as an extra feature view is real signal or an artifact of leakage (the
interaction matrix trivially encodes the labels themselves, so any SVD of
it that has "seen" validation/test positives would leak the answer).

No Hard Negative, no Reliable Negative, no extra retraining stages. Each
pre-declared class prior is trained and evaluated separately; proxy AUPR/AUROC
are never used to select a prior or checkpoint.

--------------------------------------------------------------------------
LEAKAGE PREVENTION (the core point of this script)
--------------------------------------------------------------------------
Features come from three views, concatenated:

    View 1: LS.txt  -> TruncatedSVD(32)  -> lncRNA embedding   (label-free)
    View 2: MS.txt  -> TruncatedSVD(32)  -> miRNA embedding    (label-free)
    View 3: ML_matrix.txt -> TruncatedSVD(16) -> miRNA + lncRNA embeddings
                                                   (label-derived -- DANGEROUS)

Views 1 and 2 never touch ML_matrix.txt, so they carry no label information
and are safe to fit on the whole matrix as before.

View 3 is fit directly on the interaction matrix, i.e. on the labels
themselves. To prevent leakage:

    1. Split positive and unlabeled pair INDICES into train/val/test FIRST,
       before any ML-derived feature is built.
    2. Build ML_train_only: an all-zero (n_mi, n_lnc) matrix with a 1 ONLY
       at (miRNA, lncRNA) positions belonging to TRAINING positives.
       Validation and test positive positions are left at 0, identical to
       every unlabeled pair -- the SVD literally cannot see them.
    3. Fit TruncatedSVD(16) on ML_train_only ONLY. The resulting miRNA and
       lncRNA embeddings (View 3) are then used for every pair -- train,
       validation, and test -- but the embedding itself was never fit on
       validation/test interaction labels.

The script asserts that every validation/test positive position is zero in
ML_train_only before proceeding, and that no validation/test pair index
was used when constructing ML_train_only.

Split, feature pipeline and model architecture are now imported from
lmi_pu.benchmark_core, so future controlled baselines can use identical inputs.
Seeds remain [42, 123, 2026]. The legacy baseline files are not yet controlled.

Run:
    python scripts/multiview_nnpu.py
"""

import itertools
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from lmi_pu.benchmark_core import (
    DEFAULT_SEEDS,
    SIM_EMBED_DIM,
    ML_EMBED_DIM,
    build_similarity_views,
    split_pair_indices,
    build_ml_train_only,
    build_ml_view,
    build_pair_features,
    load_matrices,
    make_model,
    set_seed,
)
from lmi_pu.evaluation import evaluate_pu_scores
from lmi_pu.pu_loss import nnpu_risk
from lmi_pu.result_utils import (
    save_seed_result,
    save_summary,
)
# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
SEEDS = list(DEFAULT_SEEDS)
BATCH_SIZE = 1024
EPOCHS = 15
LR = 1e-3
WEIGHT_DECAY = 1e-5

CANDIDATE_PRIORS = [0.05, 0.10, 0.15]
EVALUATION_KS = (10, 50, 100, 500)
NNPU_BETA = 0.0
NNPU_GAMMA = 1.0

# Explicit, shared source directory; no recursive first-match file selection.
DATA_DIR = Path("data/raw/spmlmi/data.part1/data")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# Shared benchmark inputs
# ============================================================================
def load_dataset():
    """Load the exact SPMLMI files used by every controlled benchmark method."""
    print(f"[data] source directory -> {DATA_DIR.resolve()}")
    ML, LS, MS = load_matrices(DATA_DIR)
    print(f"[data] n_miRNA={ML.shape[0]}, n_lncRNA={ML.shape[1]}")
    print(f"[data] known positives = {int(ML.sum())}")
    print(f"[data] unlabeled pairs = {int((ML == 0).sum())}")
    print(f"[data] total pairs     = {ML.size}")
    print(f"[data] observed positive density = {ML.mean():.4f}")
    return ML, LS, MS


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    outputs = []
    X_t = torch.from_numpy(X)
    for i in range(0, len(X_t), batch_size):
        batch = X_t[i:i + batch_size].to(DEVICE)
        outputs.append(model(batch).cpu().numpy())
    return np.concatenate(outputs)


def predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    logits = torch.from_numpy(predict_logits(model, X, batch_size=batch_size))
    return torch.sigmoid(logits).numpy()


def evaluate(model: nn.Module, X_pos: np.ndarray, X_unl: np.ndarray):
    positive_scores = predict_proba(model, X_pos)
    unlabeled_scores = predict_proba(model, X_unl)
    return evaluate_pu_scores(
        positive_scores=positive_scores,
        unlabeled_scores=unlabeled_scores,
        ks=EVALUATION_KS,
    )


def print_evaluation(label: str, metrics: dict, indent: str = "    ") -> None:
    ranking = metrics["ranking_metrics"]
    proxy = metrics["legacy_proxy_metrics"]

    print(f"{indent}{label} open-world known-positive ranking:")
    for k in EVALUATION_KS:
        key = f"recall_at_{k}"
        if key in ranking:
            print(f"{indent}  Recall@{k}: {ranking[key]:.4f}")
    print(
        f"{indent}  mean_positive_percentile_rank: "
        f"{ranking['mean_positive_percentile_rank']:.4f}"
    )
    print(
        f"{indent}  median_positive_percentile_rank: "
        f"{ranking['median_positive_percentile_rank']:.4f}"
    )
    print(f"{indent}  proxy_aupr: {proxy['proxy_aupr']:.4f}")
    print(f"{indent}  proxy_auroc: {proxy['proxy_auroc']:.4f}")
    print(f"{indent}  Proxy note: {proxy['note']}")


# ==========================================================================
# nnPU
# ==========================================================================
def validation_nnpu_risk(
    model,
    X_pos_val,
    X_unl_val,
    prior,
):
    pos_logits = torch.from_numpy(
        predict_logits(model, X_pos_val)
    )

    unl_logits = torch.from_numpy(
        predict_logits(model, X_unl_val)
    )

    positive_risk = (
        prior
        * torch.nn.functional.softplus(-pos_logits).mean()
    )

    negative_risk = (
        torch.nn.functional.softplus(unl_logits).mean()
        - prior
        * torch.nn.functional.softplus(pos_logits).mean()
    )

    # Standard non-negative PU risk for checkpoint selection.
    risk = positive_risk + negative_risk.clamp_min(0.0)

    return float(risk.item())

def train_nnpu_single(X, splits, prior, seed, epochs=EPOCHS):
    pos_train_idx = splits["pos_train"]
    unl_train_idx = splits["unl_train"]
    X_pos_train = X[pos_train_idx]
    X_unl_train = X[unl_train_idx]

    model = make_model(in_dim=X.shape[1], seed=seed, device=DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    pos_ds = TensorDataset(torch.from_numpy(X_pos_train))
    unl_ds = TensorDataset(torch.from_numpy(X_unl_train))

    gen_u = torch.Generator().manual_seed(seed)
    gen_p = torch.Generator().manual_seed(seed + 1)
    unl_loader = DataLoader(unl_ds, batch_size=BATCH_SIZE, shuffle=True, generator=gen_u)
    pos_batch_size = max(1, min(len(pos_ds), BATCH_SIZE))
    pos_loader = DataLoader(pos_ds, batch_size=pos_batch_size, shuffle=True, generator=gen_p)

    X_pos_val = X[splits["pos_val"]]
    X_unl_val = X[splits["unl_val"]]

    best_val_pu_risk = float("inf")
    best_state = None

    for epoch in tqdm(
        range(1, epochs + 1),
        desc=f"seed={seed} prior={prior:.2f}",
        leave=False
    ):
        model.train()
        pos_iter = itertools.cycle(pos_loader)
        total_loss, n_batches = 0.0, 0
        for (unl_xb,) in unl_loader:
            (pos_xb,) = next(pos_iter)
            unl_xb, pos_xb = unl_xb.to(DEVICE), pos_xb.to(DEVICE)
            opt.zero_grad()
            objective, _negative_risk = nnpu_risk(
                model(pos_xb),
                model(unl_xb),
                class_prior=prior,
                beta=NNPU_BETA,
                gamma=NNPU_GAMMA,
            )
            objective.backward()
            opt.step()
            total_loss += float(objective.detach().item())
            n_batches += 1
        total_loss /= max(1, n_batches)

        val_pu_risk = validation_nnpu_risk(model, X_pos_val, X_unl_val, prior)
        if val_pu_risk < best_val_pu_risk:
            best_val_pu_risk = val_pu_risk
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"    [nnPU prior={prior:.2f}] epoch {epoch:3d} "
                f"| train_nnpu_objective={total_loss:.4f} "
                f"| val_pu_risk={val_pu_risk:.4f}"
            )

    model.load_state_dict(best_state)
    final_val_metrics = evaluate(model, X_pos_val, X_unl_val)
    return model, best_val_pu_risk, final_val_metrics


def run_nnpu(X, splits, seed):
    print(
        f"\n  [nnPU seed={seed}] running pre-declared priors "
        f"{CANDIDATE_PRIORS} independently (no prior selection)"
    )
    results = {}
    for prior in CANDIDATE_PRIORS:
        model, val_pu_risk, val_metrics = train_nnpu_single(
            X, splits, prior, seed
        )
        results[prior] = dict(
            model=model,
            val_pu_risk=val_pu_risk,
            val_metrics=val_metrics,
        )
        print(
            f"\n    prior={prior:.2f} | checkpoint selected by minimum "
            f"val_pu_risk={val_pu_risk:.4f}"
        )
    return results


# ==========================================================================
# Per-seed pipeline
# ==========================================================================
def run_one_seed(ML, mi_sim_embed, lnc_sim_embed, seed):
    print("\n" + "=" * 60)
    print(f"SEED {seed}")
    print("=" * 60)

    set_seed(seed)
    n_mi, n_lnc = ML.shape

    # All benchmark methods must use the same exact pair IDs.
    splits = split_pair_indices(ML, seed=seed)
    print(f"[split seed={seed}] positives: "
          f"train={len(splits['pos_train'])} "
          f"val={len(splits['pos_val'])} test={len(splits['pos_test'])}")
    print(f"[split seed={seed}] unlabeled: "
          f"train={len(splits['unl_train'])} "
          f"val={len(splits['unl_val'])} test={len(splits['unl_test'])}")

    # The interaction-derived view sees ONLY train positives.
    ML_train_only = build_ml_train_only(ML, splits)
    mi_ml_embed, lnc_ml_embed = build_ml_view(
        ML_train_only, embed_dim=ML_EMBED_DIM
    )
    assert ML_train_only.ravel(order="C")[splits["pos_val"]].sum() == 0
    assert ML_train_only.ravel(order="C")[splits["pos_test"]].sum() == 0

    # Shared, unchanged LS/MS + train-only ML feature construction.
    X = build_pair_features(
        mi_sim_embed, lnc_sim_embed, mi_ml_embed, lnc_ml_embed
    )
    expected_dim = (
        mi_sim_embed.shape[1] + lnc_sim_embed.shape[1]
        + mi_ml_embed.shape[1] + lnc_ml_embed.shape[1]
    )
    assert X.shape == (n_mi * n_lnc, expected_dim), X.shape

    X_pos_test, X_unl_test = X[splits["pos_test"]], X[splits["unl_test"]]

    prior_results = run_nnpu(X, splits, seed)
    seed_results = {}
    for prior in CANDIDATE_PRIORS:
        result = prior_results[prior]
        test_metrics = evaluate(result["model"], X_pos_test, X_unl_test)

        print(f"\n  [seed={seed}] nnPU (multi-view) | prior={prior:.2f}")
        print(f"    checkpoint val_pu_risk: {result['val_pu_risk']:.4f}")
        print_evaluation("Validation", result["val_metrics"])
        print_evaluation("Test", test_metrics)

        seed_results[prior] = dict(
            val_pu_risk=result["val_pu_risk"],
            val_metrics=result["val_metrics"],
            test_metrics=test_metrics,
        )

    return seed_results


def mean_std(values):
    arr = np.array(values, dtype=float)
    return arr.mean(), arr.std()


def main():
    print("=" * 60)
    print("Multi-View Features (LS + MS + train-only ML) + nnPU ONLY")
    print("Leakage-check experiment for lncRNA-miRNA Interaction Prediction")
    print("=" * 60)

    ML, LS, MS = load_dataset()
    mi_sim_embed, lnc_sim_embed = build_similarity_views(LS, MS, embed_dim=SIM_EMBED_DIM)

    all_results = []

    for seed in SEEDS:
        seed_result = run_one_seed(
            ML,
            mi_sim_embed,
            lnc_sim_embed,
            seed
        )

        all_results.append(seed_result)

        save_seed_result(
            experiment_name="multiview_nnPU",
            seed=seed,
            results=seed_result,
            output_dir="results/multiview_nnpu",
        )

    print("\n" + "=" * 60)
    print(f"FINAL RESULTS (mean +/- std over seeds {SEEDS})")
    print("=" * 60)

    for prior in CANDIDATE_PRIORS:
        test_metrics = [seed_result[prior]["test_metrics"] for seed_result in all_results]
        ranking_keys = list(test_metrics[0]["ranking_metrics"])

        print(f"\nMulti-view + nnPU | pre-declared prior={prior:.2f}")
        print("  Primary open-world known-positive ranking metrics:")
        for key in ranking_keys:
            values = [m["ranking_metrics"][key] for m in test_metrics]
            metric_mean, metric_std = mean_std(values)
            label = key.replace("recall_at_", "Recall@")
            print(f"    {label}: {metric_mean:.4f} +/- {metric_std:.4f}")

        print("  Legacy closed-world proxy metrics (U temporarily coded as 0):")
        for key in ("proxy_aupr", "proxy_auroc"):
            values = [m["legacy_proxy_metrics"][key] for m in test_metrics]
            metric_mean, metric_std = mean_std(values)
            print(f"    {key}: {metric_mean:.4f} +/- {metric_std:.4f}")

    print("\n" + "-" * 60)
    save_summary(
        experiment_name="multiview_nnPU",
        all_results=all_results,
        output_dir="results/multiview_nnpu",
    )

    print(
        "\n[results] saved to results/multiview_nnpu/"
    )
        


if __name__ == "__main__":
    main()
