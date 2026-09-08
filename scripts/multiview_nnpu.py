"""
scripts/multiview_only_nnpu.py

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

Same dataset, same split strategy (70/15/15 for positives and for
unlabeled, independently), same nnPU model, same seeds [42, 123, 2026] as
the sibling baseline scripts.

Run:
    python scripts/multiview_only_nnpu.py
"""

import os
import random
import itertools
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split

from lmi_pu.evaluation import evaluate_pu_scores
from lmi_pu.pu_loss import nnpu_risk
from lmi_pu.result_utils import (
    save_seed_result,
    save_summary,
)
# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
SEEDS = [42, 123, 2026]

SIM_EMBED_DIM = 32     # LS / MS view embedding dimension
ML_EMBED_DIM = 16      # ML-matrix view embedding dimension

HIDDEN_DIM = 64
BATCH_SIZE = 1024
EPOCHS = 15
LR = 1e-3
WEIGHT_DECAY = 1e-5

CANDIDATE_PRIORS = [0.05, 0.10, 0.15]
EVALUATION_KS = (10, 50, 100, 500)
NNPU_BETA = 0.0
NNPU_GAMMA = 1.0

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15
assert abs(TRAIN_FRAC + VAL_FRAC + TEST_FRAC - 1.0) < 1e-9

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==========================================================================
# Data loading
# ==========================================================================
def find_file(filename: str, search_root: str = ".") -> str:
    for root, _dirs, files in os.walk(search_root):
        if filename in files:
            return os.path.join(root, filename)
    raise FileNotFoundError(
        f"Could not locate '{filename}' anywhere under '{os.path.abspath(search_root)}'. "
        f"Expected it under a path such as data/raw/spmlmi/{filename}."
    )


def load_matrix(path: str) -> np.ndarray:
    try:
        return np.loadtxt(path)
    except ValueError:
        import pandas as pd
        return pd.read_csv(path, sep=r"\s+", header=None).values.astype(float)


def load_dataset(search_root: str = "."):
    ml_path = find_file("ML_matrix.txt", search_root)
    ls_path = find_file("LS.txt", search_root)
    ms_path = find_file("MS.txt", search_root)

    print(f"[data] ML_matrix.txt -> {ml_path}")
    print(f"[data] LS.txt        -> {ls_path}")
    print(f"[data] MS.txt        -> {ms_path}")

    ML = load_matrix(ml_path)
    LS = load_matrix(ls_path)
    MS = load_matrix(ms_path)

    n_mi, n_lnc = ML.shape
    assert LS.shape == (n_lnc, n_lnc), f"LS shape {LS.shape} != ({n_lnc},{n_lnc})"
    assert MS.shape == (n_mi, n_mi), f"MS shape {MS.shape} != ({n_mi},{n_mi})"

    uniq = set(np.unique(ML).tolist())
    assert uniq <= {0.0, 1.0}, f"ML_matrix must be binary, found values: {uniq}"

    print(f"[data] n_miRNA={n_mi}, n_lncRNA={n_lnc}")
    print(f"[data] known positives = {int(ML.sum())}")
    print(f"[data] unlabeled pairs = {int((ML == 0).sum())}")
    print(f"[data] total pairs     = {ML.size}")
    print(f"[data] observed positive density = {ML.mean():.4f}")

    return ML, LS, MS


# ==========================================================================
# Label-free similarity views (LS, MS) -- fit once, independent of split
# ==========================================================================
def build_similarity_views(LS: np.ndarray, MS: np.ndarray, embed_dim: int = SIM_EMBED_DIM):
    n_lnc = LS.shape[0]
    n_mi = MS.shape[0]

    lnc_dim = min(embed_dim, n_lnc - 1) if n_lnc > 1 else 1
    mi_dim = min(embed_dim, n_mi - 1) if n_mi > 1 else 1
    if lnc_dim != embed_dim or mi_dim != embed_dim:
        print(f"[features] WARNING: matrix too small for embed_dim={embed_dim}, "
              f"using lnc_dim={lnc_dim}, mi_dim={mi_dim} instead.")

    svd_lnc = TruncatedSVD(n_components=lnc_dim, random_state=0)
    lnc_sim_embed = svd_lnc.fit_transform(LS)     # (n_lnc, lnc_dim)

    svd_mi = TruncatedSVD(n_components=mi_dim, random_state=0)
    mi_sim_embed = svd_mi.fit_transform(MS)       # (n_mi, mi_dim)

    print(f"[features] LS-view lncRNA embedding: {lnc_sim_embed.shape}")
    print(f"[features] MS-view miRNA  embedding: {mi_sim_embed.shape}")

    return mi_sim_embed, lnc_sim_embed


# ==========================================================================
# Split positive / unlabeled pair indices (must happen BEFORE the ML view
# is built, since the ML view is label-derived)
# ==========================================================================
def split_indices(y: np.ndarray, seed: int):
    pos_idx = np.where(y == 1.0)[0]
    unl_idx = np.where(y == 0.0)[0]

    pos_train, pos_tmp = train_test_split(pos_idx, train_size=TRAIN_FRAC, random_state=seed, shuffle=True)
    pos_val, pos_test = train_test_split(pos_tmp, train_size=VAL_FRAC / (VAL_FRAC + TEST_FRAC),
                                          random_state=seed, shuffle=True)

    unl_train, unl_tmp = train_test_split(unl_idx, train_size=TRAIN_FRAC, random_state=seed, shuffle=True)
    unl_val, unl_test = train_test_split(unl_tmp, train_size=VAL_FRAC / (VAL_FRAC + TEST_FRAC),
                                          random_state=seed, shuffle=True)

    splits = dict(
        pos_train=pos_train, pos_val=pos_val, pos_test=pos_test,
        unl_train=unl_train, unl_val=unl_val, unl_test=unl_test,
    )

    print(f"\n[split seed={seed}] positives: train={len(pos_train)} val={len(pos_val)} test={len(pos_test)}")
    print(f"[split seed={seed}] unlabeled : train={len(unl_train)} val={len(unl_val)} test={len(unl_test)}")

    all_groups = [pos_train, pos_val, pos_test, unl_train, unl_val, unl_test]
    for g in all_groups:
        assert len(g) == len(np.unique(g)), "duplicate indices found inside a single split"

    names = ["pos_train", "pos_val", "pos_test", "unl_train", "unl_val", "unl_test"]
    for a, b in itertools.combinations(names, 2):
        overlap = np.intersect1d(splits[a], splits[b])
        assert overlap.size == 0, f"leakage detected between {a} and {b} (seed={seed})"

    return splits


# ==========================================================================
# ML-matrix (interaction) view -- MUST be fit on train-only positives
# ==========================================================================
def build_ml_train_only(ML: np.ndarray, pos_train_idx: np.ndarray,
                         pos_val_idx: np.ndarray, pos_test_idx: np.ndarray) -> np.ndarray:
    n_mi, n_lnc = ML.shape
    ML_train_only = np.zeros_like(ML, dtype=np.float64)

    rows, cols = np.unravel_index(pos_train_idx, (n_mi, n_lnc))
    ML_train_only[rows, cols] = 1.0

    # --- leakage assertions ---
    flat = ML_train_only.flatten(order="C")
    assert flat[pos_train_idx].sum() == len(pos_train_idx), \
        "not all training positives were written into ML_train_only"
    assert flat[pos_val_idx].sum() == 0, \
        "LEAKAGE: a validation positive position is non-zero in ML_train_only"
    assert flat[pos_test_idx].sum() == 0, \
        "LEAKAGE: a test positive position is non-zero in ML_train_only"

    print(f"[ML-view] ML_train_only built from {len(pos_train_idx)} training positives only "
          f"(density={ML_train_only.mean():.5f}); validation/test positives confirmed absent.")

    return ML_train_only


def build_ml_view(ML_train_only: np.ndarray, embed_dim: int = ML_EMBED_DIM):
    n_mi, n_lnc = ML_train_only.shape

    k = min(embed_dim, n_mi - 1, n_lnc - 1)
    k = max(k, 1)
    if k != embed_dim:
        print(f"[ML-view] WARNING: matrix too small for embed_dim={embed_dim}, using k={k} instead.")

    svd_ml = TruncatedSVD(n_components=k, random_state=0)
    mi_ml_embed = svd_ml.fit_transform(ML_train_only)          # (n_mi, k), from U*S
    lnc_ml_embed = svd_ml.components_.T                        # (n_lnc, k), from V

    print(f"[ML-view] miRNA embedding (from ML_train_only): {mi_ml_embed.shape}")
    print(f"[ML-view] lncRNA embedding (from ML_train_only): {lnc_ml_embed.shape}")

    return mi_ml_embed, lnc_ml_embed


# ==========================================================================
# Assemble full multi-view pair features
# ==========================================================================
def build_pair_features(mi_sim_embed, lnc_sim_embed, mi_ml_embed, lnc_ml_embed, n_mi, n_lnc):
    mi_full = np.concatenate([mi_sim_embed, mi_ml_embed], axis=1)     # (n_mi, 32+16)
    lnc_full = np.concatenate([lnc_sim_embed, lnc_ml_embed], axis=1)  # (n_lnc, 32+16)

    mi_repeated = np.repeat(mi_full, n_lnc, axis=0)
    lnc_tiled = np.tile(lnc_full, (n_mi, 1))

    X = np.concatenate([mi_repeated, lnc_tiled], axis=1).astype(np.float32)
    print(f"[features] multi-view pair feature matrix X: {X.shape} "
          f"(= [{mi_sim_embed.shape[1]}-d MS-view | {mi_ml_embed.shape[1]}-d ML-view] miRNA "
          f"+ [{lnc_sim_embed.shape[1]}-d LS-view | {lnc_ml_embed.shape[1]}-d ML-view] lncRNA)")
    return X


# ==========================================================================
# Shared model architecture
# ==========================================================================
class PairClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden: int = HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def make_model(in_dim: int, seed: int) -> PairClassifier:
    set_seed(seed)
    return PairClassifier(in_dim=in_dim).to(DEVICE)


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
    model: nn.Module,
    X_pos_val: np.ndarray,
    X_unl_val: np.ndarray,
    prior: float,
) -> float:
    """Compute the canonical nnPU objective on one fixed validation P/U pool."""
    pos_logits = torch.from_numpy(predict_logits(model, X_pos_val))
    unl_logits = torch.from_numpy(predict_logits(model, X_unl_val))
    objective, _negative_risk = nnpu_risk(
        pos_logits,
        unl_logits,
        class_prior=prior,
        beta=NNPU_BETA,
        gamma=NNPU_GAMMA,
    )
    return float(objective.item())


def train_nnpu_single(X, splits, prior, seed, epochs=EPOCHS):
    pos_train_idx = splits["pos_train"]
    unl_train_idx = splits["unl_train"]
    X_pos_train = X[pos_train_idx]
    X_unl_train = X[unl_train_idx]

    model = make_model(in_dim=X.shape[1], seed=seed)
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
    y = ML.flatten(order="C").astype(np.float32)

    # Split FIRST, before touching the label-derived ML view.
    splits = split_indices(y, seed=seed)

    # Build the ML view using ONLY training positives.
    ML_train_only = build_ml_train_only(
        ML, splits["pos_train"], splits["pos_val"], splits["pos_test"]
    )
    mi_ml_embed, lnc_ml_embed = build_ml_view(ML_train_only, embed_dim=ML_EMBED_DIM)

    # Assemble full multi-view features for every pair.
    X = build_pair_features(mi_sim_embed, lnc_sim_embed, mi_ml_embed, lnc_ml_embed, n_mi, n_lnc)
    assert X.shape[0] == n_mi * n_lnc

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

    ML, LS, MS = load_dataset(search_root=".")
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
