"""
Leakage-safe nnPU ablation for lncRNA-miRNA interaction prediction.

Run:
    python scripts/multiview_ablation.py
"""

import gc
import itertools
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


SEEDS = [42, 123, 2026]

SIM_EMBED_DIM = 32
ML_EMBED_DIM = 16

HIDDEN_DIM = 64
BATCH_SIZE = 1024
EPOCHS = 15
LR = 1e-3
WEIGHT_DECAY = 1e-5

CANDIDATE_PRIORS = [0.05, 0.10, 0.15]
NNPU_BETA = 0.0
NNPU_GAMMA = 1.0

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

assert abs(TRAIN_FRAC + VAL_FRAC + TEST_FRAC - 1.0) < 1e-9

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ABLATION_NAMES = (
    "LS + MS features only",
    "ML_train_only interaction features only",
    "LS + MS + ML_train_only multi-view features",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_file(filename: str, search_root: str = ".") -> str:
    for root, _dirs, files in os.walk(search_root):
        if filename in files:
            return os.path.join(root, filename)

    raise FileNotFoundError(
        f"Could not locate '{filename}' anywhere under "
        f"'{os.path.abspath(search_root)}'."
    )


def load_matrix(path: str) -> np.ndarray:
    try:
        return np.loadtxt(path)
    except ValueError:
        import pandas as pd

        return pd.read_csv(
            path,
            sep=r"\s+",
            header=None,
        ).values.astype(float)


def load_dataset(search_root: str = "."):
    ml_path = find_file("ML_matrix.txt", search_root)
    ls_path = find_file("LS.txt", search_root)
    ms_path = find_file("MS.txt", search_root)

    print(f"[data] ML_matrix.txt -> {ml_path}")
    print(f"[data] LS.txt        -> {ls_path}")
    print(f"[data] MS.txt        -> {ms_path}")

    ml = load_matrix(ml_path)
    ls = load_matrix(ls_path)
    ms = load_matrix(ms_path)

    n_mi, n_lnc = ml.shape

    assert ls.shape == (n_lnc, n_lnc), (
        f"LS shape {ls.shape} != ({n_lnc}, {n_lnc})"
    )
    assert ms.shape == (n_mi, n_mi), (
        f"MS shape {ms.shape} != ({n_mi}, {n_mi})"
    )

    unique_values = set(np.unique(ml).tolist())
    assert unique_values <= {0.0, 1.0}, (
        f"ML_matrix must be binary, found values: {unique_values}"
    )

    print(f"[data] n_miRNA={n_mi}, n_lncRNA={n_lnc}")
    print(f"[data] known positives = {int(ml.sum())}")
    print(f"[data] unlabeled pairs = {int((ml == 0).sum())}")
    print(f"[data] total pairs     = {ml.size}")
    print(f"[data] observed positive density = {ml.mean():.4f}")

    return ml, ls, ms


def build_similarity_views(
    ls: np.ndarray,
    ms: np.ndarray,
    embed_dim: int = SIM_EMBED_DIM,
):
    n_lnc = ls.shape[0]
    n_mi = ms.shape[0]

    lnc_dim = min(embed_dim, n_lnc - 1) if n_lnc > 1 else 1
    mi_dim = min(embed_dim, n_mi - 1) if n_mi > 1 else 1

    if lnc_dim != embed_dim or mi_dim != embed_dim:
        print(
            f"[features] WARNING: matrix too small for "
            f"embed_dim={embed_dim}; using "
            f"lnc_dim={lnc_dim}, mi_dim={mi_dim}."
        )

    lnc_sim_embed = TruncatedSVD(
        n_components=lnc_dim,
        random_state=0,
    ).fit_transform(ls)

    mi_sim_embed = TruncatedSVD(
        n_components=mi_dim,
        random_state=0,
    ).fit_transform(ms)

    print(
        f"[features] LS-view lncRNA embedding: "
        f"{lnc_sim_embed.shape}"
    )
    print(
        f"[features] MS-view miRNA embedding: "
        f"{mi_sim_embed.shape}"
    )

    return mi_sim_embed, lnc_sim_embed


def split_indices(y: np.ndarray, seed: int):
    pos_idx = np.where(y == 1.0)[0]
    unl_idx = np.where(y == 0.0)[0]

    pos_train, pos_tmp = train_test_split(
        pos_idx,
        train_size=TRAIN_FRAC,
        random_state=seed,
        shuffle=True,
    )
    pos_val, pos_test = train_test_split(
        pos_tmp,
        train_size=VAL_FRAC / (VAL_FRAC + TEST_FRAC),
        random_state=seed,
        shuffle=True,
    )

    unl_train, unl_tmp = train_test_split(
        unl_idx,
        train_size=TRAIN_FRAC,
        random_state=seed,
        shuffle=True,
    )
    unl_val, unl_test = train_test_split(
        unl_tmp,
        train_size=VAL_FRAC / (VAL_FRAC + TEST_FRAC),
        random_state=seed,
        shuffle=True,
    )

    splits = {
        "pos_train": pos_train,
        "pos_val": pos_val,
        "pos_test": pos_test,
        "unl_train": unl_train,
        "unl_val": unl_val,
        "unl_test": unl_test,
    }

    print(
        f"\n[split seed={seed}] positives: "
        f"train={len(pos_train)} "
        f"val={len(pos_val)} "
        f"test={len(pos_test)}"
    )
    print(
        f"[split seed={seed}] unlabeled : "
        f"train={len(unl_train)} "
        f"val={len(unl_val)} "
        f"test={len(unl_test)}"
    )

    for name, group in splits.items():
        assert len(group) == len(np.unique(group)), (
            f"duplicate indices found inside {name}"
        )

    for first, second in itertools.combinations(splits, 2):
        overlap = np.intersect1d(
            splits[first],
            splits[second],
        )
        assert overlap.size == 0, (
            f"leakage detected between {first} and {second} "
            f"(seed={seed})"
        )

    return splits


def build_ml_train_only(
    ml: np.ndarray,
    pos_train_idx: np.ndarray,
    pos_val_idx: np.ndarray,
    pos_test_idx: np.ndarray,
) -> np.ndarray:
    n_mi, n_lnc = ml.shape

    ml_train_only = np.zeros_like(
        ml,
        dtype=np.float64,
    )

    rows, cols = np.unravel_index(
        pos_train_idx,
        (n_mi, n_lnc),
    )
    ml_train_only[rows, cols] = 1.0

    flat = ml_train_only.flatten(order="C")

    assert np.count_nonzero(flat) == len(pos_train_idx), (
        "ML_train_only must contain exactly the training positives"
    )
    assert flat[pos_train_idx].sum() == len(pos_train_idx), (
        "not all training positives were written into ML_train_only"
    )
    assert flat[pos_val_idx].sum() == 0, (
        "LEAKAGE: a validation positive is non-zero "
        "in ML_train_only"
    )
    assert flat[pos_test_idx].sum() == 0, (
        "LEAKAGE: a test positive is non-zero "
        "in ML_train_only"
    )

    print(
        f"[ML-view] ML_train_only built after splitting from "
        f"{len(pos_train_idx)} training positives only "
        f"(density={ml_train_only.mean():.5f}); "
        f"validation/test positives absent."
    )

    return ml_train_only


def build_ml_view(
    ml_train_only: np.ndarray,
    embed_dim: int = ML_EMBED_DIM,
):
    n_mi, n_lnc = ml_train_only.shape

    n_components = max(
        min(embed_dim, n_mi - 1, n_lnc - 1),
        1,
    )

    if n_components != embed_dim:
        print(
            f"[ML-view] WARNING: matrix too small for "
            f"embed_dim={embed_dim}; using "
            f"n_components={n_components}."
        )

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=0,
    )

    mi_ml_embed = svd.fit_transform(ml_train_only)
    lnc_ml_embed = svd.components_.T

    print(
        f"[ML-view] miRNA embedding: "
        f"{mi_ml_embed.shape}"
    )
    print(
        f"[ML-view] lncRNA embedding: "
        f"{lnc_ml_embed.shape}"
    )

    return mi_ml_embed, lnc_ml_embed


def build_pair_features(
    mi_embed: np.ndarray,
    lnc_embed: np.ndarray,
) -> np.ndarray:
    mi_repeated = np.repeat(
        mi_embed,
        len(lnc_embed),
        axis=0,
    )
    lnc_tiled = np.tile(
        lnc_embed,
        (len(mi_embed), 1),
    )

    return np.concatenate(
        [mi_repeated, lnc_tiled],
        axis=1,
    ).astype(
        np.float32,
        copy=False,
    )


class PairClassifier(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: int = HIDDEN_DIM,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def make_model(
    in_dim: int,
    seed: int,
) -> PairClassifier:
    set_seed(seed)

    return PairClassifier(
        in_dim=in_dim,
    ).to(DEVICE)


@torch.no_grad()
def predict_proba(
    model: nn.Module,
    features: np.ndarray,
    batch_size: int = 4096,
) -> np.ndarray:
    model.eval()

    probabilities = []
    features_tensor = torch.from_numpy(features)

    for start in range(
        0,
        len(features_tensor),
        batch_size,
    ):
        batch = features_tensor[
            start:start + batch_size
        ].to(DEVICE)

        logits = model(batch)

        probabilities.append(
            torch.sigmoid(logits).cpu().numpy()
        )

    return np.concatenate(probabilities)


def evaluate(
    model: nn.Module,
    positive_features: np.ndarray,
    unlabeled_features: np.ndarray,
):
    features = np.concatenate(
        [
            positive_features,
            unlabeled_features,
        ],
        axis=0,
    )

    labels = np.concatenate(
        [
            np.ones(len(positive_features)),
            np.zeros(len(unlabeled_features)),
        ]
    )

    probabilities = predict_proba(
        model,
        features,
    )

    aupr = average_precision_score(
        labels,
        probabilities,
    )
    auc = roc_auc_score(
        labels,
        probabilities,
    )

    return aupr, auc


def nnpu_loss(
    pos_logits,
    unl_logits,
    prior,
    beta=NNPU_BETA,
    gamma=NNPU_GAMMA,
):
    loss_pos_as_pos = F.softplus(-pos_logits)
    loss_pos_as_neg = F.softplus(pos_logits)
    loss_unl_as_neg = F.softplus(unl_logits)

    positive_risk = (
        prior * loss_pos_as_pos.mean()
    )
    positive_as_negative_risk = (
        prior * loss_pos_as_neg.mean()
    )
    unlabeled_as_negative_risk = (
        loss_unl_as_neg.mean()
    )

    negative_risk = (
        unlabeled_as_negative_risk
        - positive_as_negative_risk
    )

    if negative_risk.item() < -beta:
        loss = -gamma * negative_risk
        reported_loss = (
            positive_risk - beta
        ).item()
    else:
        loss = positive_risk + negative_risk
        reported_loss = loss.item()

    return loss, reported_loss


def train_nnpu_single(
    features: np.ndarray,
    splits,
    prior: float,
    seed: int,
    epochs: int = EPOCHS,
):
    positive_train = features[
        splits["pos_train"]
    ]
    unlabeled_train = features[
        splits["unl_train"]
    ]
    positive_val = features[
        splits["pos_val"]
    ]
    unlabeled_val = features[
        splits["unl_val"]
    ]

    model = make_model(
        in_dim=features.shape[1],
        seed=seed,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    positive_dataset = TensorDataset(
        torch.from_numpy(positive_train)
    )
    unlabeled_dataset = TensorDataset(
        torch.from_numpy(unlabeled_train)
    )

    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    positive_loader = DataLoader(
        positive_dataset,
        batch_size=max(
            1,
            min(len(positive_dataset), BATCH_SIZE),
        ),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed + 1),
    )

    best_val_aupr = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()

        positive_iterator = itertools.cycle(
            positive_loader
        )

        total_loss = 0.0
        num_batches = 0

        for (unlabeled_batch,) in unlabeled_loader:
            (positive_batch,) = next(
                positive_iterator
            )

            unlabeled_batch = unlabeled_batch.to(
                DEVICE
            )
            positive_batch = positive_batch.to(
                DEVICE
            )

            optimizer.zero_grad()

            loss, reported_loss = nnpu_loss(
                model(positive_batch),
                model(unlabeled_batch),
                prior,
            )

            loss.backward()
            optimizer.step()

            total_loss += reported_loss
            num_batches += 1

        total_loss /= max(1, num_batches)

        val_aupr, val_auc = evaluate(
            model,
            positive_val,
            unlabeled_val,
        )

        if val_aupr > best_val_aupr:
            best_val_aupr = val_aupr
            best_state = {
                name: value.detach().clone()
                for name, value
                in model.state_dict().items()
            }

        if (
            epoch == 1
            or epoch % 5 == 0
            or epoch == epochs
        ):
            print(
                f"      [prior={prior:.2f}] "
                f"epoch {epoch:3d} "
                f"| pu_risk={total_loss:.4f} "
                f"| val_AUPR={val_aupr:.4f} "
                f"| val_AUC={val_auc:.4f}"
            )

    assert best_state is not None

    model.load_state_dict(best_state)

    final_val_aupr, final_val_auc = evaluate(
        model,
        positive_val,
        unlabeled_val,
    )

    return (
        model,
        final_val_aupr,
        final_val_auc,
    )


def run_nnpu(
    features: np.ndarray,
    splits,
    seed: int,
    ablation_name: str,
):
    print(
        f"\n  [{ablation_name}] nnPU prior sweep "
        f"{CANDIDATE_PRIORS} "
        f"(validation AUPR selection)"
    )

    results = {}

    for prior in CANDIDATE_PRIORS:
        model, val_aupr, val_auc = (
            train_nnpu_single(
                features,
                splits,
                prior,
                seed,
            )
        )

        results[prior] = {
            "model": model,
            "val_aupr": val_aupr,
            "val_auc": val_auc,
        }

    best_prior = max(
        results,
        key=lambda prior: (
            results[prior]["val_aupr"]
        ),
    )

    for prior in CANDIDATE_PRIORS:
        result = results[prior]

        marker = (
            "  <-- selected"
            if prior == best_prior
            else ""
        )

        print(
            f"      prior={prior:.2f} "
            f"| val_AUPR={result['val_aupr']:.4f} "
            f"| val_AUC={result['val_auc']:.4f}"
            f"{marker}"
        )

    selected = results[best_prior]

    return (
        selected["model"],
        best_prior,
        selected["val_aupr"],
        selected["val_auc"],
    )


def run_ablation(
    name: str,
    mi_embed: np.ndarray,
    lnc_embed: np.ndarray,
    splits,
    seed: int,
):
    features = build_pair_features(
        mi_embed,
        lnc_embed,
    )

    print(
        f"\n[features] {name}: "
        f"{features.shape}"
    )

    model, prior, val_aupr, val_auc = run_nnpu(
        features,
        splits,
        seed,
        name,
    )

    test_aupr, test_auc = evaluate(
        model,
        features[splits["pos_test"]],
        features[splits["unl_test"]],
    )

    print(
        f"\n  [seed={seed}] {name} "
        f"| prior={prior:.2f} "
        f"| val_AUPR={val_aupr:.4f} "
        f"val_AUC={val_auc:.4f} "
        f"| test_AUPR={test_aupr:.4f} "
        f"test_AUC={test_auc:.4f}"
    )

    result = {
        "prior": prior,
        "val_aupr": val_aupr,
        "val_auc": val_auc,
        "test_aupr": test_aupr,
        "test_auc": test_auc,
    }

    del model, features
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def run_one_seed(
    ml: np.ndarray,
    mi_sim_embed: np.ndarray,
    lnc_sim_embed: np.ndarray,
    seed: int,
):
    print("\n" + "=" * 72)
    print(f"SEED {seed}")
    print("=" * 72)

    set_seed(seed)

    labels = ml.flatten(
        order="C"
    ).astype(np.float32)

    # One split is reused unchanged by all ablations.
    splits = split_indices(
        labels,
        seed,
    )

    # Construct interaction data only after splitting.
    ml_train_only = build_ml_train_only(
        ml,
        splits["pos_train"],
        splits["pos_val"],
        splits["pos_test"],
    )

    mi_ml_embed, lnc_ml_embed = build_ml_view(
        ml_train_only,
        ML_EMBED_DIM,
    )

    del ml_train_only

    mi_multiview_embed = np.concatenate(
        [
            mi_sim_embed,
            mi_ml_embed,
        ],
        axis=1,
    )
    lnc_multiview_embed = np.concatenate(
        [
            lnc_sim_embed,
            lnc_ml_embed,
        ],
        axis=1,
    )

    ablation_views = (
        (
            ABLATION_NAMES[0],
            mi_sim_embed,
            lnc_sim_embed,
        ),
        (
            ABLATION_NAMES[1],
            mi_ml_embed,
            lnc_ml_embed,
        ),
        (
            ABLATION_NAMES[2],
            mi_multiview_embed,
            lnc_multiview_embed,
        ),
    )

    return {
        name: run_ablation(
            name,
            mi_embed,
            lnc_embed,
            splits,
            seed,
        )
        for name, mi_embed, lnc_embed
        in ablation_views
    }


def mean_std(values):
    values = np.asarray(
        values,
        dtype=float,
    )

    return (
        values.mean(),
        values.std(),
    )


def main() -> None:
    print("=" * 72)
    print("Leakage-Safe Multi-View nnPU Ablation")
    print(f"Seeds: {SEEDS}")
    print(f"Device: {DEVICE}")
    print("=" * 72)

    ml, ls, ms = load_dataset(
        search_root="."
    )

    mi_sim_embed, lnc_sim_embed = (
        build_similarity_views(
            ls,
            ms,
            SIM_EMBED_DIM,
        )
    )

    results_by_seed = {
        seed: run_one_seed(
            ml,
            mi_sim_embed,
            lnc_sim_embed,
            seed,
        )
        for seed in SEEDS
    }

    print("\n" + "=" * 72)
    print(
        f"FINAL ABLATION RESULTS "
        f"(mean +/- std over seeds {SEEDS})"
    )
    print("=" * 72)

    for name in ABLATION_NAMES:
        results = [
            results_by_seed[seed][name]
            for seed in SEEDS
        ]

        priors = [
            result["prior"]
            for result in results
        ]

        aupr_mean, aupr_std = mean_std(
            [
                result["test_aupr"]
                for result in results
            ]
        )

        auc_mean, auc_std = mean_std(
            [
                result["test_auc"]
                for result in results
            ]
        )

        print(
            f"\n{name} + nnPU "
            f"(selected priors per seed: {priors})"
        )
        print(
            f"  Test AUPR: "
            f"{aupr_mean:.4f} +/- {aupr_std:.4f}"
        )
        print(
            f"  Test AUC:  "
            f"{auc_mean:.4f} +/- {auc_std:.4f}"
        )


if __name__ == "__main__":
    main()