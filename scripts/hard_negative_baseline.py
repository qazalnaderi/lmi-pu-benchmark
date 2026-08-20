"""
scripts/hard_negative_baseline.py

Hard Negative Mining experiment for lncRNA-miRNA interaction prediction.

Procedure:
    1. Train an initial model using nnPU (Kiryo et al., non-negative PU risk).
    2. Score all unlabeled TRAINING pairs with that model.
    3. Select hard negatives from the unlabeled training pool using:
         - high predicted positive score, and/or
         - uncertainty near the decision boundary (score close to 0.5)
       The strategy and the number of hard negatives kept (ratio x positives)
       are chosen using VALIDATION AUPR only.
    4. Train a final classifier on positives + selected hard negatives.
    5. Evaluate on the untouched test set.

Same dataset, same 32+32 TruncatedSVD -> 64-dim pair features, same
train/validation/test split logic, and same neural classifier architecture
as used for the nnPU baseline. Seeds: 42, 123, 2026. Test labels are never
used for model selection, prior selection, hard-negative selection, or
early stopping -- only for the final reported test metrics.

Run:
    python scripts/hard_negative_baseline.py
"""

import os
import random
import itertools
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, roc_auc_score

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
SEEDS = [42, 123, 2026]

EMBED_DIM = 32
HIDDEN_DIM = 64
BATCH_SIZE = 1024
EPOCHS = 15
LR = 1e-3
WEIGHT_DECAY = 1e-5

CANDIDATE_PRIORS = [0.05, 0.10, 0.15]        # nnPU stage-1 prior, validation-only
CANDIDATE_HN_RATIOS = [1, 2, 5]              # hard negatives = ratio x n_train_positives
HARD_NEGATIVE_STRATEGIES = ["high_score", "uncertainty"]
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
# Feature construction
# ==========================================================================
def build_pair_features(ML: np.ndarray, LS: np.ndarray, MS: np.ndarray, embed_dim: int = EMBED_DIM):
    n_mi, n_lnc = ML.shape

    lnc_dim = min(embed_dim, LS.shape[1] - 1) if LS.shape[1] > 1 else 1
    mi_dim = min(embed_dim, MS.shape[1] - 1) if MS.shape[1] > 1 else 1
    if lnc_dim != embed_dim or mi_dim != embed_dim:
        print(f"[features] WARNING: matrix too small for embed_dim={embed_dim}, "
              f"using lnc_dim={lnc_dim}, mi_dim={mi_dim} instead.")

    svd_lnc = TruncatedSVD(n_components=lnc_dim, random_state=0)
    lnc_embed = svd_lnc.fit_transform(LS)

    svd_mi = TruncatedSVD(n_components=mi_dim, random_state=0)
    mi_embed = svd_mi.fit_transform(MS)

    print(f"[features] lncRNA embedding: {lnc_embed.shape}")
    print(f"[features] miRNA  embedding: {mi_embed.shape}")

    mi_repeated = np.repeat(mi_embed, n_lnc, axis=0)
    lnc_tiled = np.tile(lnc_embed, (n_mi, 1))

    X = np.concatenate([mi_repeated, lnc_tiled], axis=1).astype(np.float32)
    y = ML.flatten(order="C").astype(np.float32)

    print(f"[features] pair feature matrix X: {X.shape}")
    assert X.shape[0] == y.shape[0] == n_mi * n_lnc

    return X, y


# ==========================================================================
# Splitting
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
def predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    probs = []
    X_t = torch.from_numpy(X)
    for i in range(0, len(X_t), batch_size):
        batch = X_t[i:i + batch_size].to(DEVICE)
        logits = model(batch)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs)


def evaluate(model: nn.Module, X_pos: np.ndarray, X_unl: np.ndarray):
    X_eval = np.concatenate([X_pos, X_unl], axis=0)
    y_eval = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_unl))])
    probs = predict_proba(model, X_eval)
    aupr = average_precision_score(y_eval, probs)
    auc = roc_auc_score(y_eval, probs)
    return aupr, auc


def train_bce_classifier(X, pos_idx, neg_idx, in_dim, seed, epochs, X_pos_val, X_unl_val, tag=""):
    model = make_model(in_dim=in_dim, seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    train_idx = np.concatenate([pos_idx, neg_idx])
    train_y = np.concatenate([np.ones(len(pos_idx)), np.zeros(len(neg_idx))]).astype(np.float32)
    train_X = X[train_idx]

    dataset = TensorDataset(torch.from_numpy(train_X), torch.from_numpy(train_y))
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, generator=gen)

    best_val_aupr = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(xb)
        total_loss /= len(dataset)

        val_aupr, val_auc = evaluate(model, X_pos_val, X_unl_val)
        if val_aupr > best_val_aupr:
            best_val_aupr = val_aupr
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"      [{tag}] epoch {epoch:3d} | train_loss={total_loss:.4f} "
                  f"| val_AUPR={val_aupr:.4f} | val_AUC={val_auc:.4f}")

    model.load_state_dict(best_state)
    return model


# ==========================================================================
# Step 1: nnPU initial model (also used as the hard-negative scorer)
# ==========================================================================
def nnpu_loss(pos_logits, unl_logits, prior, beta=NNPU_BETA, gamma=NNPU_GAMMA):
    loss_pos_as_pos = F.softplus(-pos_logits)
    loss_pos_as_neg = F.softplus(pos_logits)
    loss_unl_as_neg = F.softplus(unl_logits)

    R_p_plus = prior * loss_pos_as_pos.mean()
    R_p_minus = prior * loss_pos_as_neg.mean()
    R_u_minus = loss_unl_as_neg.mean()
    negative_risk = R_u_minus - R_p_minus

    if negative_risk.item() < -beta:
        loss = -gamma * negative_risk
        reported = (R_p_plus - beta).item()
    else:
        loss = R_p_plus + negative_risk
        reported = loss.item()
    return loss, reported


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

    best_val_aupr = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        pos_iter = itertools.cycle(pos_loader)
        total_loss, n_batches = 0.0, 0
        for (unl_xb,) in unl_loader:
            (pos_xb,) = next(pos_iter)
            unl_xb, pos_xb = unl_xb.to(DEVICE), pos_xb.to(DEVICE)
            opt.zero_grad()
            loss, reported = nnpu_loss(model(pos_xb), model(unl_xb), prior)
            loss.backward()
            opt.step()
            total_loss += reported
            n_batches += 1
        total_loss /= max(1, n_batches)

        val_aupr, val_auc = evaluate(model, X_pos_val, X_unl_val)
        if val_aupr > best_val_aupr:
            best_val_aupr = val_aupr
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"      [nnPU prior={prior:.2f}] epoch {epoch:3d} | pu_risk={total_loss:.4f} "
                  f"| val_AUPR={val_aupr:.4f} | val_AUC={val_auc:.4f}")

    model.load_state_dict(best_state)
    final_val_aupr, final_val_auc = evaluate(model, X_pos_val, X_unl_val)
    return model, final_val_aupr, final_val_auc


def run_nnpu(X, splits, seed):
    print(f"\n  [Step 1: nnPU seed={seed}] sweeping priors {CANDIDATE_PRIORS} (validation-only selection)")
    results = {}
    for prior in CANDIDATE_PRIORS:
        model, val_aupr, val_auc = train_nnpu_single(X, splits, prior, seed)
        results[prior] = dict(model=model, val_aupr=val_aupr, val_auc=val_auc)
    best_prior = max(results, key=lambda p: results[p]["val_aupr"])
    for prior in CANDIDATE_PRIORS:
        marker = "  <-- selected" if prior == best_prior else ""
        r = results[prior]
        print(f"    prior={prior:.2f} | val_AUPR={r['val_aupr']:.4f} | val_AUC={r['val_auc']:.4f}{marker}")
    return results[best_prior]["model"], best_prior


# ==========================================================================
# Steps 2-4: score unlabeled pairs, select hard negatives, train final model
# ==========================================================================
def select_hard_negative_indices(strategy: str, unl_train_idx: np.ndarray,
                                  scores: np.ndarray, n_select: int) -> np.ndarray:
    n_select = min(n_select, len(unl_train_idx))
    if strategy == "high_score":
        order = np.argsort(-scores)                # descending: most positive-like first
    elif strategy == "uncertainty":
        order = np.argsort(np.abs(scores - 0.5))    # ascending: closest to decision boundary first
    else:
        raise ValueError(f"unknown hard-negative strategy: {strategy}")
    return unl_train_idx[order[:n_select]]


def run_hard_negative_mining(X, splits, seed, stage1_model):
    pos_train_idx = splits["pos_train"]
    unl_train_idx = splits["unl_train"]
    n_pos = len(pos_train_idx)

    X_pos_val = X[splits["pos_val"]]
    X_unl_val = X[splits["unl_val"]]

    print(f"\n  [Step 2: HardNeg seed={seed}] scoring {len(unl_train_idx)} unlabeled "
          f"training pairs with the validated nnPU model")
    scores = predict_proba(stage1_model, X[unl_train_idx])

    print(f"  [Step 3: HardNeg seed={seed}] sweeping strategies {HARD_NEGATIVE_STRATEGIES} "
          f"x ratios {CANDIDATE_HN_RATIOS} (validation-only selection)")

    grid_results = {}
    for strategy in HARD_NEGATIVE_STRATEGIES:
        for ratio in CANDIDATE_HN_RATIOS:
            n_select = ratio * n_pos
            hard_neg_idx = select_hard_negative_indices(strategy, unl_train_idx, scores, n_select)

            # sanity: hard negatives must come only from the training unlabeled pool
            assert np.all(np.isin(hard_neg_idx, unl_train_idx))
            assert np.intersect1d(hard_neg_idx, splits["unl_val"]).size == 0
            assert np.intersect1d(hard_neg_idx, splits["unl_test"]).size == 0
            assert np.intersect1d(hard_neg_idx, splits["pos_train"]).size == 0

            tag = f"HardNeg strat={strategy} ratio={ratio}x"
            model = train_bce_classifier(
                X, pos_train_idx, hard_neg_idx, in_dim=X.shape[1], seed=seed, epochs=EPOCHS,
                X_pos_val=X_pos_val, X_unl_val=X_unl_val, tag=tag,
            )
            val_aupr, val_auc = evaluate(model, X_pos_val, X_unl_val)
            grid_results[(strategy, ratio)] = dict(
                model=model, val_aupr=val_aupr, val_auc=val_auc, n_hard=len(hard_neg_idx)
            )

    best_key = max(grid_results, key=lambda k: grid_results[k]["val_aupr"])
    print(f"\n  [Step 3: HardNeg seed={seed}] validation grid results:")
    for (strategy, ratio), r in grid_results.items():
        marker = "  <-- selected" if (strategy, ratio) == best_key else ""
        print(f"    strategy={strategy:<11s} ratio={ratio}x n_hard={r['n_hard']:5d} | "
              f"val_AUPR={r['val_aupr']:.4f} | val_AUC={r['val_auc']:.4f}{marker}")

    best_strategy, best_ratio = best_key
    chosen = grid_results[best_key]
    return chosen["model"], best_strategy, best_ratio, chosen["n_hard"]


# ==========================================================================
# Per-seed pipeline
# ==========================================================================
def run_one_seed(ML, LS, MS, seed):
    print("\n" + "=" * 60)
    print(f"SEED {seed}")
    print("=" * 60)

    set_seed(seed)
    X, y = build_pair_features(ML, LS, MS, embed_dim=EMBED_DIM)
    splits = split_indices(y, seed=seed)

    X_pos_val, X_unl_val = X[splits["pos_val"]], X[splits["unl_val"]]
    X_pos_test, X_unl_test = X[splits["pos_test"]], X[splits["unl_test"]]

    # Step 1: nnPU initial model
    pu_model, best_prior = run_nnpu(X, splits, seed)
    pu_val = evaluate(pu_model, X_pos_val, X_unl_val)
    pu_test = evaluate(pu_model, X_pos_test, X_unl_test)   # reported for comparison only

    # Steps 2-4: hard negative mining + final classifier
    hn_model, best_strategy, best_ratio, n_hard = run_hard_negative_mining(X, splits, seed, pu_model)
    hn_val = evaluate(hn_model, X_pos_val, X_unl_val)

    # Step 5: evaluate final model on untouched test set
    hn_test = evaluate(hn_model, X_pos_test, X_unl_test)

    print(f"\n  [seed={seed}] SUMMARY")
    print(f"    nnPU (stage 1)      | prior={best_prior:.2f} | val_AUPR={pu_val[0]:.4f} val_AUC={pu_val[1]:.4f} "
          f"| test_AUPR={pu_test[0]:.4f} test_AUC={pu_test[1]:.4f}")
    print(f"    Hard Negative Mining| strat={best_strategy} ratio={best_ratio}x n={n_hard} | "
          f"val_AUPR={hn_val[0]:.4f} val_AUC={hn_val[1]:.4f} "
          f"| test_AUPR={hn_test[0]:.4f} test_AUC={hn_test[1]:.4f}")

    return dict(
        pu_val=pu_val, pu_test=pu_test, pu_prior=best_prior,
        hn_val=hn_val, hn_test=hn_test, hn_strategy=best_strategy, hn_ratio=best_ratio, hn_n=n_hard,
    )


def mean_std(values):
    arr = np.array(values, dtype=float)
    return arr.mean(), arr.std()


def main():
    print("=" * 60)
    print("Hard Negative Mining (nnPU-scored) for lncRNA-miRNA Interaction Prediction")
    print("=" * 60)

    ML, LS, MS = load_dataset(search_root=".")

    all_results = [run_one_seed(ML, LS, MS, seed) for seed in SEEDS]

    pu_test_aupr = [r["pu_test"][0] for r in all_results]
    pu_test_auc = [r["pu_test"][1] for r in all_results]
    hn_test_aupr = [r["hn_test"][0] for r in all_results]
    hn_test_auc = [r["hn_test"][1] for r in all_results]

    delta_aupr = [h - p for h, p in zip(hn_test_aupr, pu_test_aupr)]
    delta_auc = [h - p for h, p in zip(hn_test_auc, pu_test_auc)]

    print("\n" + "=" * 60)
    print(f"FINAL RESULTS (mean +/- std over seeds {SEEDS})")
    print("=" * 60)

    pu_aupr_m, pu_aupr_s = mean_std(pu_test_aupr)
    pu_auc_m, pu_auc_s = mean_std(pu_test_auc)
    hn_aupr_m, hn_aupr_s = mean_std(hn_test_aupr)
    hn_auc_m, hn_auc_s = mean_std(hn_test_auc)
    d_aupr_m, d_aupr_s = mean_std(delta_aupr)
    d_auc_m, d_auc_s = mean_std(delta_auc)

    priors_used = [r["pu_prior"] for r in all_results]
    strategies_used = [r["hn_strategy"] for r in all_results]
    ratios_used = [r["hn_ratio"] for r in all_results]
    n_hard_used = [r["hn_n"] for r in all_results]

    print(f"\nnnPU (stage 1, for comparison)  (priors per seed: {priors_used})")
    print(f"  Test AUPR: {pu_aupr_m:.4f} +/- {pu_aupr_s:.4f}")
    print(f"  Test AUC:  {pu_auc_m:.4f} +/- {pu_auc_s:.4f}")

    print(f"\nHard Negative Mining  (strategies per seed: {strategies_used}, "
          f"ratios: {ratios_used}, n_hard: {n_hard_used})")
    print(f"  Test AUPR: {hn_aupr_m:.4f} +/- {hn_aupr_s:.4f}")
    print(f"  Test AUC:  {hn_auc_m:.4f} +/- {hn_auc_s:.4f}")

    print(f"\nDelta Test AUPR (Hard Negative - nnPU): {d_aupr_m:+.4f} +/- {d_aupr_s:.4f}")
    print(f"Delta Test AUC  (Hard Negative - nnPU): {d_auc_m:+.4f} +/- {d_auc_s:.4f}")

    print("\n" + "-" * 60)
    print("METHODOLOGICAL WARNING")
    print("-" * 60)
    print(
        "Test 'negatives' are unlabeled pairs scored as negative for benchmark\n"
        "purposes only; some may be undiscovered true interactions. This risk is\n"
        "elevated for Hard Negative Mining by construction, since it selects the\n"
        "unlabeled pairs that look most positive-like or most ambiguous -- exactly\n"
        "where undiscovered positives are most likely to be. All hyperparameters\n"
        "(nnPU prior, hard-negative strategy, hard-negative ratio) were selected\n"
        "using validation AUPR only, never test data, for every seed."
    )


if __name__ == "__main__":
    main()
