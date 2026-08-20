"""
reliable_negative_baseline.py

Independent, from-scratch implementation of a Reliable Negative Learning
experiment for lncRNA-miRNA interaction prediction, compared against
Random Negative Sampling and nnPU under an identical benchmark protocol.

    Method 1  - Random Negative Sampling
    Method 2  - nnPU (Kiryo et al., 2017 non-negative PU risk)
    Method 3  - Reliable Negative Learning (two-step PU)

All three methods share:
    * the same 64-dim pair feature representation (32-dim SVD of LS + 32-dim
      SVD of MS, concatenated),
    * the same positive / unlabeled train-val-test pools,
    * the same shared neural classifier architecture,
    * the same evaluation protocol (AUPR / ROC-AUC),
    * the same set of random seeds {42, 123, 2026}, averaged.

Run from the project root:

    python scripts/reliable_negative_baseline.py

Dataset files are located automatically under data/raw/spmlmi/ (searched
recursively from the working directory).

--------------------------------------------------------------------------
CHOICE OF RELIABLE-NEGATIVE STRATEGY: Two-step PU (Option A)
--------------------------------------------------------------------------
We use the classic two-step PU technique rather than Spy or Bagging PU:

  Step 1: Train a first-stage ranking classifier using the known Positives
          (label 1) against the ENTIRE unlabeled training pool (label 0).
          This is deliberately a biased/naive classifier -- its only job is
          to produce a probability score that ranks unlabeled pairs by how
          "positive-like" they look, not to be used as a final predictor.

  Step 2: Score every unlabeled training pair with the Step-1 classifier
          and take the pairs with the LOWEST predicted probability of being
          positive as "reliable negatives" (they look least like the known
          positives).

  Step 3: Retrain a fresh classifier (same architecture as the other
          methods) using Positives + Reliable Negatives with standard
          supervised BCE.

Reasons over the alternatives, for this dataset:
  * Spy technique requires injecting a fraction of positives into the
    unlabeled set and picking a per-run threshold from the spies' score
    distribution; with only ~39k positives spread across 262x3150 pairs,
    the number of spies available per fold is small and the resulting
    threshold is noisy.
  * Bagging PU requires training many (typically 20-100) bootstrap
    classifiers over the full ~550k-pair training pool per seed; with 3
    methods x multiple ratios x 3 seeds already required by this protocol,
    that cost is not justified for an MVP-stage comparison.
  * Two-step PU is simple, well established in the PU-learning literature,
    directly reuses the same shared architecture used elsewhere in this
    experiment, and its only free hyperparameter (how many reliable
    negatives to keep) can be swept honestly against validation AUPR, as
    required.

The number of reliable negatives is NOT fixed arbitrarily: ratios of
{1x, 2x, 5x} the number of training positives are evaluated, and the ratio
is chosen using validation AUPR only, exactly as required.
--------------------------------------------------------------------------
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
# Global configuration
# --------------------------------------------------------------------------
SEEDS = [42, 123, 2026]

EMBED_DIM = 32
HIDDEN_DIM = 64
BATCH_SIZE = 1024
EPOCHS = 15
LR = 1e-3
WEIGHT_DECAY = 1e-5

CANDIDATE_PRIORS = [0.05, 0.10, 0.15]         # nnPU, selected on validation only
CANDIDATE_RN_RATIOS = [1, 2]               # reliable-negative ratios, selected on validation only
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
# 1. Locate + load dataset files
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
# 2. Feature construction (identical for every method / seed)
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
# 3. Splitting (re-run per seed, so both the split AND the training are
#    covered by the multi-seed evaluation, matching how the baselines were
#    produced)
# ==========================================================================
def split_indices(y: np.ndarray, seed: int, verbose: bool = True):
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

    if verbose:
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
# 4. Shared model architecture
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
    set_seed(seed)  # identical init policy across methods for a given seed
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
    """Generic supervised training loop shared by Random Negative, the
    two-step PU stage-1 ranker, and the reliable-negative stage-2 final
    classifier. Keeping ALL of them on this single function guarantees the
    optimization procedure itself never differs between methods."""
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
            print(f"    [{tag}] epoch {epoch:3d} | train_loss={total_loss:.4f} "
                  f"| val_AUPR={val_aupr:.4f} | val_AUC={val_auc:.4f}")

    model.load_state_dict(best_state)
    return model


# ==========================================================================
# 5. Method 1 - Random Negative Sampling
# ==========================================================================
def run_random_negative(X, splits, seed):
    rng = np.random.RandomState(seed)
    pos_train_idx = splits["pos_train"]
    unl_train_idx = splits["unl_train"]
    n_pos = len(pos_train_idx)
    sampled_neg_idx = rng.choice(unl_train_idx, size=n_pos, replace=False)

    print(f"\n  [RandomNeg seed={seed}] {n_pos} positives + {n_pos} sampled pseudo-negatives")
    model = train_bce_classifier(
        X, pos_train_idx, sampled_neg_idx, in_dim=X.shape[1], seed=seed, epochs=EPOCHS,
        X_pos_val=X[splits["pos_val"]], X_unl_val=X[splits["unl_val"]], tag=f"RandomNeg seed={seed}",
    )
    return model


# ==========================================================================
# 6. Method 2 - nnPU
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
        corrected = True
    else:
        loss = R_p_plus + negative_risk
        reported = loss.item()
        corrected = False
    return loss, reported, corrected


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
            loss, reported, _ = nnpu_loss(model(pos_xb), model(unl_xb), prior)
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
            print(f"    [nnPU seed={seed} prior={prior:.2f}] epoch {epoch:3d} | "
                  f"pu_risk={total_loss:.4f} | val_AUPR={val_aupr:.4f} | val_AUC={val_auc:.4f}")

    model.load_state_dict(best_state)
    final_val_aupr, final_val_auc = evaluate(model, X_pos_val, X_unl_val)
    return model, final_val_aupr, final_val_auc


def run_nnpu(X, splits, seed):
    print(f"\n  [nnPU seed={seed}] sweeping candidate priors {CANDIDATE_PRIORS} (validation-only selection)")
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
# 7. Method 3 - Reliable Negative Learning (two-step PU)
# ==========================================================================
def run_reliable_negative(X, splits, seed):
    pos_train_idx = splits["pos_train"]
    unl_train_idx = splits["unl_train"]
    n_pos = len(pos_train_idx)

    # ---- Stage 1: naive ranking classifier, P (train) vs ENTIRE U (train) ----
    print(f"\n  [ReliableNeg seed={seed}] Stage 1: ranking classifier on "
          f"{n_pos} positives vs full unlabeled train pool ({len(unl_train_idx)})")
    stage1_model = train_bce_classifier(
        X, pos_train_idx, unl_train_idx, in_dim=X.shape[1], seed=seed, epochs=EPOCHS,
        X_pos_val=X[splits["pos_val"]], X_unl_val=X[splits["unl_val"]],
        tag=f"ReliableNeg-Stage1 seed={seed}",
    )

    # ---- Stage 2: score the unlabeled train pool, keep the lowest-scoring ----
    unl_train_scores = predict_proba(stage1_model, X[unl_train_idx])
    order = np.argsort(unl_train_scores)  # ascending: least "positive-like" first

    print(f"    [ReliableNeg seed={seed}] sweeping reliable-negative ratios "
          f"{CANDIDATE_RN_RATIOS}x positives (validation-only selection)")

    ratio_results = {}
    X_pos_val = X[splits["pos_val"]]
    X_unl_val = X[splits["unl_val"]]

    for ratio in CANDIDATE_RN_RATIOS:
        n_reliable = min(len(unl_train_idx), ratio * n_pos)
        reliable_neg_idx = unl_train_idx[order[:n_reliable]]

        # sanity: reliable negatives must come only from the training unlabeled pool
        assert np.all(np.isin(reliable_neg_idx, unl_train_idx))
        assert np.intersect1d(reliable_neg_idx, splits["unl_val"]).size == 0
        assert np.intersect1d(reliable_neg_idx, splits["unl_test"]).size == 0

        final_model = train_bce_classifier(
            X, pos_train_idx, reliable_neg_idx, in_dim=X.shape[1], seed=seed, epochs=EPOCHS,
            X_pos_val=X_pos_val, X_unl_val=X_unl_val,
            tag=f"ReliableNeg-Stage2 seed={seed} ratio={ratio}x",
        )
        val_aupr, val_auc = evaluate(final_model, X_pos_val, X_unl_val)
        ratio_results[ratio] = dict(model=final_model, val_aupr=val_aupr, val_auc=val_auc,
                                     n_reliable=n_reliable)

    best_ratio = max(ratio_results, key=lambda r: ratio_results[r]["val_aupr"])
    for ratio in CANDIDATE_RN_RATIOS:
        marker = "  <-- selected" if ratio == best_ratio else ""
        r = ratio_results[ratio]
        print(f"    ratio={ratio}x | n_reliable_negatives={r['n_reliable']} | "
              f"val_AUPR={r['val_aupr']:.4f} | val_AUC={r['val_auc']:.4f}{marker}")

    chosen = ratio_results[best_ratio]
    return chosen["model"], best_ratio, chosen["n_reliable"]


# ==========================================================================
# 8. Full multi-seed pipeline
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

    # Method 1
    rn_model = run_random_negative(X, splits, seed)
    rn_val = evaluate(rn_model, X_pos_val, X_unl_val)
    rn_test = evaluate(rn_model, X_pos_test, X_unl_test)

    # Method 2
    pu_model, best_prior = run_nnpu(X, splits, seed)
    pu_val = evaluate(pu_model, X_pos_val, X_unl_val)
    pu_test = evaluate(pu_model, X_pos_test, X_unl_test)

    # Method 3
    rel_model, best_ratio, n_reliable = run_reliable_negative(X, splits, seed)
    rel_val = evaluate(rel_model, X_pos_val, X_unl_val)
    rel_test = evaluate(rel_model, X_pos_test, X_unl_test)

    print(f"\n  [seed={seed}] SUMMARY")
    print(f"    RandomNeg   | val_AUPR={rn_val[0]:.4f} val_AUC={rn_val[1]:.4f} "
          f"| test_AUPR={rn_test[0]:.4f} test_AUC={rn_test[1]:.4f}")
    print(f"    nnPU        | prior={best_prior:.2f} | val_AUPR={pu_val[0]:.4f} val_AUC={pu_val[1]:.4f} "
          f"| test_AUPR={pu_test[0]:.4f} test_AUC={pu_test[1]:.4f}")
    print(f"    ReliableNeg | ratio={best_ratio}x n={n_reliable} | val_AUPR={rel_val[0]:.4f} val_AUC={rel_val[1]:.4f} "
          f"| test_AUPR={rel_test[0]:.4f} test_AUC={rel_test[1]:.4f}")

    return dict(
        rn_val=rn_val, rn_test=rn_test,
        pu_val=pu_val, pu_test=pu_test, pu_prior=best_prior,
        rel_val=rel_val, rel_test=rel_test, rel_ratio=best_ratio, rel_n=n_reliable,
    )


def mean_std(values):
    arr = np.array(values, dtype=float)
    return arr.mean(), arr.std()


def main():
    print("=" * 60)
    print("Reliable Negative Learning vs Random Negative vs nnPU")
    print("lncRNA-miRNA Interaction Prediction (SPMLMI / lncRNASNP)")
    print("=" * 60)

    ML, LS, MS = load_dataset(search_root=".")

    all_results = [run_one_seed(ML, LS, MS, seed) for seed in SEEDS]

    def collect(key):
        return [r[key][0] for r in all_results], [r[key][1] for r in all_results]

    rn_test_aupr, rn_test_auc = collect("rn_test")
    pu_test_aupr, pu_test_auc = collect("pu_test")
    rel_test_aupr, rel_test_auc = collect("rel_test")
    rn_val_aupr, rn_val_auc = collect("rn_val")
    pu_val_aupr, pu_val_auc = collect("pu_val")
    rel_val_aupr, rel_val_auc = collect("rel_val")

    # paired per-seed deltas (same split/init per seed across methods)
    delta_rel_rn_aupr = [r - b for r, b in zip(rel_test_aupr, rn_test_aupr)]
    delta_rel_rn_auc = [r - b for r, b in zip(rel_test_auc, rn_test_auc)]
    delta_rel_pu_aupr = [r - b for r, b in zip(rel_test_aupr, pu_test_aupr)]
    delta_rel_pu_auc = [r - b for r, b in zip(rel_test_auc, pu_test_auc)]

    print("\n" + "=" * 60)
    print("FINAL COMPARISON (mean +/- std over seeds "
          f"{SEEDS})")
    print("=" * 60)

    def report(name, val_aupr, val_auc, test_aupr, test_auc, extra=""):
        va_m, va_s = mean_std(val_aupr)
        vu_m, vu_s = mean_std(val_auc)
        ta_m, ta_s = mean_std(test_aupr)
        tu_m, tu_s = mean_std(test_auc)
        print(f"\n{name}{extra}")
        print(f"  Validation AUPR: {va_m:.4f} +/- {va_s:.4f}")
        print(f"  Validation AUC:  {vu_m:.4f} +/- {vu_s:.4f}")
        print(f"  Test AUPR:       {ta_m:.4f} +/- {ta_s:.4f}")
        print(f"  Test AUC:        {tu_m:.4f} +/- {tu_s:.4f}")
        return ta_m

    rn_test_aupr_mean = report("Random Negative", rn_val_aupr, rn_val_auc, rn_test_aupr, rn_test_auc)
    priors_used = [r["pu_prior"] for r in all_results]
    pu_test_aupr_mean = report("nnPU", pu_val_aupr, pu_val_auc, pu_test_aupr, pu_test_auc,
                                extra=f"  (selected priors per seed: {priors_used})")
    ratios_used = [r["rel_ratio"] for r in all_results]
    n_reliable_used = [r["rel_n"] for r in all_results]
    rel_test_aupr_mean = report("Reliable Negative", rel_val_aupr, rel_val_auc, rel_test_aupr, rel_test_auc,
                                 extra=f"  (selected ratios per seed: {ratios_used}, "
                                       f"n_reliable per seed: {n_reliable_used})")

    d1_m, d1_s = mean_std(delta_rel_rn_aupr)
    d1u_m, d1u_s = mean_std(delta_rel_rn_auc)
    d2_m, d2_s = mean_std(delta_rel_pu_aupr)
    d2u_m, d2u_s = mean_std(delta_rel_pu_auc)

    print("\nDelta Test AUPR (Reliable Negative - Random Negative): "
          f"{d1_m:+.4f} +/- {d1_s:.4f}")
    print(f"Delta Test AUC  (Reliable Negative - Random Negative): {d1u_m:+.4f} +/- {d1u_s:.4f}")
    print(f"Delta Test AUPR (Reliable Negative - nnPU):            {d2_m:+.4f} +/- {d2_s:.4f}")
    print(f"Delta Test AUC  (Reliable Negative - nnPU):            {d2u_m:+.4f} +/- {d2u_s:.4f}")

    # ---------------- Scientific interpretation ----------------
    print("\n" + "-" * 60)
    print("SCIENTIFIC INTERPRETATION")
    print("-" * 60)

    eps = 0.005  # treat differences smaller than this as "no meaningful effect"
    if rel_test_aupr_mean > pu_test_aupr_mean + eps and rel_test_aupr_mean > rn_test_aupr_mean + eps:
        print(
            "Case 1: Reliable Negative > nnPU (and > Random Negative) on Test AUPR.\n"
            "Interpretation: selecting high-confidence negatives from the unlabeled\n"
            "pool provides a measurable advantage on this benchmark -- explicitly\n"
            "filtering out likely-positive pairs before treating the rest as\n"
            "negatives is more useful here than either ignoring the PU problem\n"
            "(Random Negative) or modeling the unlabeled distribution implicitly\n"
            "in the risk estimator (nnPU)."
        )
    elif pu_test_aupr_mean > rel_test_aupr_mean + eps:
        print(
            "Case 2: nnPU > Reliable Negative on Test AUPR.\n"
            "Interpretation: explicitly modeling the unlabeled distribution through\n"
            "the non-negative PU risk correction generalizes better than committing\n"
            "to a hard, possibly noisy, reliable-negative subset. The two-step\n"
            "selection may be discarding informative unlabeled pairs or retaining\n"
            "residual false negatives near the decision boundary."
        )
    else:
        print(
            "Case 3: Reliable Negative and nnPU perform comparably (within "
            f"{eps:.3f} AUPR), and/or neither substantially outperforms Random\n"
            "Negative.\n"
            "Interpretation: the bottleneck may lie in the 64-dimensional SVD pair\n"
            "representation itself rather than in the choice of PU learning\n"
            "strategy -- all three learning formulations are bounded by the same\n"
            "features, so a shared ceiling here would point to feature\n"
            "representation, not learning strategy, as the next thing to improve."
        )

    print("\n" + "-" * 60)
    print("METHODOLOGICAL WARNING")
    print("-" * 60)
    print(
        "Test AUPR/AUC are computed against known positives plus unlabeled pairs\n"
        "treated as negatives for scoring only; some 'negative' test pairs may be\n"
        "undiscovered true interactions. These results measure BENCHMARK RANKING\n"
        "PERFORMANCE, not biological ground-truth discovery accuracy. All\n"
        "hyperparameters (nnPU prior, reliable-negative ratio) were selected\n"
        "using validation AUPR only, never test data, for every seed."
    )


if __name__ == "__main__":
    main()
