"""
compare_random_vs_pu.py

Independent, from-scratch experiment comparing two learning formulations for
lncRNA-miRNA interaction prediction on the SPMLMI / lncRNASNP benchmark:

    Method 1  - Random Negative Sampling  (unlabeled pairs treated as negatives)
    Method 2  - nnPU        (non-negative Positive-Unlabeled learning, Kiryo et al. 2017)

Both methods use IDENTICAL 64-dimensional pair features and an IDENTICAL small
neural classifier architecture. Only the training objective differs. This is
the whole point of the experiment: isolate the effect of the *learning
formulation*, not the model capacity or the input representation.

Run from the project root:

    python scripts/compare_random_vs_pu.py

Dataset files (ML_matrix.txt, LS.txt, MS.txt) are located recursively,
starting from the current working directory (they are expected somewhere
under data/raw/spmlmi/, but the search is not hard-coded to that path).

IMPORTANT SCIENTIFIC CAVEAT (read before interpreting results):
The benchmark "Test Set" used here consists of known positives plus unlabeled
pairs that are treated as negatives ONLY for the purpose of computing AUPR /
ROC-AUC. Some of those unlabeled test pairs may in reality be undiscovered
true interactions. This script therefore measures BENCHMARK RANKING
PERFORMANCE, not biological ground-truth discovery performance. Do not
present these numbers as a claim about real-world discovery accuracy.
"""

import os
import sys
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
# Reproducibility
# --------------------------------------------------------------------------
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------------------------------------------------------
# Hyperparameters (kept identical across methods wherever they are shared)
# --------------------------------------------------------------------------
EMBED_DIM = 32          # SVD embedding dimension per entity (lncRNA / miRNA)
HIDDEN_DIM = 64          # hidden width of the shared classifier architecture
BATCH_SIZE = 1024
EPOCHS = 25
LR = 1e-3
WEIGHT_DECAY = 1e-5

CANDIDATE_PRIORS = [0.05, 0.10, 0.15]   # never selected using test data
NNPU_BETA = 0.0
NNPU_GAMMA = 1.0

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15
assert abs(TRAIN_FRAC + VAL_FRAC + TEST_FRAC - 1.0) < 1e-9


# ==========================================================================
# 1. Locate + load dataset files
# ==========================================================================
def find_file(filename: str, search_root: str = ".") -> str:
    """Recursively search for `filename` starting at search_root."""
    for root, _dirs, files in os.walk(search_root):
        if filename in files:
            return os.path.join(root, filename)
    raise FileNotFoundError(
        f"Could not locate '{filename}' anywhere under '{os.path.abspath(search_root)}'. "
        f"Expected it somewhere under a path like data/raw/spmlmi/{filename}."
    )


def load_matrix(path: str) -> np.ndarray:
    """Load a whitespace/tab delimited numeric matrix robustly."""
    try:
        return np.loadtxt(path)
    except ValueError:
        # fall back to a more permissive parser (mixed whitespace, etc.)
        import pandas as pd
        return pd.read_csv(path, sep=r"\s+", header=None).values.astype(float)


def load_dataset(search_root: str = "."):
    ml_path = find_file("ML_matrix.txt", search_root)
    ls_path = find_file("LS.txt", search_root)
    ms_path = find_file("MS.txt", search_root)

    print(f"[data] ML_matrix.txt -> {ml_path}")
    print(f"[data] LS.txt        -> {ls_path}")
    print(f"[data] MS.txt        -> {ms_path}")

    ML = load_matrix(ml_path)   # (n_mi, n_lnc)
    LS = load_matrix(ls_path)   # (n_lnc, n_lnc)
    MS = load_matrix(ms_path)   # (n_mi, n_mi)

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
# 2. Feature construction (identical for every method)
# ==========================================================================
def build_pair_features(ML: np.ndarray, LS: np.ndarray, MS: np.ndarray, embed_dim: int = EMBED_DIM):
    n_mi, n_lnc = ML.shape

    lnc_dim = min(embed_dim, LS.shape[1] - 1) if LS.shape[1] > 1 else 1
    mi_dim = min(embed_dim, MS.shape[1] - 1) if MS.shape[1] > 1 else 1
    if lnc_dim != embed_dim or mi_dim != embed_dim:
        print(f"[features] WARNING: matrix too small for embed_dim={embed_dim}, "
              f"using lnc_dim={lnc_dim}, mi_dim={mi_dim} instead.")

    svd_lnc = TruncatedSVD(n_components=lnc_dim, random_state=SEED)
    lnc_embed = svd_lnc.fit_transform(LS)          # (n_lnc, lnc_dim)

    svd_mi = TruncatedSVD(n_components=mi_dim, random_state=SEED)
    mi_embed = svd_mi.fit_transform(MS)             # (n_mi, mi_dim)

    print(f"[features] lncRNA embedding: {lnc_embed.shape}")
    print(f"[features] miRNA  embedding: {mi_embed.shape}")

    # Vectorized construction of all (miRNA, lncRNA) pair features.
    # Row-major order (miRNA i slow index, lncRNA j fast index) matches
    # ML.flatten() default 'C' order, so pair_id = i * n_lnc + j everywhere.
    mi_repeated = np.repeat(mi_embed, n_lnc, axis=0)   # (n_mi*n_lnc, mi_dim)
    lnc_tiled = np.tile(lnc_embed, (n_mi, 1))          # (n_mi*n_lnc, lnc_dim)

    X = np.concatenate([mi_repeated, lnc_tiled], axis=1).astype(np.float32)
    y = ML.flatten(order="C").astype(np.float32)

    print(f"[features] pair feature matrix X: {X.shape}")
    assert X.shape[0] == y.shape[0] == n_mi * n_lnc

    return X, y


# ==========================================================================
# 3. Splitting positives and unlabeled pairs into train / val / test pools
# ==========================================================================
def split_indices(y: np.ndarray):
    pos_idx = np.where(y == 1.0)[0]
    unl_idx = np.where(y == 0.0)[0]

    pos_train, pos_tmp = train_test_split(
        pos_idx, train_size=TRAIN_FRAC, random_state=SEED, shuffle=True
    )
    pos_val, pos_test = train_test_split(
        pos_tmp, train_size=VAL_FRAC / (VAL_FRAC + TEST_FRAC), random_state=SEED, shuffle=True
    )

    unl_train, unl_tmp = train_test_split(
        unl_idx, train_size=TRAIN_FRAC, random_state=SEED, shuffle=True
    )
    unl_val, unl_test = train_test_split(
        unl_tmp, train_size=VAL_FRAC / (VAL_FRAC + TEST_FRAC), random_state=SEED, shuffle=True
    )

    splits = dict(
        pos_train=pos_train, pos_val=pos_val, pos_test=pos_test,
        unl_train=unl_train, unl_val=unl_val, unl_test=unl_test,
    )

    print("\n[split] Sanity checks")
    print(f"  positives total        = {len(pos_idx)}")
    print(f"    train positive count = {len(pos_train)}")
    print(f"    val   positive count = {len(pos_val)}")
    print(f"    test  positive count = {len(pos_test)}")
    print(f"  unlabeled total         = {len(unl_idx)}")
    print(f"    training unlabeled count   = {len(unl_train)}")
    print(f"    validation unlabeled count = {len(unl_val)}")
    print(f"    test unlabeled count       = {len(unl_test)}")

    # --- hard assertions: no leakage across splits, no duplicates ---
    all_groups = [pos_train, pos_val, pos_test, unl_train, unl_val, unl_test]
    for g in all_groups:
        assert len(g) == len(np.unique(g)), "duplicate indices found inside a single split"

    pairs_to_check = [
        ("pos_train", "pos_val"), ("pos_train", "pos_test"), ("pos_val", "pos_test"),
        ("unl_train", "unl_val"), ("unl_train", "unl_test"), ("unl_val", "unl_test"),
        ("pos_train", "unl_train"), ("pos_train", "unl_val"), ("pos_train", "unl_test"),
        ("pos_val", "unl_train"), ("pos_val", "unl_val"), ("pos_val", "unl_test"),
        ("pos_test", "unl_train"), ("pos_test", "unl_val"), ("pos_test", "unl_test"),
    ]
    for a, b in pairs_to_check:
        overlap = np.intersect1d(splits[a], splits[b])
        assert overlap.size == 0, f"leakage detected between {a} and {b}: {overlap.size} shared indices"

    print("  [OK] no duplicate indices within any split")
    print("  [OK] no overlap between train / validation / test pools (positives or unlabeled)")

    return splits


# ==========================================================================
# 4. Shared model architecture
# ==========================================================================
class PairClassifier(nn.Module):
    """A small, shared network used identically by both methods.

    Kept intentionally simple (one hidden layer) so that any performance
    difference between Random Negative Sampling and nnPU can be attributed
    to the training *objective*, not to model capacity.
    """

    def __init__(self, in_dim: int = 2 * EMBED_DIM, hidden: int = HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)  # raw logits


def make_model(in_dim: int) -> PairClassifier:
    set_seed(SEED)  # identical initialization for every training run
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
    """Evaluate on a set = (held-out positives) + (held-out unlabeled treated
    as negatives, per the stated benchmark-ranking caveat)."""
    X_eval = np.concatenate([X_pos, X_unl], axis=0)
    y_eval = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_unl))])
    probs = predict_proba(model, X_eval)
    aupr = average_precision_score(y_eval, probs)
    auc = roc_auc_score(y_eval, probs)
    return aupr, auc


# ==========================================================================
# 5. Method 1 - Random Negative Sampling
# ==========================================================================
def train_random_negative(X, splits, epochs=EPOCHS):
    rng = np.random.RandomState(SEED)

    pos_train_idx = splits["pos_train"]
    unl_train_idx = splits["unl_train"]

    n_pos = len(pos_train_idx)
    sampled_neg_idx = rng.choice(unl_train_idx, size=n_pos, replace=False)

    train_idx = np.concatenate([pos_train_idx, sampled_neg_idx])
    train_y = np.concatenate([np.ones(n_pos), np.zeros(n_pos)]).astype(np.float32)
    train_X = X[train_idx]

    print(f"\n[RandomNeg] training pairs: {n_pos} positives + {n_pos} sampled pseudo-negatives")

    model = make_model(in_dim=X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    dataset = TensorDataset(torch.from_numpy(train_X), torch.from_numpy(train_y))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                         generator=torch.Generator().manual_seed(SEED))

    X_pos_val = X[splits["pos_val"]]
    X_unl_val = X[splits["unl_val"]]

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
            print(f"  [RandomNeg] epoch {epoch:3d} | train_loss={total_loss:.4f} "
                  f"| val_AUPR={val_aupr:.4f} | val_AUC={val_auc:.4f}")

    model.load_state_dict(best_state)
    return model


# ==========================================================================
# 6. Method 2 - nnPU (Kiryo et al., 2017)
# ==========================================================================
def nnpu_loss(pos_logits, unl_logits, prior, beta=NNPU_BETA, gamma=NNPU_GAMMA):
    """Non-negative PU risk estimator.

    Surrogate loss: logistic / softplus loss, i.e.
        loss_as_positive(z) = softplus(-z) = log(1 + exp(-z))
        loss_as_negative(z) = softplus(z)  = log(1 + exp(z))

    R_p+ = pi * E_p[loss_as_positive(f(x))]
    R_p- = pi * E_p[loss_as_negative(f(x))]
    R_u- =      E_u[loss_as_negative(f(x))]

    PU risk = R_p+ + max(0, R_u- - R_p-)

    When the estimated negative risk (R_u- - R_p-) goes negative, the model
    is overfitting the (incorrectly assumed) negative class; instead of
    letting the optimizer drive it further negative, we perform a gradient
    ascent step on that term (Kiryo et al.'s non-negative correction).
    """
    loss_pos_as_pos = F.softplus(-pos_logits)
    loss_pos_as_neg = F.softplus(pos_logits)
    loss_unl_as_neg = F.softplus(unl_logits)

    R_p_plus = prior * loss_pos_as_pos.mean()
    R_p_minus = prior * loss_pos_as_neg.mean()
    R_u_minus = loss_unl_as_neg.mean()

    negative_risk = R_u_minus - R_p_minus

    if negative_risk.item() < -beta:
        # non-negative correction: ascend on the (over-negative) risk term
        loss = -gamma * negative_risk
        reported_risk = (R_p_plus - beta).item()
        corrected = True
    else:
        loss = R_p_plus + negative_risk
        reported_risk = loss.item()
        corrected = False

    return loss, reported_risk, corrected


def train_nnpu(X, splits, prior, epochs=EPOCHS):
    pos_train_idx = splits["pos_train"]
    unl_train_idx = splits["unl_train"]

    X_pos_train = X[pos_train_idx]
    X_unl_train = X[unl_train_idx]

    print(f"\n[nnPU prior={prior:.3f}] training with {len(X_pos_train)} positives "
          f"and {len(X_unl_train)} unlabeled pairs")

    model = make_model(in_dim=X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    pos_ds = TensorDataset(torch.from_numpy(X_pos_train))
    unl_ds = TensorDataset(torch.from_numpy(X_unl_train))

    # Unlabeled pool is much larger than the positive pool -> unlabeled
    # DataLoader defines the epoch length; the (much smaller) positive
    # loader is cycled to keep pairing every unlabeled minibatch with a
    # positive minibatch, as in standard nnPU minibatch training.
    unl_loader = DataLoader(unl_ds, batch_size=BATCH_SIZE, shuffle=True,
                             generator=torch.Generator().manual_seed(SEED))
    pos_batch_size = max(1, min(len(pos_ds), BATCH_SIZE))
    pos_loader = DataLoader(pos_ds, batch_size=pos_batch_size, shuffle=True,
                             generator=torch.Generator().manual_seed(SEED))

    X_pos_val = X[splits["pos_val"]]
    X_unl_val = X[splits["unl_val"]]

    best_val_aupr = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        pos_iter = itertools.cycle(pos_loader)
        total_loss = 0.0
        n_batches = 0
        n_corrected = 0

        for (unl_xb,) in unl_loader:
            (pos_xb,) = next(pos_iter)
            unl_xb = unl_xb.to(DEVICE)
            pos_xb = pos_xb.to(DEVICE)

            opt.zero_grad()
            pos_logits = model(pos_xb)
            unl_logits = model(unl_xb)
            loss, reported_risk, corrected = nnpu_loss(pos_logits, unl_logits, prior)
            loss.backward()
            opt.step()

            total_loss += reported_risk
            n_batches += 1
            n_corrected += int(corrected)

        total_loss /= max(1, n_batches)
        val_aupr, val_auc = evaluate(model, X_pos_val, X_unl_val)

        if val_aupr > best_val_aupr:
            best_val_aupr = val_aupr
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"  [nnPU prior={prior:.3f}] epoch {epoch:3d} | pu_risk={total_loss:.4f} "
                  f"| corrected_batches={n_corrected}/{n_batches} "
                  f"| val_AUPR={val_aupr:.4f} | val_AUC={val_auc:.4f}")

    model.load_state_dict(best_state)
    final_val_aupr, final_val_auc = evaluate(model, X_pos_val, X_unl_val)
    return model, final_val_aupr, final_val_auc


def select_prior_and_train_nnpu(X, splits, candidate_priors=CANDIDATE_PRIORS):
    """Train one nnPU model per candidate prior, select the prior using
    VALIDATION AUPR only. Test data is never touched here."""
    results = {}
    for prior in candidate_priors:
        model, val_aupr, val_auc = train_nnpu(X, splits, prior)
        results[prior] = dict(model=model, val_aupr=val_aupr, val_auc=val_auc)

    best_prior = max(results, key=lambda p: results[p]["val_aupr"])
    print("\n[nnPU] Candidate prior validation results:")
    for prior in candidate_priors:
        marker = "  <-- selected" if prior == best_prior else ""
        r = results[prior]
        print(f"    prior={prior:.3f} | val_AUPR={r['val_aupr']:.4f} | val_AUC={r['val_auc']:.4f}{marker}")

    return best_prior, results[best_prior]["model"], results


# ==========================================================================
# 7. Main
# ==========================================================================
def main():
    set_seed(SEED)
    print("=" * 60)
    print("Random Negative Sampling vs nnPU Learning")
    print("lncRNA-miRNA Interaction Prediction (SPMLMI / lncRNASNP)")
    print("=" * 60)

    ML, LS, MS = load_dataset(search_root=".")
    X, y = build_pair_features(ML, LS, MS, embed_dim=EMBED_DIM)
    splits = split_indices(y)

    # ---------------- Method 1: Random Negative Sampling ----------------
    rn_model = train_random_negative(X, splits)
    rn_val_aupr, rn_val_auc = evaluate(rn_model, X[splits["pos_val"]], X[splits["unl_val"]])
    rn_test_aupr, rn_test_auc = evaluate(rn_model, X[splits["pos_test"]], X[splits["unl_test"]])

    # ---------------- Method 2: nnPU ----------------
    best_prior, pu_model, _all_prior_results = select_prior_and_train_nnpu(X, splits)
    pu_val_aupr, pu_val_auc = evaluate(pu_model, X[splits["pos_val"]], X[splits["unl_val"]])
    pu_test_aupr, pu_test_auc = evaluate(pu_model, X[splits["pos_test"]], X[splits["unl_test"]])

    delta_test_aupr = pu_test_aupr - rn_test_aupr
    delta_test_auc = pu_test_auc - rn_test_auc

    print("\n" + "=" * 60)
    print("FINAL COMPARISON")
    print("=" * 60)
    print("\nRandom Negative")
    print(f"  Validation AUPR: {rn_val_aupr:.4f}")
    print(f"  Validation AUC:  {rn_val_auc:.4f}")
    print(f"  Test AUPR:       {rn_test_aupr:.4f}")
    print(f"  Test AUC:        {rn_test_auc:.4f}")

    print("\nnnPU")
    print(f"  Selected class prior: {best_prior:.3f}")
    print(f"  Validation AUPR: {pu_val_aupr:.4f}")
    print(f"  Validation AUC:  {pu_val_auc:.4f}")
    print(f"  Test AUPR:       {pu_test_aupr:.4f}")
    print(f"  Test AUC:        {pu_test_auc:.4f}")

    print(f"\nDelta Test AUPR (nnPU - RandomNeg): {delta_test_aupr:+.4f}")
    print(f"Delta Test AUC  (nnPU - RandomNeg): {delta_test_auc:+.4f}")

    print("\n" + "-" * 60)
    print("METHODOLOGICAL WARNING")
    print("-" * 60)
    print(
        "This Test Set contains known positives plus unlabeled pairs treated\n"
        "as negatives for scoring purposes only. Some 'negative' test pairs\n"
        "may be undiscovered true interactions. These numbers measure\n"
        "BENCHMARK RANKING PERFORMANCE ONLY, not biological ground-truth\n"
        "discovery accuracy. The class prior was selected using validation\n"
        "AUPR only; test data was never used for model or prior selection."
    )


if __name__ == "__main__":
    main()