"""
gae_independent_nnpu.py

Independent Graph-Autoencoder (GAE) representation-learning experiment for the
SPMLMI lncRNA-miRNA bipartite interaction network, evaluated under the SAME
Positive-Unlabeled (nnPU) classification protocol used for the Node2Vec
baseline (ML_train_only graph + Node2Vec + nnPU).

This script is written from first principles and does NOT reuse or inspect
any prior GAE implementation. It implements its own:
  - PU splitting protocol
  - bipartite graph construction (train-positives only)
  - GCN-based GAE encoder + bipartite dot-product decoder
  - nnPU (non-negative PU) risk estimator + MLP classifier

STRICT protocol enforced (see inline comments marked [LEAKAGE-GUARD]):
  1. Positive/unlabeled pairs are split FIRST, before anything else.
  2. The graph is built ONLY from training-positive interactions.
  3. Validation/test positive edges are NEVER used for graph construction,
     GAE training, or representation learning.
  4. GAE negative samples come ONLY from the training-unlabeled pool.
  5. The nnPU classifier (risk estimator + MLP) is fixed and unchanged
     across GAE configs / priors -- only its input features change.
  6. PU prior candidates: [0.05, 0.10, 0.15].
  7. GAE hyperparameters AND the PU prior are selected using VALIDATION
     metrics only.
  8. Test metrics are computed exactly once, after every choice is frozen.

Requirements: numpy, pandas, scipy, scikit-learn, torch
"""

import os
import random
import argparse

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

# ============================================================================
# 0. Global configuration
# ============================================================================

# EDIT THIS to point to your SPMLMI interaction matrix (binary, rows=lncRNA,
# cols=miRNA). Supported formats: .csv/.tsv/.txt (plain numeric matrix, no
# header/index), .npy, .npz (scipy sparse).
DATA_PATH = "data/SPMLMI.csv"

SEEDS = [42, 123, 2026]

# Positive-pair split ratios: train / val / test
POS_SPLIT = (0.70, 0.15, 0.15)

# Unlabeled:positive ratio used ONLY to build the val/test evaluation sets
# (AUPR/AUC are evaluated by treating held-out unlabeled pairs as the
# negative class, standard practice under PU assumptions).
# NOTE: if your Node2Vec baseline used a different eval ratio, change this
# to match, or the two Test AUPR numbers are not strictly comparable.
NEG_RATIO_EVAL = 1.0

# Cap on the number of training-unlabeled pairs actually used for nnPU
# training (for computational efficiency on very large unlabeled pools).
# The GAE's negative sampler draws from this same capped pool each epoch.
MAX_TRAIN_UNL = 50000

PRIOR_GRID = [0.05, 0.10, 0.15]

# Small, deliberately modest GAE hyperparameter grid, selected on
# validation link-prediction AUC only.
GAE_GRID = [
    {"num_layers": 2, "embed_dim": 32},
    {"num_layers": 2, "embed_dim": 64},
    {"num_layers": 3, "embed_dim": 64},
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASELINE_TEST_AUPR = (0.6847, 0.0047)   # Node2Vec + nnPU
BASELINE_TEST_AUC = (0.9399, 0.0016)    # Node2Vec + nnPU


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================================
# 1. Data loading
# ============================================================================

def load_spmlmi_matrix(path=DATA_PATH):
    """
    Loads the SPMLMI lncRNA-miRNA interaction matrix as a dense 0/1 numpy
    array of shape (n_lncRNA, n_miRNA). Edit this if your file has a
    header/index column, or a different layout.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find SPMLMI matrix at '{path}'. "
            f"Edit DATA_PATH at the top of this script (or pass --data) "
            f"to point to your interaction matrix file."
        )
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".tsv", ".txt"):
        sep = "\t" if ext == ".tsv" else ","
        df = pd.read_csv(path, sep=sep, header=None)
        mat = df.values.astype(float)
    elif ext == ".npy":
        mat = np.load(path).astype(float)
    elif ext == ".npz":
        mat = sp.load_npz(path).toarray().astype(float)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
    mat = (mat > 0).astype(np.int64)
    return mat


# ============================================================================
# 2. PU pair construction and leakage-free splitting
# ============================================================================

def get_all_pairs(mat):
    pos_i, pos_j = np.where(mat == 1)
    unl_i, unl_j = np.where(mat == 0)
    pos_pairs = list(zip(pos_i.tolist(), pos_j.tolist()))
    unl_pairs = list(zip(unl_i.tolist(), unl_j.tolist()))
    return pos_pairs, unl_pairs


def split_pu(pos_pairs, unl_pairs, seed,
             pos_split=POS_SPLIT, neg_ratio_eval=NEG_RATIO_EVAL,
             max_train_unl=MAX_TRAIN_UNL):
    """
    [LEAKAGE-GUARD] This is the FIRST operation performed on the data,
    before any graph is built or any model is trained.
    """
    rng = np.random.RandomState(seed)

    pos = pos_pairs[:]
    rng.shuffle(pos)
    n = len(pos)
    n_train = int(round(pos_split[0] * n))
    n_val = int(round(pos_split[1] * n))
    train_pos = pos[:n_train]
    val_pos = pos[n_train:n_train + n_val]
    test_pos = pos[n_train + n_val:]

    unl = unl_pairs[:]
    rng.shuffle(unl)

    n_test_unl = int(round(len(test_pos) * neg_ratio_eval))
    n_val_unl = int(round(len(val_pos) * neg_ratio_eval))

    test_unl = unl[:n_test_unl]
    val_unl = unl[n_test_unl:n_test_unl + n_val_unl]
    train_unl = unl[n_test_unl + n_val_unl:]   # remaining pool -> TRAIN ONLY

    if len(train_unl) > max_train_unl:
        idx = rng.choice(len(train_unl), size=max_train_unl, replace=False)
        train_unl = [train_unl[t] for t in idx]

    return {
        "train_pos": train_pos, "val_pos": val_pos, "test_pos": test_pos,
        "train_unl": train_unl, "val_unl": val_unl, "test_unl": test_unl,
    }


# ============================================================================
# 3. Bipartite graph construction (TRAIN-POSITIVES ONLY)
# ============================================================================

def build_norm_adj(n_lnc, n_mi, train_pos_pairs):
    """
    [LEAKAGE-GUARD] Builds the symmetric-normalized bipartite adjacency
    (GCN renormalization trick: A' = D^-1/2 (A + I) D^-1/2) using ONLY
    training-positive edges. No val/test edge ever enters this function.
    """
    n = n_lnc + n_mi
    rows, cols = [], []
    for i, j in train_pos_pairs:
        rows.append(i); cols.append(n_lnc + j)
        rows.append(n_lnc + j); cols.append(i)
    data = np.ones(len(rows))
    A = sp.coo_matrix((data, (rows, cols)), shape=(n, n))
    A = A + sp.eye(n)  # self loops

    deg = np.array(A.sum(1)).flatten()
    deg_inv_sqrt = np.zeros_like(deg)
    nz = deg > 0
    deg_inv_sqrt[nz] = np.power(deg[nz], -0.5)
    D_inv_sqrt = sp.diags(deg_inv_sqrt)

    A_norm = (D_inv_sqrt @ A @ D_inv_sqrt).tocoo()
    idx = torch.LongTensor(np.vstack([A_norm.row, A_norm.col]))
    val = torch.FloatTensor(A_norm.data)
    A_t = torch.sparse_coo_tensor(idx, val, (n, n)).coalesce()
    return A_t


# ============================================================================
# 4. GAE model: GCN encoder + bipartite dot-product decoder
# ============================================================================

class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, A_norm, X):
        return torch.sparse.mm(A_norm, self.lin(X))


class BipartiteGAE(nn.Module):
    """
    Node initialization: learnable embedding table (no external node
    features / similarity matrices are used, per the task constraints).
    Encoder: 2- or 3-layer GCN, message passing restricted to the
    bipartite adjacency (only lncRNA<->miRNA edges exist).
    Decoder: bipartite dot product z_lnc_i . z_mi_j (Hadamard-sum),
    which only ever scores lncRNA-miRNA pairs -- matching the graph's
    actual structure instead of wastefully reconstructing same-type
    blocks that are always zero.
    """
    def __init__(self, n_lnc, n_mi, embed_dim=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.n_lnc = n_lnc
        self.n_mi = n_mi
        n = n_lnc + n_mi
        self.node_emb = nn.Embedding(n, embed_dim)
        nn.init.xavier_uniform_(self.node_emb.weight)

        dims = [embed_dim] * (num_layers + 1)
        self.layers = nn.ModuleList([
            GCNLayer(dims[k], dims[k + 1]) for k in range(num_layers)
        ])
        self.dropout = dropout

    def encode(self, A_norm):
        X = self.node_emb.weight
        for k, layer in enumerate(self.layers):
            X = layer(A_norm, X)
            if k < len(self.layers) - 1:
                X = F.relu(X)
                X = F.dropout(X, p=self.dropout, training=self.training)
        z_lnc = X[:self.n_lnc]
        z_mi = X[self.n_lnc:]
        return z_lnc, z_mi

    @staticmethod
    def decode(z_lnc, z_mi, pairs):
        device = z_lnc.device
        i = torch.LongTensor([p[0] for p in pairs]).to(device)
        j = torch.LongTensor([p[1] for p in pairs]).to(device)
        return (z_lnc[i] * z_mi[j]).sum(dim=1)


def sample_neg(unl_pairs, k, rng):
    replace = len(unl_pairs) < k
    idx = rng.choice(len(unl_pairs), size=k, replace=replace)
    return [unl_pairs[t] for t in idx]


def train_gae(n_lnc, n_mi, A_norm, split, cfg, seed,
              max_epochs=200, patience=20, lr=1e-3, weight_decay=5e-4,
              device=DEVICE):
    """
    Trains the GAE with a link-reconstruction BCE loss.
    [LEAKAGE-GUARD] Negative edges for training come ONLY from
    split['train_unl']. Validation uses split['val_pos'] / split['val_unl']
    purely as a read-only signal for early stopping / model selection --
    these pairs never contribute a gradient.
    """
    set_seed(seed)
    rng = np.random.RandomState(seed)

    model = BipartiteGAE(n_lnc, n_mi, embed_dim=cfg["embed_dim"],
                          num_layers=cfg["num_layers"]).to(device)
    A_norm = A_norm.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_pos = split["train_pos"]
    train_unl = split["train_unl"]
    val_pos = split["val_pos"]
    val_unl = split["val_unl"]

    best_val_auc = -1.0
    best_state = None
    best_z = None
    patience_ctr = 0

    for _ in range(max_epochs):
        model.train()
        neg = sample_neg(train_unl, len(train_pos), rng)

        z_lnc, z_mi = model.encode(A_norm)
        pos_score = model.decode(z_lnc, z_mi, train_pos)
        neg_score = model.decode(z_lnc, z_mi, neg)
        logits = torch.cat([pos_score, neg_score])
        labels = torch.cat([
            torch.ones(len(train_pos)), torch.zeros(len(neg))
        ]).to(device)
        loss = F.binary_cross_entropy_with_logits(logits, labels)

        opt.zero_grad()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            z_lnc, z_mi = model.encode(A_norm)
            vp = torch.sigmoid(model.decode(z_lnc, z_mi, val_pos)).cpu().numpy()
            vn = torch.sigmoid(model.decode(z_lnc, z_mi, val_unl)).cpu().numpy()
        y = np.concatenate([np.ones(len(vp)), np.zeros(len(vn))])
        s = np.concatenate([vp, vn])
        val_auc = roc_auc_score(y, s)

        if val_auc > best_val_auc + 1e-5:
            best_val_auc = val_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_z = (z_lnc.detach().clone(), z_mi.detach().clone())
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                break

    model.load_state_dict(best_state)
    z_lnc, z_mi = best_z
    return model, z_lnc, z_mi, best_val_auc


# ============================================================================
# 5. Edge features for the downstream classifier
# ============================================================================

def make_features(z_lnc, z_mi, pairs):
    """
    Hadamard-product edge operator (dimension-preserving, consistent with
    the dot-product decoder used during GAE training).
    """
    device = z_lnc.device
    i = torch.LongTensor([p[0] for p in pairs]).to(device)
    j = torch.LongTensor([p[1] for p in pairs]).to(device)
    return (z_lnc[i] * z_mi[j]).cpu().numpy()


# ============================================================================
# 6. nnPU classifier (fixed, unchanged across GAE configs / priors)
# ============================================================================

class MLPClassifier(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def nnpu_loss(pos_logits, unl_logits, prior, beta=0.0, gamma=1.0):
    """
    Non-negative PU risk estimator (Kiryo et al., 2017) with a logistic
    surrogate loss l(t) = softplus(-t).
    """
    def l(t):
        return F.softplus(-t)

    positive_risk = prior * l(pos_logits).mean()
    negative_risk = l(-unl_logits).mean() - prior * l(-pos_logits).mean()

    if negative_risk.item() < -beta:
        loss = -gamma * negative_risk
    else:
        loss = positive_risk + negative_risk
    return loss


def train_nnpu(train_pos_feat, train_unl_feat, val_pos_feat, val_unl_feat,
               prior, seed, in_dim, max_epochs=200, patience=20, lr=1e-3,
               weight_decay=1e-4, device=DEVICE):
    """
    [LEAKAGE-GUARD] Only train_pos_feat / train_unl_feat contribute
    gradients. val_pos_feat / val_unl_feat are read-only, used to select
    the best prior / early-stop epoch via validation AUPR.
    """
    set_seed(seed)
    model = MLPClassifier(in_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    Xp = torch.FloatTensor(train_pos_feat).to(device)
    Xu = torch.FloatTensor(train_unl_feat).to(device)
    Xvp = torch.FloatTensor(val_pos_feat).to(device)
    Xvu = torch.FloatTensor(val_unl_feat).to(device)

    best_val_aupr, best_val_auc = -1.0, -1.0
    best_state = None
    patience_ctr = 0

    for _ in range(max_epochs):
        model.train()
        pos_logits = model(Xp)
        unl_logits = model(Xu)
        loss = nnpu_loss(pos_logits, unl_logits, prior)

        opt.zero_grad()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            vp = torch.sigmoid(model(Xvp)).cpu().numpy()
            vu = torch.sigmoid(model(Xvu)).cpu().numpy()
        y = np.concatenate([np.ones(len(vp)), np.zeros(len(vu))])
        s = np.concatenate([vp, vu])
        val_aupr = average_precision_score(y, s)
        val_auc = roc_auc_score(y, s)

        if val_aupr > best_val_aupr + 1e-5:
            best_val_aupr, best_val_auc = val_aupr, val_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val_aupr, best_val_auc


# ============================================================================
# 7. Per-seed experiment
# ============================================================================

def run_seed(mat, n_lnc, n_mi, seed):
    pos_pairs, unl_pairs = get_all_pairs(mat)
    split = split_pu(pos_pairs, unl_pairs, seed)                 # step 1

    A_norm = build_norm_adj(n_lnc, n_mi, split["train_pos"])     # step 2

    # ---- GAE hyperparameter selection on VALIDATION only ----
    best_cfg, best_val_auc, best_pack = None, -1.0, None
    for cfg in GAE_GRID:
        _, z_lnc, z_mi, val_auc = train_gae(n_lnc, n_mi, A_norm, split, cfg, seed)
        if val_auc > best_val_auc:
            best_val_auc, best_cfg, best_pack = val_auc, cfg, (z_lnc, z_mi)

    z_lnc, z_mi = best_pack  # frozen embeddings from the selected GAE config

    feats = {
        key: make_features(z_lnc, z_mi, split[key])
        for key in ["train_pos", "train_unl", "val_pos", "val_unl",
                    "test_pos", "test_unl"]
    }
    in_dim = z_lnc.shape[1]

    # ---- PU prior selection on VALIDATION only ----
    best_prior, best_prior_val_aupr, best_prior_val_auc, best_model = (
        None, -1.0, -1.0, None
    )
    for prior in PRIOR_GRID:
        model, val_aupr, val_auc = train_nnpu(
            feats["train_pos"], feats["train_unl"],
            feats["val_pos"], feats["val_unl"],
            prior, seed, in_dim,
        )
        if val_aupr > best_prior_val_aupr:
            best_prior_val_aupr, best_prior_val_auc = val_aupr, val_auc
            best_prior, best_model = prior, model

    # ---- TEST evaluation, exactly once, after all choices are frozen ----
    best_model.eval()
    with torch.no_grad():
        tp = torch.sigmoid(
            best_model(torch.FloatTensor(feats["test_pos"]).to(DEVICE))
        ).cpu().numpy()
        tu = torch.sigmoid(
            best_model(torch.FloatTensor(feats["test_unl"]).to(DEVICE))
        ).cpu().numpy()
    y = np.concatenate([np.ones(len(tp)), np.zeros(len(tu))])
    s = np.concatenate([tp, tu])
    test_aupr = average_precision_score(y, s)
    test_auc = roc_auc_score(y, s)

    return {
        "seed": seed,
        "gae_config": best_cfg,
        "gae_val_link_auc": best_val_auc,
        "prior": best_prior,
        "val_aupr": best_prior_val_aupr,
        "val_auc": best_prior_val_auc,
        "test_aupr": test_aupr,
        "test_auc": test_auc,
    }


# ============================================================================
# 8. Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=DATA_PATH,
                         help="Path to the SPMLMI interaction matrix")
    args = parser.parse_args()

    mat = load_spmlmi_matrix(args.data)
    n_lnc, n_mi = mat.shape
    print(f"Loaded SPMLMI matrix: {n_lnc} lncRNAs x {n_mi} miRNAs, "
          f"{int(mat.sum())} positive interactions.")

    results = []
    for seed in SEEDS:
        print(f"\n===== Seed {seed} =====")
        r = run_seed(mat, n_lnc, n_mi, seed)
        print(f"Selected GAE config : {r['gae_config']} "
              f"(val link-AUC={r['gae_val_link_auc']:.4f})")
        print(f"Selected PU prior   : {r['prior']}")
        print(f"Val  AUPR={r['val_aupr']:.4f}  Val  AUC={r['val_auc']:.4f}")
        print(f"Test AUPR={r['test_aupr']:.4f}  Test AUC={r['test_auc']:.4f}")
        results.append(r)

    df = pd.DataFrame(results)
    print("\n===== Per-seed summary =====")
    print(df[["seed", "gae_config", "prior", "val_aupr", "val_auc",
               "test_aupr", "test_auc"]].to_string(index=False))

    aupr_mean, aupr_std = df["test_aupr"].mean(), df["test_aupr"].std()
    auc_mean, auc_std = df["test_auc"].mean(), df["test_auc"].std()

    print("\n===== Final report (mean +/- std over seeds) =====")
    print(f"GAE + nnPU        Test AUPR: {aupr_mean:.4f} +/- {aupr_std:.4f}")
    print(f"GAE + nnPU        Test AUC : {auc_mean:.4f} +/- {auc_std:.4f}")
    print(f"Node2Vec + nnPU   Test AUPR: {BASELINE_TEST_AUPR[0]:.4f} +/- "
          f"{BASELINE_TEST_AUPR[1]:.4f}  (baseline)")
    print(f"Node2Vec + nnPU   Test AUC : {BASELINE_TEST_AUC[0]:.4f} +/- "
          f"{BASELINE_TEST_AUC[1]:.4f}  (baseline)")

    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "gae_independent_nnpu_results.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved detailed per-seed results to {out_path}")


if __name__ == "__main__":
    main()