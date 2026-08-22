import os
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score, average_precision_score

# =====================================================================================
# 1. CONFIG & REPRODUCIBILITY
# =====================================================================================
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# Dataset Stats (Fixed by problem definition)
N_MI = 262
N_LNC = 3150
N_TOTAL = N_MI + N_LNC

# =====================================================================================
# 2. FIXED HYPERPARAMETERS (UNCHANGED)
# =====================================================================================
CFG = {
    "seed": 42,
    # GraphMAE
    "svd_dim": 128,
    "hidden_dim": 256,
    "out_dim": 128,
    "gnn_layers": 2,
    "dropout": 0.3,
    "mask_rate": 0.3,
    "lr_gae": 1e-3,
    "wd_gae": 5e-4,
    "epochs_gae": 200,
    # nnPU (LOCKED TO BASELINE)
    "lr_pu": 1e-3,
    "wd_pu": 1e-4,
    "epochs_pu": 100,
    "batch_size_pu": 4096,
    "prior": 0.05,
    "beta": 0.0,
    "gamma": 1.0,
    "nnpu_hidden": [512, 256],
}

# =====================================================================================
# 3. DATA MODULE: LOADS ML_matrix.txt, FULL COMPLEMENT, EXACT 70/15/15 SPLITS
# =====================================================================================
class PULinkerDataset:
    """
    Loads ML_matrix.txt (262 x 3150).
    Splits Positives (1s) and Unlabeled (0s) independently 70/15/15.
    Constructs Train Graph using ONLY Train Positives.
    """
    def __init__(self, data_path="data/raw/spmlmi/data.part1/data/ML_matrix.txt", seed=42):
        self.seed = seed
        self.n_mi = N_MI
        self.n_lnc = N_LNC
        
        self._load_matrix(data_path)
        self._split_data_exact()
        self._build_train_graph()

    def _load_matrix(self, path):
        """Loads the 262x3150 matrix from text file."""
        print(f"Loading matrix from: {path}")
        # Load as float, then convert to bool/int. Handles space/tab delimiter.
        mat = np.loadtxt(path, dtype=np.float32)
        
        # Validation
        assert mat.shape == (N_MI, N_LNC), f"Expected ({N_MI}, {N_LNC}), got {mat.shape}"
        
        # Binarize just in case (1.0 -> 1, 0.0 -> 0)
        mat = (mat > 0.5).astype(np.int8)
        
        # Extract Positive Indices
        pos_mi, pos_lnc = np.where(mat == 1)
        self.pos_edges = np.stack([pos_mi, pos_lnc], axis=1).astype(np.int64)
        
        n_pos = len(self.pos_edges)
        n_total_pairs = N_MI * N_LNC
        n_unl = n_total_pairs - n_pos
        
        print(f"Matrix Shape: {mat.shape}")
        print(f"Number of Positives (1s): {n_pos}")
        print(f"Number of Unlabeled Pairs (0s): {n_unl}")
        
        # Store full matrix for unlabeled complement construction (memory efficient: 825k bool ~ 0.8MB)
        self.full_mat_bool = (mat == 1)

    def _split_data_exact(self):
        """
        Protocol:
        1. Shuffle Positive indices (70/15/15).
        2. Construct FULL Unlabeled Complement from matrix (where 0).
        3. Shuffle Unlabeled indices (70/15/15) independently.
        """
        n_pos = len(self.pos_edges)
        rng = np.random.RandomState(self.seed)
        
        # --- 1. Split Positives ---
        pos_indices = np.arange(n_pos)
        rng.shuffle(pos_indices)
        
        n_train = int(0.7 * n_pos)
        n_val = int(0.15 * n_pos)
        
        tr_pos_idx = pos_indices[:n_train]
        va_pos_idx = pos_indices[n_train:n_train+n_val]
        te_pos_idx = pos_indices[n_train+n_val:]
        
        self.train_pos = self.pos_edges[tr_pos_idx]
        self.val_pos = self.pos_edges[va_pos_idx]
        self.test_pos = self.pos_edges[te_pos_idx]
        
        # --- 2. Full Unlabeled Complement (from loaded matrix) ---
        # np.where on boolean matrix is fast
        unl_mi, unl_lnc = np.where(~self.full_mat_bool)
        self.unlabeled_edges = np.stack([unl_mi, unl_lnc], axis=1).astype(np.int64)
        n_unl = len(self.unlabeled_edges)
        
        # --- 3. Split Unlabeled (Independent Shuffle, Same Seed) ---
        rng_unl = np.random.RandomState(self.seed) # Independent stream
        unl_indices = np.arange(n_unl)
        rng_unl.shuffle(unl_indices)
        
        n_train_u = int(0.7 * n_unl)
        n_val_u = int(0.15 * n_unl)
        
        tr_unl_idx = unl_indices[:n_train_u]
        va_unl_idx = unl_indices[n_train_u:n_train_u+n_val_u]
        te_unl_idx = unl_indices[n_train_u+n_val_u:]
        
        self.train_unl = self.unlabeled_edges[tr_unl_idx]
        self.val_unl = self.unlabeled_edges[va_unl_idx]
        self.test_unl = self.unlabeled_edges[te_unl_idx]
        
        print(f"Train Pos: {len(self.train_pos)} | Train Unl: {len(self.train_unl)}")
        print(f"Val   Pos: {len(self.val_pos)} | Val   Unl: {len(self.val_unl)}")
        print(f"Test  Pos: {len(self.test_pos)} | Test  Unl: {len(self.test_unl)}")

    def _build_train_graph(self):
        """Builds SymNorm Adj & SVD Features using ONLY self.train_pos"""
        rows = self.train_pos[:, 0]
        cols = self.train_pos[:, 1]
        
        # 1. Bipartite Adjacency (Train Only) for SVD
        bi_adj = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(N_MI, N_LNC))
        
        # 2. SVD Features (Leakage-Free: Fit on Train Bi-Adjacency only)
        svd = TruncatedSVD(n_components=CFG["svd_dim"], random_state=self.seed, n_iter=10)
        mi_feat = svd.fit_transform(bi_adj)                   
        lnc_feat = svd.components_.T * svd.singular_values_   
        
        feat = np.vstack([mi_feat, lnc_feat]).astype(np.float32)
        feat_norm = np.linalg.norm(feat, axis=1, keepdims=True)
        feat = feat / (feat_norm + 1e-9)
        self.features = torch.from_numpy(feat).float().to(DEVICE)
        
        # 3. Homogeneous Symmetric Normalized Adjacency (Train Only)
        rows_h = rows
        cols_h = cols + N_MI
        
        edge_idx = np.concatenate([
            np.stack([rows_h, cols_h]),
            np.stack([cols_h, rows_h])
        ], axis=1)
        edge_val = np.ones(edge_idx.shape[1], dtype=np.float32)
        
        adj_sp = sp.coo_matrix((edge_val, edge_idx), shape=(N_TOTAL, N_TOTAL)).tocsr()
        
        deg = np.array(adj_sp.sum(1)).flatten()
        deg_inv_sqrt = np.power(deg, -0.5)
        deg_inv_sqrt[np.isinf(deg_inv_sqrt)] = 0.0
        D_inv_sqrt = sp.diags(deg_inv_sqrt)
        adj_norm = D_inv_sqrt @ adj_sp @ D_inv_sqrt
        
        adj_norm = adj_norm.tocoo()
        indices = torch.from_numpy(np.vstack([adj_norm.row, adj_norm.col])).long()
        values = torch.from_numpy(adj_norm.data).float()
        self.adj_norm = torch.sparse_coo_tensor(indices, values, (N_TOTAL, N_TOTAL)).coalesce().to(DEVICE)
        
        print(f"Train Graph Built: Nodes={N_TOTAL}, Edges={self.adj_norm._nnz()//2}, FeatDim={CFG['svd_dim']}")

    def get_pu_arrays(self, split="train"):
        """Returns (mi_idx, lnc_idx, labels) for nnPU."""
        if split == "train":
            pos, unl = self.train_pos, self.train_unl
        elif split == "val":
            pos, unl = self.val_pos, self.val_unl
        else:
            pos, unl = self.test_pos, self.test_unl
        
        mi_idx = np.concatenate([pos[:, 0], unl[:, 0]])
        lnc_idx = np.concatenate([pos[:, 1], unl[:, 1]])
        labels = np.concatenate([
            np.ones(len(pos), dtype=np.float32), 
            np.zeros(len(unl), dtype=np.float32)
        ])
        return mi_idx, lnc_idx, labels

# =====================================================================================
# 4. GRAPHMAE: RESIDUAL GRAPHSAGE (BUG FIXED) + MASKED FEATURE RECON
# =====================================================================================
class ResidualGraphSAGE(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.3):
        super().__init__()
        self.dropout = dropout
        self.w_self_1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.w_neigh_1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.norm_1 = nn.LayerNorm(hidden_dim)
        self.res_proj_1 = nn.Linear(in_dim, hidden_dim, bias=False) if in_dim != hidden_dim else nn.Identity()
        self.w_self_2 = nn.Linear(hidden_dim, out_dim, bias=False)
        self.w_neigh_2 = nn.Linear(hidden_dim, out_dim, bias=False)
        self.norm_2 = nn.LayerNorm(out_dim)
        self.res_proj_2 = nn.Linear(hidden_dim, out_dim, bias=False) if hidden_dim != out_dim else nn.Identity()

    def forward(self, x, adj_norm):
        # Layer 1
        h_in_1 = x
        h_self = self.w_self_1(h_in_1)
        h_neigh = torch.sparse.mm(adj_norm, h_in_1)
        h_neigh = self.w_neigh_1(h_neigh)
        h = F.relu(self.norm_1(h_self + h_neigh))
        h = F.dropout(h, self.dropout, training=self.training)
        h = h + self.res_proj_1(h_in_1)
        
        # Layer 2 (Fixed Residual)
        h_in_2 = h
        h_self = self.w_self_2(h_in_2)
        h_neigh = torch.sparse.mm(adj_norm, h_in_2)
        h_neigh = self.w_neigh_2(h_neigh)
        h = self.norm_2(h_self + h_neigh)
        h = h + self.res_proj_2(h_in_2)
        return h

class GraphMAE(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout, mask_rate):
        super().__init__()
        self.encoder = ResidualGraphSAGE(in_dim, hidden_dim, out_dim, dropout)
        self.decoder = nn.Sequential(
            nn.Linear(out_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, in_dim)
        )
        self.mask_rate = mask_rate
        self.criterion = nn.SmoothL1Loss()

    def forward(self, x, adj):
        mask = torch.rand(x.size(0), device=x.device) < self.mask_rate
        x_masked = x.clone()
        x_masked[mask] = 0.0
        z = self.encoder(x_masked, adj)
        x_rec = self.decoder(z)
        loss = self.criterion(x_rec[mask], x[mask])
        return loss, z, x_rec

    @torch.no_grad()
    def get_embeddings(self, x, adj):
        self.eval()
        return self.encoder(x, adj)

# =====================================================================================
# 5. nnPU CLASSIFIER (LOCKED ARCHITECTURE)
# =====================================================================================
class NNPU(nn.Module):
    def __init__(self, in_dim, hidden_dims, prior, beta=0.0, gamma=1.0):
        super().__init__()
        self.prior = prior
        self.beta = beta
        self.gamma = gamma
        layers = []
        last = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(last, h))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.Dropout(0.3))
            last = h
        layers.append(nn.Linear(last, 1))
        self.net = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.net(x).squeeze(-1)

    def nnpu_loss(self, logits, labels):
        pos_mask = (labels == 1.0)
        unl_mask = (labels == 0.0)
        loss_pos = F.softplus(-logits[pos_mask]).mean()
        loss_unl = F.softplus(logits[unl_mask]).mean()
        loss_pos_neg = F.softplus(logits[pos_mask]).mean()
        neg_risk = loss_unl - self.prior * loss_pos_neg
        if self.beta > 0 and neg_risk < -self.beta:
            loss = self.prior * loss_pos - self.gamma * neg_risk
        else:
            loss = self.prior * loss_pos + neg_risk.clamp(min=0)
        return loss

# =====================================================================================
# 6. TRAINING LOOPS (UNCHANGED)
# =====================================================================================
def train_gae(model, dataset, cfg):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr_gae"], weight_decay=cfg["wd_gae"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs_gae"])
    x, adj = dataset.features, dataset.adj_norm
    print("\n--- Pre-training GraphMAE (Unsupervised) ---")
    for epoch in range(cfg["epochs_gae"]):
        opt.zero_grad()
        loss, _, _ = model(x, adj)
        loss.backward()
        opt.step()
        scheduler.step()
        if (epoch + 1) % 40 == 0:
            print(f"  Epoch {epoch+1:3d}/{cfg['epochs_gae']} | Recon Loss: {loss.item():.4f}")
    with torch.no_grad():
        model.eval()
        return model.get_embeddings(x, adj).cpu().numpy()

def train_nnpu_fixed(embeddings, dataset, cfg):
    in_dim = embeddings.shape[1] * 2
    model = NNPU(in_dim, cfg["nnpu_hidden"], cfg["prior"], beta=0.0, gamma=cfg["gamma"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr_pu"], weight_decay=cfg["wd_pu"])
    mi_idx, lnc_idx, labels = dataset.get_pu_arrays("train")
    n_samples = len(labels)
    mi_idx_t = torch.from_numpy(mi_idx).long().to(DEVICE)
    lnc_idx_t = torch.from_numpy(lnc_idx).long().to(DEVICE)
    labels_t = torch.from_numpy(labels).float().to(DEVICE)
    emb_t = torch.from_numpy(embeddings).float().to(DEVICE)
    bs = cfg["batch_size_pu"]
    beta_step = 1.0 / cfg["epochs_pu"]
    print(f"\n--- Training nnPU (Fixed Protocol: {cfg['epochs_pu']} epochs, BS={bs}) ---")
    model.train()
    for epoch in range(cfg["epochs_pu"]):
        perm = torch.randperm(n_samples, device=DEVICE)
        epoch_loss = 0.0
        for i in range(0, n_samples, bs):
            idx = perm[i:i+bs]
            x = torch.cat([emb_t[mi_idx_t[idx]], emb_t[lnc_idx_t[idx]]], dim=1)
            opt.zero_grad()
            logits = model(x)
            loss = model.nnpu_loss(logits, labels_t[idx])
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(idx)
        model.beta = min(1.0, model.beta + beta_step)
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1:3d}/{cfg['epochs_pu']} | Loss: {epoch_loss/n_samples:.4f} | Beta: {model.beta:.2f}")
    return model

@torch.no_grad()
def evaluate(model, embeddings, dataset, split="test"):
    model.eval()
    mi_idx, lnc_idx, labels = dataset.get_pu_arrays(split)
    mi_idx_t = torch.from_numpy(mi_idx).long().to(DEVICE)
    lnc_idx_t = torch.from_numpy(lnc_idx).long().to(DEVICE)
    emb_t = torch.from_numpy(embeddings).float().to(DEVICE)
    logits = model(torch.cat([emb_t[mi_idx_t], emb_t[lnc_idx_t]], dim=1))
    probs = torch.sigmoid(logits).cpu().numpy()
    return roc_auc_score(labels, probs), average_precision_score(labels, probs)

# =====================================================================================
# 7. MAIN
# =====================================================================================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/raw/spmlmi/data.part1/data/ML_matrix.txt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    set_seed(args.seed)
    CFG["seed"] = args.seed
    
    dataset = PULinkerDataset(args.data, seed=args.seed)
    
    gae_model = GraphMAE(
        in_dim=CFG["svd_dim"], hidden_dim=CFG["hidden_dim"], 
        out_dim=CFG["out_dim"], dropout=CFG["dropout"], mask_rate=CFG["mask_rate"]
    ).to(DEVICE)
    
    embeddings = train_gae(gae_model, dataset, CFG)
    pu_model = train_nnpu_fixed(embeddings, dataset, CFG)
    
    val_auc, val_aupr = evaluate(pu_model, embeddings, dataset, "val")
    test_auc, test_aupr = evaluate(pu_model, embeddings, dataset, "test")
    
    print("\n" + "="*60)
    print(f"FINAL RESULTS (Seed {args.seed})")
    print("="*60)
    print(f"Val  AUC: {val_auc:.4f} | Val  AUPR: {val_aupr:.4f}")
    print(f"Test AUC: {test_auc:.4f} | Test AUPR: {test_aupr:.4f}")
    print("-"*60)
    print(f"Baseline Node2Vec+nnPU: AUPR 0.6847 | AUC 0.9399")
    print(f"Baseline SVD+nnPU:      AUPR 0.5915")
    print("-"*60)
    improved = test_aupr > 0.6847
    print(f"Improvement over Node2Vec: {'YES' if improved else 'NO'} (Delta AUPR: {test_aupr - 0.6847:+.4f})")
    
    np.savez(f"gnn_embeddings_seed{args.seed}.npz", 
             embeddings=embeddings, mi_emb=embeddings[:N_MI], lnc_emb=embeddings[N_MI:])

if __name__ == "__main__":
    main()
