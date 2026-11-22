"""Leakage-safe feature construction for cold-RNA PU learning (standalone; NumPy/pandas only).

Conventions
-----------
* "query" side  = the cold RNA entity (rows of the interaction matrix A, shape n_q x n_t).
* "target" side = the partner RNA entity (columns of A).
* Missing sequence features are NaN. They are NEVER imputed; any pair touching a missing
  RNA is excluded from pools, and PairStore refuses non-finite inputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


class LeakageError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- loading
@dataclass
class SeqFeatures:
    ids: list
    X: np.ndarray                      # (n, D) float64, NaN rows for missing RNAs
    missing: np.ndarray                # (n,) bool
    reasons: dict = field(default_factory=dict)   # id -> list[str]
    feature_cols: list = field(default_factory=list)


def load_sequence_features(path, id_col, expected_dim=65, feature_cols=None,
                           missing_col=None, extra_missing_ids=()):
    df = pd.read_csv(path)
    if id_col not in df.columns:
        raise KeyError(f"id column {id_col!r} not in {list(df.columns)[:8]}...")
    if df[id_col].duplicated().any():
        raise ValueError("duplicate RNA identifiers in feature table")
    if feature_cols is None:
        # The actual 3-mer CSV contains 66 numeric columns: 64 k-mers,
        # log1p_length, and an extra raw `length` metadata column.
        # Explicitly exclude `length` rather than treating it as model input.
        kmers = sorted(c for c in df.columns if c.startswith("kmer_"))
        if len(kmers) == 64 and "log1p_length" in df.columns:
            feature_cols = kmers + ["log1p_length"]
        else:
            feature_cols = [c for c in df.columns
                            if c not in (id_col, missing_col)
                            and pd.api.types.is_numeric_dtype(df[c])
                            and not pd.api.types.is_bool_dtype(df[c])]
    if len(feature_cols) != expected_dim or len(set(feature_cols)) != len(feature_cols):
        raise ValueError(f"found {len(feature_cols)} selected feature columns (possibly duplicated), "
                         f"expected {expected_dim}; pass explicit --feature-cols")
    if any(c not in df.columns for c in feature_cols):
        raise ValueError("selected feature column is absent")
    if any(not pd.api.types.is_numeric_dtype(df[c]) for c in feature_cols):
        raise ValueError("selected features must all be numeric")
    ids = df[id_col].astype(str).tolist()
    X = df[feature_cols].to_numpy(dtype=float).copy()
    extra = {str(i) for i in extra_missing_ids}
    flagged = np.zeros(len(df), bool)
    if missing_col:
        flagged = df[missing_col].astype(str).str.lower().isin(["1", "true", "yes"]).to_numpy()
    reasons = {}
    for k, row in enumerate(X):
        r = []
        if not np.isfinite(row).all():
            r.append("non_finite")
        elif not np.any(row != 0):
            r.append("all_zero_suspected_imputation")
        if ids[k] in extra:
            r.append("listed_missing")
        if flagged[k]:
            r.append("flagged_missing")
        if r:
            reasons[ids[k]] = r
    missing = np.array([i in reasons for i in ids])
    X[missing] = np.nan                 # explicit NaN, never zeros / means
    return SeqFeatures(ids, X, missing, reasons, list(feature_cols))


def align_features_to_ids(seq: SeqFeatures, ordered_ids):
    """Return (X, missing) in the order of `ordered_ids` (e.g. matrix row order).
    Identifiers absent from the feature table become missing (NaN), never imputed."""
    idx = {i: k for k, i in enumerate(seq.ids)}
    D = seq.X.shape[1]
    X = np.full((len(ordered_ids), D), np.nan)
    miss = np.ones(len(ordered_ids), bool)
    for r, i in enumerate(ordered_ids):
        k = idx.get(str(i))
        if k is not None and not seq.missing[k]:
            X[r] = seq.X[k]
            miss[r] = False
    return X, miss


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @staticmethod
    def fit(X):
        X = np.asarray(X, float)
        rows = X[np.isfinite(X).reshape(len(X), -1).all(1)]
        if len(rows) < 2:
            raise ValueError("need >=2 finite rows to fit a standardizer")
        std = rows.std(0)
        std = np.where(std < 1e-8, 1.0, std)
        return Standardizer(rows.mean(0), std)

    def transform(self, X):
        return (np.asarray(X, float) - self.mean) / self.std   # NaN preserved


# ----------------------------------------------------------------------------- features
def cosine_sim(A, B):
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    B = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return A @ B.T


def reference_features(A, Z, valid, query_idx, ref_idx, k):
    """Degree + similarity-transfer features for `query_idx` using ONLY rows `ref_idx` of A.

    pop[t] = (number of reference queries interacting with t) / n_ref   (all refs, labels only)
    st[q,t] = sim-weighted mean of A[ref,t] over the top-k most similar *valid* references
    Raises LeakageError if any query is also a reference. Never reads A[query_idx].
    """
    query_idx = np.asarray(query_idx, int)
    ref_idx = np.asarray(ref_idx, int)
    if np.intersect1d(query_idx, ref_idx).size:
        raise LeakageError("query RNA present in its own reference set")
    if len(ref_idx) == 0:
        raise ValueError("empty reference set")
    Aref = A[ref_idx]
    pop = Aref.sum(0).astype(float) / len(ref_idx)
    n_t = A.shape[1]
    st = np.full((len(query_idx), n_t), np.nan)
    ref_v = ref_idx[valid[ref_idx]]
    qmask = valid[query_idx]
    if qmask.any() and len(ref_v):
        S = np.clip(cosine_sim(Z[query_idx[qmask]], Z[ref_v]), 0, None)
        kk = min(k, len(ref_v))
        top = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
        w = np.take_along_axis(S, top, 1)
        Arv = A[ref_v].astype(float)
        out = np.empty((int(qmask.sum()), n_t))
        for i in range(out.shape[0]):
            out[i] = w[i] @ Arv[top[i]] / (w[i].sum() + 1e-8)
        st[qmask] = out
    return pop, st


def make_folds(train_idx, n_folds, seed):
    train_idx = np.asarray(train_idx, int)
    if n_folds < 2 or n_folds > len(train_idx):
        raise ValueError("need 2 <= n_folds <= n_train_queries")
    perm = np.random.default_rng(seed).permutation(train_idx)
    return [np.sort(f) for f in np.array_split(perm, n_folds)]


def build_oof_features(A, Z, valid, train_idx, n_folds, k, seed):
    """Entity-level out-of-fold features. A query in fold f is described only by
    interactions of training queries in OTHER folds -> its own row (every candidate
    pair of that query) cannot contribute to its own degree or similarity-transfer."""
    n_q, n_t = A.shape
    folds = make_folds(train_idx, n_folds, seed)
    POP = np.full((n_q, n_t), np.nan)
    ST = np.full((n_q, n_t), np.nan)
    fold_of = -np.ones(n_q, int)
    for f, qf in enumerate(folds):
        ref = np.concatenate([folds[g] for g in range(n_folds) if g != f])
        pop, st = reference_features(A, Z, valid, qf, ref, k)
        POP[qf] = pop
        ST[qf] = st
        fold_of[qf] = f
    return POP, ST, fold_of, folds


def build_cold_features(A, Z, valid, train_idx, cold_idx, k):
    """Features for genuinely cold queries: references = all training queries."""
    pop, st = reference_features(A, Z, valid, cold_idx, train_idx, k)
    POP = np.tile(pop, (len(cold_idx), 1))
    return POP, st


# ----------------------------------------------------------------------------- pool
@dataclass
class Pool:
    q: np.ndarray
    t: np.ndarray
    is_pos: np.ndarray
    pos: np.ndarray = None
    unl: np.ndarray = None
    n_pos: int = 0
    n_unl: int = 0
    annotation_rate: float = 0.0   # rho = N_P/(N_P+N_U), observed, never biological pi
    unlabeled_to_positive_ratio: float = 0.0  # N_U/N_P, separate from rho


def build_pool(A, train_idx, qvalid, tvalid, allowed_pair_mask):
    """Sample labels ONLY from an explicit training-pair mask (not Test/val_report).

    A MUST be a training-positive-only interaction view; any positive outside
    allowed_pair_mask is rejected, preventing accidental use of held-out labels.
    """
    mask = np.asarray(allowed_pair_mask, dtype=bool)
    if mask.shape != A.shape:
        raise ValueError("allowed_pair_mask must have the same shape as A")
    if not np.isin(A, (0, 1)).all():
        raise ValueError("A must be binary")
    if np.any((A == 1) & ~mask):
        raise LeakageError("training adjacency has positives outside allowed training pairs")
    candidate_queries = np.zeros(A.shape[0], bool)
    candidate_queries[np.asarray(train_idx, int)] = True
    if np.any(mask[~candidate_queries]):
        raise LeakageError("allowed training pairs contain held-out query entities")
    qs = np.asarray(train_idx, int)
    qs = qs[qvalid[qs]]
    ts = np.where(tvalid)[0]
    qq, tt = np.meshgrid(qs, ts, indexing="ij")
    q, t = qq.ravel(), tt.ravel()
    allowed = mask[q, t]
    q, t = q[allowed], t[allowed]
    is_pos = A[q, t] == 1
    p = Pool(q, t, is_pos)
    p.pos = np.where(is_pos)[0]
    p.unl = np.where(~is_pos)[0]
    p.n_pos, p.n_unl = len(p.pos), len(p.unl)
    if p.n_pos == 0 or p.n_unl == 0:
        raise ValueError("pool needs both labeled positives and unlabeled pairs")
    p.unlabeled_to_positive_ratio = p.n_unl / p.n_pos
    p.annotation_rate = p.n_pos / (p.n_pos + p.n_unl)
    return p


class PairStore:
    """Pair input = [z_query(D), z_target(D), pop_z, st_z]; refuses non-finite values."""

    def __init__(self, Zq, Zt, POP, ST, scal_pop, scal_st):
        self.Zq, self.Zt, self.POP, self.ST = Zq, Zt, POP, ST
        self.sp, self.ss = scal_pop, scal_st
        self.dim = Zq.shape[1] + Zt.shape[1] + 2

    def gather(self, q, t):
        x = np.hstack([self.Zq[q], self.Zt[t],
                       self.sp.transform(self.POP[q, t][:, None]),
                       self.ss.transform(self.ST[q, t][:, None])]).astype(np.float64)
        if not np.isfinite(x).all():
            raise ValueError("non-finite model input (missing RNA or feature leaked into a pair)")
        return x
