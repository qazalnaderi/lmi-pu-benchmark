"""
Leakage-safe Node2Vec + SVD multi-view fusion + nnPU experiment.

The positive and unlabeled pairs are split before either representation is
learned. Both Node2Vec and SVD receive the same ML_train_only matrix, which is
zero everywhere except at training-positive interactions. Validation and test
positives never enter the graph, random walks, or SVD fitting.

This first validation intentionally runs only seed 42.

Run from the repository root:
    python scripts/node2vec_svd_nnpu.py
"""

from __future__ import annotations

import gc

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD

if __package__:
    from . import node2vec_nnpu as common
else:
    import node2vec_nnpu as common


SEEDS = [42, 123, 2026]
SVD_DIM = 16

NODE2VEC_BASELINE_TEST_AUPR = 0.6847
SVD_BASELINE_TEST_AUPR = 0.5915


# These assertions ensure the fusion experiment cannot silently change the
# classifier or representation settings inherited from the current baseline.
assert common.NODE2VEC_DIM == 16
assert SVD_DIM == 16
assert common.HIDDEN_DIM == 64
assert common.BATCH_SIZE == 1024
assert common.EPOCHS == 15
assert common.LR == 1e-3
assert common.WEIGHT_DECAY == 1e-5
assert common.CANDIDATE_PRIORS == [0.05, 0.10, 0.15]
assert common.NNPU_BETA == 0.0
assert common.NNPU_GAMMA == 1.0


def assert_train_only_representation_input(
    ml_train_only: np.ndarray,
    splits,
) -> None:
    """Verify that a representation input contains training positives only."""
    flat = np.asarray(ml_train_only).flatten(order="C")
    positive_train = np.asarray(splits["pos_train"], dtype=np.int64)
    positive_val = np.asarray(splits["pos_val"], dtype=np.int64)
    positive_test = np.asarray(splits["pos_test"], dtype=np.int64)

    assert np.count_nonzero(flat) == len(positive_train), (
        "representation input must contain exactly the training positives"
    )
    assert flat[positive_train].sum() == len(positive_train), (
        "a training positive is missing from the representation input"
    )
    assert flat[positive_val].sum() == 0, (
        "LEAKAGE: validation positive entered representation learning"
    )
    assert flat[positive_test].sum() == 0, (
        "LEAKAGE: test positive entered representation learning"
    )


def build_svd_embeddings(
    ml_train_only: np.ndarray,
    embedding_dim: int = SVD_DIM,
):
    """Fit the existing interaction-view SVD on ML_train_only."""
    n_mi, n_lnc = ml_train_only.shape
    n_components = max(
        min(embedding_dim, n_mi - 1, n_lnc - 1),
        1,
    )
    if n_components != embedding_dim:
        print(
            f"[SVD] WARNING: matrix too small for dim={embedding_dim}; "
            f"using dim={n_components}"
        )

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=0,
    )
    mi_embeddings = svd.fit_transform(ml_train_only)
    lnc_embeddings = svd.components_.T

    mi_embeddings = mi_embeddings.astype(np.float32, copy=False)
    lnc_embeddings = lnc_embeddings.astype(np.float32, copy=False)

    assert mi_embeddings.shape == (n_mi, n_components)
    assert lnc_embeddings.shape == (n_lnc, n_components)
    assert np.isfinite(mi_embeddings).all()
    assert np.isfinite(lnc_embeddings).all()

    print(f"[SVD] miRNA embedding:  {mi_embeddings.shape}")
    print(f"[SVD] lncRNA embedding: {lnc_embeddings.shape}")
    return mi_embeddings, lnc_embeddings


def build_fused_pair_features(
    mi_node2vec: np.ndarray,
    lnc_node2vec: np.ndarray,
    mi_svd: np.ndarray,
    lnc_svd: np.ndarray,
) -> np.ndarray:
    """Build row-major [mi_N2V, lnc_N2V, mi_SVD, lnc_SVD] features."""
    mi_node2vec = np.asarray(mi_node2vec, dtype=np.float32)
    lnc_node2vec = np.asarray(lnc_node2vec, dtype=np.float32)
    mi_svd = np.asarray(mi_svd, dtype=np.float32)
    lnc_svd = np.asarray(lnc_svd, dtype=np.float32)

    if mi_node2vec.ndim != 2 or mi_svd.ndim != 2:
        raise ValueError("miRNA embeddings must be two-dimensional")
    if lnc_node2vec.ndim != 2 or lnc_svd.ndim != 2:
        raise ValueError("lncRNA embeddings must be two-dimensional")
    if len(mi_node2vec) != len(mi_svd):
        raise ValueError("miRNA representation row counts do not match")
    if len(lnc_node2vec) != len(lnc_svd):
        raise ValueError("lncRNA representation row counts do not match")

    n_mi = len(mi_node2vec)
    n_lnc = len(lnc_node2vec)
    n2v_dim = mi_node2vec.shape[1]
    n2v_lnc_dim = lnc_node2vec.shape[1]
    svd_dim = mi_svd.shape[1]
    svd_lnc_dim = lnc_svd.shape[1]

    total_dim = n2v_dim + n2v_lnc_dim + svd_dim + svd_lnc_dim
    features = np.empty(
        (n_mi * n_lnc, total_dim),
        dtype=np.float32,
    )

    n2v_mi_slice = slice(0, n2v_dim)
    n2v_lnc_slice = slice(n2v_dim, n2v_dim + n2v_lnc_dim)
    svd_mi_slice = slice(
        n2v_dim + n2v_lnc_dim,
        n2v_dim + n2v_lnc_dim + svd_dim,
    )
    svd_lnc_slice = slice(
        n2v_dim + n2v_lnc_dim + svd_dim,
        total_dim,
    )

    for mi_idx in range(n_mi):
        start = mi_idx * n_lnc
        stop = start + n_lnc
        features[start:stop, n2v_mi_slice] = mi_node2vec[mi_idx]
        features[start:stop, n2v_lnc_slice] = lnc_node2vec
        features[start:stop, svd_mi_slice] = mi_svd[mi_idx]
        features[start:stop, svd_lnc_slice] = lnc_svd

    assert np.isfinite(features).all()
    return features


def run_one_seed(ml: np.ndarray, seed: int):
    print("\n" + "=" * 76)
    print(f"NODE2VEC + SVD MULTI-VIEW FUSION | SEED {seed}")
    print("=" * 76)

    common.set_seed(seed)
    n_mi, n_lnc = ml.shape
    labels = ml.flatten(order="C").astype(np.float32)

    # Split before constructing either representation.
    splits = common.split_indices(labels, seed=seed)
    ml_train_only = common.build_ml_train_only(
        ml,
        splits["pos_train"],
        splits["pos_val"],
        splits["pos_test"],
    )
    assert_train_only_representation_input(ml_train_only, splits)

    # Node2Vec and SVD both consume exactly the same train-only matrix.
    adjacency = common.build_bipartite_adjacency(
        ml_train_only,
        splits["pos_val"],
        splits["pos_test"],
    )
    node_embeddings = common.train_node2vec(
        adjacency,
        seed=seed,
        embedding_dim=common.NODE2VEC_DIM,
    )
    mi_node2vec = node_embeddings[:n_mi]
    lnc_node2vec = node_embeddings[n_mi : n_mi + n_lnc]

    mi_svd, lnc_svd = build_svd_embeddings(
        ml_train_only,
        embedding_dim=SVD_DIM,
    )

    assert mi_node2vec.shape == (n_mi, common.NODE2VEC_DIM)
    assert lnc_node2vec.shape == (n_lnc, common.NODE2VEC_DIM)
    assert mi_svd.shape == (n_mi, SVD_DIM)
    assert lnc_svd.shape == (n_lnc, SVD_DIM)

    features = build_fused_pair_features(
        mi_node2vec=mi_node2vec,
        lnc_node2vec=lnc_node2vec,
        mi_svd=mi_svd,
        lnc_svd=lnc_svd,
    )
    expected_dim = 2 * common.NODE2VEC_DIM + 2 * SVD_DIM
    assert features.shape == (n_mi * n_lnc, expected_dim)

    print(
        "[fusion] feature order: "
        "[miRNA_Node2Vec, lncRNA_Node2Vec, miRNA_SVD, lncRNA_SVD]"
    )
    print(f"[fusion] pair feature matrix: {features.shape}")

    # The unchanged baseline routine selects the prior by validation AUPR.
    model, prior, val_aupr, val_auc = common.run_nnpu(
        features,
        splits,
        seed,
    )
    test_aupr, test_auc = common.evaluate(
        model,
        features[splits["pos_test"]],
        features[splits["unl_test"]],
    )

    result = {
        "seed": seed,
        "prior": prior,
        "val_aupr": val_aupr,
        "val_auc": val_auc,
        "test_aupr": test_aupr,
        "test_auc": test_auc,
    }

    print("\n" + "-" * 76)
    print(f"RESULTS | SEED {seed}")
    print("-" * 76)
    print(f"Selected prior:  {prior:.2f} (validation AUPR only)")
    print(f"Validation AUPR: {val_aupr:.4f}")
    print(f"Validation AUC:  {val_auc:.4f}")
    print(f"Test AUPR:       {test_aupr:.4f}")
    print(f"Test AUC:        {test_auc:.4f}")
    print(
        f"Node2Vec baseline Test AUPR: "
        f"{NODE2VEC_BASELINE_TEST_AUPR:.4f}"
    )
    print(
        "Fusion - Node2Vec Test AUPR: "
        f"{test_aupr - NODE2VEC_BASELINE_TEST_AUPR:+.4f}"
    )

    del model, features, adjacency, node_embeddings
    del mi_node2vec, lnc_node2vec, mi_svd, lnc_svd
    del ml_train_only
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def main() -> None:
    print("=" * 76)
    print("SPMLMI Node2Vec + SVD Multi-View Fusion + nnPU")
    print("Leakage-safe single-seed validation")
    print(f"Seeds: {SEEDS}")
    print(f"Device: {common.DEVICE}")
    print("=" * 76)

    ml = common.load_dataset(search_root=".")
    results = [run_one_seed(ml, seed) for seed in SEEDS]

    print("\n" + "=" * 76)
    print("FINAL SINGLE-SEED VALIDATION")
    print("=" * 76)
    for result in results:
        print(
            f"Seed {result['seed']} | prior={result['prior']:.2f} | "
            f"Val AUPR={result['val_aupr']:.4f} | "
            f"Val AUC={result['val_auc']:.4f} | "
            f"Test AUPR={result['test_aupr']:.4f} | "
            f"Test AUC={result['test_auc']:.4f}"
        )

    test_aupr = results[0]["test_aupr"]
    print("\nBaselines:")
    print(f"  SVD + nnPU Test AUPR:      {SVD_BASELINE_TEST_AUPR:.4f}")
    print(
        f"  Node2Vec + nnPU Test AUPR: "
        f"{NODE2VEC_BASELINE_TEST_AUPR:.4f}"
    )
    print(
        "  Fusion improvement over Node2Vec: "
        f"{test_aupr - NODE2VEC_BASELINE_TEST_AUPR:+.4f}"
    )


if __name__ == "__main__":
    main()
