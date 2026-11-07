"""
Leakage-safe Node2Vec + SVD + biological-similarity fusion + nnPU.

The ML positive/unlabeled pairs are split before any interaction-derived
representation is learned. Node2Vec and the interaction SVD both consume the
same ML_train_only matrix, which contains training positives only.

LS.txt and MS.txt are independent biological similarity views. The SPMLMI
paper (PeerJ 2021, DOI: 10.7717/peerj.11426) describes the lncRNA and miRNA
similarity networks as being constructed from expression profiles; the
official dataset repository also lists LS/MS separately from ML_matrix. They
are therefore used directly and never reconstructed from held-out ML labels.

This fast validation intentionally runs only seed 42.

Run from the repository root:
    python scripts/node2vec_svd_similarity_nnpu.py
"""

from __future__ import annotations

import gc

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD

if __package__:
    from . import node2vec_nnpu as common
    from . import node2vec_svd_nnpu as node2vec_svd
else:
    import node2vec_nnpu as common
    import node2vec_svd_nnpu as node2vec_svd


SEEDS = [42]
SIMILARITY_DIM = 32

NODE2VEC_SVD_MEAN_TEST_AUPR = 0.7168
NODE2VEC_SVD_SEED42_TEST_AUPR = 0.7252


# Guard the exact representation and classifier settings inherited from the
# current Node2Vec + SVD baseline.
assert SEEDS == [42]
assert common.NODE2VEC_DIM == 16
assert common.NODE2VEC_WALK_LENGTH == 20
assert common.NODE2VEC_NUM_WALKS == 10
assert common.NODE2VEC_P == 1.0
assert common.NODE2VEC_Q == 0.5
assert common.NODE2VEC_WINDOW_SIZE == 5
assert common.NODE2VEC_NEGATIVE_SAMPLES == 5
assert common.NODE2VEC_EPOCHS == 5
assert common.NODE2VEC_BATCH_SIZE == 4096
assert common.NODE2VEC_LR == 0.025
assert node2vec_svd.SVD_DIM == 16
assert common.HIDDEN_DIM == 64
assert common.BATCH_SIZE == 1024
assert common.EPOCHS == 15
assert common.LR == 1e-3
assert common.WEIGHT_DECAY == 1e-5
assert common.CANDIDATE_PRIORS == [0.05, 0.10, 0.15]
assert common.NNPU_BETA == 0.0
assert common.NNPU_GAMMA == 1.0


def validate_similarity_matrices(
    ml: np.ndarray,
    ls: np.ndarray,
    ms: np.ndarray,
) -> None:
    """Validate that LS maps to lncRNAs and MS maps to miRNAs."""
    ml = np.asarray(ml)
    ls = np.asarray(ls)
    ms = np.asarray(ms)

    if ml.ndim != 2:
        raise ValueError(f"ML_matrix must be two-dimensional, got {ml.shape}")

    n_mi, n_lnc = ml.shape
    if ls.shape != (n_lnc, n_lnc):
        raise ValueError(
            f"LS shape {ls.shape} != ({n_lnc}, {n_lnc}); "
            "LS must be the lncRNA similarity matrix"
        )
    if ms.shape != (n_mi, n_mi):
        raise ValueError(
            f"MS shape {ms.shape} != ({n_mi}, {n_mi}); "
            "MS must be the miRNA similarity matrix"
        )
    if not np.isfinite(ls).all():
        raise ValueError("LS must contain only finite values")
    if not np.isfinite(ms).all():
        raise ValueError("MS must contain only finite values")


def load_dataset(search_root: str = "."):
    """Load ML, LS, and MS with their SPMLMI entity alignment verified."""
    ml = common.load_dataset(search_root=search_root)
    ls_path = common.find_file("LS.txt", search_root)
    ms_path = common.find_file("MS.txt", search_root)

    print(f"[data] LS.txt        -> {ls_path}")
    print(f"[data] MS.txt        -> {ms_path}")

    ls = common.load_matrix(ls_path)
    ms = common.load_matrix(ms_path)
    validate_similarity_matrices(ml, ls, ms)

    print(
        "[similarity provenance] LS/MS are independent expression-profile "
        "biological similarity matrices, not derivatives of ML_matrix"
    )
    print(
        "[similarity leakage policy] LS/MS are used directly; no validation "
        "or test interaction labels enter either similarity view"
    )
    return ml, ls, ms


def build_similarity_embeddings(
    ls: np.ndarray,
    ms: np.ndarray,
    embedding_dim: int = SIMILARITY_DIM,
):
    """Build the existing deterministic 32-D LS/MS similarity views."""
    ls = np.asarray(ls)
    ms = np.asarray(ms)

    if ls.ndim != 2 or ls.shape[0] != ls.shape[1]:
        raise ValueError("LS must be a square two-dimensional matrix")
    if ms.ndim != 2 or ms.shape[0] != ms.shape[1]:
        raise ValueError("MS must be a square two-dimensional matrix")
    if embedding_dim <= 0:
        raise ValueError("embedding_dim must be positive")
    if not np.isfinite(ls).all() or not np.isfinite(ms).all():
        raise ValueError("LS/MS must contain only finite values")

    n_lnc = ls.shape[0]
    n_mi = ms.shape[0]
    lnc_dim = max(min(embedding_dim, n_lnc - 1), 1)
    mi_dim = max(min(embedding_dim, n_mi - 1), 1)

    if lnc_dim != embedding_dim or mi_dim != embedding_dim:
        print(
            f"[similarity] WARNING: matrices too small for "
            f"dim={embedding_dim}; using miRNA dim={mi_dim}, "
            f"lncRNA dim={lnc_dim}"
        )

    lnc_similarity = TruncatedSVD(
        n_components=lnc_dim,
        random_state=0,
    ).fit_transform(ls)
    mi_similarity = TruncatedSVD(
        n_components=mi_dim,
        random_state=0,
    ).fit_transform(ms)

    mi_similarity = mi_similarity.astype(np.float32, copy=False)
    lnc_similarity = lnc_similarity.astype(np.float32, copy=False)

    assert mi_similarity.shape == (n_mi, mi_dim)
    assert lnc_similarity.shape == (n_lnc, lnc_dim)
    assert np.isfinite(mi_similarity).all()
    assert np.isfinite(lnc_similarity).all()

    print(f"[similarity] MS-view miRNA embedding:  {mi_similarity.shape}")
    print(f"[similarity] LS-view lncRNA embedding: {lnc_similarity.shape}")
    return mi_similarity, lnc_similarity


def build_fused_pair_features(
    mi_node2vec: np.ndarray,
    lnc_node2vec: np.ndarray,
    mi_svd: np.ndarray,
    lnc_svd: np.ndarray,
    mi_similarity: np.ndarray,
    lnc_similarity: np.ndarray,
) -> np.ndarray:
    """Build row-major pair features in the requested six-view order."""
    mi_views = [
        np.asarray(mi_node2vec, dtype=np.float32),
        np.asarray(mi_svd, dtype=np.float32),
        np.asarray(mi_similarity, dtype=np.float32),
    ]
    lnc_views = [
        np.asarray(lnc_node2vec, dtype=np.float32),
        np.asarray(lnc_svd, dtype=np.float32),
        np.asarray(lnc_similarity, dtype=np.float32),
    ]

    if any(view.ndim != 2 for view in mi_views):
        raise ValueError("miRNA embeddings must be two-dimensional")
    if any(view.ndim != 2 for view in lnc_views):
        raise ValueError("lncRNA embeddings must be two-dimensional")

    mi_counts = {len(view) for view in mi_views}
    lnc_counts = {len(view) for view in lnc_views}
    if len(mi_counts) != 1:
        raise ValueError("miRNA representation row counts do not match")
    if len(lnc_counts) != 1:
        raise ValueError("lncRNA representation row counts do not match")

    n_mi = len(mi_views[0])
    n_lnc = len(lnc_views[0])
    ordered_dims = [
        mi_views[0].shape[1],
        lnc_views[0].shape[1],
        mi_views[1].shape[1],
        lnc_views[1].shape[1],
        mi_views[2].shape[1],
        lnc_views[2].shape[1],
    ]
    offsets = np.cumsum([0, *ordered_dims])
    slices = [
        slice(int(offsets[index]), int(offsets[index + 1]))
        for index in range(len(ordered_dims))
    ]

    features = np.empty(
        (n_mi * n_lnc, int(offsets[-1])),
        dtype=np.float32,
    )

    for mi_idx in range(n_mi):
        start = mi_idx * n_lnc
        stop = start + n_lnc
        block = features[start:stop]
        block[:, slices[0]] = mi_views[0][mi_idx]
        block[:, slices[1]] = lnc_views[0]
        block[:, slices[2]] = mi_views[1][mi_idx]
        block[:, slices[3]] = lnc_views[1]
        block[:, slices[4]] = mi_views[2][mi_idx]
        block[:, slices[5]] = lnc_views[2]

    if not np.isfinite(features).all():
        raise ValueError("fused pair features contain non-finite values")
    return features


def run_one_seed(
    ml: np.ndarray,
    ls: np.ndarray,
    ms: np.ndarray,
    seed: int,
):
    print("\n" + "=" * 80)
    print(f"NODE2VEC + SVD + SIMILARITY FUSION | SEED {seed}")
    print("=" * 80)

    common.set_seed(seed)
    n_mi, n_lnc = ml.shape
    labels = ml.flatten(order="C").astype(np.float32)

    # The ML split is established before any representation is learned.
    splits = common.split_indices(labels, seed=seed)
    ml_train_only = common.build_ml_train_only(
        ml,
        splits["pos_train"],
        splits["pos_val"],
        splits["pos_test"],
    )
    node2vec_svd.assert_train_only_representation_input(
        ml_train_only,
        splits,
    )

    # Both interaction-derived views consume only ML_train_only.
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

    mi_svd, lnc_svd = node2vec_svd.build_svd_embeddings(
        ml_train_only,
        embedding_dim=node2vec_svd.SVD_DIM,
    )

    # LS/MS contain independent side information and no ML split labels.
    mi_similarity, lnc_similarity = build_similarity_embeddings(
        ls,
        ms,
        embedding_dim=SIMILARITY_DIM,
    )

    assert mi_node2vec.shape == (n_mi, common.NODE2VEC_DIM)
    assert lnc_node2vec.shape == (n_lnc, common.NODE2VEC_DIM)
    assert mi_svd.shape == (n_mi, node2vec_svd.SVD_DIM)
    assert lnc_svd.shape == (n_lnc, node2vec_svd.SVD_DIM)
    assert len(mi_similarity) == n_mi
    assert len(lnc_similarity) == n_lnc

    features = build_fused_pair_features(
        mi_node2vec=mi_node2vec,
        lnc_node2vec=lnc_node2vec,
        mi_svd=mi_svd,
        lnc_svd=lnc_svd,
        mi_similarity=mi_similarity,
        lnc_similarity=lnc_similarity,
    )
    expected_dim = (
        2 * common.NODE2VEC_DIM
        + 2 * node2vec_svd.SVD_DIM
        + mi_similarity.shape[1]
        + lnc_similarity.shape[1]
    )
    assert features.shape == (n_mi * n_lnc, expected_dim)

    print(
        "[fusion] feature order: [miRNA_Node2Vec, lncRNA_Node2Vec, "
        "miRNA_SVD, lncRNA_SVD, miRNA_similarity, lncRNA_similarity]"
    )
    print(f"[fusion] pair feature matrix: {features.shape}")

    # This unchanged routine selects the prior using validation AUPR only.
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

    print("\n" + "-" * 80)
    print(f"RESULTS | SEED {seed}")
    print("-" * 80)
    print(f"Selected prior:  {prior:.2f} (validation AUPR only)")
    print(f"Validation AUPR: {val_aupr:.4f}")
    print(f"Validation AUC:  {val_auc:.4f}")
    print(f"Test AUPR:       {test_aupr:.4f}")
    print(f"Test AUC:        {test_auc:.4f}")
    print(
        "Node2Vec + SVD mean Test AUPR baseline: "
        f"{NODE2VEC_SVD_MEAN_TEST_AUPR:.4f}"
    )
    print(
        "Similarity fusion - mean baseline Test AUPR: "
        f"{test_aupr - NODE2VEC_SVD_MEAN_TEST_AUPR:+.4f}"
    )
    print(
        "Node2Vec + SVD seed-42 Test AUPR baseline: "
        f"{NODE2VEC_SVD_SEED42_TEST_AUPR:.4f}"
    )
    print(
        "Similarity fusion - seed-42 baseline Test AUPR: "
        f"{test_aupr - NODE2VEC_SVD_SEED42_TEST_AUPR:+.4f}"
    )

    del model, features, adjacency, node_embeddings
    del mi_node2vec, lnc_node2vec, mi_svd, lnc_svd
    del mi_similarity, lnc_similarity, ml_train_only
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def main() -> None:
    print("=" * 80)
    print("SPMLMI Node2Vec + SVD + Similarity-View Fusion + nnPU")
    print("Leakage-safe single-seed validation")
    print(f"Seeds: {SEEDS}")
    print(f"Device: {common.DEVICE}")
    print("=" * 80)

    ml, ls, ms = load_dataset(search_root=".")
    results = [run_one_seed(ml, ls, ms, seed) for seed in SEEDS]

    print("\n" + "=" * 80)
    print("FINAL SINGLE-SEED VALIDATION")
    print("=" * 80)
    for result in results:
        print(
            f"Seed {result['seed']} | prior={result['prior']:.2f} | "
            f"Val AUPR={result['val_aupr']:.4f} | "
            f"Val AUC={result['val_auc']:.4f} | "
            f"Test AUPR={result['test_aupr']:.4f} | "
            f"Test AUC={result['test_auc']:.4f}"
        )

    test_aupr = results[0]["test_aupr"]
    print("\nComparison:")
    print(
        f"  Node2Vec + SVD mean Test AUPR: "
        f"{NODE2VEC_SVD_MEAN_TEST_AUPR:.4f}"
    )
    print(
        f"  Node2Vec + SVD seed-42 Test AUPR: "
        f"{NODE2VEC_SVD_SEED42_TEST_AUPR:.4f}"
    )
    print(
        f"  New fusion delta vs mean: "
        f"{test_aupr - NODE2VEC_SVD_MEAN_TEST_AUPR:+.4f}"
    )
    print(
        f"  New fusion delta vs seed 42: "
        f"{test_aupr - NODE2VEC_SVD_SEED42_TEST_AUPR:+.4f}"
    )


if __name__ == "__main__":
    main()
