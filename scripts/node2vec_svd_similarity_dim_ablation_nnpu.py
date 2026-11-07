"""
Controlled similarity-dimension ablation for the leakage-safe SPMLMI model.

Only the per-entity LS/MS similarity embedding dimension changes. The seed-42
pair split, ML_train_only matrix, Node2Vec representation, interaction SVD,
nnPU classifier, loss, optimizer, training hyperparameters, and validation-only
PU-prior selection are inherited unchanged from the existing experiments.

Configurations:
    1. similarity dimension = 16 per entity
    2. similarity dimension = 8 per entity

Run from the repository root:
    python scripts/node2vec_svd_similarity_dim_ablation_nnpu.py
"""

from __future__ import annotations

import gc

import numpy as np
import torch

if __package__:
    from . import node2vec_nnpu as common
    from . import node2vec_svd_nnpu as node2vec_svd
    from . import node2vec_svd_similarity_nnpu as similarity_base
else:
    import node2vec_nnpu as common
    import node2vec_svd_nnpu as node2vec_svd
    import node2vec_svd_similarity_nnpu as similarity_base


SEEDS = [42]
SIMILARITY_DIMS = (16, 8)
NODE2VEC_SVD_SEED42_TEST_AUPR = 0.7252


# Freeze every setting outside the requested similarity dimension ablation.
assert SEEDS == [42]
assert SIMILARITY_DIMS == (16, 8)
assert common.TRAIN_FRAC == 0.70
assert common.VAL_FRAC == 0.15
assert common.TEST_FRAC == 0.15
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


def expected_pair_feature_dim(similarity_dim: int) -> int:
    """Return the fused pair dimension without changing other views."""
    if similarity_dim <= 0:
        raise ValueError("similarity_dim must be positive")
    return (
        2 * common.NODE2VEC_DIM
        + 2 * node2vec_svd.SVD_DIM
        + 2 * similarity_dim
    )


def add_baseline_delta(result):
    """Attach the Test-AUPR delta versus the seed-42 fusion baseline."""
    result_with_delta = dict(result)
    result_with_delta["delta_vs_baseline"] = (
        result_with_delta["test_aupr"]
        - NODE2VEC_SVD_SEED42_TEST_AUPR
    )
    return result_with_delta


def run_one_seed(
    ml: np.ndarray,
    ls: np.ndarray,
    ms: np.ndarray,
    seed: int,
):
    print("\n" + "=" * 84)
    print(f"SIMILARITY-DIMENSION ABLATION | SEED {seed}")
    print("=" * 84)

    common.set_seed(seed)
    n_mi, n_lnc = ml.shape
    labels = ml.flatten(order="C").astype(np.float32)

    # Establish one shared leakage-safe split before representation learning.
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

    # These representations are shared unchanged by both ablation runs.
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

    assert mi_node2vec.shape == (n_mi, common.NODE2VEC_DIM)
    assert lnc_node2vec.shape == (n_lnc, common.NODE2VEC_DIM)
    assert mi_svd.shape == (n_mi, node2vec_svd.SVD_DIM)
    assert lnc_svd.shape == (n_lnc, node2vec_svd.SVD_DIM)

    results = []
    for similarity_dim in SIMILARITY_DIMS:
        print("\n" + "-" * 84)
        print(
            f"CONFIGURATION | SEED {seed} | "
            f"SIMILARITY DIMENSION {similarity_dim}"
        )
        print("-" * 84)

        mi_similarity, lnc_similarity = (
            similarity_base.build_similarity_embeddings(
                ls,
                ms,
                embedding_dim=similarity_dim,
            )
        )
        assert mi_similarity.shape == (n_mi, similarity_dim)
        assert lnc_similarity.shape == (n_lnc, similarity_dim)

        features = similarity_base.build_fused_pair_features(
            mi_node2vec=mi_node2vec,
            lnc_node2vec=lnc_node2vec,
            mi_svd=mi_svd,
            lnc_svd=lnc_svd,
            mi_similarity=mi_similarity,
            lnc_similarity=lnc_similarity,
        )
        expected_dim = expected_pair_feature_dim(similarity_dim)
        assert features.shape == (n_mi * n_lnc, expected_dim)

        print(
            "[ablation] changed parameter: "
            f"similarity_dim={similarity_dim} only"
        )
        print(f"[ablation] pair feature matrix: {features.shape}")

        # Reset the same seed for a controlled classifier comparison. The
        # unchanged routine selects the prior using validation AUPR only.
        common.set_seed(seed)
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

        result = add_baseline_delta(
            {
                "seed": seed,
                "similarity_dim": similarity_dim,
                "prior": prior,
                "val_aupr": val_aupr,
                "val_auc": val_auc,
                "test_aupr": test_aupr,
                "test_auc": test_auc,
            }
        )
        results.append(result)

        print(f"Selected prior:  {prior:.2f} (validation AUPR only)")
        print(f"Validation AUPR: {val_aupr:.4f}")
        print(f"Validation AUC:  {val_auc:.4f}")
        print(f"Test AUPR:       {test_aupr:.4f}")
        print(f"Test AUC:        {test_auc:.4f}")
        print(
            "Node2Vec + SVD seed-42 Test AUPR baseline: "
            f"{NODE2VEC_SVD_SEED42_TEST_AUPR:.4f}"
        )
        print(
            "Delta vs Node2Vec + SVD baseline: "
            f"{result['delta_vs_baseline']:+.4f}"
        )

        del model, features, mi_similarity, lnc_similarity
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del adjacency, node_embeddings, mi_node2vec, lnc_node2vec
    del mi_svd, lnc_svd, ml_train_only
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


def main() -> None:
    print("=" * 84)
    print("SPMLMI Node2Vec + SVD + Similarity + nnPU")
    print("Controlled similarity-dimension ablation")
    print(f"Seeds: {SEEDS}")
    print(f"Similarity dimensions: {list(SIMILARITY_DIMS)}")
    print(f"Device: {common.DEVICE}")
    print("=" * 84)

    ml, ls, ms = similarity_base.load_dataset(search_root=".")
    results = []
    for seed in SEEDS:
        results.extend(run_one_seed(ml, ls, ms, seed))

    print("\n" + "=" * 84)
    print("FINAL SIMILARITY-DIMENSION ABLATION | SEED 42")
    print("=" * 84)
    print(
        "sim_dim | prior | Val AUPR | Val AUC | Test AUPR | Test AUC "
        "| Delta vs 0.7252"
    )
    print("-" * 84)
    for result in results:
        print(
            f"{result['similarity_dim']:7d} | "
            f"{result['prior']:.2f}  | "
            f"{result['val_aupr']:.4f}   | "
            f"{result['val_auc']:.4f}  | "
            f"{result['test_aupr']:.4f}    | "
            f"{result['test_auc']:.4f}   | "
            f"{result['delta_vs_baseline']:+.4f}"
        )

    print(
        "\nReference: Node2Vec + SVD seed-42 Test AUPR = "
        f"{NODE2VEC_SVD_SEED42_TEST_AUPR:.4f}"
    )
    print("No configuration is selected using test data.")


if __name__ == "__main__":
    main()
