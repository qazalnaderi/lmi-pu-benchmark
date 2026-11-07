"""
Controlled Node2Vec tuning for the leakage-safe Node2Vec + SVD + nnPU model.

Only Node2Vec embedding_dim and q are varied. The ML pair split,
ML_train_only graph, interaction SVD, Node2Vec walk/training settings other
than q and embedding_dim, nnPU classifier, loss, optimizer, epochs, batch
size, prior selection, and evaluation are inherited unchanged.

The best configuration is locked using validation AUPR before any test
metrics are computed. This fast validation runs seed 42 only.

Run from the repository root:
    python scripts/node2vec_svd_tuning_nnpu.py
"""

from __future__ import annotations

import gc

import numpy as np
import torch

if __package__:
    from . import node2vec_nnpu as common
    from . import node2vec_svd_nnpu as fusion
    from . import node2vec_tuning_nnpu as node2vec_tuning
else:
    import node2vec_nnpu as common
    import node2vec_svd_nnpu as fusion
    import node2vec_tuning_nnpu as node2vec_tuning


SEEDS = [42]
EMBEDDING_DIMS = (16, 32, 64)
Q_VALUES = (0.5, 1.0, 2.0)

WALK_LENGTH = 20
NUM_WALKS = 10
P = 1.0

CONFIGURATIONS = tuple(
    (embedding_dim, q)
    for embedding_dim in EMBEDDING_DIMS
    for q in Q_VALUES
)

NODE2VEC_SVD_SEED42_TEST_AUPR = 0.7252


# Freeze all settings outside embedding_dim and q.
assert SEEDS == [42]
assert common.TRAIN_FRAC == 0.70
assert common.VAL_FRAC == 0.15
assert common.TEST_FRAC == 0.15
assert WALK_LENGTH == common.NODE2VEC_WALK_LENGTH == 20
assert NUM_WALKS == common.NODE2VEC_NUM_WALKS == 10
assert P == common.NODE2VEC_P == 1.0
assert common.NODE2VEC_WINDOW_SIZE == 5
assert common.NODE2VEC_NEGATIVE_SAMPLES == 5
assert common.NODE2VEC_EPOCHS == 5
assert common.NODE2VEC_BATCH_SIZE == 4096
assert common.NODE2VEC_LR == 0.025
assert fusion.SVD_DIM == 16
assert common.HIDDEN_DIM == 64
assert common.BATCH_SIZE == 1024
assert common.EPOCHS == 15
assert common.LR == 1e-3
assert common.WEIGHT_DECAY == 1e-5
assert common.CANDIDATE_PRIORS == [0.05, 0.10, 0.15]
assert common.NNPU_BETA == 0.0
assert common.NNPU_GAMMA == 1.0


def expected_pair_feature_dim(embedding_dim: int) -> int:
    """Return [mi_N2V, lnc_N2V, mi_SVD, lnc_SVD] feature width."""
    if embedding_dim <= 0:
        raise ValueError("embedding_dim must be positive")
    return 2 * embedding_dim + 2 * fusion.SVD_DIM


def select_best_configuration(configuration_results):
    """Select exclusively by validation AUPR; test metrics are ignored."""
    if not configuration_results:
        raise ValueError("configuration_results cannot be empty")
    return max(
        configuration_results,
        key=lambda config: configuration_results[config]["val_aupr"],
    )


def train_configuration(
    adjacency,
    centers: np.ndarray,
    contexts: np.ndarray,
    mi_svd: np.ndarray,
    lnc_svd: np.ndarray,
    n_mi: int,
    n_lnc: int,
    splits,
    seed: int,
    embedding_dim: int,
    q: float,
):
    """Train one Node2Vec representation and unchanged nnPU model."""
    print("\n" + "-" * 88)
    print(
        f"CONFIG | seed={seed} embedding_dim={embedding_dim} q={q:.1f} "
        f"walk_length={WALK_LENGTH} num_walks={NUM_WALKS} p={P:.1f}"
    )
    print("-" * 88)

    node_embeddings = node2vec_tuning.train_node2vec_from_pairs(
        adjacency=adjacency,
        centers=centers,
        contexts=contexts,
        seed=seed,
        embedding_dim=embedding_dim,
    )
    mi_node2vec = node_embeddings[:n_mi]
    lnc_node2vec = node_embeddings[n_mi : n_mi + n_lnc]

    features = fusion.build_fused_pair_features(
        mi_node2vec=mi_node2vec,
        lnc_node2vec=lnc_node2vec,
        mi_svd=mi_svd,
        lnc_svd=lnc_svd,
    )
    assert features.shape == (
        n_mi * n_lnc,
        expected_pair_feature_dim(embedding_dim),
    )

    # The existing routine keeps the classifier, optimizer, loss, epochs,
    # batch size, prior sweep, and validation-based selection unchanged.
    model, prior, val_aupr, val_auc = common.run_nnpu(
        features,
        splits,
        seed,
    )
    model_state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }

    result = {
        "embedding_dim": embedding_dim,
        "q": q,
        "walk_length": WALK_LENGTH,
        "num_walks": NUM_WALKS,
        "p": P,
        "prior": prior,
        "val_aupr": val_aupr,
        "val_auc": val_auc,
        "node_embeddings": node_embeddings,
        "model_state": model_state,
    }

    print(
        f"[validation] dim={embedding_dim} q={q:.1f} "
        f"prior={prior:.2f} AUPR={val_aupr:.4f} AUC={val_auc:.4f}"
    )

    del model, features, mi_node2vec, lnc_node2vec
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def evaluate_configuration_on_test(
    result,
    mi_svd: np.ndarray,
    lnc_svd: np.ndarray,
    n_mi: int,
    n_lnc: int,
    splits,
):
    """Evaluate one configuration after validation selection is locked."""
    embedding_dim = result["embedding_dim"]
    node_embeddings = result["node_embeddings"]
    mi_node2vec = node_embeddings[:n_mi]
    lnc_node2vec = node_embeddings[n_mi : n_mi + n_lnc]

    features = fusion.build_fused_pair_features(
        mi_node2vec=mi_node2vec,
        lnc_node2vec=lnc_node2vec,
        mi_svd=mi_svd,
        lnc_svd=lnc_svd,
    )
    model = common.PairClassifier(
        in_dim=expected_pair_feature_dim(embedding_dim)
    ).to(common.DEVICE)
    model.load_state_dict(result["model_state"])

    test_aupr, test_auc = common.evaluate(
        model,
        features[splits["pos_test"]],
        features[splits["unl_test"]],
    )
    result["test_aupr"] = test_aupr
    result["test_auc"] = test_auc
    result["delta_vs_baseline"] = (
        test_aupr - NODE2VEC_SVD_SEED42_TEST_AUPR
    )

    del result["node_embeddings"]
    del result["model_state"]
    del model, features, mi_node2vec, lnc_node2vec
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_one_seed(ml: np.ndarray, seed: int):
    print("\n" + "=" * 88)
    print(f"CONTROLLED NODE2VEC + SVD TUNING | SEED {seed}")
    print("=" * 88)

    common.set_seed(seed)
    n_mi, n_lnc = ml.shape
    labels = ml.flatten(order="C").astype(np.float32)

    # One split is created before all representation learning and reused.
    splits = common.split_indices(labels, seed=seed)
    ml_train_only = common.build_ml_train_only(
        ml,
        splits["pos_train"],
        splits["pos_val"],
        splits["pos_test"],
    )
    fusion.assert_train_only_representation_input(ml_train_only, splits)

    adjacency = common.build_bipartite_adjacency(
        ml_train_only,
        splits["pos_val"],
        splits["pos_test"],
    )
    mi_svd, lnc_svd = fusion.build_svd_embeddings(
        ml_train_only,
        embedding_dim=fusion.SVD_DIM,
    )
    del ml_train_only

    configuration_results = {}

    # q changes only the second-order Node2Vec transition probabilities.
    # The same q-specific walks/context pairs are reused across dimensions.
    for q in Q_VALUES:
        walks = common.generate_node2vec_walks(
            adjacency,
            seed=seed,
            num_walks=NUM_WALKS,
            walk_length=WALK_LENGTH,
            p=P,
            q=q,
        )
        centers, contexts = common.walks_to_skipgram_pairs(
            walks,
            window_size=common.NODE2VEC_WINDOW_SIZE,
        )
        del walks

        for embedding_dim in EMBEDDING_DIMS:
            config = (embedding_dim, q)
            configuration_results[config] = train_configuration(
                adjacency=adjacency,
                centers=centers,
                contexts=contexts,
                mi_svd=mi_svd,
                lnc_svd=lnc_svd,
                n_mi=n_mi,
                n_lnc=n_lnc,
                splits=splits,
                seed=seed,
                embedding_dim=embedding_dim,
                q=q,
            )

        del centers, contexts
        gc.collect()

    assert set(configuration_results) == set(CONFIGURATIONS)

    # Lock the winner without reading any test metrics.
    selected_config = select_best_configuration(configuration_results)
    selected_validation = configuration_results[selected_config]["val_aupr"]
    print(
        f"\n[selection] validation AUPR only: "
        f"embedding_dim={selected_config[0]} q={selected_config[1]:.1f} "
        f"val_AUPR={selected_validation:.4f}"
    )

    # Test evaluation starts only after selected_config is final.
    for config in CONFIGURATIONS:
        evaluate_configuration_on_test(
            configuration_results[config],
            mi_svd=mi_svd,
            lnc_svd=lnc_svd,
            n_mi=n_mi,
            n_lnc=n_lnc,
            splits=splits,
        )

    print("\n" + "=" * 88)
    print(f"CONFIGURATION RESULTS | SEED {seed}")
    print("=" * 88)
    for config in CONFIGURATIONS:
        result = configuration_results[config]
        marker = "  <-- selected by validation AUPR" if (
            config == selected_config
        ) else ""
        print(
            f"\nembedding_dim={result['embedding_dim']} "
            f"q={result['q']:.1f} walk_length={result['walk_length']} "
            f"num_walks={result['num_walks']} p={result['p']:.1f} "
            f"prior={result['prior']:.2f}{marker}"
        )
        print(f"  Validation AUPR: {result['val_aupr']:.4f}")
        print(f"  Validation AUC:  {result['val_auc']:.4f}")
        print(f"  Test AUPR:       {result['test_aupr']:.4f}")
        print(f"  Test AUC:        {result['test_auc']:.4f}")
        print(
            f"  Delta vs 0.7252: {result['delta_vs_baseline']:+.4f}"
        )

    del adjacency, mi_svd, lnc_svd
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "selected_config": selected_config,
        "configurations": configuration_results,
    }


def main() -> None:
    print("=" * 88)
    print("SPMLMI Controlled Node2Vec Hyperparameter Tuning")
    print("Node2Vec + SVD + unchanged nnPU | seed 42")
    print(f"Embedding dimensions: {list(EMBEDDING_DIMS)}")
    print(f"q values: {list(Q_VALUES)}")
    print(
        f"Fixed Node2Vec: walk_length={WALK_LENGTH}, "
        f"num_walks={NUM_WALKS}, p={P:.1f}"
    )
    print("Selection metric: validation AUPR only")
    print(f"Device: {common.DEVICE}")
    print("=" * 88)

    ml = common.load_dataset(search_root=".")
    seed_results = {
        seed: run_one_seed(ml, seed)
        for seed in SEEDS
    }

    result = seed_results[42]
    selected_config = result["selected_config"]
    selected = result["configurations"][selected_config]

    print("\n" + "=" * 88)
    print("FINAL SELECTED CONFIGURATION | VALIDATION AUPR ONLY")
    print("=" * 88)
    print(f"embedding_dim: {selected_config[0]}")
    print(f"q:             {selected_config[1]:.1f}")
    print(f"walk_length:   {WALK_LENGTH}")
    print(f"num_walks:     {NUM_WALKS}")
    print(f"p:             {P:.1f}")
    print(f"selected prior: {selected['prior']:.2f}")
    print(f"Validation AUPR: {selected['val_aupr']:.4f}")
    print(f"Validation AUC:  {selected['val_auc']:.4f}")
    print(f"Test AUPR:       {selected['test_aupr']:.4f}")
    print(f"Test AUC:        {selected['test_auc']:.4f}")
    print(
        f"Baseline Test AUPR: {NODE2VEC_SVD_SEED42_TEST_AUPR:.4f}"
    )
    print(
        f"Selected delta vs baseline: "
        f"{selected['delta_vs_baseline']:+.4f}"
    )
    print("Test data did not participate in configuration selection.")


if __name__ == "__main__":
    main()
