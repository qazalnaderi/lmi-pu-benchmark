"""
Controlled Node2Vec representation tuning for the leakage-safe SPMLMI
ML_train_only graph + nnPU experiment.

Only embedding_dim and walk_length are varied. All graph construction,
Node2Vec parameters, nnPU training, splitting, and evaluation behavior
are inherited unchanged from node2vec_nnpu.py.

Configuration selection uses validation AUPR only. Test metrics are
calculated only after the selected configuration has been locked.

Run:
    python scripts/node2vec_tuning_nnpu.py
"""

import gc

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


if __package__:
    from .node2vec_nnpu import (
        DEVICE,
        NODE2VEC_BATCH_SIZE,
        NODE2VEC_EPOCHS,
        NODE2VEC_LR,
        NODE2VEC_NEGATIVE_SAMPLES,
        NODE2VEC_NUM_WALKS,
        NODE2VEC_P,
        NODE2VEC_Q,
        NODE2VEC_WINDOW_SIZE,
        PairClassifier,
        SEEDS,
        SkipGramNegativeSampling,
        build_bipartite_adjacency,
        build_ml_train_only,
        build_pair_features,
        evaluate,
        generate_node2vec_walks,
        load_dataset,
        mean_std,
        run_nnpu,
        set_seed,
        split_indices,
        walks_to_skipgram_pairs,
    )
else:
    from node2vec_nnpu import (
        DEVICE,
        NODE2VEC_BATCH_SIZE,
        NODE2VEC_EPOCHS,
        NODE2VEC_LR,
        NODE2VEC_NEGATIVE_SAMPLES,
        NODE2VEC_NUM_WALKS,
        NODE2VEC_P,
        NODE2VEC_Q,
        NODE2VEC_WINDOW_SIZE,
        PairClassifier,
        SEEDS,
        SkipGramNegativeSampling,
        build_bipartite_adjacency,
        build_ml_train_only,
        build_pair_features,
        evaluate,
        generate_node2vec_walks,
        load_dataset,
        mean_std,
        run_nnpu,
        set_seed,
        split_indices,
        walks_to_skipgram_pairs,
    )


EMBEDDING_DIMS = (16, 32, 64)
WALK_LENGTHS = (10, 20, 40)

CONFIGURATIONS = tuple(
    (embedding_dim, walk_length)
    for embedding_dim in EMBEDDING_DIMS
    for walk_length in WALK_LENGTHS
)

CURRENT_BEST_AUPR = 0.6847


def select_best_configuration(configuration_results):
    """Select exclusively using validation AUPR."""
    if not configuration_results:
        raise ValueError(
            "configuration_results cannot be empty"
        )

    return max(
        configuration_results,
        key=lambda config: (
            configuration_results[config]["val_aupr"]
        ),
    )


def train_node2vec_from_pairs(
    adjacency,
    centers: np.ndarray,
    contexts: np.ndarray,
    seed: int,
    embedding_dim: int,
) -> np.ndarray:
    """
    Train the unchanged Node2Vec skip-gram model using
    precomputed random-walk context pairs.
    """
    set_seed(seed)

    center_tensor = torch.from_numpy(centers)
    context_tensor = torch.from_numpy(contexts)

    pair_dataset = TensorDataset(
        center_tensor,
        context_tensor,
    )

    pair_loader = DataLoader(
        pair_dataset,
        batch_size=NODE2VEC_BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(
            seed + 10_000
        ),
    )

    n_nodes = len(adjacency)

    degrees = np.asarray(
        [
            len(neighbors)
            for neighbors in adjacency
        ],
        dtype=np.float64,
    )

    noise_weights = np.power(
        degrees,
        0.75,
    )

    if noise_weights.sum() <= 0:
        raise ValueError(
            "Cannot train Node2Vec on a graph "
            "without edges"
        )

    noise_distribution = torch.tensor(
        noise_weights / noise_weights.sum(),
        dtype=torch.float32,
        device=DEVICE,
    )

    model = SkipGramNegativeSampling(
        n_nodes=n_nodes,
        embedding_dim=embedding_dim,
    ).to(DEVICE)

    optimizer = torch.optim.SparseAdam(
        model.parameters(),
        lr=NODE2VEC_LR,
    )

    for epoch in range(
        1,
        NODE2VEC_EPOCHS + 1,
    ):
        model.train()

        total_loss = 0.0
        num_batches = 0

        for (
            center_batch,
            context_batch,
        ) in pair_loader:
            center_batch = center_batch.to(DEVICE)
            context_batch = context_batch.to(DEVICE)

            negative_nodes = torch.multinomial(
                noise_distribution,
                num_samples=(
                    center_batch.numel()
                    * NODE2VEC_NEGATIVE_SAMPLES
                ),
                replacement=True,
            ).view(
                center_batch.numel(),
                NODE2VEC_NEGATIVE_SAMPLES,
            )

            optimizer.zero_grad()

            loss = model(
                center_batch,
                context_batch,
                negative_nodes,
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        print(
            f"[Node2Vec dim={embedding_dim}] "
            f"epoch {epoch:2d}/{NODE2VEC_EPOCHS} "
            f"loss={total_loss / max(1, num_batches):.4f}"
        )

    embeddings = (
        model.input_embeddings
        .weight
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    # Isolated nodes have no learned graph context.
    embeddings[degrees == 0] = 0.0

    assert embeddings.shape == (
        n_nodes,
        embedding_dim,
    )

    assert np.isfinite(embeddings).all()

    del model
    del optimizer
    del pair_loader
    del pair_dataset
    del center_tensor
    del context_tensor
    del noise_distribution

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return embeddings


def train_configuration(
    adjacency,
    centers: np.ndarray,
    contexts: np.ndarray,
    n_mi: int,
    n_lnc: int,
    splits,
    seed: int,
    embedding_dim: int,
    walk_length: int,
):
    """
    Train one Node2Vec representation and nnPU model.

    This function performs validation evaluation only.
    It never evaluates or accesses the test split.
    """
    print("\n" + "-" * 72)

    print(
        f"CONFIG seed={seed} "
        f"embedding_dim={embedding_dim} "
        f"walk_length={walk_length}"
    )

    print("-" * 72)

    node_embeddings = train_node2vec_from_pairs(
        adjacency=adjacency,
        centers=centers,
        contexts=contexts,
        seed=seed,
        embedding_dim=embedding_dim,
    )

    mi_embeddings = node_embeddings[:n_mi]

    lnc_embeddings = node_embeddings[
        n_mi:n_mi + n_lnc
    ]

    features = build_pair_features(
        mi_embeddings,
        lnc_embeddings,
    )

    assert features.shape == (
        n_mi * n_lnc,
        2 * embedding_dim,
    )

    model, prior, val_aupr, val_auc = run_nnpu(
        features,
        splits,
        seed,
    )

    model_state = {
        name: value.detach().cpu().clone()
        for name, value
        in model.state_dict().items()
    }

    print(
        f"[validation] "
        f"dim={embedding_dim} "
        f"walk={walk_length} "
        f"prior={prior:.2f} "
        f"AUPR={val_aupr:.4f} "
        f"AUC={val_auc:.4f}"
    )

    result = {
        "embedding_dim": embedding_dim,
        "walk_length": walk_length,
        "prior": prior,
        "val_aupr": val_aupr,
        "val_auc": val_auc,
        "node_embeddings": node_embeddings,
        "model_state": model_state,
    }

    del model
    del features

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def evaluate_configuration_on_test(
    result,
    n_mi: int,
    n_lnc: int,
    splits,
):
    """
    Evaluate a configuration after validation-based
    configuration selection has been finalized.
    """
    embedding_dim = result["embedding_dim"]
    node_embeddings = result["node_embeddings"]

    mi_embeddings = node_embeddings[:n_mi]

    lnc_embeddings = node_embeddings[
        n_mi:n_mi + n_lnc
    ]

    features = build_pair_features(
        mi_embeddings,
        lnc_embeddings,
    )

    model = PairClassifier(
        in_dim=2 * embedding_dim
    ).to(DEVICE)

    model.load_state_dict(
        result["model_state"]
    )

    test_aupr, test_auc = evaluate(
        model,
        features[splits["pos_test"]],
        features[splits["unl_test"]],
    )

    result["test_aupr"] = test_aupr
    result["test_auc"] = test_auc

    del result["node_embeddings"]
    del result["model_state"]

    del model
    del features

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_one_seed(
    ml: np.ndarray,
    seed: int,
):
    print("\n" + "=" * 72)
    print(f"SEED {seed}")
    print("=" * 72)

    set_seed(seed)

    n_mi, n_lnc = ml.shape

    labels = ml.flatten(
        order="C"
    ).astype(np.float32)

    # Split before constructing any interaction-derived feature.
    # The same split is reused by all nine configurations.
    splits = split_indices(
        labels,
        seed=seed,
    )

    ml_train_only = build_ml_train_only(
        ml,
        splits["pos_train"],
        splits["pos_val"],
        splits["pos_test"],
    )

    # Graph construction receives only ML_train_only.
    adjacency = build_bipartite_adjacency(
        ml_train_only,
        splits["pos_val"],
        splits["pos_test"],
    )

    del ml_train_only

    configuration_results = {}

    # Walks depend on walk_length but not embedding_dim.
    # Reusing walks across dimensions makes the comparison controlled.
    for walk_length in WALK_LENGTHS:
        walks = generate_node2vec_walks(
            adjacency,
            seed=seed,
            num_walks=NODE2VEC_NUM_WALKS,
            walk_length=walk_length,
            p=NODE2VEC_P,
            q=NODE2VEC_Q,
        )

        centers, contexts = walks_to_skipgram_pairs(
            walks,
            window_size=NODE2VEC_WINDOW_SIZE,
        )

        del walks

        for embedding_dim in EMBEDDING_DIMS:
            config = (
                embedding_dim,
                walk_length,
            )

            configuration_results[config] = (
                train_configuration(
                    adjacency=adjacency,
                    centers=centers,
                    contexts=contexts,
                    n_mi=n_mi,
                    n_lnc=n_lnc,
                    splits=splits,
                    seed=seed,
                    embedding_dim=embedding_dim,
                    walk_length=walk_length,
                )
            )

        del centers
        del contexts

        gc.collect()

    assert set(configuration_results) == set(
        CONFIGURATIONS
    )

    # Lock the best configuration using validation AUPR.
    # No test metric has been calculated at this point.
    selected_config = select_best_configuration(
        configuration_results
    )

    selected_validation_aupr = (
        configuration_results[
            selected_config
        ]["val_aupr"]
    )

    print(
        f"\n[selection seed={seed}] "
        f"selected by validation AUPR only: "
        f"embedding_dim={selected_config[0]}, "
        f"walk_length={selected_config[1]}, "
        f"val_AUPR={selected_validation_aupr:.4f}"
    )

    # Selection is now fixed. Test values cannot affect it.
    for config in CONFIGURATIONS:
        evaluate_configuration_on_test(
            configuration_results[config],
            n_mi=n_mi,
            n_lnc=n_lnc,
            splits=splits,
        )

    print("\n" + "=" * 72)
    print(
        f"CONFIGURATION RESULTS — SEED {seed}"
    )
    print("=" * 72)

    for config in CONFIGURATIONS:
        result = configuration_results[config]

        marker = (
            "  <-- selected"
            if config == selected_config
            else ""
        )

        print(
            f"\nembedding_dim={config[0]} "
            f"walk_length={config[1]} "
            f"prior={result['prior']:.2f}"
            f"{marker}"
        )

        print(
            f"  Validation AUPR: "
            f"{result['val_aupr']:.4f}"
        )

        print(
            f"  Validation AUC:  "
            f"{result['val_auc']:.4f}"
        )

        print(
            f"  Test AUPR:       "
            f"{result['test_aupr']:.4f}"
        )

        print(
            f"  Test AUC:        "
            f"{result['test_auc']:.4f}"
        )

    del adjacency

    gc.collect()

    return {
        "selected_config": selected_config,
        "configurations": configuration_results,
    }


def main() -> None:
    print("=" * 72)
    print(
        "Controlled Node2Vec "
        "Hyperparameter Tuning + nnPU"
    )
    print(
        "SPMLMI ML_train_only Bipartite Graph"
    )
    print(f"Seeds: {SEEDS}")
    print(
        f"Embedding dimensions: "
        f"{list(EMBEDDING_DIMS)}"
    )
    print(
        f"Walk lengths: "
        f"{list(WALK_LENGTHS)}"
    )
    print(f"Device: {DEVICE}")
    print(
        "Selection metric: validation AUPR only"
    )
    print("=" * 72)

    ml = load_dataset(
        search_root="."
    )

    seed_results = {
        seed: run_one_seed(
            ml,
            seed,
        )
        for seed in SEEDS
    }

    print("\n" + "=" * 72)
    print(
        f"CONFIGURATION SUMMARY "
        f"(mean +/- std over seeds {SEEDS})"
    )
    print("=" * 72)

    for config in CONFIGURATIONS:
        results = [
            seed_results[seed][
                "configurations"
            ][config]
            for seed in SEEDS
        ]

        val_aupr_mean, val_aupr_std = mean_std(
            [
                result["val_aupr"]
                for result in results
            ]
        )

        val_auc_mean, val_auc_std = mean_std(
            [
                result["val_auc"]
                for result in results
            ]
        )

        test_aupr_mean, test_aupr_std = mean_std(
            [
                result["test_aupr"]
                for result in results
            ]
        )

        test_auc_mean, test_auc_std = mean_std(
            [
                result["test_auc"]
                for result in results
            ]
        )

        print(
            f"\nembedding_dim={config[0]} "
            f"walk_length={config[1]}"
        )

        print(
            f"  Validation AUPR: "
            f"{val_aupr_mean:.4f} "
            f"+/- {val_aupr_std:.4f}"
        )

        print(
            f"  Validation AUC:  "
            f"{val_auc_mean:.4f} "
            f"+/- {val_auc_std:.4f}"
        )

        print(
            f"  Test AUPR:       "
            f"{test_aupr_mean:.4f} "
            f"+/- {test_aupr_std:.4f}"
        )

        print(
            f"  Test AUC:        "
            f"{test_auc_mean:.4f} "
            f"+/- {test_auc_std:.4f}"
        )

    selected_configs = [
        seed_results[seed]["selected_config"]
        for seed in SEEDS
    ]

    selected_results = [
        seed_results[seed]["configurations"][
            seed_results[seed]["selected_config"]
        ]
        for seed in SEEDS
    ]

    selected_aupr_mean, selected_aupr_std = mean_std(
        [
            result["test_aupr"]
            for result in selected_results
        ]
    )

    selected_auc_mean, selected_auc_std = mean_std(
        [
            result["test_auc"]
            for result in selected_results
        ]
    )

    print("\n" + "=" * 72)
    print("FINAL VALIDATION-SELECTED MODEL")
    print("=" * 72)

    for seed, config in zip(
        SEEDS,
        selected_configs,
    ):
        result = seed_results[seed][
            "configurations"
        ][config]

        print(
            f"Seed {seed}: "
            f"embedding_dim={config[0]}, "
            f"walk_length={config[1]}, "
            f"prior={result['prior']:.2f}, "
            f"val_AUPR={result['val_aupr']:.4f}"
        )

    print(
        f"\nSelected-model Test AUPR: "
        f"{selected_aupr_mean:.4f} "
        f"+/- {selected_aupr_std:.4f}"
    )

    print(
        f"Selected-model Test AUC:  "
        f"{selected_auc_mean:.4f} "
        f"+/- {selected_auc_std:.4f}"
    )

    print(
        f"Current-best reference Test AUPR: "
        f"{CURRENT_BEST_AUPR:.4f}"
    )

    print(
        f"Difference in mean Test AUPR: "
        f"{selected_aupr_mean - CURRENT_BEST_AUPR:+.4f}"
    )


if __name__ == "__main__":
    main()