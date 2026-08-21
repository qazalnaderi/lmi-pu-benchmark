"""
Leakage-safe random-pair and unseen-entity evaluation for SPMLMI.

Compares ML_train_only SVD + nnPU against ML_train_only Node2Vec + nnPU
under three protocols:

1. Random-pair: existing 70/15/15 positive and unlabeled pair split.
2. miRNA cold-start: disjoint 70/15/15 miRNA node split.
3. lncRNA cold-start: disjoint 70/15/15 lncRNA node split.

For cold-start protocols, validation/test target nodes have no training
interactions. Their SVD and Node2Vec embeddings are explicitly set to all-zero
vectors. Validation/test interactions are never used to infer embeddings.

Run from the repository root:
    python scripts/cold_start_nnpu.py
"""

from __future__ import annotations

import gc
import itertools

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split

if __package__:
    from . import node2vec_nnpu as common
else:
    import node2vec_nnpu as common


SEEDS = [42, 123, 2026]
SVD_DIM = 16

PROTOCOLS = (
    "random_pair",
    "mirna_cold_start",
    "lncrna_cold_start",
)
PROTOCOL_LABELS = {
    "random_pair": "Random-pair",
    "mirna_cold_start": "miRNA cold-start",
    "lncrna_cold_start": "lncRNA cold-start",
}
REPRESENTATIONS = ("SVD", "Node2Vec")

CURRENT_RANDOM_PAIR_NODE2VEC_AUPR = 0.6847
CURRENT_RANDOM_PAIR_NODE2VEC_AUPR_STD = 0.0047
CURRENT_RANDOM_PAIR_NODE2VEC_AUC = 0.9399
CURRENT_RANDOM_PAIR_NODE2VEC_AUC_STD = 0.0016


# Fail immediately if the shared baseline settings are changed accidentally.
assert common.SEEDS == SEEDS
assert common.HIDDEN_DIM == 64
assert common.BATCH_SIZE == 1024
assert common.EPOCHS == 15
assert common.WEIGHT_DECAY == 1e-5
assert common.CANDIDATE_PRIORS == [0.05, 0.10, 0.15]
assert common.NODE2VEC_DIM == SVD_DIM


def split_entity_ids(n_entities: int, seed: int):
    """Split entity IDs into disjoint 70/15/15 partitions."""
    if n_entities < 3:
        raise ValueError("at least three entities are required")

    entity_ids = np.arange(n_entities, dtype=np.int64)
    train_ids, temporary_ids = train_test_split(
        entity_ids,
        train_size=common.TRAIN_FRAC,
        random_state=seed,
        shuffle=True,
    )
    val_ids, test_ids = train_test_split(
        temporary_ids,
        train_size=(
            common.VAL_FRAC / (common.VAL_FRAC + common.TEST_FRAC)
        ),
        random_state=seed,
        shuffle=True,
    )

    partitions = {
        "train": np.sort(np.asarray(train_ids, dtype=np.int64)),
        "val": np.sort(np.asarray(val_ids, dtype=np.int64)),
        "test": np.sort(np.asarray(test_ids, dtype=np.int64)),
    }

    combined = np.concatenate(list(partitions.values()))
    assert len(combined) == n_entities
    assert len(np.unique(combined)) == n_entities
    np.testing.assert_array_equal(np.sort(combined), entity_ids)

    for first, second in itertools.combinations(partitions, 2):
        assert np.intersect1d(
            partitions[first],
            partitions[second],
        ).size == 0

    return partitions


def pair_indices_for_entities(
    entity_ids: np.ndarray,
    target_entity: str,
    n_mi: int,
    n_lnc: int,
) -> np.ndarray:
    """Return all row-major pair indices belonging to target entity IDs."""
    entity_ids = np.asarray(entity_ids, dtype=np.int64).reshape(-1)

    if target_entity == "miRNA":
        if np.any(entity_ids < 0) or np.any(entity_ids >= n_mi):
            raise ValueError("miRNA entity ID outside the ML matrix")
        pair_indices = (
            entity_ids[:, None] * n_lnc
            + np.arange(n_lnc, dtype=np.int64)[None, :]
        )
    elif target_entity == "lncRNA":
        if np.any(entity_ids < 0) or np.any(entity_ids >= n_lnc):
            raise ValueError("lncRNA entity ID outside the ML matrix")
        pair_indices = (
            np.arange(n_mi, dtype=np.int64)[:, None] * n_lnc
            + entity_ids[None, :]
        )
    else:
        raise ValueError("target_entity must be 'miRNA' or 'lncRNA'")

    return pair_indices.reshape(-1)


def build_entity_cold_start_splits(
    ml: np.ndarray,
    target_entity: str,
    seed: int,
):
    """Split entities first and assign every pair by its target entity."""
    if ml.ndim != 2:
        raise ValueError("ML matrix must be two-dimensional")

    n_mi, n_lnc = ml.shape
    if target_entity == "miRNA":
        n_entities = n_mi
    elif target_entity == "lncRNA":
        n_entities = n_lnc
    else:
        raise ValueError("target_entity must be 'miRNA' or 'lncRNA'")

    entity_partitions = split_entity_ids(n_entities, seed)
    labels = ml.flatten(order="C")
    splits = {}
    all_pair_groups = []

    for stage in ("train", "val", "test"):
        stage_indices = pair_indices_for_entities(
            entity_partitions[stage],
            target_entity=target_entity,
            n_mi=n_mi,
            n_lnc=n_lnc,
        )
        stage_labels = labels[stage_indices]
        positive_indices = stage_indices[stage_labels == 1.0]
        unlabeled_indices = stage_indices[stage_labels == 0.0]

        if len(positive_indices) == 0 or len(unlabeled_indices) == 0:
            raise ValueError(
                f"{target_entity} {stage} partition must contain both "
                "positive and unlabeled pairs"
            )

        splits[f"pos_{stage}"] = positive_indices.astype(
            np.int64,
            copy=False,
        )
        splits[f"unl_{stage}"] = unlabeled_indices.astype(
            np.int64,
            copy=False,
        )
        all_pair_groups.append(stage_indices)

    combined_pairs = np.concatenate(all_pair_groups)
    assert len(combined_pairs) == ml.size
    assert len(np.unique(combined_pairs)) == ml.size
    np.testing.assert_array_equal(
        np.sort(combined_pairs),
        np.arange(ml.size, dtype=np.int64),
    )

    for first, second in itertools.combinations(splits, 2):
        assert np.intersect1d(splits[first], splits[second]).size == 0

    return splits, entity_partitions


def zero_unseen_entity_embeddings(
    mi_embeddings: np.ndarray,
    lnc_embeddings: np.ndarray,
    heldout_mi_ids: np.ndarray | None = None,
    heldout_lnc_ids: np.ndarray | None = None,
):
    """Return embeddings with held-out entity rows explicitly zeroed."""
    mi_result = np.asarray(mi_embeddings).copy()
    lnc_result = np.asarray(lnc_embeddings).copy()

    if heldout_mi_ids is not None:
        heldout_mi_ids = np.asarray(heldout_mi_ids, dtype=np.int64)
        if np.any(heldout_mi_ids < 0) or np.any(
            heldout_mi_ids >= len(mi_result)
        ):
            raise ValueError("held-out miRNA ID outside embedding matrix")
        mi_result[heldout_mi_ids] = 0.0

    if heldout_lnc_ids is not None:
        heldout_lnc_ids = np.asarray(heldout_lnc_ids, dtype=np.int64)
        if np.any(heldout_lnc_ids < 0) or np.any(
            heldout_lnc_ids >= len(lnc_result)
        ):
            raise ValueError("held-out lncRNA ID outside embedding matrix")
        lnc_result[heldout_lnc_ids] = 0.0

    return mi_result, lnc_result


def assert_cold_start_training_isolation(
    ml_train_only: np.ndarray,
    target_entity: str,
    entity_partitions,
) -> None:
    """Ensure validation/test target entities have no training edges."""
    heldout_ids = np.concatenate(
        [entity_partitions["val"], entity_partitions["test"]]
    ).astype(np.int64, copy=False)

    if target_entity == "miRNA":
        heldout_values = ml_train_only[heldout_ids, :]
    elif target_entity == "lncRNA":
        heldout_values = ml_train_only[:, heldout_ids]
    else:
        raise ValueError("target_entity must be 'miRNA' or 'lncRNA'")

    assert np.count_nonzero(heldout_values) == 0, (
        f"LEAKAGE: held-out {target_entity} has an edge in ML_train_only"
    )


def get_protocol_splits(
    ml: np.ndarray,
    protocol: str,
    seed: int,
):
    labels = ml.flatten(order="C").astype(np.float32)

    if protocol == "random_pair":
        return common.split_indices(labels, seed=seed), None
    if protocol == "mirna_cold_start":
        return build_entity_cold_start_splits(
            ml,
            target_entity="miRNA",
            seed=seed,
        )
    if protocol == "lncrna_cold_start":
        return build_entity_cold_start_splits(
            ml,
            target_entity="lncRNA",
            seed=seed,
        )

    raise ValueError(f"unknown protocol: {protocol}")


def get_heldout_entity_ids(protocol: str, entity_partitions):
    if protocol == "random_pair":
        return None, None

    heldout_ids = np.concatenate(
        [entity_partitions["val"], entity_partitions["test"]]
    ).astype(np.int64, copy=False)

    if protocol == "mirna_cold_start":
        return heldout_ids, None
    if protocol == "lncrna_cold_start":
        return None, heldout_ids

    raise ValueError(f"unknown protocol: {protocol}")


def count_split_entities(splits, n_lnc: int):
    counts = {}
    for stage in ("train", "val", "test"):
        pair_indices = np.concatenate(
            [splits[f"pos_{stage}"], splits[f"unl_{stage}"]]
        )
        counts[stage] = {
            "miRNA": len(np.unique(pair_indices // n_lnc)),
            "lncRNA": len(np.unique(pair_indices % n_lnc)),
        }
    return counts


def print_split_report(
    protocol: str,
    seed: int,
    splits,
    n_lnc: int,
) -> None:
    entity_counts = count_split_entities(splits, n_lnc)

    print("\n" + "=" * 88)
    print(f"PROTOCOL: {PROTOCOL_LABELS[protocol]} | SEED: {seed}")
    print("=" * 88)
    print("Entities represented in each pair partition:")
    for stage in ("train", "val", "test"):
        print(
            f"  {stage:<5} miRNA={entity_counts[stage]['miRNA']:<5d} "
            f"lncRNA={entity_counts[stage]['lncRNA']:<5d}"
        )

    print("Positive/unlabeled pair counts:")
    for stage in ("train", "val", "test"):
        print(
            f"  {stage:<5} positive={len(splits[f'pos_{stage}']):<8d} "
            f"unlabeled={len(splits[f'unl_{stage}']):<8d}"
        )


def train_svd_embeddings(
    ml_train_only: np.ndarray,
    heldout_mi_ids: np.ndarray | None,
    heldout_lnc_ids: np.ndarray | None,
):
    n_mi, n_lnc = ml_train_only.shape
    n_components = max(min(SVD_DIM, n_mi - 1, n_lnc - 1), 1)

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=0,
    )
    mi_embeddings = svd.fit_transform(ml_train_only)
    lnc_embeddings = svd.components_.T

    mi_embeddings, lnc_embeddings = zero_unseen_entity_embeddings(
        mi_embeddings,
        lnc_embeddings,
        heldout_mi_ids=heldout_mi_ids,
        heldout_lnc_ids=heldout_lnc_ids,
    )

    mi_embeddings = mi_embeddings.astype(np.float32, copy=False)
    lnc_embeddings = lnc_embeddings.astype(np.float32, copy=False)

    assert mi_embeddings.shape == (n_mi, n_components)
    assert lnc_embeddings.shape == (n_lnc, n_components)
    assert np.isfinite(mi_embeddings).all()
    assert np.isfinite(lnc_embeddings).all()

    if heldout_mi_ids is not None:
        assert np.count_nonzero(mi_embeddings[heldout_mi_ids]) == 0
    if heldout_lnc_ids is not None:
        assert np.count_nonzero(lnc_embeddings[heldout_lnc_ids]) == 0

    print(
        f"[SVD] miRNA embedding={mi_embeddings.shape} "
        f"lncRNA embedding={lnc_embeddings.shape}"
    )
    return mi_embeddings, lnc_embeddings


def train_node2vec_embeddings(
    adjacency,
    n_mi: int,
    n_lnc: int,
    seed: int,
    heldout_mi_ids: np.ndarray | None,
    heldout_lnc_ids: np.ndarray | None,
):
    node_embeddings = common.train_node2vec(
        adjacency,
        seed=seed,
        embedding_dim=common.NODE2VEC_DIM,
    )
    mi_embeddings = node_embeddings[:n_mi]
    lnc_embeddings = node_embeddings[n_mi : n_mi + n_lnc]

    mi_embeddings, lnc_embeddings = zero_unseen_entity_embeddings(
        mi_embeddings,
        lnc_embeddings,
        heldout_mi_ids=heldout_mi_ids,
        heldout_lnc_ids=heldout_lnc_ids,
    )

    if heldout_mi_ids is not None:
        assert np.count_nonzero(mi_embeddings[heldout_mi_ids]) == 0
        for node_id in heldout_mi_ids:
            assert len(adjacency[int(node_id)]) == 0

    if heldout_lnc_ids is not None:
        assert np.count_nonzero(lnc_embeddings[heldout_lnc_ids]) == 0
        for node_id in heldout_lnc_ids:
            assert len(adjacency[n_mi + int(node_id)]) == 0

    del node_embeddings
    return mi_embeddings, lnc_embeddings


def run_nnpu_evaluation(
    mi_embeddings: np.ndarray,
    lnc_embeddings: np.ndarray,
    splits,
    seed: int,
    representation: str,
):
    features = common.build_pair_features(mi_embeddings, lnc_embeddings)
    expected_rows = len(mi_embeddings) * len(lnc_embeddings)
    assert features.shape[0] == expected_rows

    print(
        f"[{representation}] pair feature matrix={features.shape}; "
        "PU prior selected by validation AUPR only"
    )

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
        "prior": prior,
        "val_aupr": val_aupr,
        "val_auc": val_auc,
        "test_aupr": test_aupr,
        "test_auc": test_auc,
    }

    print(
        f"[{representation} seed={seed}] "
        f"selected_prior={prior:.2f} "
        f"Validation AUPR={val_aupr:.4f} "
        f"AUC={val_auc:.4f} "
        f"Test AUPR={test_aupr:.4f} "
        f"AUC={test_auc:.4f}"
    )

    del model, features
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def run_protocol_seed(
    ml: np.ndarray,
    protocol: str,
    seed: int,
):
    common.set_seed(seed)
    n_mi, n_lnc = ml.shape

    # The split is always completed before ML_train_only or embeddings exist.
    splits, entity_partitions = get_protocol_splits(ml, protocol, seed)
    print_split_report(protocol, seed, splits, n_lnc)

    ml_train_only = common.build_ml_train_only(
        ml,
        splits["pos_train"],
        splits["pos_val"],
        splits["pos_test"],
    )

    if protocol == "mirna_cold_start":
        assert_cold_start_training_isolation(
            ml_train_only,
            target_entity="miRNA",
            entity_partitions=entity_partitions,
        )
    elif protocol == "lncrna_cold_start":
        assert_cold_start_training_isolation(
            ml_train_only,
            target_entity="lncRNA",
            entity_partitions=entity_partitions,
        )

    heldout_mi_ids, heldout_lnc_ids = get_heldout_entity_ids(
        protocol,
        entity_partitions,
    )

    if protocol != "random_pair":
        target_name = (
            "miRNA" if protocol == "mirna_cold_start" else "lncRNA"
        )
        heldout_count = (
            len(heldout_mi_ids)
            if heldout_mi_ids is not None
            else len(heldout_lnc_ids)
        )
        print(
            f"[unseen-node handling] {heldout_count} validation/test "
            f"{target_name} embeddings are explicit all-zero vectors "
            "for both SVD and Node2Vec. No held-out interactions are used."
        )

    svd_mi, svd_lnc = train_svd_embeddings(
        ml_train_only,
        heldout_mi_ids=heldout_mi_ids,
        heldout_lnc_ids=heldout_lnc_ids,
    )
    svd_result = run_nnpu_evaluation(
        svd_mi,
        svd_lnc,
        splits,
        seed,
        representation="SVD",
    )
    del svd_mi, svd_lnc

    adjacency = common.build_bipartite_adjacency(
        ml_train_only,
        splits["pos_val"],
        splits["pos_test"],
    )
    node2vec_mi, node2vec_lnc = train_node2vec_embeddings(
        adjacency,
        n_mi=n_mi,
        n_lnc=n_lnc,
        seed=seed,
        heldout_mi_ids=heldout_mi_ids,
        heldout_lnc_ids=heldout_lnc_ids,
    )
    node2vec_result = run_nnpu_evaluation(
        node2vec_mi,
        node2vec_lnc,
        splits,
        seed,
        representation="Node2Vec",
    )

    del adjacency, node2vec_mi, node2vec_lnc, ml_train_only
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "SVD": svd_result,
        "Node2Vec": node2vec_result,
    }


def metric_summary(results, metric: str):
    values = [result[metric] for result in results]
    return common.mean_std(values)


def format_summary(results, metric: str) -> str:
    mean, std = metric_summary(results, metric)
    return f"{mean:.4f} +/- {std:.4f}"


def print_final_table(all_results) -> None:
    print("\n" + "=" * 132)
    print(f"FINAL COLD-START RESULTS (mean +/- std over seeds {SEEDS})")
    print("=" * 132)
    print(
        f"{'Protocol':<22} {'Representation':<12} "
        f"{'Validation AUPR':<20} {'Validation AUC':<20} "
        f"{'Test AUPR':<20} {'Test AUC':<20}"
    )
    print("-" * 132)

    for protocol in PROTOCOLS:
        for representation in REPRESENTATIONS:
            results = all_results[protocol][representation]
            print(
                f"{PROTOCOL_LABELS[protocol]:<22} "
                f"{representation + ' + nnPU':<12} "
                f"{format_summary(results, 'val_aupr'):<20} "
                f"{format_summary(results, 'val_auc'):<20} "
                f"{format_summary(results, 'test_aupr'):<20} "
                f"{format_summary(results, 'test_auc'):<20}"
            )

    print("\nSelected priors per protocol/model (seed order 42, 123, 2026):")
    for protocol in PROTOCOLS:
        for representation in REPRESENTATIONS:
            priors = [
                result["prior"]
                for result in all_results[protocol][representation]
            ]
            print(
                f"  {PROTOCOL_LABELS[protocol]:<22} "
                f"{representation:<8}: {priors}"
            )

    print("\nCurrent random-pair Node2Vec + nnPU reference:")
    print(
        f"  Test AUPR: {CURRENT_RANDOM_PAIR_NODE2VEC_AUPR:.4f} "
        f"+/- {CURRENT_RANDOM_PAIR_NODE2VEC_AUPR_STD:.4f}"
    )
    print(
        f"  Test AUC:  {CURRENT_RANDOM_PAIR_NODE2VEC_AUC:.4f} "
        f"+/- {CURRENT_RANDOM_PAIR_NODE2VEC_AUC_STD:.4f}"
    )


def main() -> None:
    print("=" * 88)
    print("SPMLMI ML_train_only SVD/Node2Vec + nnPU Cold-Start Evaluation")
    print(f"Seeds: {SEEDS}")
    print(f"Device: {common.DEVICE}")
    print("=" * 88)
    print(
        "Unseen-node policy: validation/test target-entity embeddings are "
        "all-zero vectors for both SVD and Node2Vec."
    )
    print(
        "Validation/test interactions never enter ML_train_only, SVD, "
        "the Node2Vec graph, random walks, or embedding training."
    )

    ml = common.load_dataset(search_root=".")
    all_results = {
        protocol: {representation: [] for representation in REPRESENTATIONS}
        for protocol in PROTOCOLS
    }

    for protocol in PROTOCOLS:
        for seed in SEEDS:
            seed_results = run_protocol_seed(ml, protocol, seed)
            for representation in REPRESENTATIONS:
                all_results[protocol][representation].append(
                    seed_results[representation]
                )

    print_final_table(all_results)


if __name__ == "__main__":
    main()
