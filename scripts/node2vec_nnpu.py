"""
Leakage-safe Node2Vec + nnPU experiment for SPMLMI.

The data is split before constructing interaction-derived features. The
bipartite graph contains only training-positive interactions from
ML_train_only. Validation and test positives never become graph edges.

Run:
    python scripts/node2vec_nnpu.py
"""

import gc
import itertools
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


SEEDS = [42, 123, 2026]

# Same per-node dimension as the ML_train_only SVD baseline.
NODE2VEC_DIM = 16
NODE2VEC_WALK_LENGTH = 20
NODE2VEC_NUM_WALKS = 10
NODE2VEC_P = 1.0
NODE2VEC_Q = 0.5
NODE2VEC_WINDOW_SIZE = 5
NODE2VEC_NEGATIVE_SAMPLES = 5
NODE2VEC_EPOCHS = 5
NODE2VEC_BATCH_SIZE = 4096
NODE2VEC_LR = 0.025

HIDDEN_DIM = 64
BATCH_SIZE = 1024
EPOCHS = 15
LR = 1e-3
WEIGHT_DECAY = 1e-5

CANDIDATE_PRIORS = [0.05, 0.10, 0.15]
NNPU_BETA = 0.0
NNPU_GAMMA = 1.0

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

assert abs(TRAIN_FRAC + VAL_FRAC + TEST_FRAC - 1.0) < 1e-9

SVD_NNPU_BASELINE_AUPR = 0.5908

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_file(
    filename: str,
    search_root: str = ".",
) -> str:
    for root, _dirs, files in os.walk(search_root):
        if filename in files:
            return os.path.join(root, filename)

    raise FileNotFoundError(
        f"Could not locate '{filename}' anywhere under "
        f"'{os.path.abspath(search_root)}'."
    )


def load_matrix(path: str) -> np.ndarray:
    try:
        return np.loadtxt(path)
    except ValueError:
        import pandas as pd

        return pd.read_csv(
            path,
            sep=r"\s+",
            header=None,
        ).values.astype(float)


def load_dataset(
    search_root: str = ".",
) -> np.ndarray:
    ml_path = find_file(
        "ML_matrix.txt",
        search_root,
    )

    print(f"[data] ML_matrix.txt -> {ml_path}")

    ml = load_matrix(ml_path)

    if ml.ndim != 2:
        raise ValueError(
            f"ML_matrix must be two-dimensional, got {ml.shape}"
        )

    unique_values = set(np.unique(ml).tolist())

    assert unique_values <= {0.0, 1.0}, (
        f"ML_matrix must be binary, found values: "
        f"{unique_values}"
    )

    n_mi, n_lnc = ml.shape

    print(f"[data] n_miRNA={n_mi}, n_lncRNA={n_lnc}")
    print(f"[data] known positives = {int(ml.sum())}")
    print(f"[data] unlabeled pairs = {int((ml == 0).sum())}")
    print(f"[data] total pairs     = {ml.size}")
    print(
        f"[data] observed positive density = "
        f"{ml.mean():.4f}"
    )

    return ml


def split_indices(
    y: np.ndarray,
    seed: int,
):
    pos_idx = np.where(y == 1.0)[0]
    unl_idx = np.where(y == 0.0)[0]

    pos_train, pos_tmp = train_test_split(
        pos_idx,
        train_size=TRAIN_FRAC,
        random_state=seed,
        shuffle=True,
    )

    pos_val, pos_test = train_test_split(
        pos_tmp,
        train_size=VAL_FRAC / (VAL_FRAC + TEST_FRAC),
        random_state=seed,
        shuffle=True,
    )

    unl_train, unl_tmp = train_test_split(
        unl_idx,
        train_size=TRAIN_FRAC,
        random_state=seed,
        shuffle=True,
    )

    unl_val, unl_test = train_test_split(
        unl_tmp,
        train_size=VAL_FRAC / (VAL_FRAC + TEST_FRAC),
        random_state=seed,
        shuffle=True,
    )

    splits = {
        "pos_train": pos_train,
        "pos_val": pos_val,
        "pos_test": pos_test,
        "unl_train": unl_train,
        "unl_val": unl_val,
        "unl_test": unl_test,
    }

    print(
        f"\n[split seed={seed}] positives: "
        f"train={len(pos_train)} "
        f"val={len(pos_val)} "
        f"test={len(pos_test)}"
    )

    print(
        f"[split seed={seed}] unlabeled : "
        f"train={len(unl_train)} "
        f"val={len(unl_val)} "
        f"test={len(unl_test)}"
    )

    for name, group in splits.items():
        assert len(group) == len(np.unique(group)), (
            f"duplicate indices found inside {name}"
        )

    for first, second in itertools.combinations(
        splits,
        2,
    ):
        overlap = np.intersect1d(
            splits[first],
            splits[second],
        )

        assert overlap.size == 0, (
            f"leakage detected between {first} and "
            f"{second} (seed={seed})"
        )

    return splits


def build_ml_train_only(
    ml: np.ndarray,
    pos_train_idx: np.ndarray,
    pos_val_idx: np.ndarray,
    pos_test_idx: np.ndarray,
) -> np.ndarray:
    n_mi, n_lnc = ml.shape

    ml_train_only = np.zeros_like(
        ml,
        dtype=np.float64,
    )

    rows, cols = np.unravel_index(
        pos_train_idx,
        (n_mi, n_lnc),
    )

    ml_train_only[rows, cols] = 1.0

    flat = ml_train_only.flatten(order="C")

    assert np.count_nonzero(flat) == len(pos_train_idx), (
        "ML_train_only must contain exactly the "
        "training positives"
    )

    assert flat[pos_train_idx].sum() == len(
        pos_train_idx
    ), (
        "not all training positives were written into "
        "ML_train_only"
    )

    assert flat[pos_val_idx].sum() == 0, (
        "LEAKAGE: a validation positive is present in "
        "ML_train_only"
    )

    assert flat[pos_test_idx].sum() == 0, (
        "LEAKAGE: a test positive is present in "
        "ML_train_only"
    )

    print(
        f"[train-only ML] positives={len(pos_train_idx)} "
        f"density={ml_train_only.mean():.5f}; "
        f"validation/test positives confirmed absent"
    )

    return ml_train_only


def build_bipartite_adjacency(
    ml_train_only: np.ndarray,
    pos_val_idx: np.ndarray,
    pos_test_idx: np.ndarray,
):
    n_mi, n_lnc = ml_train_only.shape
    flat = ml_train_only.flatten(order="C")

    assert flat[pos_val_idx].sum() == 0, (
        "LEAKAGE: validation positive found before "
        "graph construction"
    )

    assert flat[pos_test_idx].sum() == 0, (
        "LEAKAGE: test positive found before "
        "graph construction"
    )

    train_rows, train_cols = np.where(
        ml_train_only == 1.0
    )

    n_edges = len(train_rows)
    n_nodes = n_mi + n_lnc

    adjacency_lists = [
        [] for _ in range(n_nodes)
    ]

    for mi_idx, lnc_idx in zip(
        train_rows,
        train_cols,
    ):
        mi_node = int(mi_idx)
        lnc_node = n_mi + int(lnc_idx)

        adjacency_lists[mi_node].append(lnc_node)
        adjacency_lists[lnc_node].append(mi_node)

    adjacency = [
        np.asarray(
            sorted(neighbors),
            dtype=np.int64,
        )
        for neighbors in adjacency_lists
    ]

    assert (
        sum(len(neighbors) for neighbors in adjacency)
        == 2 * n_edges
    )

    assert n_edges == int(
        np.count_nonzero(ml_train_only)
    )

    for mi_node in range(n_mi):
        assert np.all(
            adjacency[mi_node] >= n_mi
        ), "invalid miRNA-to-miRNA graph edge"

    for lnc_node in range(n_mi, n_nodes):
        assert np.all(
            adjacency[lnc_node] < n_mi
        ), "invalid lncRNA-to-lncRNA graph edge"

    isolated_nodes = sum(
        len(neighbors) == 0
        for neighbors in adjacency
    )

    print(
        f"[graph] nodes={n_nodes} "
        f"(miRNA={n_mi}, lncRNA={n_lnc}) "
        f"edges={n_edges} "
        f"isolated_nodes={isolated_nodes}"
    )

    print(
        "[graph] every edge comes from an "
        "ML_train_only training positive"
    )

    return adjacency


def generate_node2vec_walks(
    adjacency,
    seed: int,
    num_walks: int = NODE2VEC_NUM_WALKS,
    walk_length: int = NODE2VEC_WALK_LENGTH,
    p: float = NODE2VEC_P,
    q: float = NODE2VEC_Q,
):
    if num_walks <= 0:
        raise ValueError(
            "num_walks must be positive"
        )

    if walk_length <= 0:
        raise ValueError(
            "walk_length must be positive"
        )

    if p <= 0 or q <= 0:
        raise ValueError(
            "Node2Vec p and q must be positive"
        )

    rng = np.random.default_rng(seed)

    n_nodes = len(adjacency)

    node_ids = np.arange(
        n_nodes,
        dtype=np.int64,
    )

    neighbor_sets = [
        set(neighbors.tolist())
        for neighbors in adjacency
    ]

    walks = []

    for _ in range(num_walks):
        for start_node in rng.permutation(node_ids):
            walk = [int(start_node)]

            while len(walk) < walk_length:
                current_node = walk[-1]
                neighbors = adjacency[current_node]

                if len(neighbors) == 0:
                    break

                if len(walk) == 1:
                    next_node = int(
                        rng.choice(neighbors)
                    )
                else:
                    previous_node = walk[-2]

                    transition_weights = np.empty(
                        len(neighbors),
                        dtype=np.float64,
                    )

                    for index, candidate in enumerate(
                        neighbors
                    ):
                        candidate = int(candidate)

                        if candidate == previous_node:
                            transition_weights[index] = (
                                1.0 / p
                            )
                        elif (
                            candidate
                            in neighbor_sets[previous_node]
                        ):
                            transition_weights[index] = 1.0
                        else:
                            transition_weights[index] = (
                                1.0 / q
                            )

                    probabilities = (
                        transition_weights
                        / transition_weights.sum()
                    )

                    next_node = int(
                        rng.choice(
                            neighbors,
                            p=probabilities,
                        )
                    )

                walk.append(next_node)

            walks.append(walk)

    for walk in walks:
        for source, target in zip(
            walk,
            walk[1:],
        ):
            assert target in neighbor_sets[source], (
                "random walk traversed an edge absent "
                "from the training graph"
            )

    print(
        f"[Node2Vec] generated {len(walks)} walks "
        f"(length={walk_length}, "
        f"walks_per_node={num_walks}, "
        f"p={p}, q={q})"
    )

    return walks


def walks_to_skipgram_pairs(
    walks,
    window_size: int,
):
    if window_size <= 0:
        raise ValueError(
            "window_size must be positive"
        )

    total_pairs = 0

    for walk in walks:
        walk_length = len(walk)

        total_pairs += 2 * sum(
            walk_length - distance
            for distance in range(
                1,
                min(
                    window_size,
                    walk_length - 1,
                ) + 1,
            )
        )

    if total_pairs == 0:
        raise ValueError(
            "The training graph produced no "
            "Node2Vec context pairs"
        )

    centers = np.empty(
        total_pairs,
        dtype=np.int64,
    )

    contexts = np.empty(
        total_pairs,
        dtype=np.int64,
    )

    cursor = 0

    for walk in walks:
        nodes = np.asarray(
            walk,
            dtype=np.int64,
        )

        max_distance = min(
            window_size,
            len(nodes) - 1,
        )

        for distance in range(
            1,
            max_distance + 1,
        ):
            count = len(nodes) - distance

            centers[
                cursor:cursor + count
            ] = nodes[:-distance]

            contexts[
                cursor:cursor + count
            ] = nodes[distance:]

            cursor += count

            centers[
                cursor:cursor + count
            ] = nodes[distance:]

            contexts[
                cursor:cursor + count
            ] = nodes[:-distance]

            cursor += count

    assert cursor == total_pairs

    print(
        f"[Node2Vec] skip-gram positive pairs="
        f"{total_pairs}"
    )

    return centers, contexts


class SkipGramNegativeSampling(nn.Module):
    def __init__(
        self,
        n_nodes: int,
        embedding_dim: int,
    ):
        super().__init__()

        self.input_embeddings = nn.Embedding(
            n_nodes,
            embedding_dim,
            sparse=True,
        )

        self.output_embeddings = nn.Embedding(
            n_nodes,
            embedding_dim,
            sparse=True,
        )

        bound = 0.5 / embedding_dim

        nn.init.uniform_(
            self.input_embeddings.weight,
            -bound,
            bound,
        )

        nn.init.zeros_(
            self.output_embeddings.weight
        )

    def forward(
        self,
        centers,
        contexts,
        negative_nodes,
    ):
        center_vectors = self.input_embeddings(
            centers
        )

        context_vectors = self.output_embeddings(
            contexts
        )

        positive_scores = (
            center_vectors * context_vectors
        ).sum(dim=1)

        negative_vectors = self.output_embeddings(
            negative_nodes
        )

        negative_scores = torch.bmm(
            negative_vectors,
            center_vectors.unsqueeze(2),
        ).squeeze(2)

        positive_term = F.logsigmoid(
            positive_scores
        )

        negative_term = F.logsigmoid(
            -negative_scores
        ).sum(dim=1)

        return -(
            positive_term + negative_term
        ).mean()


def train_node2vec(
    adjacency,
    seed: int,
    embedding_dim: int = NODE2VEC_DIM,
):
    set_seed(seed)

    walks = generate_node2vec_walks(
        adjacency,
        seed=seed,
        num_walks=NODE2VEC_NUM_WALKS,
        walk_length=NODE2VEC_WALK_LENGTH,
        p=NODE2VEC_P,
        q=NODE2VEC_Q,
    )

    centers, contexts = walks_to_skipgram_pairs(
        walks,
        window_size=NODE2VEC_WINDOW_SIZE,
    )

    del walks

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
            f"[Node2Vec] epoch "
            f"{epoch:2d}/{NODE2VEC_EPOCHS} "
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

    # Isolated nodes have no graph context.
    embeddings[degrees == 0] = 0.0

    assert embeddings.shape == (
        n_nodes,
        embedding_dim,
    )

    assert np.isfinite(embeddings).all()

    del model
    del pair_loader
    del pair_dataset
    del center_tensor
    del context_tensor
    del centers
    del contexts

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return embeddings


def build_pair_features(
    mi_embeddings: np.ndarray,
    lnc_embeddings: np.ndarray,
) -> np.ndarray:
    mi_repeated = np.repeat(
        mi_embeddings,
        len(lnc_embeddings),
        axis=0,
    )

    lnc_tiled = np.tile(
        lnc_embeddings,
        (len(mi_embeddings), 1),
    )

    features = np.concatenate(
        [
            mi_repeated,
            lnc_tiled,
        ],
        axis=1,
    )

    return features.astype(
        np.float32,
        copy=False,
    )


class PairClassifier(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: int = HIDDEN_DIM,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def make_model(
    in_dim: int,
    seed: int,
) -> PairClassifier:
    set_seed(seed)

    return PairClassifier(
        in_dim=in_dim
    ).to(DEVICE)


@torch.no_grad()
def predict_proba(
    model: nn.Module,
    features: np.ndarray,
    batch_size: int = 4096,
) -> np.ndarray:
    model.eval()

    probabilities = []
    feature_tensor = torch.from_numpy(features)

    for start in range(
        0,
        len(feature_tensor),
        batch_size,
    ):
        batch = feature_tensor[
            start:start + batch_size
        ].to(DEVICE)

        logits = model(batch)

        probabilities.append(
            torch.sigmoid(logits)
            .cpu()
            .numpy()
        )

    return np.concatenate(probabilities)


def evaluate(
    model: nn.Module,
    positive_features: np.ndarray,
    unlabeled_features: np.ndarray,
):
    features = np.concatenate(
        [
            positive_features,
            unlabeled_features,
        ],
        axis=0,
    )

    labels = np.concatenate(
        [
            np.ones(len(positive_features)),
            np.zeros(len(unlabeled_features)),
        ]
    )

    probabilities = predict_proba(
        model,
        features,
    )

    return (
        average_precision_score(
            labels,
            probabilities,
        ),
        roc_auc_score(
            labels,
            probabilities,
        ),
    )


def nnpu_loss(
    pos_logits,
    unl_logits,
    prior,
    beta=NNPU_BETA,
    gamma=NNPU_GAMMA,
):
    loss_pos_as_pos = F.softplus(
        -pos_logits
    )

    loss_pos_as_neg = F.softplus(
        pos_logits
    )

    loss_unl_as_neg = F.softplus(
        unl_logits
    )

    positive_risk = (
        prior * loss_pos_as_pos.mean()
    )

    positive_as_negative_risk = (
        prior * loss_pos_as_neg.mean()
    )

    unlabeled_as_negative_risk = (
        loss_unl_as_neg.mean()
    )

    negative_risk = (
        unlabeled_as_negative_risk
        - positive_as_negative_risk
    )

    if negative_risk.item() < -beta:
        loss = -gamma * negative_risk

        reported_loss = (
            positive_risk - beta
        ).item()
    else:
        loss = (
            positive_risk + negative_risk
        )

        reported_loss = loss.item()

    return loss, reported_loss


def train_nnpu_single(
    features: np.ndarray,
    splits,
    prior: float,
    seed: int,
    epochs: int = EPOCHS,
):
    positive_train = features[
        splits["pos_train"]
    ]

    unlabeled_train = features[
        splits["unl_train"]
    ]

    positive_val = features[
        splits["pos_val"]
    ]

    unlabeled_val = features[
        splits["unl_val"]
    ]

    model = make_model(
        in_dim=features.shape[1],
        seed=seed,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    positive_dataset = TensorDataset(
        torch.from_numpy(positive_train)
    )

    unlabeled_dataset = TensorDataset(
        torch.from_numpy(unlabeled_train)
    )

    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(
            seed
        ),
    )

    positive_loader = DataLoader(
        positive_dataset,
        batch_size=max(
            1,
            min(
                len(positive_dataset),
                BATCH_SIZE,
            ),
        ),
        shuffle=True,
        generator=torch.Generator().manual_seed(
            seed + 1
        ),
    )

    best_val_aupr = -1.0
    best_state = None

    for epoch in range(
        1,
        epochs + 1,
    ):
        model.train()

        positive_iterator = itertools.cycle(
            positive_loader
        )

        total_loss = 0.0
        num_batches = 0

        for (
            unlabeled_batch,
        ) in unlabeled_loader:
            (
                positive_batch,
            ) = next(positive_iterator)

            unlabeled_batch = (
                unlabeled_batch.to(DEVICE)
            )

            positive_batch = (
                positive_batch.to(DEVICE)
            )

            optimizer.zero_grad()

            loss, reported_loss = nnpu_loss(
                model(positive_batch),
                model(unlabeled_batch),
                prior,
            )

            loss.backward()
            optimizer.step()

            total_loss += reported_loss
            num_batches += 1

        total_loss /= max(
            1,
            num_batches,
        )

        val_aupr, val_auc = evaluate(
            model,
            positive_val,
            unlabeled_val,
        )

        if val_aupr > best_val_aupr:
            best_val_aupr = val_aupr

            best_state = {
                name: value.detach().clone()
                for name, value
                in model.state_dict().items()
            }

        if (
            epoch == 1
            or epoch % 5 == 0
            or epoch == epochs
        ):
            print(
                f"    [nnPU prior={prior:.2f}] "
                f"epoch {epoch:3d} "
                f"| pu_risk={total_loss:.4f} "
                f"| val_AUPR={val_aupr:.4f} "
                f"| val_AUC={val_auc:.4f}"
            )

    assert best_state is not None

    model.load_state_dict(best_state)

    final_val_aupr, final_val_auc = evaluate(
        model,
        positive_val,
        unlabeled_val,
    )

    return (
        model,
        final_val_aupr,
        final_val_auc,
    )


def run_nnpu(
    features: np.ndarray,
    splits,
    seed: int,
):
    print(
        f"\n[nnPU seed={seed}] sweeping priors "
        f"{CANDIDATE_PRIORS} "
        f"(validation AUPR selection)"
    )

    results = {}

    for prior in CANDIDATE_PRIORS:
        model, val_aupr, val_auc = (
            train_nnpu_single(
                features,
                splits,
                prior,
                seed,
            )
        )

        results[prior] = {
            "model": model,
            "val_aupr": val_aupr,
            "val_auc": val_auc,
        }

    best_prior = max(
        results,
        key=lambda prior: (
            results[prior]["val_aupr"]
        ),
    )

    for prior in CANDIDATE_PRIORS:
        result = results[prior]

        marker = (
            "  <-- selected"
            if prior == best_prior
            else ""
        )

        print(
            f"    prior={prior:.2f} "
            f"| val_AUPR={result['val_aupr']:.4f} "
            f"| val_AUC={result['val_auc']:.4f}"
            f"{marker}"
        )

    selected = results[best_prior]

    return (
        selected["model"],
        best_prior,
        selected["val_aupr"],
        selected["val_auc"],
    )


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

    # Split before constructing any interaction features.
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

    node_embeddings = train_node2vec(
        adjacency,
        seed=seed,
        embedding_dim=NODE2VEC_DIM,
    )

    del adjacency

    mi_embeddings = node_embeddings[:n_mi]

    lnc_embeddings = node_embeddings[
        n_mi:n_mi + n_lnc
    ]

    assert mi_embeddings.shape == (
        n_mi,
        NODE2VEC_DIM,
    )

    assert lnc_embeddings.shape == (
        n_lnc,
        NODE2VEC_DIM,
    )

    features = build_pair_features(
        mi_embeddings,
        lnc_embeddings,
    )

    assert features.shape == (
        n_mi * n_lnc,
        2 * NODE2VEC_DIM,
    )

    print(
        f"[features] Node2Vec pair feature matrix: "
        f"{features.shape}"
    )

    model, prior, val_aupr, val_auc = run_nnpu(
        features,
        splits,
        seed,
    )

    test_aupr, test_auc = evaluate(
        model,
        features[splits["pos_test"]],
        features[splits["unl_test"]],
    )

    print(
        f"\n[seed={seed}] Node2Vec + nnPU "
        f"| prior={prior:.2f} "
        f"| val_AUPR={val_aupr:.4f} "
        f"val_AUC={val_auc:.4f} "
        f"| test_AUPR={test_aupr:.4f} "
        f"test_AUC={test_auc:.4f}"
    )

    result = {
        "prior": prior,
        "val_aupr": val_aupr,
        "val_auc": val_auc,
        "test_aupr": test_aupr,
        "test_auc": test_auc,
    }

    del model
    del features
    del node_embeddings

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def mean_std(values):
    values = np.asarray(
        values,
        dtype=float,
    )

    return (
        values.mean(),
        values.std(),
    )


def main() -> None:
    print("=" * 72)
    print("ML_train_only Bipartite Node2Vec + nnPU")
    print("SPMLMI lncRNA-miRNA Interaction Prediction")
    print(f"Seeds: {SEEDS}")
    print(f"Device: {DEVICE}")
    print("=" * 72)

    ml = load_dataset(
        search_root="."
    )

    results = [
        run_one_seed(
            ml,
            seed,
        )
        for seed in SEEDS
    ]

    test_aupr = [
        result["test_aupr"]
        for result in results
    ]

    test_auc = [
        result["test_auc"]
        for result in results
    ]

    priors = [
        result["prior"]
        for result in results
    ]

    aupr_mean, aupr_std = mean_std(
        test_aupr
    )

    auc_mean, auc_std = mean_std(
        test_auc
    )

    print("\n" + "=" * 72)
    print(
        f"FINAL RESULTS "
        f"(mean +/- std over seeds {SEEDS})"
    )
    print("=" * 72)

    print(
        f"\nNode2Vec + nnPU "
        f"(selected priors per seed: {priors})"
    )

    print(
        f"  Test AUPR: "
        f"{aupr_mean:.4f} +/- {aupr_std:.4f}"
    )

    print(
        f"  Test AUC:  "
        f"{auc_mean:.4f} +/- {auc_std:.4f}"
    )

    print(
        "\nComparison with "
        "ML_train_only SVD + nnPU baseline"
    )

    print(
        f"  Baseline Test AUPR: "
        f"{SVD_NNPU_BASELINE_AUPR:.4f}"
    )

    print(
        f"  Difference in mean Test AUPR "
        f"(Node2Vec - SVD): "
        f"{aupr_mean - SVD_NNPU_BASELINE_AUPR:+.4f}"
    )


if __name__ == "__main__":
    main()