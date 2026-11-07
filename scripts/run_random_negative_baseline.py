from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from lmi_pu.evaluation import evaluate_pu_scores
from lmi_pu.result_utils import save_seed_result, save_summary


DATA_ROOT = Path("data/raw/spmlmi")

# Keep Baseline-1 separate from the original Baseline-0 results.
RESULTS_DIR = Path("results/random_negative_interaction_features")
EXPERIMENT_NAME = "random_negative_interaction_features"

SEED = 42
EMBEDDING_DIM = 32


def find_file(filename: str) -> Path:
    matches = list(DATA_ROOT.rglob(filename))

    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} under {DATA_ROOT.resolve()}"
        )

    return matches[0]


def main():
    print("=" * 70)
    print("RANDOM-NEGATIVE BASELINE - INTERACTION FEATURES")
    print("Baseline-1")
    print("SVD embeddings + bilinear cross-interaction features + LR")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Load data
    # ---------------------------------------------------------

    ml_path = find_file("ML_matrix.txt")
    ls_path = find_file("LS.txt")
    ms_path = find_file("MS.txt")

    print("\nLoading matrices...")

    ML = np.loadtxt(
        ml_path,
        dtype=np.float32
    )

    LS = np.loadtxt(
        ls_path,
        dtype=np.float32
    )

    MS = np.loadtxt(
        ms_path,
        dtype=np.float32
    )

    print("ML:", ML.shape)
    print("LS:", LS.shape)
    print("MS:", MS.shape)

    # ML:
    # rows    = miRNAs
    # columns = lncRNAs

    # ---------------------------------------------------------
    # 2. Create compact RNA embeddings
    # ---------------------------------------------------------

    print("\nCreating lncRNA embeddings...")

    lnc_svd = TruncatedSVD(
        n_components=EMBEDDING_DIM,
        random_state=SEED
    )

    lnc_embeddings = lnc_svd.fit_transform(LS)

    print(
        "lncRNA embeddings:",
        lnc_embeddings.shape
    )

    print("\nCreating miRNA embeddings...")

    mirna_svd = TruncatedSVD(
        n_components=EMBEDDING_DIM,
        random_state=SEED
    )

    mirna_embeddings = mirna_svd.fit_transform(MS)

    print(
        "miRNA embeddings:",
        mirna_embeddings.shape
    )

    # ---------------------------------------------------------
    # 3. Get known positives
    # ---------------------------------------------------------

    positive_pairs = np.argwhere(
        ML == 1
    )

    print("\nKnown positive interactions:")
    print(len(positive_pairs))

    # Each pair:
    # [miRNA_index, lncRNA_index]

    # ---------------------------------------------------------
    # 4. Get unlabeled pairs
    # ---------------------------------------------------------

    unlabeled_pairs = np.argwhere(
        ML == 0
    )

    print("Available unlabeled pairs:")
    print(len(unlabeled_pairs))

    # ---------------------------------------------------------
    # 5. Random pseudo-negative sampling
    # ---------------------------------------------------------
    #
    # Sampling logic is intentionally unchanged from Baseline-0.
    #
    # The sampled pairs come from the unlabeled pool and are used
    # as pseudo-negatives for classifier training.
    #
    # They must NOT be interpreted as experimentally confirmed
    # biological negatives.

    rng = np.random.default_rng(SEED)

    negative_indices = rng.choice(
        len(unlabeled_pairs),
        size=len(positive_pairs),
        replace=False
    )

    sampled_negatives = unlabeled_pairs[
        negative_indices
    ]

    print("\nRandom pseudo-negatives sampled:")
    print(len(sampled_negatives))

    # ---------------------------------------------------------
    # 6. Build interaction-aware pair features
    # ---------------------------------------------------------
    #
    # Baseline-0:
    #
    #   miRNA embedding (32)
    #       +
    #   lncRNA embedding (32)
    #
    #   = 64 features
    #
    #
    # Baseline-1:
    #
    #   miRNA embedding (32)
    #       +
    #   lncRNA embedding (32)
    #       +
    #   full pairwise cross-interactions (32 x 32)
    #
    #   = 32 + 32 + 1024
    #   = 1088 features
    #
    #
    # We intentionally use an outer product rather than
    # element-wise multiplication.
    #
    # LS and MS are decomposed independently, so component i
    # of the miRNA latent space is not guaranteed to have the
    # same semantic meaning as component i of the lncRNA
    # latent space.
    #
    # The outer product lets the linear classifier learn a
    # general bilinear interaction between the two latent spaces.

    def make_features(pairs):
        mirna_idx = pairs[:, 0]
        lnc_idx = pairs[:, 1]

        mirna_features = mirna_embeddings[
            mirna_idx
        ]

        lnc_features = lnc_embeddings[
            lnc_idx
        ]

        # Shape:
        # (n_pairs, 32, 32)
        cross_features = np.einsum(
            "bi,bj->bij",
            mirna_features,
            lnc_features,
            optimize=True
        )

        # Shape:
        # (n_pairs, 1024)
        cross_features = cross_features.reshape(
            len(pairs),
            -1
        )

        # Final shape:
        # (n_pairs, 1088)
        return np.concatenate(
            [
                mirna_features,
                lnc_features,
                cross_features
            ],
            axis=1
        )

    print("\nBuilding interaction-aware features...")

    X_positive = make_features(
        positive_pairs
    )

    X_negative = make_features(
        sampled_negatives
    )

    y_positive = np.ones(
        len(X_positive),
        dtype=np.int8
    )

    y_negative = np.zeros(
        len(X_negative),
        dtype=np.int8
    )

    X = np.vstack(
        [
            X_positive,
            X_negative
        ]
    )

    y = np.concatenate(
        [
            y_positive,
            y_negative
        ]
    )

    print("Feature matrix:", X.shape)
    print("Labels:", y.shape)

    expected_feature_dim = (
        EMBEDDING_DIM
        + EMBEDDING_DIM
        + EMBEDDING_DIM * EMBEDDING_DIM
    )

    if X.shape[1] != expected_feature_dim:
        raise RuntimeError(
            "Unexpected feature dimension: "
            f"expected {expected_feature_dim}, "
            f"got {X.shape[1]}"
        )

    print(
        "Feature dimension:",
        expected_feature_dim
    )

    print(
        "Representation: "
        f"{EMBEDDING_DIM} miRNA + "
        f"{EMBEDDING_DIM} lncRNA + "
        f"{EMBEDDING_DIM * EMBEDDING_DIM} cross-interaction"
    )

    # ---------------------------------------------------------
    # 7. Fixed train / validation / test split
    # ---------------------------------------------------------
    #
    # IMPORTANT:
    #
    # Split logic is intentionally identical to Baseline-0.
    # This allows a controlled comparison where the primary
    # experimental change is the pair representation.

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=SEED
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=SEED
    )

    print("\nSplit:")
    print("Train:", len(y_train))
    print("Validation:", len(y_val))
    print("Test:", len(y_test))

    # ---------------------------------------------------------
    # 8. Train Logistic Regression
    # ---------------------------------------------------------
    #
    # Classifier is intentionally unchanged from Baseline-0.
    #
    # n_jobs has been removed because current sklearn versions
    # ignore it for LogisticRegression.

    print("\nTraining Logistic Regression...")

    model = LogisticRegression(
        max_iter=2000,
        random_state=SEED
    )

    model.fit(
        X_train,
        y_train
    )

    # ---------------------------------------------------------
    # 9. Evaluate
    # ---------------------------------------------------------
    #
    # Evaluation logic is intentionally unchanged from
    # Baseline-0 so that differences can be attributed mainly
    # to the improved representation.

    def evaluate_split(
        name,
        X_eval,
        y_eval
    ):
        probabilities = model.predict_proba(
            X_eval
        )[:, 1]

        positive_scores = probabilities[
            y_eval == 1
        ]

        unlabeled_scores = probabilities[
            y_eval == 0
        ]

        pu_results = evaluate_pu_scores(
            positive_scores,
            unlabeled_scores,
        )

        ranking = pu_results[
            "ranking_metrics"
        ]

        proxy = pu_results[
            "legacy_proxy_metrics"
        ]

        print("\n" + "=" * 70)
        print(name)
        print("=" * 70)

        print(
            "Held-out known positives : "
            f"{pu_results['n_positive']}"
        )

        print(
            "Held-out unlabeled cands  : "
            f"{pu_results['n_unlabeled']}"
        )

        print(
            "\n--- Known-positive ranking "
            "(primary) ---"
        )

        for k in (
            10,
            50,
            100,
            500
        ):
            key = f"recall_at_{k}"

            if key in ranking:
                print(
                    f"Recall@{k:<4}: "
                    f"{ranking[key]:.4f}"
                )

        print(
            "Mean positive percentile rank   : "
            f"{ranking['mean_positive_percentile_rank']:.4f}"
        )

        print(
            "Median positive percentile rank : "
            f"{ranking['median_positive_percentile_rank']:.4f}"
        )

        print(
            "\n--- Legacy closed-world proxy metrics "
            "(secondary) ---"
        )

        print(
            f"proxy_aupr  : "
            f"{proxy['proxy_aupr']:.4f}"
        )

        print(
            f"proxy_auroc : "
            f"{proxy['proxy_auroc']:.4f}"
        )

        print(
            f"Note: {proxy['note']}"
        )

        return pu_results

    validation_results = evaluate_split(
        "VALIDATION RESULTS",
        X_val,
        y_val
    )

    test_results = evaluate_split(
        "TEST RESULTS",
        X_test,
        y_test
    )

    # ---------------------------------------------------------
    # 10. Persist results
    # ---------------------------------------------------------

    seed_results = {
        "validation": validation_results,
        "test": test_results,
    }

    seed_file = save_seed_result(
        experiment_name=EXPERIMENT_NAME,
        seed=SEED,
        results=seed_results,
        output_dir=RESULTS_DIR,
    )

    print(
        f"\nSaved seed result to: "
        f"{seed_file}"
    )

    summary_file = save_summary(
        experiment_name=EXPERIMENT_NAME,
        all_results=[
            {
                "seed": SEED,
                **seed_results,
            }
        ],
        output_dir=RESULTS_DIR,
    )

    print(
        f"Saved summary to: "
        f"{summary_file}"
    )

    print(
        "\nBaseline-1 completed."
    )


if __name__ == "__main__":
    main()