from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split


DATA_ROOT = Path("data/raw/spmlmi")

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
    print("RANDOM-NEGATIVE BASELINE")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Load data
    # ---------------------------------------------------------

    ml_path = find_file("ML_matrix.txt")
    ls_path = find_file("LS.txt")
    ms_path = find_file("MS.txt")

    print("\nLoading matrices...")

    ML = np.loadtxt(ml_path, dtype=np.float32)
    LS = np.loadtxt(ls_path, dtype=np.float32)
    MS = np.loadtxt(ms_path, dtype=np.float32)

    print("ML:", ML.shape)
    print("LS:", LS.shape)
    print("MS:", MS.shape)

    # ML shape:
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

    print("lncRNA embeddings:", lnc_embeddings.shape)

    print("\nCreating miRNA embeddings...")

    mirna_svd = TruncatedSVD(
        n_components=EMBEDDING_DIM,
        random_state=SEED
    )

    mirna_embeddings = mirna_svd.fit_transform(MS)

    print("miRNA embeddings:", mirna_embeddings.shape)

    # ---------------------------------------------------------
    # 3. Get known positives
    # ---------------------------------------------------------

    positive_pairs = np.argwhere(ML == 1)

    print("\nKnown positive interactions:")
    print(len(positive_pairs))

    # Each pair:
    # [miRNA_index, lncRNA_index]

    # ---------------------------------------------------------
    # 4. Get unlabeled pairs
    # ---------------------------------------------------------

    unlabeled_pairs = np.argwhere(ML == 0)

    print("Available unlabeled pairs:")
    print(len(unlabeled_pairs))

    # ---------------------------------------------------------
    # 5. Random negative sampling
    # ---------------------------------------------------------

    rng = np.random.default_rng(SEED)

    negative_indices = rng.choice(
        len(unlabeled_pairs),
        size=len(positive_pairs),
        replace=False
    )

    sampled_negatives = unlabeled_pairs[negative_indices]

    print("\nRandom pseudo-negatives sampled:")
    print(len(sampled_negatives))

    # ---------------------------------------------------------
    # 6. Build pair features
    # ---------------------------------------------------------

    def make_features(pairs):
        mirna_idx = pairs[:, 0]
        lnc_idx = pairs[:, 1]

        mirna_features = mirna_embeddings[mirna_idx]
        lnc_features = lnc_embeddings[lnc_idx]

        return np.concatenate(
            [mirna_features, lnc_features],
            axis=1
        )

    print("\nBuilding features...")

    X_positive = make_features(positive_pairs)
    X_negative = make_features(sampled_negatives)

    y_positive = np.ones(
        len(X_positive),
        dtype=np.int8
    )

    y_negative = np.zeros(
        len(X_negative),
        dtype=np.int8
    )

    X = np.vstack([
        X_positive,
        X_negative
    ])

    y = np.concatenate([
        y_positive,
        y_negative
    ])

    print("Feature matrix:", X.shape)
    print("Labels:", y.shape)

    # ---------------------------------------------------------
    # 7. Fixed train / validation / test split
    # ---------------------------------------------------------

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
    # 8. Train simple baseline
    # ---------------------------------------------------------

    print("\nTraining Logistic Regression...")

    model = LogisticRegression(
        max_iter=2000,
        random_state=SEED,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train
    )

    # ---------------------------------------------------------
    # 9. Evaluate
    # ---------------------------------------------------------

    def evaluate(name, X_eval, y_eval):
        probabilities = model.predict_proba(X_eval)[:, 1]

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        aupr = average_precision_score(
            y_eval,
            probabilities
        )

        auc = roc_auc_score(
            y_eval,
            probabilities
        )

        precision = precision_score(
            y_eval,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_eval,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_eval,
            predictions,
            zero_division=0
        )

        print("\n" + "=" * 70)
        print(name)
        print("=" * 70)

        print(f"AUPR      : {aupr:.4f}")
        print(f"ROC-AUC   : {auc:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"F1        : {f1:.4f}")

    evaluate(
        "VALIDATION RESULTS",
        X_val,
        y_val
    )

    evaluate(
        "TEST RESULTS",
        X_test,
        y_test
    )

    print("\nBaseline completed.")


if __name__ == "__main__":
    main()