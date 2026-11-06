
"""Validation-only probe: SVD(16) reconstruction of train interactions.

Run from the project root:
    python scripts/svd_reconstruction_probe.py

No classifier training, no Test scoring, no existing results overwritten.
"""

from pathlib import Path

import numpy as np

from lmi_pu.benchmark_core import (
    DEFAULT_SEEDS,
    build_ml_train_only,
    build_ml_view,
    split_pair_indices,
)
from lmi_pu.evaluation import evaluate_pu_scores


DATA_DIR = Path("data/raw/spmlmi/data.part1/data")
KS = (10, 50, 100, 500)


def svd_pair_scores(indices, mi_embed, lnc_embed, n_lnc):
    """Compute truncated-SVD reconstruction score for each pair."""
    rows, cols = divmod(
        np.asarray(indices, dtype=np.int64),
        n_lnc,
    )

    scores = np.einsum(
        "ij,ij->i",
        mi_embed[rows],
        lnc_embed[cols],
        optimize=True,
    )

    if not np.isfinite(scores).all():
        raise ValueError("Non-finite SVD scores")

    return scores


def degree_pair_scores(indices, mi_degree, lnc_degree, n_lnc):
    rows, cols = divmod(
        np.asarray(indices, dtype=np.int64),
        n_lnc,
    )

    return (
        (mi_degree[rows] + 1.0)
        * (lnc_degree[cols] + 1.0)
    )


def validation_metrics(pos_scores, unl_scores):
    metrics = evaluate_pu_scores(
        positive_scores=pos_scores,
        unlabeled_scores=unl_scores,
        ks=KS,
    )

    ranking = metrics["ranking_metrics"]
    proxy = metrics["legacy_proxy_metrics"]

    return {
        "ap": float(proxy["proxy_aupr"]),
        "auroc": float(proxy["proxy_auroc"]),
        "r500": float(ranking["recall_at_500"]),
        "mean_pct": float(
            ranking["mean_positive_percentile_rank"]
        ),
    }


def main():
    ml_path = DATA_DIR / "ML_matrix.txt"

    if not ml_path.is_file():
        raise FileNotFoundError(
            f"Run from project root; missing {ml_path}"
        )

    ml = np.loadtxt(ml_path)

    if ml.ndim != 2 or not np.isin(ml, [0.0, 1.0]).all():
        raise ValueError("Expected binary 2D ML matrix")

    n_mi, n_lnc = ml.shape

    print(f"ML={ml.shape}; SVD rank=16")
    print("Validation only; no Test scoring.")

    results = {
        "svd16": [],
        "degree": [],
    }

    self_inclusion_gaps = []

    for seed in DEFAULT_SEEDS:
        splits = split_pair_indices(
            ml,
            seed=seed,
        )

        ml_train = build_ml_train_only(
            ml,
            splits,
        )

        assert (
            np.count_nonzero(ml_train)
            == len(splits["pos_train"])
        )

        flat = ml_train.ravel(order="C")

        assert np.count_nonzero(
            flat[splits["pos_val"]]
        ) == 0

        assert np.count_nonzero(
            flat[splits["pos_test"]]
        ) == 0

        # Exactly the same SVD(16) used in ML View.
        mi_embed, lnc_embed = build_ml_view(
            ml_train,
            embed_dim=16,
        )

        assert mi_embed.shape == (n_mi, 16)
        assert lnc_embed.shape == (n_lnc, 16)

        pos_val = splits["pos_val"]
        unl_val = splits["unl_val"]
        pos_train = splits["pos_train"]

        # Direct SVD reconstruction scores.
        svd_pos = svd_pair_scores(
            pos_val,
            mi_embed,
            lnc_embed,
            n_lnc,
        )

        svd_unl = svd_pair_scores(
            unl_val,
            mi_embed,
            lnc_embed,
            n_lnc,
        )

        svd_metrics = validation_metrics(
            svd_pos,
            svd_unl,
        )

        # Existing degree-product baseline.
        mi_degree = np.bincount(
            pos_train // n_lnc,
            minlength=n_mi,
        ).astype(float)

        lnc_degree = np.bincount(
            pos_train % n_lnc,
            minlength=n_lnc,
        ).astype(float)

        degree_metrics = validation_metrics(
            degree_pair_scores(
                pos_val,
                mi_degree,
                lnc_degree,
                n_lnc,
            ),
            degree_pair_scores(
                unl_val,
                mi_degree,
                lnc_degree,
                n_lnc,
            ),
        )

        # Diagnostic: Train positives participated in
        # constructing SVD; Validation positives did not.
        svd_train_pos = svd_pair_scores(
            pos_train,
            mi_embed,
            lnc_embed,
            n_lnc,
        )

        gap = float(
            svd_train_pos.mean()
            - svd_pos.mean()
        )

        self_inclusion_gaps.append(gap)

        results["svd16"].append(svd_metrics)
        results["degree"].append(degree_metrics)

        print(f"\nSEED {seed}")

        for name, metrics in (
            ("SVD16", svd_metrics),
            ("Degree", degree_metrics),
        ):
            print(
                f"  {name:6s} VAL | "
                f"AP={metrics['ap']:.4f} | "
                f"AUROC={metrics['auroc']:.4f} | "
                f"R@500={metrics['r500']:.4f} | "
                f"mean_pct={metrics['mean_pct']:.2f}"
            )

        print(
            "  SVD score on positive pairs: "
            f"Train mean={svd_train_pos.mean():.5f}, "
            f"Val mean={svd_pos.mean():.5f}, "
            f"gap={gap:+.5f}"
        )

    print(
        "\nVALIDATION SUMMARY "
        "(3 seeds; mean +/- population std)"
    )

    for name in ("svd16", "degree"):
        for key in (
            "ap",
            "auroc",
            "r500",
            "mean_pct",
        ):
            values = np.array([
                result[key]
                for result in results[name]
            ])

            print(
                f"  {name:6s} {key:8s}: "
                f"{values.mean():.4f} "
                f"+/- {values.std():.4f}"
            )

    gaps = np.asarray(self_inclusion_gaps)

    print(
        "  SVD train-positive minus "
        "val-positive mean raw score: "
        f"{gaps.mean():+.5f} "
        f"+/- {gaps.std():.5f}"
    )

    print(
        "\nTrain/Validation score differences "
        "are diagnostic, not proof of leakage."
    )

    print(
        "This is not a cross-fitted "
        "feature-training experiment."
    )

    print(
        "U remains unlabeled; "
        "AUPR and AUROC are proxy metrics."
    )


if __name__ == "__main__":
    main()
