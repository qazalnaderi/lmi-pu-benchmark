
"""Leakage audit and train-degree baselines for SPMLMI.

No neural network training.
Smoke: seed 42, Validation only.
Full: three seeds, Validation and Test.

Run from project root with PYTHONPATH=src.
"""

import argparse
from pathlib import Path

import numpy as np

from lmi_pu.benchmark_core import (
    DEFAULT_SEEDS,
    build_ml_train_only,
    build_ml_view,
    build_pair_features,
    build_similarity_views,
    load_matrices,
    split_pair_indices,
    validate_splits,
)
from lmi_pu.evaluation import evaluate_pu_scores


DATA_DIR = Path("data/raw/spmlmi/data.part1/data")
KS = (10, 50, 100, 500)


def inspect_similarity(name, s):
    diag = np.diag(s)

    offdiag_min = float("inf")
    offdiag_max = -float("inf")

    for i in range(len(s) - 1):
        part = s[i, i + 1:]
        offdiag_min = min(
            offdiag_min, float(part.min())
        )
        offdiag_max = max(
            offdiag_max, float(part.max())
        )

    symmetry_error = float(
        np.max(np.abs(s - s.T))
    )

    print(
        f"[{name}] size={s.shape}, "
        f"symmetry_max_error={symmetry_error:.3g}, "
        f"diagonal_range="
        f"({diag.min():.4g}, {diag.max():.4g}), "
        f"offdiag_range="
        f"({offdiag_min:.4g}, {offdiag_max:.4g})"
    )

    if symmetry_error > 1e-5:
        print(
            f"  WARNING: {name} "
            "is not approximately symmetric"
        )


def inspect_full_label_gip(
    name,
    similarity,
    profiles,
    seed=42,
):
    """
    Check whether a similarity matrix matches one common
    Gaussian Interaction Profile kernel computed from
    the FULL interaction matrix.

    A match is suspicious.
    A nonmatch does not prove absence of leakage.
    """

    rng = np.random.default_rng(seed)

    n = similarity.shape[0]
    count = min(2000, n * (n - 1))

    a = rng.integers(0, n, count)
    b = rng.integers(0, n - 1, count)
    b += (b >= a)

    degree = np.square(profiles).sum(axis=1)

    gamma = 1.0 / max(
        float(degree.mean()),
        1e-12,
    )

    overlap = np.einsum(
        "ij,ij->i",
        profiles[a],
        profiles[b],
    )

    squared_distance = np.maximum(
        0.0,
        degree[a] + degree[b] - 2 * overlap,
    )

    expected = np.exp(
        -gamma * squared_distance
    )

    actual = similarity[a, b]
    error = np.abs(actual - expected)

    matched = bool(
        np.allclose(
            actual,
            expected,
            atol=1e-6,
            rtol=1e-6,
        )
    )

    print(
        f"[{name}] full-ML GIP fingerprint: "
        f"exact_match={matched}, "
        f"max_abs_error={error.max():.6g}"
    )

    if matched:
        print(
            "  WARNING: similarity matches "
            "GIP calculated from FULL ML labels!"
        )
        print(
            "  Investigate upstream leakage "
            "before interpreting results."
        )
    else:
        print(
            "  A nonmatch does NOT prove "
            "absence of upstream leakage."
        )


def expected_train_ml(ml, splits):
    result = np.zeros(
        ml.shape,
        dtype=np.float64,
        order="C",
    )

    result.ravel(order="C")[
        splits["pos_train"]
    ] = 1.0

    return result


def audit_train_mask(
    ml,
    splits,
    check_fortran=False,
):
    validate_splits(ml, splits)

    expected = expected_train_ml(ml, splits)

    observed = build_ml_train_only(
        ml,
        splits,
    )

    if not np.array_equal(
        observed,
        expected,
    ):
        raise AssertionError(
            "Train-only ML differs from "
            "the independent expected mask"
        )

    flat = observed.ravel(order="C")

    assert np.count_nonzero(flat) == len(
        splits["pos_train"]
    )

    for name in (
        "pos_val",
        "pos_test",
        "unl_train",
        "unl_val",
        "unl_test",
    ):
        assert np.all(
            flat[splits[name]] == 0
        ), f"Unexpected edges in {name}"

    print(
        "[PASS] Splits: disjoint, exhaustive, "
        "correct P/U types"
    )

    print(
        "[PASS] ML view: only P_train, "
        "no P_val/P_test or U"
    )

    if check_fortran:
        observed_f = build_ml_train_only(
            np.asfortranarray(ml),
            splits,
        )

        if np.array_equal(
            observed_f,
            expected,
        ):
            print(
                "[PASS] ML mask works "
                "on Fortran-order inputs"
            )
        else:
            print(
                "[WARNING] Fortran-order ML "
                "mask construction is broken."
            )
            print(
                "  Use np.zeros("
                "ml.shape, dtype=np.float64, order='C')"
            )

    return observed


def audit_pair_features(
    ml,
    train_ml,
    splits,
    mi_sim,
    lnc_sim,
    seed,
):
    mi_ml, lnc_ml = build_ml_view(
        train_ml
    )

    X = build_pair_features(
        mi_sim,
        lnc_sim,
        mi_ml,
        lnc_ml,
    )

    n_mi, n_lnc = ml.shape

    assert X.shape[0] == ml.size

    expected_dim = (
        mi_sim.shape[1]
        + lnc_sim.shape[1]
        + mi_ml.shape[1]
        + lnc_ml.shape[1]
    )

    assert X.shape[1] == expected_dim
    assert np.isfinite(X).all()

    rng = np.random.default_rng(seed)

    checks = np.concatenate([
        rng.choice(
            splits[name],
            size=min(5, len(splits[name])),
            replace=False,
        )
        for name in (
            "pos_train",
            "pos_val",
            "pos_test",
            "unl_train",
            "unl_val",
            "unl_test",
        )
    ])

    for idx in checks:
        i, j = divmod(
            int(idx),
            n_lnc,
        )

        reference = np.concatenate(
            (
                mi_sim[i],
                mi_ml[i],
                lnc_sim[j],
                lnc_ml[j],
            )
        )

        np.testing.assert_allclose(
            X[idx],
            reference,
            atol=1e-5,
            rtol=1e-5,
        )

        assert (
            ml[i, j]
            == ml.ravel(order="C")[idx]
        )

    print(
        f"[PASS] Pair-feature C-order alignment "
        f"({len(checks)} checks; "
        f"{expected_dim} dimensions)"
    )

    del X


def train_degrees(ml, splits):
    n_mi, n_lnc = ml.shape

    positives = splits["pos_train"]

    mi_degree = np.bincount(
        positives // n_lnc,
        minlength=n_mi,
    )

    lnc_degree = np.bincount(
        positives % n_lnc,
        minlength=n_lnc,
    )

    assert (
        mi_degree.sum()
        == lnc_degree.sum()
        == len(positives)
    )

    return mi_degree, lnc_degree


def score_pairs(
    indices,
    mi_degree,
    lnc_degree,
    n_lnc,
    mode,
):
    mi_idx = indices // n_lnc
    lnc_idx = indices % n_lnc

    if mode == "mi_only":
        return mi_degree[
            mi_idx
        ].astype(np.float64)

    if mode == "lnc_only":
        return lnc_degree[
            lnc_idx
        ].astype(np.float64)

    if mode == "degree_product":
        # Smoothed degree-product score.
        return (
            (mi_degree[mi_idx] + 1).astype(
                np.float64
            )
            * (lnc_degree[lnc_idx] + 1).astype(
                np.float64
            )
        )

    raise ValueError(mode)


def eval_one(
    name,
    splits,
    mode,
    mi_deg,
    lnc_deg,
    n_lnc,
):
    p_idx = splits[f"pos_{name}"]
    u_idx = splits[f"unl_{name}"]

    p_scores = score_pairs(
        p_idx,
        mi_deg,
        lnc_deg,
        n_lnc,
        mode,
    )

    u_scores = score_pairs(
        u_idx,
        mi_deg,
        lnc_deg,
        n_lnc,
        mode,
    )

    metrics = evaluate_pu_scores(
        positive_scores=p_scores,
        unlabeled_scores=u_scores,
        ks=KS,
    )

    ranking = metrics["ranking_metrics"]
    proxy = metrics["legacy_proxy_metrics"]

    return {
        "recall_at_500": float(
            ranking["recall_at_500"]
        ),
        "mean_positive_percentile_rank": float(
            ranking[
                "mean_positive_percentile_rank"
            ]
        ),
        "proxy_aupr": float(
            proxy["proxy_aupr"]
        ),
        "proxy_auroc": float(
            proxy["proxy_auroc"]
        ),
    }


def print_metrics(
    split_name,
    mode,
    result,
):
    print(
        f"  {split_name:>4} | "
        f"{mode:<14} | "
        f"R@500="
        f"{result['recall_at_500']:.4f} | "
        f"mean_pct="
        f"{result['mean_positive_percentile_rank']:.2f} | "
        f"proxy_AP="
        f"{result['proxy_aupr']:.4f} | "
        f"proxy_AUROC="
        f"{result['proxy_auroc']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Seed 42; Validation only",
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
    )

    args = parser.parse_args()

    seeds = (
        (42,)
        if args.smoke
        else tuple(DEFAULT_SEEDS)
    )

    mode = (
        "VALIDATION ONLY"
        if args.smoke
        else "VALIDATION + TEST"
    )

    print(
        "SPMLMI leakage audit "
        "+ training-degree baselines"
    )
    print(
        f"Seeds={seeds}; mode={mode}"
    )

    ml, ls, ms = load_matrices(
        args.data_dir
    )

    print(
        f"ML={ml.shape}, "
        f"P={int(ml.sum())}, "
        f"U={int((ml == 0).sum())}"
    )

    inspect_similarity("LS", ls)
    inspect_similarity("MS", ms)

    inspect_full_label_gip(
        "LS",
        ls,
        ml.T,
    )

    inspect_full_label_gip(
        "MS",
        ms,
        ml,
    )

    print(
        "[UNRESOLVED] LS/MS provenance "
        "and RNA identifier order require "
        "source documentation."
    )

    # Similarity embeddings are shared across seeds.
    mi_sim, lnc_sim = build_similarity_views(
        ls,
        ms,
    )

    per_seed = []

    for seed in seeds:
        print("\n" + "=" * 68)
        print(f"SEED {seed}")
        print("=" * 68)

        splits = split_pair_indices(
            ml,
            seed=seed,
        )

        train_ml = audit_train_mask(
            ml,
            splits,
            check_fortran=(seed == seeds[0]),
        )

        if seed == seeds[0]:
            audit_pair_features(
                ml,
                train_ml,
                splits,
                mi_sim,
                lnc_sim,
                seed,
            )

        mi_deg, lnc_deg = train_degrees(
            ml,
            splits,
        )

        if seed == seeds[0]:
            parts = (
                ("val",)
                if args.smoke
                else ("val", "test")
            )

            for part in parts:
                n_eval = (
                    len(splits[f"pos_{part}"])
                    + len(splits[f"unl_{part}"])
                )

                prevalence = (
                    len(splits[f"pos_{part}"])
                    / n_eval
                )

                print(
                    f"  Chance expectation ({part}): "
                    f"R@500="
                    f"{min(500, n_eval) / n_eval:.4f}, "
                    f"AP~{prevalence:.4f}, "
                    f"AUROC=0.5000"
                )

        print(
            f"Train-only degrees: "
            f"miRNA=[{mi_deg.min()}, {mi_deg.max()}], "
            f"lncRNA=[{lnc_deg.min()}, {lnc_deg.max()}]"
        )

        for baseline in (
            "degree_product",
            "mi_only",
            "lnc_only",
        ):
            val_result = eval_one(
                "val",
                splits,
                baseline,
                mi_deg,
                lnc_deg,
                ml.shape[1],
            )

            print_metrics(
                "VAL",
                baseline,
                val_result,
            )

            if baseline == "degree_product":
                per_seed.append({
                    "seed": seed,
                    "val": val_result,
                })

            if not args.smoke:
                test_result = eval_one(
                    "test",
                    splits,
                    baseline,
                    mi_deg,
                    lnc_deg,
                    ml.shape[1],
                )

                print_metrics(
                    "TEST",
                    baseline,
                    test_result,
                )

                if baseline == "degree_product":
                    per_seed[-1]["test"] = test_result

    if not args.smoke:
        print("\n" + "=" * 68)
        print(
            "DEGREE-PRODUCT TEST SUMMARY "
            "(3 seeds; mean +/- population std)"
        )
        print("=" * 68)

        for key in (
            "recall_at_500",
            "mean_positive_percentile_rank",
            "proxy_aupr",
            "proxy_auroc",
        ):
            values = np.array([
                result["test"][key]
                for result in per_seed
            ], dtype=float)

            print(
                f"  {key}: "
                f"{values.mean():.4f} "
                f"+/- {values.std():.4f}"
            )

    print(
        "\nAudit is diagnostic, not proof "
        "of biological label independence."
    )

    print(
        "U remains unlabeled; "
        "AP/AUROC are proxy metrics only."
    )


if __name__ == "__main__":
    main()
