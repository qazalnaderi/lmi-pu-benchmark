
"""Controlled Hard Negative Mining for the SPMLMI PU benchmark.

Stage 1: Train an nnPU scorer using P_train and all U_train.
Stage 2: Mine hard negatives from U_train only, then train fresh MLPs.

All final classifiers have the same architecture, features, optimizer,
batch size, epochs, and optimizer-step budget as controlled RN.

The extra nnPU scoring stage and reduced unique-U coverage are
methodological differences and must be reported.
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from lmi_pu.benchmark_core import (
    DEFAULT_SEEDS,
    build_ml_train_only,
    build_ml_view,
    build_pair_features,
    build_similarity_views,
    load_matrices,
    make_model,
    set_seed,
    split_pair_indices,
)
from lmi_pu.evaluation import evaluate_pu_scores
from lmi_pu.pu_loss import nnpu_risk
from lmi_pu.result_utils import save_seed_result, save_summary


DATA_DIR = Path("data/raw/spmlmi/data.part1/data")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 1024
EPOCHS = 15
LR = 1e-3
WEIGHT_DECAY = 1e-5

NNPU_PRIOR = 0.05
RATIOS = (1, 2, 5)
STRATEGIES = ("high_score", "uncertainty")
KS = (10, 50, 100, 500)


def make_loader(X, indices, seed):
    dataset = TensorDataset(
        torch.from_numpy(X[indices])
    )

    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )


@torch.no_grad()
def predict_logits(model, X, batch_size=4096):
    model.eval()
    outputs = []

    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(
            X[start:start + batch_size]
        ).to(DEVICE)

        outputs.append(
            model(xb).detach().cpu().numpy().reshape(-1)
        )

    return np.concatenate(outputs)


def validation_nnpu_risk(model, X_pos, X_unl, prior):
    """
    Correct non-negative PU risk for checkpoint selection.

    This is NOT the corrective training objective.
    """

    p = torch.from_numpy(
        predict_logits(model, X_pos)
    )

    u = torch.from_numpy(
        predict_logits(model, X_unl)
    )

    positive_risk = (
        prior * F.softplus(-p).mean()
    )

    negative_risk = (
        F.softplus(u).mean()
        - prior * F.softplus(p).mean()
    )

    risk = (
        positive_risk
        + negative_risk.clamp_min(0.0)
    )

    return float(risk.item())


def validation_bce(model, X_pos, X_unl):
    """Balanced BCE, consistent with controlled RN."""

    p = torch.from_numpy(
        predict_logits(model, X_pos)
    )

    u = torch.from_numpy(
        predict_logits(model, X_unl)
    )

    loss = (
        0.5 * F.softplus(-p).mean()
        + 0.5 * F.softplus(u).mean()
    )

    return float(loss.item())


def evaluate(model, X_pos, X_unl):
    p_logits = predict_logits(model, X_pos)
    u_logits = predict_logits(model, X_unl)

    p_scores = torch.sigmoid(
        torch.from_numpy(p_logits)
    ).numpy()

    u_scores = torch.sigmoid(
        torch.from_numpy(u_logits)
    ).numpy()

    return evaluate_pu_scores(
        positive_scores=p_scores,
        unlabeled_scores=u_scores,
        ks=KS,
    )


def train_nnpu_stage(
    X,
    splits,
    seed,
    epochs,
    prior,
):
    """Train initial nnPU model using all training U."""

    set_seed(seed)

    model = make_model(
        in_dim=X.shape[1],
        seed=seed,
        device=DEVICE,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    pos_loader = make_loader(
        X,
        splits["pos_train"],
        seed + 1,
    )

    unl_loader = make_loader(
        X,
        splits["unl_train"],
        seed,
    )

    X_pos_val = X[splits["pos_val"]]
    X_unl_val = X[splits["unl_val"]]

    best_risk = float("inf")
    best_state = None
    best_epoch = None

    for epoch in range(1, epochs + 1):
        model.train()

        # Matches the existing controlled nnPU sampling policy.
        pos_iter = itertools.cycle(pos_loader)

        train_loss_sum = 0.0
        corrected_batches = 0
        n_steps = 0

        for (unl_xb,) in unl_loader:
            (pos_xb,) = next(pos_iter)

            pos_xb = pos_xb.to(DEVICE)
            unl_xb = unl_xb.to(DEVICE)

            optimizer.zero_grad()

            pos_logits = model(pos_xb)
            unl_logits = model(unl_xb)

            objective, negative_risk = nnpu_risk(
                pos_logits,
                unl_logits,
                class_prior=prior,
                beta=0.0,
                gamma=1.0,
            )

            objective.backward()
            optimizer.step()

            train_loss_sum += float(
                objective.detach().item()
            )

            corrected_batches += int(
                negative_risk.item() < 0.0
            )

            n_steps += 1

        val_risk = validation_nnpu_risk(
            model,
            X_pos_val,
            X_unl_val,
            prior,
        )

        if val_risk < best_risk:
            best_risk = val_risk
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        if (
            epoch == 1
            or epoch % 5 == 0
            or epoch == epochs
        ):
            print(
                f"    [stage1 nnPU] "
                f"epoch {epoch:2d}/{epochs} | "
                f"train_objective="
                f"{train_loss_sum / n_steps:.5f} | "
                f"val_nnPU_risk={val_risk:.5f} | "
                f"correction="
                f"{corrected_batches / n_steps:.1%}"
            )

    model.load_state_dict(best_state)

    print(
        f"    [stage1 nnPU] "
        f"selected epoch={best_epoch}, "
        f"val_risk={best_risk:.5f}"
    )

    return model, best_risk, best_epoch


def train_hard_stage(
    X,
    splits,
    hard_indices,
    seed,
    epochs,
    steps_per_epoch,
    tag,
):
    """
    Train a fresh model with balanced P/hard-U BCE.

    Number of optimizer steps matches controlled RN.
    Selected U instances are repeated when the pool is small.
    """

    set_seed(seed)

    model = make_model(
        in_dim=X.shape[1],
        seed=seed,
        device=DEVICE,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    pos_loader = make_loader(
        X,
        splits["pos_train"],
        seed + 1,
    )

    hard_loader = make_loader(
        X,
        hard_indices,
        seed,
    )

    X_pos_val = X[splits["pos_val"]]
    X_unl_val = X[splits["unl_val"]]

    best_val_bce = float("inf")
    best_state = None
    best_epoch = None

    for epoch in range(1, epochs + 1):
        model.train()

        # Same within-epoch cycling as controlled RN/ReliableNeg.
        pos_iter = itertools.cycle(pos_loader)
        hard_iter = itertools.cycle(hard_loader)

        train_loss_sum = 0.0

        for _ in range(steps_per_epoch):
            (pos_xb,) = next(pos_iter)
            (hard_xb,) = next(hard_iter)

            pos_xb = pos_xb.to(DEVICE)
            hard_xb = hard_xb.to(DEVICE)

            optimizer.zero_grad()

            pos_logits = model(pos_xb)
            hard_logits = model(hard_xb)

            loss = (
                0.5 * F.softplus(-pos_logits).mean()
                + 0.5 * F.softplus(hard_logits).mean()
            )

            loss.backward()
            optimizer.step()

            train_loss_sum += float(
                loss.detach().item()
            )

        val_bce = validation_bce(
            model,
            X_pos_val,
            X_unl_val,
        )

        if val_bce < best_val_bce:
            best_val_bce = val_bce
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        if (
            epoch == 1
            or epoch % 5 == 0
            or epoch == epochs
        ):
            print(
                f"    [{tag}] "
                f"epoch {epoch:2d}/{epochs} | "
                f"train_BCE="
                f"{train_loss_sum / steps_per_epoch:.5f} | "
                f"val_BCE={val_bce:.5f}"
            )

    model.load_state_dict(best_state)

    print(
        f"    [{tag}] selected epoch={best_epoch}, "
        f"val_BCE={best_val_bce:.5f}"
    )

    return model, best_val_bce, best_epoch


def mine_indices(
    unl_idx,
    unl_logits,
    strategy,
    n_select,
):
    """Select hard negatives strictly from U_train."""

    if strategy == "high_score":
        # Highest predicted positive score first.
        order = np.argsort(
            -unl_logits,
            kind="stable",
        )

    elif strategy == "uncertainty":
        # Near logit=0 is equivalent to probability near 0.5.
        order = np.argsort(
            np.abs(unl_logits),
            kind="stable",
        )

    else:
        raise ValueError(
            f"Unknown hard-negative strategy: {strategy}"
        )

    return unl_idx[order[:n_select]]


def run_seed(
    ml,
    mi_sim,
    lnc_sim,
    seed,
    epochs,
    strategies,
    ratios,
    test_enabled,
):
    print("\n" + "=" * 62)
    print(
        f"SEED {seed} | epochs={epochs} | device={DEVICE}"
    )
    print("=" * 62)

    set_seed(seed)

    splits = split_pair_indices(
        ml,
        seed=seed,
    )

    train_ml = build_ml_train_only(
        ml,
        splits,
    )

    mi_ml, lnc_ml = build_ml_view(train_ml)

    X = build_pair_features(
        mi_sim,
        lnc_sim,
        mi_ml,
        lnc_ml,
    )

    assert X.shape == (ml.size, 96), X.shape

    pos_idx = splits["pos_train"]
    unl_idx = splits["unl_train"]

    steps_per_epoch = (
        len(unl_idx) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    print(
        f"  Train P={len(pos_idx)}, "
        f"U={len(unl_idx)}, "
        f"steps/epoch={steps_per_epoch}, "
        f"features={X.shape[1]}"
    )

    # --------------------------------------------------
    # Stage 1: nnPU scorer
    # --------------------------------------------------

    print("  Stage 1: train nnPU scorer on all U_train")

    scorer, stage1_risk, stage1_epoch = train_nnpu_stage(
        X,
        splits,
        seed,
        epochs,
        NNPU_PRIOR,
    )

    stage1_val_metrics = evaluate(
        scorer,
        X[splits["pos_val"]],
        X[splits["unl_val"]],
    )

    print(
        "  Stage 1 validation proxy_AUPR="
        f"{stage1_val_metrics['legacy_proxy_metrics']['proxy_aupr']:.4f}"
    )

    unl_logits = predict_logits(
        scorer,
        X[unl_idx],
    )

    assert np.isfinite(unl_logits).all()

    del scorer

    # --------------------------------------------------
    # Stage 2: mine candidates and train fresh models
    # --------------------------------------------------

    candidates = {}

    for strategy in strategies:
        for ratio in ratios:
            n_select = min(
                len(unl_idx),
                ratio * len(pos_idx),
            )

            hard_idx = mine_indices(
                unl_idx,
                unl_logits,
                strategy,
                n_select,
            )

            # Mining must use training U only.
            assert len(hard_idx) == n_select
            assert np.unique(hard_idx).size == n_select
            assert np.isin(hard_idx, unl_idx).all()

            assert np.intersect1d(
                hard_idx,
                splits["unl_val"],
            ).size == 0

            assert np.intersect1d(
                hard_idx,
                splits["unl_test"],
            ).size == 0

            assert np.intersect1d(
                hard_idx,
                splits["pos_train"],
            ).size == 0

            tag = f"stage2 {strategy} {ratio}x"

            print(
                f"  {tag}: "
                f"selected U={n_select}"
            )

            model, val_bce, best_epoch = train_hard_stage(
                X,
                splits,
                hard_idx,
                seed,
                epochs,
                steps_per_epoch,
                tag,
            )

            candidates[(strategy, ratio)] = {
                "model": model,
                "val_bce": val_bce,
                "selected_epoch": best_epoch,
                "n_selected": n_select,
            }

    # --------------------------------------------------
    # Select using Validation only
    # --------------------------------------------------

    best_key = min(
        candidates,
        key=lambda key: candidates[key]["val_bce"],
    )

    winner = candidates[best_key]
    selected_strategy, selected_ratio = best_key

    model = winner["model"]

    print(
        f"  Selected strategy={selected_strategy}, "
        f"ratio={selected_ratio}x, "
        f"val_BCE={winner['val_bce']:.5f}"
    )

    val_metrics = evaluate(
        model,
        X[splits["pos_val"]],
        X[splits["unl_val"]],
    )

    result = {
        "selected_strategy": selected_strategy,
        "selected_ratio": selected_ratio,
        "n_selected": winner["n_selected"],
        "stage1_val_nnpu_risk": stage1_risk,
        "stage1_checkpoint_epoch": stage1_epoch,
        "stage1_val_metrics": stage1_val_metrics,
        "stage2_val_bce": winner["val_bce"],
        "stage2_checkpoint_epoch": winner["selected_epoch"],
        "val_metrics": val_metrics,
    }

    # Test is not touched during the smoke test.
    if test_enabled:
        test_metrics = evaluate(
            model,
            X[splits["pos_test"]],
            X[splits["unl_test"]],
        )

        result["test_metrics"] = test_metrics

        ranking = test_metrics["ranking_metrics"]
        proxy = test_metrics["legacy_proxy_metrics"]

        print(
            f"  Test: "
            f"Recall@500={ranking['recall_at_500']:.4f} | "
            f"mean_percentile="
            f"{ranking['mean_positive_percentile_rank']:.4f} | "
            f"proxy_AUPR={proxy['proxy_aupr']:.4f} | "
            f"proxy_AUROC={proxy['proxy_auroc']:.4f}"
        )

    else:
        print(
            "  Smoke test: Test set was not evaluated."
        )

    return result


def mean_std(values):
    arr = np.asarray(
        values,
        dtype=np.float64,
    )

    return float(arr.mean()), float(arr.std())


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    if args.smoke:
        seeds = [42]
        epochs = 2
        strategies = ("high_score",)
        ratios = (1,)
        output_dir = (
            "results/hard_negative_controlled/smoke"
        )

    else:
        seeds = list(DEFAULT_SEEDS)
        epochs = EPOCHS
        strategies = STRATEGIES
        ratios = RATIOS
        output_dir = (
            "results/hard_negative_controlled"
        )

    print(
        "Hard Negative Mining: "
        "nnPU-scored, controlled 96-D benchmark"
    )

    print(
        f"Seeds={seeds}, epochs={epochs}, "
        f"strategies={strategies}, "
        f"ratios={ratios}, prior={NNPU_PRIOR}"
    )

    print(
        "Mining uses Train U only. "
        "Selection uses Validation BCE."
    )

    print(
        "Final models match RN optimizer-step budget; "
        "initial nnPU scorer adds computation."
    )

    ml, ls, ms = load_matrices(DATA_DIR)

    mi_sim, lnc_sim = build_similarity_views(
        ls,
        ms,
    )

    all_results = []

    for seed in seeds:
        result = run_seed(
            ml,
            mi_sim,
            lnc_sim,
            seed,
            epochs,
            strategies,
            ratios,
            test_enabled=not args.smoke,
        )

        all_results.append(result)

        save_seed_result(
            experiment_name="hard_negative_controlled",
            seed=seed,
            results=result,
            output_dir=output_dir,
        )

    metric_group = (
        "val_metrics"
        if args.smoke
        else "test_metrics"
    )

    print("\n" + "=" * 62)

    title = (
        "FINAL VALIDATION SMOKE RESULTS"
        if args.smoke
        else "FINAL TEST RESULTS"
    )

    print(
        f"{title} "
        f"(mean +/- std over seeds {seeds})"
    )
    print("=" * 62)

    for key in all_results[0][metric_group]["ranking_metrics"]:
        values = [
            r[metric_group]["ranking_metrics"][key]
            for r in all_results
        ]

        mean, std = mean_std(values)

        print(
            f"  {key}: "
            f"{mean:.4f} +/- {std:.4f}"
        )

    for key in ("proxy_aupr", "proxy_auroc"):
        values = [
            r[metric_group]["legacy_proxy_metrics"][key]
            for r in all_results
        ]

        mean, std = mean_std(values)

        print(
            f"  {key}: "
            f"{mean:.4f} +/- {std:.4f}"
        )

    print(
        "  selected strategies:",
        [r["selected_strategy"] for r in all_results],
    )

    print(
        "  selected ratios:",
        [r["selected_ratio"] for r in all_results],
    )

    print(
        "  selected U counts:",
        [r["n_selected"] for r in all_results],
    )

    save_summary(
        experiment_name="hard_negative_controlled",
        all_results=all_results,
        output_dir=output_dir,
    )

    print(f"[results] saved to {output_dir}/")


if __name__ == "__main__":
    main()
