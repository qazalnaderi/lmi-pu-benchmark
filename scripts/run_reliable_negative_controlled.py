
"""Two-stage Reliable Negative baseline under the shared 96-D benchmark.

Stage 1: Train a full-U Random Negative ranker.
Stage 2: Select the lowest-scoring U_train pairs and retrain a fresh MLP.

Only training data is used for reliable-negative mining.
Final models use the same number of steps as controlled RN and nnPU.

The smaller selected U pool is repeated: equal steps do NOT mean
an equal number of unique unlabeled training examples.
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
from lmi_pu.result_utils import save_seed_result, save_summary


DATA_DIR = Path("data/raw/spmlmi/data.part1/data")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 1024
EPOCHS = 15
LR = 1e-3
WEIGHT_DECAY = 1e-5

RATIOS = (1, 2)
KS = (10, 50, 100, 500)


def predict_logits(model, features, batch_size=4096):
    model.eval()
    outputs = []

    with torch.no_grad():
        for begin in range(0, len(features), batch_size):
            xb = torch.from_numpy(
                features[begin:begin + batch_size]
            ).to(DEVICE)

            logits = model(xb)
            outputs.append(
                logits.detach().cpu().numpy().reshape(-1)
            )

    return np.concatenate(outputs)


def val_bce(model, pos_val, unl_val):
    """Balanced validation BCE, consistent with controlled RN."""

    p = torch.from_numpy(predict_logits(model, pos_val))
    u = torch.from_numpy(predict_logits(model, unl_val))

    loss = (
        0.5 * F.softplus(-p).mean()
        + 0.5 * F.softplus(u).mean()
    )

    return float(loss.item())


def evaluate(model, pos, unl):
    p_logits = predict_logits(model, pos)
    u_logits = predict_logits(model, unl)

    # Match the probability-based evaluation of existing baselines.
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


def make_loader(features, seed):
    dataset = TensorDataset(
        torch.from_numpy(features)
    )

    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )


def train_bce_stage(
    X,
    pos_idx,
    neg_idx,
    val_p,
    val_u,
    *,
    seed,
    epochs,
    steps_per_epoch,
    label,
):
    """
    Train with balanced P/pseudo-negative BCE.

    The number of optimizer steps is fixed to the full-U baseline.
    Selected pseudo-negatives are repeated when their pool is smaller.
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

    p_loader = make_loader(X[pos_idx], seed + 1)
    u_loader = make_loader(X[neg_idx], seed)

    best_loss = float("inf")
    best_state = None
    best_epoch = None

    for epoch in range(1, epochs + 1):
        model.train()

        # Preserve sampling behavior of the existing baselines.
        p_iter = itertools.cycle(p_loader)
        u_iter = itertools.cycle(u_loader)

        loss_sum = 0.0

        for _ in range(steps_per_epoch):
            (p_x,) = next(p_iter)
            (u_x,) = next(u_iter)

            p_x = p_x.to(DEVICE)
            u_x = u_x.to(DEVICE)

            optimizer.zero_grad()

            p_logits = model(p_x)
            u_logits = model(u_x)

            loss = (
                0.5 * F.softplus(-p_logits).mean()
                + 0.5 * F.softplus(u_logits).mean()
            )

            loss.backward()
            optimizer.step()

            loss_sum += float(loss.detach().item())

        validation_loss = val_bce(
            model,
            val_p,
            val_u,
        )

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"    [{label}] "
                f"epoch {epoch:2d}/{epochs} | "
                f"train_BCE={loss_sum / steps_per_epoch:.5f} | "
                f"val_BCE={validation_loss:.5f}"
            )

    model.load_state_dict(best_state)

    print(
        f"    [{label}] selected epoch={best_epoch}, "
        f"val_BCE={best_loss:.5f}"
    )

    return model, best_loss, best_epoch


def run_seed(ml, mi_sim, lnc_sim, seed, epochs, ratios):
    print("\n" + "=" * 60)
    print(
        f"SEED {seed} | epochs={epochs} | device={DEVICE}"
    )
    print("=" * 60)

    set_seed(seed)

    # Exactly the same pair-wise split as nnPU and controlled RN.
    splits = split_pair_indices(
        ml,
        seed=seed,
    )

    # ML-derived features see training positives only.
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

    p_idx = splits["pos_train"]
    u_idx = splits["unl_train"]

    val_p = X[splits["pos_val"]]
    val_u = X[splits["unl_val"]]

    steps = (
        len(u_idx) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    print(
        f"  Train P={len(p_idx)}, U={len(u_idx)}, "
        f"steps/epoch={steps}, features={X.shape[1]}"
    )

    # ---------------------------------------------------
    # Stage 1: naive full-U ranking model
    # ---------------------------------------------------
    print(
        "  Stage 1: train initial ranker "
        "on P_train versus full U_train"
    )

    stage1, stage1_val_bce, stage1_epoch = train_bce_stage(
        X,
        p_idx,
        u_idx,
        val_p,
        val_u,
        seed=seed,
        epochs=epochs,
        steps_per_epoch=steps,
        label="stage1 full-U",
    )

    # Score ONLY unlabeled training pairs.
    u_scores = predict_logits(
        stage1,
        X[u_idx],
    )

    # Low logit = least similar to observed positives.
    order = np.argsort(
        u_scores,
        kind="stable",
    )

    del stage1

    # ---------------------------------------------------
    # Stage 2: train candidates on reliable negatives
    # ---------------------------------------------------
    candidates = {}

    for ratio in ratios:
        n_reliable = min(
            len(u_idx),
            ratio * len(p_idx),
        )

        selected_idx = u_idx[
            order[:n_reliable]
        ]

        # Selection must use training U only.
        assert len(np.unique(selected_idx)) == n_reliable
        assert np.isin(selected_idx, u_idx).all()

        assert np.intersect1d(
            selected_idx,
            splits["unl_val"],
        ).size == 0

        assert np.intersect1d(
            selected_idx,
            splits["unl_test"],
        ).size == 0

        print(
            f"  Stage 2: ratio={ratio}x, "
            f"unique reliable negatives={n_reliable}, "
            f"steps/epoch={steps}"
        )

        # New model, same initialization policy as other baselines.
        model, checkpoint_bce, checkpoint_epoch = (
            train_bce_stage(
                X,
                p_idx,
                selected_idx,
                val_p,
                val_u,
                seed=seed,
                epochs=epochs,
                steps_per_epoch=steps,
                label=f"stage2 ratio={ratio}x",
            )
        )

        candidates[ratio] = {
            "model": model,
            "val_bce": checkpoint_bce,
            "selected_epoch": checkpoint_epoch,
            "n_selected": n_reliable,
        }

    # ---------------------------------------------------
    # Select ratio using Validation ONLY
    # ---------------------------------------------------
    selected_ratio = min(
        candidates,
        key=lambda r: candidates[r]["val_bce"],
    )

    winner = candidates[selected_ratio]
    model = winner["model"]

    print(
        f"  Selected ratio={selected_ratio}x "
        "by minimum Validation BCE"
    )

    val_metrics = evaluate(
        model,
        val_p,
        val_u,
    )

    # Test evaluated only after final selection.
    test_metrics = evaluate(
        model,
        X[splits["pos_test"]],
        X[splits["unl_test"]],
    )

    proxy = test_metrics["legacy_proxy_metrics"]
    rank = test_metrics["ranking_metrics"]

    print(
        f"  Test: "
        f"Recall@500={rank['recall_at_500']:.4f} | "
        f"mean_percentile="
        f"{rank['mean_positive_percentile_rank']:.4f} | "
        f"proxy_AUPR={proxy['proxy_aupr']:.4f} | "
        f"proxy_AUROC={proxy['proxy_auroc']:.4f}"
    )

    return {
        "selected_ratio": selected_ratio,
        "n_selected": winner["n_selected"],
        "stage1_val_bce": stage1_val_bce,
        "stage1_checkpoint_epoch": stage1_epoch,
        "stage2_val_bce": winner["val_bce"],
        "stage2_checkpoint_epoch": winner["selected_epoch"],
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }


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
        ratios = (1,)
        output_dir = (
            "results/reliable_negative_controlled/smoke"
        )
    else:
        seeds = list(DEFAULT_SEEDS)
        epochs = EPOCHS
        ratios = RATIOS
        output_dir = (
            "results/reliable_negative_controlled"
        )

    print(
        "Reliable Negative: "
        "two-stage controlled 96-D multi-view"
    )

    print(
        f"Seeds={seeds}, epochs={epochs}, "
        f"candidate_ratios={ratios}"
    )

    print(
        "Stage 1 adds extra training. "
        "Stage 2 matches the final-model step budget."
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
            ratios,
        )

        all_results.append(result)

        save_seed_result(
            experiment_name="reliable_negative_controlled",
            seed=seed,
            results=result,
            output_dir=output_dir,
        )

    print("\n" + "=" * 60)
    print(
        f"FINAL RESULTS "
        f"(mean +/- std over seeds {seeds})"
    )
    print("=" * 60)

    for key in all_results[0]["test_metrics"]["ranking_metrics"]:
        values = [
            r["test_metrics"]["ranking_metrics"][key]
            for r in all_results
        ]

        m, s = mean_std(values)
        print(f"  {key}: {m:.4f} +/- {s:.4f}")

    for key in ("proxy_aupr", "proxy_auroc"):
        values = [
            r["test_metrics"]["legacy_proxy_metrics"][key]
            for r in all_results
        ]

        m, s = mean_std(values)
        print(f"  {key}: {m:.4f} +/- {s:.4f}")

    print(
        "  selected ratios:",
        [r["selected_ratio"] for r in all_results],
    )

    print(
        "  selected U counts:",
        [r["n_selected"] for r in all_results],
    )

    save_summary(
        experiment_name="reliable_negative_controlled",
        all_results=all_results,
        output_dir=output_dir,
    )

    print(f"[results] saved to {output_dir}/")


if __name__ == "__main__":
    main()
