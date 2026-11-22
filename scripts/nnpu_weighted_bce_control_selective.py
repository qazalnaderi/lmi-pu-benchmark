#!/usr/bin/env python3
"""Validation-only weighted-BCE control for the SPMLMI nnPU benchmark.

The default comparison is deliberately short: (1) BCE weighted by the
training observed-positive fraction rho, (2) BCE weighted by pi, and
(3) corrected conditional-U nnPU at the *same* pi. Optional --full adds
balanced RN, legacy nnPU, and corrected nnPU at pi=rho.

All arms share train pair IDs, 96-dimensional features, model initialization,
P/U permutations, 15-epoch budget, and val_tune Proxy-AP checkpoint rule.
Original test labels are never used for fitting, selection, or reporting.
The original repository files are never modified.

Run from the project root:
    python scripts/nnpu_weighted_bce_control.py --self-test
    python scripts/nnpu_weighted_bce_control.py --smoke
    python scripts/nnpu_weighted_bce_control.py --data-dir data/raw/spmlmi/data.part1/data --seed 42
    python scripts/nnpu_weighted_bce_control.py --data-dir data/raw/spmlmi/data.part1/data --all-seeds

Optional: --arms rn_balanced to train only RN.
Optional: --seeds 123 2026 to train only the two remaining seeds.
Optional: append --full for all 6 training arms.
"""

from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
from itertools import cycle
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, roc_auc_score

SEEDS = (42, 123, 2026)
BATCH = 1024
BASE_ARMS = ("weighted_rho", "weighted_pi", "corrected_pi")
EXTRA_ARMS = ("rn_balanced", "legacy_pi", "corrected_rho")


def weighted_bce(p: torch.Tensor, u: torch.Tensor, positive_weight: float) -> torch.Tensor:
    """Group-normalized BCE, not sample-count-normalized BCE."""
    return (positive_weight * F.softplus(-p).mean()
            + (1.0 - positive_weight) * F.softplus(u).mean())


def corrected_conditional_nnpu(p: torch.Tensor, u: torch.Tensor,
                               pi: float, rho: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Corrected all-pairs nnPU under SCAR with U={S=0}, beta=0, gamma=1.

    This formula's biological-risk interpretation needs SCAR and a valid pi.
    """
    if not (0 < rho <= pi < 1):
        raise ValueError(f"Require 0 < rho <= pi < 1; rho={rho}, pi={pi}")
    pos = pi * F.softplus(-p).mean()
    neg = (1.0 - rho) * F.softplus(u).mean() - (pi - rho) * F.softplus(p).mean()
    # Match original nnPU correction-gradient policy. Detach only for branching.
    loss = -neg if neg.detach().item() < 0 else pos + neg
    return loss, neg.detach()


def loss_for_arm(arm, p, u, pi, rho, original_loss=None):
    if arm == "weighted_rho":
        return weighted_bce(p, u, rho), None
    if arm == "weighted_pi":
        return weighted_bce(p, u, pi), None
    if arm == "corrected_pi":
        return corrected_conditional_nnpu(p, u, pi, rho)
    if arm == "corrected_rho":
        return corrected_conditional_nnpu(p, u, rho, rho)
    if arm == "rn_balanced":
        return weighted_bce(p, u, 0.5), None
    if arm == "legacy_pi":
        if original_loss is None:
            raise RuntimeError("Original lmi_pu.pu_loss.nnpu_risk is required for legacy_pi")
        return original_loss(p, u, pi)
    raise ValueError(f"Unknown arm: {arm}")


def self_test():
    """Prove the pi=rho BCE boundary for both values and gradients."""
    for dtype in (torch.float32, torch.float64):
        for rho in (.047699, .1, .25):
            p0 = torch.tensor([-3., -1., .4, 1., 5.], dtype=dtype)
            u0 = torch.tensor([-4., -.2, .6, 2.], dtype=dtype)
            p, u = p0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
            target = weighted_bce(p, u, rho)
            tg = torch.autograd.grad(target, (p, u))
            p, u = p0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
            candidate, neg = corrected_conditional_nnpu(p, u, rho, rho)
            cg = torch.autograd.grad(candidate, (p, u))
            torch.testing.assert_close(target, candidate, rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(tg[0], cg[0], rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(tg[1], cg[1], rtol=1e-6, atol=1e-7)
            assert neg.item() >= 0
    # At pi=rho, gradients also match after a full parameter update.
    torch.manual_seed(42)
    a = torch.nn.Linear(3, 1)
    b = copy.deepcopy(a)
    x_p = torch.randn(11, 3)
    x_u = torch.randn(13, 3)
    optim_a = torch.optim.Adam(a.parameters(), lr=.001, weight_decay=1e-5)
    optim_b = torch.optim.Adam(b.parameters(), lr=.001, weight_decay=1e-5)
    optim_a.zero_grad(); optim_b.zero_grad()
    weighted_bce(a(x_p), a(x_u), .047699).backward()
    corrected_conditional_nnpu(b(x_p), b(x_u), .047699, .047699)[0].backward()
    optim_a.step(); optim_b.step()
    for pa, pb in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(pa, pb, rtol=2e-6, atol=2e-7)
    # For pi>rho, corrected objective has an explicit nonzero PU subtraction.
    p, u = torch.tensor([2., 3.]), torch.tensor([-.5, .2])
    a, _ = corrected_conditional_nnpu(p, u, .05, .047699)
    b = weighted_bce(p, u, .05)
    assert not torch.isclose(a, b, atol=1e-7, rtol=1e-7)
    print("PASS: pi=rho weighted-BCE equivalence (loss, logits gradients, Adam step)", flush=True)
    print("PASS: corrected pi>rho is not identically weighted BCE", flush=True)


def load_repo_modules(repo: Path, include_legacy: bool):
    root = repo.resolve()
    src = root / "src"
    if not src.is_dir():
        raise FileNotFoundError(f"Expected source directory: {src}")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from lmi_pu import benchmark_core as core
    legacy = None
    if include_legacy:
        from lmi_pu.pu_loss import nnpu_risk
        legacy = nnpu_risk
    return core, legacy


def check_device(request):
    if request == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available")
    return torch.device("cuda" if (request == "cuda" or request == "auto" and torch.cuda.is_available()) else "cpu")


def unique_output(path: Path | None) -> Path:
    if path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = Path("results") / f"nnpu_weighted_bce_control_{stamp}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_score_metrics(scores_p, scores_u):
    # Raw logits: do not apply sigmoid(float32), which can introduce ties.
    y = np.r_[np.ones(len(scores_p), dtype=np.int8), np.zeros(len(scores_u), dtype=np.int8)]
    scores = np.concatenate([scores_p, scores_u]).astype(np.float64, copy=False)
    if not np.isfinite(scores).all():
        raise RuntimeError("Nonfinite prediction scores")
    return float(average_precision_score(y, scores)), float(roc_auc_score(y, scores))


def prepare(core, matrices, seed):
    ml, ls, ms = matrices
    split = core.split_pair_indices(ml, seed)
    p_train, u_train = split["pos_train"], split["unl_train"]
    # Preserve the previous audit script's exact val_tune/report partition.
    rng = np.random.default_rng(seed)
    p_tune, p_report = np.array_split(rng.permutation(split["pos_val"]),
                                     [len(split["pos_val"]) // 2])
    u_tune, u_report = np.array_split(rng.permutation(split["unl_val"]),
                                     [len(split["unl_val"]) // 2])
    groups = ((p_train, u_train), (p_tune, u_tune), (p_report, u_report))
    if min(len(x) for pair in groups for x in pair) == 0:
        raise RuntimeError("Each train/tune/report group must have both classes")
    seen = [np.concatenate(pair) for pair in groups]
    assert len(np.unique(np.concatenate(seen))) == sum(map(len, seen)), "Train/validation overlap"
    ml_train = np.zeros(ml.shape, dtype=np.float64, order="C")
    ml_train.ravel(order="C")[p_train] = 1.0
    assert ml_train.sum() == len(p_train)
    assert (ml_train.ravel()[p_tune] == 0).all() and (ml_train.ravel()[p_report] == 0).all()
    mi_sim, lnc_sim = core.build_similarity_views(ls, ms)
    mi_ml, lnc_ml = core.build_ml_view(ml_train)
    mi = np.column_stack([mi_sim, mi_ml]).astype(np.float32)
    lnc = np.column_stack([lnc_sim, lnc_ml]).astype(np.float32)
    rho = len(p_train) / (len(p_train) + len(u_train))
    return groups, rho, (mi, lnc), (mi_ml, lnc_ml)


def run_seed(core, legacy, matrices, seed, pi, epochs, device, arms, writer, out):
    groups, rho, (mi, lnc), (mi_ml, lnc_ml) = prepare(core, matrices, seed)
    if not (rho <= pi < 1.0):
        raise ValueError(f"pi={pi} is below training rho={rho:.6f}; all-pairs prior must be >=rho")
    train, tune, report = groups
    n_lnc = lnc.shape[0]

    def features(ids):
        if isinstance(ids, torch.Tensor):
            ids = ids.detach().cpu().numpy()
        i, j = divmod(np.asarray(ids, dtype=np.int64), n_lnc)
        return torch.from_numpy(np.column_stack([mi[i], lnc[j]])).to(device=device)

    @torch.no_grad()
    def predict(model, ids):
        chunks = []
        for start in range(0, len(ids), 8192):
            logits = model(features(ids[start:start+8192]))
            chunks.append(logits.detach().cpu().reshape(-1).numpy())
        return np.concatenate(chunks)

    print(f"Seed {seed}: device={device}, rho={rho:.9f}, pi={pi:.6f}, "
          f"train={tuple(map(len, train))}, tune={tuple(map(len,tune))}, "
          f"report={tuple(map(len,report))}", flush=True)

    comparisons = {}
    for arm in arms:
        started = time.perf_counter()
        model = core.make_model(mi.shape[1]+lnc.shape[1], seed, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-5)
        loaders = [DataLoader(ids, batch_size=BATCH, shuffle=True,
                              generator=torch.Generator().manual_seed(s))
                   for ids, s in zip(train, (seed + 1, seed))]
        p_loader, u_loader = loaders
        best_ap, best_epoch, best_state = -1., 0, None
        corrections = updates = 0
        for epoch in range(1, epochs + 1):
            model.train()
            for u_ids, p_ids in zip(u_loader, cycle(p_loader)):
                optimizer.zero_grad()
                p_logits = model(features(p_ids))
                u_logits = model(features(u_ids))
                loss, neg = loss_for_arm(arm, p_logits, u_logits, pi, rho, legacy)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"Nonfinite loss: seed={seed}, arm={arm}, epoch={epoch}")
                corrections += int(neg is not None and neg.item() < 0)
                updates += 1
                loss.backward()
                optimizer.step()
            model.eval()
            tune_ap, _ = get_score_metrics(predict(model, tune[0]), predict(model, tune[1]))
            if tune_ap > best_ap:
                best_ap, best_epoch = tune_ap, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  {arm:15s} epoch {epoch:2}/{epochs} tune_AP={tune_ap:.6f} "
                  f"best={best_ap:.6f}@{best_epoch}", flush=True)
        assert best_state is not None
        model.load_state_dict(best_state)
        report_ap, report_auc = get_score_metrics(predict(model, report[0]), predict(model, report[1]))
        comparisons[arm] = report_ap
        row = {"seed": seed, "arm": arm, "pi": pi, "rho": rho, "epoch": best_epoch,
               "tune_ap": best_ap, "report_ap": report_ap, "report_auc": report_auc,
               "clip_rate": corrections/updates, "updates": updates,
               "train_p": len(train[0]), "train_u": len(train[1]),
               "report_p": len(report[0]), "report_u": len(report[1]),
               "elapsed_s": round(time.perf_counter()-started, 2),
               "notes": "Proxy labels S=1 vs S=0; val_report exploratory"}
        writer.writerow(row); out.flush()
        print(f"  FINAL {arm:15s} report_AP={report_ap:.6f} AUROC={report_auc:.6f} "
              f"clip={corrections/updates:.3%} epoch={best_epoch}", flush=True)

    # Reference only. SVD direct is not trainable in this control.
    p_ids, u_ids = report
    def svd_scores(ids):
        i, j = divmod(np.asarray(ids, dtype=np.int64), n_lnc)
        return np.einsum("ij,ij->i", mi_ml[i], lnc_ml[j])
    svd_ap, svd_auc = get_score_metrics(svd_scores(p_ids), svd_scores(u_ids))
    writer.writerow({"seed": seed, "arm": "svd_direct", "rho": rho,
                     "report_ap": svd_ap, "report_auc": svd_auc,
                     "report_p": len(p_ids), "report_u": len(u_ids),
                     "notes": "Direct train-only SVD baseline"}); out.flush()
    print(f"  SVD direct: AP={svd_ap:.6f}, AUROC={svd_auc:.6f}", flush=True)
    if "weighted_pi" in comparisons and "corrected_pi" in comparisons:
        print(f"  MAIN corrected_pi - weighted_pi AP = "
              f"{comparisons['corrected_pi']-comparisons['weighted_pi']:+.6f}", flush=True)
    if "weighted_rho" in comparisons and "corrected_rho" in comparisons:
        diff = comparisons["corrected_rho"]-comparisons["weighted_rho"]
        print(f"  BOUNDARY corrected_rho - weighted_rho AP = {diff:+.9f}", flush=True)
        if abs(diff) > 1e-4:
            print("  WARNING: boundary outcomes unexpectedly differ; investigate determinism", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path("."), help="Repository root (default: .)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--data-dir", type=Path, help="Directory containing ML_matrix.txt, LS.txt, MS.txt")
    mode.add_argument("--smoke", action="store_true", help="Synthetic tiny end-to-end training smoke test")
    mode.add_argument("--self-test", action="store_true", help="Loss/gradient/optimizer equivalence checks")
    parser.add_argument("--seed", type=int, default=42, help="Single seed, default 42")
    parser.add_argument("--all-seeds", action="store_true", help="Run seeds 42, 123, 2026")
    parser.add_argument("--seeds", type=int, nargs="+", help="Explicit seed list, e.g. 123 2026")
    parser.add_argument("--pi", type=float, default=.05, help="Assumed all-pairs prior (default .05)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    parser.add_argument("--full", action="store_true", help="Also train RN, legacy nnPU and corrected at pi=rho")
    parser.add_argument("--arms", nargs="+", choices=BASE_ARMS + EXTRA_ARMS,
                        help="Only these training arms; overrides default/--full")
    parser.add_argument("--output-csv", type=Path, help="New CSV path; overwriting forbidden")
    args = parser.parse_args()
    if not math.isfinite(args.pi) or not 0 < args.pi < 1 or args.epochs < 1:
        parser.error("pi must be finite in (0,1), epochs >=1")
    if args.all_seeds and args.seeds is not None:
        parser.error("Use either --seeds or --all-seeds, not both")
    arms = tuple(dict.fromkeys(args.arms)) if args.arms else BASE_ARMS + (EXTRA_ARMS if args.full else ())
    if args.self_test:
        self_test(); return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = check_device(args.device)
    core, legacy = load_repo_modules(args.repo, include_legacy=("legacy_pi" in arms))
    if args.smoke:
        rng = np.random.default_rng(8)
        x = rng.normal(size=(38,8)); y = rng.normal(size=(47,8))
        ml = (rng.random((38,47)) < .12).astype(np.float64)
        matrices = ml, y@y.T, x@x.T
        seeds, pi, epochs = (42,), .15, 2
        print("SMOKE: synthetic 38 x 47 matrix, 2 epochs", flush=True)
    else:
        if args.data_dir is None:
            parser.error("Provide --data-dir, --smoke, or --self-test")
        matrices = core.load_matrices(args.data_dir)
        seeds, pi, epochs = (tuple(args.seeds) if args.seeds is not None
                              else SEEDS if args.all_seeds else (args.seed,)), args.pi, args.epochs
    csv_path = unique_output(args.output_csv)
    fields = ["seed", "arm", "pi", "rho", "epoch", "tune_ap", "report_ap", "report_auc",
              "clip_rate", "updates", "train_p", "train_u", "report_p", "report_u",
              "elapsed_s", "notes"]
    with csv_path.open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for seed in seeds:
            run_seed(core, legacy, matrices, seed, pi, epochs, device, arms, writer, out)
    print(f"CSV saved: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
