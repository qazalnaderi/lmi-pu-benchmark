#!/usr/bin/env python3
"""Interaction-cold RNA validation of 40-epoch RN/weighted BCE/corrected nnPU.

Uses the repository's SPMLMI pair split, 96-dimensional feature construction,
64-hidden-unit MLP, sampling schedule, and val_tune AP checkpoint criterion.
Holds ~20% of active RNA entities entirely out of *training interactions*.
Reports only previously defined val_report pairs involving those RNA entities.

IMPORTANT: LS/MS similarity matrices cover ALL RNA entities. This is a
TRANSDUCTIVE INTERACTION-COLD diagnostic, NOT a strictly inductive cold-start
experiment; provenance/alignment of LS/MS must be verified separately.
The val_report pool has been used in earlier explorations; not a pristine holdout.
The original TEST split is never evaluated. No repository sources are changed.

PowerShell:
  python scripts/cold_rna_final_audit.py --self-test
  python scripts/cold_rna_final_audit.py --smoke
  python scripts/cold_rna_final_audit.py --data-dir data/raw/spmlmi/data.part1/data --seeds 42 --axis both --epochs 40 --device auto
  python scripts/cold_rna_final_audit.py --data-dir data/raw/spmlmi/data.part1/data --seeds 123 2026 --axis both --epochs 40 --device auto
"""
from __future__ import annotations

import argparse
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
ARMS = ("rn_balanced", "weighted_pi", "corrected_pi")
BATCH = 1024


def weighted_bce(p, u, weight):
    return weight * F.softplus(-p).mean() + (1.0 - weight) * F.softplus(u).mean()


def corrected_loss(p, u, pi, rho):
    if not 0 < rho <= pi < 1:
        raise ValueError(f"Corrected nnPU needs 0 < rho <= pi < 1; got {rho}, {pi}")
    pos = pi * F.softplus(-p).mean()
    neg = (1.0 - rho) * F.softplus(u).mean() - (pi - rho) * F.softplus(p).mean()
    return (-neg if neg.detach().item() < 0 else pos + neg), neg.detach()


def loss_for_arm(arm, p, u, pi, rho):
    if arm == "rn_balanced":
        return weighted_bce(p, u, .5), None
    if arm == "weighted_pi":
        return weighted_bce(p, u, pi), None
    if arm == "corrected_pi":
        return corrected_loss(p, u, pi, rho)
    raise ValueError(arm)


def metrics(p_scores, u_scores):
    y = np.r_[np.ones(len(p_scores), dtype=np.int8), np.zeros(len(u_scores), dtype=np.int8)]
    s = np.r_[p_scores, u_scores].astype(np.float64)
    if min(len(p_scores), len(u_scores)) == 0 or not np.isfinite(s).all():
        raise ValueError("Cannot score empty positive/unlabeled group or nonfinite scores")
    return float(average_precision_score(y, s)), float(roc_auc_score(y, s))


def tie_aware_recall(scores, labels, k):
    """Expected Recall@K under uniform selection across ties at the cutoff."""
    scores = np.asarray(scores)
    labels = np.asarray(labels, dtype=bool)
    npos = int(labels.sum())
    if npos == 0:
        return float("nan")
    k = min(int(k), len(scores))
    if k <= 0:
        return 0.0
    threshold = np.partition(scores, len(scores) - k)[len(scores) - k]
    strictly_above = scores > threshold
    at = scores == threshold
    hits = labels[strictly_above].sum()
    hits += (k - int(strictly_above.sum())) * labels[at].sum() / int(at.sum())
    return float(hits / npos)


def within_warm_auc(scores, labels, warm_ids, tol=1e-6):
    """Weighted pairwise AUROC within fixed known RNA; eliminates its popularity effect.

    Each warm RNA contributes nP*nU positive-unlabeled comparisons, with
    undefined single-class groups excluded. Also return score variation by group.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int8)
    warm_ids = np.asarray(warm_ids)
    numerator, denominator, mixed_groups, varying_groups = 0.0, 0, 0, 0
    for warm in np.unique(warm_ids):
        m = warm_ids == warm
        s, y = scores[m], labels[m]
        if s.size > 1 and np.ptp(s) > tol:
            varying_groups += 1
        n_p, n_u = int(y.sum()), int((1-y).sum())
        if not n_p or not n_u:
            continue
        mixed_groups += 1
        comparable = n_p * n_u
        numerator += roc_auc_score(y, s) * comparable
        denominator += comparable
    return (float(numerator / denominator) if denominator else float("nan"),
            mixed_groups, varying_groups, int(np.unique(warm_ids).size))


def read_core(repo):
    src = (Path(repo).resolve() / "src")
    if not src.is_dir():
        raise FileNotFoundError(f"Missing source directory {src}")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from lmi_pu import benchmark_core
    return benchmark_core


def check_device(req):
    if req == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device("cuda" if req == "cuda" or req == "auto" and torch.cuda.is_available() else "cpu")


def split_validation(split, seed):
    """Exact RNG sequence used in the preceding weighted-BCE validation."""
    rng = np.random.default_rng(seed)
    p_tune, p_report = np.array_split(rng.permutation(split["pos_val"]), [len(split["pos_val"])//2])
    u_tune, u_report = np.array_split(rng.permutation(split["unl_val"]), [len(split["unl_val"])//2])
    return (p_tune, u_tune), (p_report, u_report)


def pick_cold(split, ml_shape, axis, seed, frac):
    """Choose entities from TRAIN-active nodes only, never validation labels."""
    n_mi, n_lnc = ml_shape
    p = np.asarray(split["pos_train"])
    ids = p // n_lnc if axis == "miRNA" else p % n_lnc
    n_entities = n_mi if axis == "miRNA" else n_lnc
    degree = np.bincount(ids, minlength=n_entities)
    active = np.flatnonzero(degree > 0)
    count = max(1, int(round(frac * n_entities)))
    if count >= len(active):
        raise ValueError(f"Too few TRAIN-active {axis} nodes for {count} held nodes")
    rng = np.random.default_rng(seed + (100_009 if axis == "miRNA" else 200_003))
    held = np.sort(rng.choice(active, size=count, replace=False))
    assert np.all(degree[held] > 0)
    return held


def cold_mask(ids, n_lnc, axis, cold_nodes):
    node_ids = np.asarray(ids, dtype=np.int64)
    node_ids = node_ids // n_lnc if axis == "miRNA" else node_ids % n_lnc
    return np.isin(node_ids, cold_nodes)


def make_trial(core, ml, sim, seed, axis, held_fraction):
    split = core.split_pair_indices(ml, seed)
    tune_original, report_original = split_validation(split, seed)
    n_mi, n_lnc = ml.shape
    held = pick_cold(split, ml.shape, axis, seed, held_fraction)
    kept_train = tuple(np.asarray(ids)[~cold_mask(ids, n_lnc, axis, held)]
                       for ids in (split["pos_train"], split["unl_train"]))
    tune = tuple(np.asarray(ids)[~cold_mask(ids, n_lnc, axis, held)] for ids in tune_original)
    report = tuple(np.asarray(ids)[cold_mask(ids, n_lnc, axis, held)] for ids in report_original)
    if any(len(x)==0 for groups in (kept_train, tune, report) for x in groups):
        raise ValueError(f"Insufficient P/U for cold {axis}, seed {seed}: "
                         f"train={[len(x) for x in kept_train]}, "
                         f"tune={[len(x) for x in tune]}, report={[len(x) for x in report]}")
    assert not any(cold_mask(ids, n_lnc, axis, held).any() for ids in kept_train + tune)
    assert all(cold_mask(ids, n_lnc, axis, held).all() for ids in report)
    # The entity holdout removes ALL training pairs involving those nodes.
    ml_train = np.zeros(ml.shape, dtype=np.float64, order="C")
    ml_train.ravel(order="C")[kept_train[0]] = 1.0
    if axis == "miRNA":
        assert not ml_train[held, :].any()
    else:
        assert not ml_train[:, held].any()
    mi_ml, lnc_ml = core.build_ml_view(ml_train)
    # Numerical SVD roundoff on all-zero rows/columns should not define cold scores.
    if axis == "miRNA":
        assert np.max(np.abs(mi_ml[held])) < 1e-5
        mi_ml[held] = 0
    else:
        assert np.max(np.abs(lnc_ml[held])) < 1e-5
        lnc_ml[held] = 0
    mi_sim, lnc_sim = sim
    mi = np.column_stack((mi_sim, mi_ml)).astype(np.float32)
    lnc = np.column_stack((lnc_sim, lnc_ml)).astype(np.float32)
    rho = len(kept_train[0]) / (len(kept_train[0])+len(kept_train[1]))
    mi_degree = ml_train.sum(axis=1)
    lnc_degree = ml_train.sum(axis=0)
    return dict(axis=axis, seed=seed, held=held, train=kept_train,
                tune=tune, report=report, mi=mi, lnc=lnc,
                mi_ml=mi_ml, lnc_ml=lnc_ml,
                mi_degree=mi_degree, lnc_degree=lnc_degree, rho=rho)


def train_and_score(core, trial, arm, pi, epochs, device):
    seed, axis, mi, lnc = trial["seed"], trial["axis"], trial["mi"], trial["lnc"]
    n_lnc = len(lnc)
    train, tune, report = trial["train"], trial["tune"], trial["report"]
    rho = trial["rho"]
    model = core.make_model(mi.shape[1] + lnc.shape[1], seed, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-5)
    p_loader, u_loader = [DataLoader(ids, batch_size=BATCH, shuffle=True,
                                    generator=torch.Generator().manual_seed(s))
                          for ids, s in zip(train, (seed+1, seed))]

    def features(ids):
        if isinstance(ids, torch.Tensor):
            ids = ids.detach().cpu().numpy()
        i, j = divmod(np.asarray(ids, dtype=np.int64), n_lnc)
        return torch.from_numpy(np.column_stack((mi[i], lnc[j]))).to(device)

    @torch.no_grad()
    def predict(ids):
        output = []
        for start in range(0, len(ids), 8192):
            output.append(model(features(ids[start:start+8192])).detach().cpu().reshape(-1).numpy())
        return np.concatenate(output)

    started = time.perf_counter()
    best_ap, best_state, best_epoch, clipping, updates = -1., None, 0, 0, 0
    for epoch in range(1, epochs+1):
        model.train()
        for u_ids, p_ids in zip(u_loader, cycle(p_loader)):
            optimizer.zero_grad()
            p_logits, u_logits = model(features(p_ids)), model(features(u_ids))
            loss, neg = loss_for_arm(arm, p_logits, u_logits, pi, rho)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Nonfinite loss: {axis} seed={seed} arm={arm} epoch={epoch}")
            clipping += int(neg is not None and neg.item() < 0)
            updates += 1
            loss.backward()
            optimizer.step()
        model.eval()
        tune_ap, _ = metrics(predict(tune[0]), predict(tune[1]))
        if tune_ap > best_ap:
            best_ap, best_epoch = tune_ap, epoch
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
        if epoch in (1, epochs) or epoch % 5 == 0:
            print(f"    {arm:14s} epoch={epoch:2}/{epochs} "
                  f"warm_tune_AP={tune_ap:.5f} best={best_ap:.5f}@{best_epoch}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    return (predict(report[0]), predict(report[1]),
            {"epoch": best_epoch, "tune_ap": best_ap,
             "clip_rate": clipping / updates, "updates": updates,
             "elapsed_s": round(time.perf_counter()-started, 2)})


def score_diagnostics(trial, name, p_scores, u_scores):
    p, u = trial["report"]
    n_lnc = len(trial["lnc"])
    all_ids = np.r_[p, u]
    labels = np.r_[np.ones(len(p), dtype=np.int8), np.zeros(len(u), dtype=np.int8)]
    scores = np.r_[p_scores, u_scores].astype(np.float64)
    warm_ids = all_ids % n_lnc if trial["axis"] == "miRNA" else all_ids // n_lnc
    ap, auc = metrics(p_scores, u_scores)
    within, mixed, varying, total = within_warm_auc(scores, labels, warm_ids)
    return {"arm": name, "report_ap": ap, "report_auroc": auc,
            "recall_100": tie_aware_recall(scores, labels, 100),
            "recall_500": tie_aware_recall(scores, labels, 500),
            "within_warm_auc": within, "warm_groups_mixed": mixed,
            "warm_groups_varying": varying, "warm_groups_total": total,
            "score_span": float(np.ptp(scores))}


def run_trial(core, matrices, sim, seed, axis, fraction, pi, epochs, device, arms, writer, out):
    ml, _, _ = matrices
    trial = make_trial(core, ml, sim, seed, axis, fraction)
    rho = trial["rho"]
    if not (rho <= pi < 1):
        raise ValueError(f"seed={seed} cold-{axis} train rho={rho:.6f} > pi={pi}; "
                         "explicitly choose a defensible all-pairs pi >= rho")
    train, tune, report = trial["train"], trial["tune"], trial["report"]
    print(f"COLD-{axis} seed={seed}: device={device}, held_nodes={len(trial['held'])}, "
          f"rho_train={rho:.6f}, pi={pi:.5f}", flush=True)
    print(f"  train P/U={tuple(map(len,train))} warm_tune P/U={tuple(map(len,tune))} "
          f"cold_val_report P/U={tuple(map(len,report))}, "
          f"cold_prevalence={len(report[0])/sum(map(len, report)):.6f}", flush=True)

    def baseline(ids, kind):
        i, j = divmod(np.asarray(ids, dtype=np.int64), len(trial["lnc"]))
        if kind == "svd_direct":
            return np.einsum("ij,ij->i", trial["mi_ml"][i], trial["lnc_ml"][j])
        return np.log1p(trial["lnc_degree"][j] if axis == "miRNA" else trial["mi_degree"][i])

    for name in ("svd_direct", "warm_degree"):
        sp, su = [baseline(ids, name) for ids in report]
        item = score_diagnostics(trial, name, sp, su)
        print(f"  {name:14s} AP={item['report_ap']:.6f} "
              f"AUROC={item['report_auroc']:.6f} "
              f"within_warm_AUROC={item['within_warm_auc']:.5f}", flush=True)
        row = {**item, "seed": seed, "axis": axis, "held_fraction": fraction,
               "held_nodes": len(trial["held"]), "rho": rho, "pi": pi,
               "train_p": len(train[0]), "train_u": len(train[1]),
               "tune_p": len(tune[0]), "tune_u": len(tune[1]),
               "report_p": len(report[0]), "report_u": len(report[1]),
               "prevalence": len(report[0])/sum(map(len, report)),
               "notes": "Interaction-cold; LS/MS transductive; val_report exploratory"}
        writer.writerow(row); out.flush()

    for arm in arms:
        sp, su, training = train_and_score(core, trial, arm, pi, epochs, device)
        item = score_diagnostics(trial, arm, sp, su)
        row = {**item, **training, "seed": seed, "axis": axis,
               "held_fraction": fraction, "held_nodes": len(trial["held"]),
               "rho": rho, "pi": pi,
               "train_p": len(train[0]), "train_u": len(train[1]),
               "tune_p": len(tune[0]), "tune_u": len(tune[1]),
               "report_p": len(report[0]), "report_u": len(report[1]),
               "prevalence": len(report[0])/sum(map(len, report)),
               "notes": "Interaction-cold; LS/MS transductive; val_report exploratory"}
        writer.writerow(row); out.flush()
        print(f"  FINAL {arm:14s} AP={item['report_ap']:.6f} "
              f"AUROC={item['report_auroc']:.6f} "
              f"within_warm_AUROC={item['within_warm_auc']:.5f} "
              f"varying_warm_groups={item['warm_groups_varying']}/{item['warm_groups_total']} "
              f"best_epoch={training['epoch']} clip={training['clip_rate']:.2%}", flush=True)


def self_test():
    rho = .0476987549
    p = torch.tensor([-.5, .4, 2.], dtype=torch.float64, requires_grad=True)
    u = torch.tensor([-2., 1., .3], dtype=torch.float64, requires_grad=True)
    ref = weighted_bce(p, u, rho)
    act, _ = corrected_loss(p, u, rho, rho)
    torch.testing.assert_close(ref, act, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(ref, (p,u)),
                               torch.autograd.grad(act, (p,u)), rtol=1e-12, atol=1e-12)
    s = np.array([1., 1., 0., 0.])
    y = np.array([1, 0, 1, 0], dtype=np.int8)
    assert math.isclose(tie_aware_recall(s, y, 1), .25)
    auc, n, varied, total = within_warm_auc([3, 2, 7, 4], [1, 0, 1, 0], [0, 0, 1, 1])
    assert math.isclose(auc, 1.) and (n, varied, total) == (2, 2, 2)
    constant, _, _, _ = within_warm_auc([3,3,7,7], [1,0,1,0], [0,0,1,1])
    assert math.isclose(constant, .5)
    print("PASS: corrected pi=rho BCE boundary, gradients, tie-aware recall, within-warm AUROC", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path("."))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--data-dir", type=Path)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--axis", choices=("miRNA", "lncRNA", "both"), default="both")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--held-fraction", type=float, default=.2)
    parser.add_argument("--pi", type=float, default=.05)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-csv", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if not 0 < args.held_fraction < .5 or not 0 < args.pi < 1 or args.epochs < 1:
        parser.error("Require 0 < held-fraction < .5, 0 < pi < 1, epochs >=1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    core = read_core(args.repo)
    device = check_device(args.device)
    if args.smoke:
        rng = np.random.default_rng(810)
        n_mi, n_lnc = 70, 75
        ml = (rng.random((n_mi, n_lnc)) < .16).astype(np.float64)
        a = rng.normal(size=(n_mi, 9))
        b = rng.normal(size=(n_lnc, 9))
        matrices = (ml, b@b.T, a@a.T)
        seeds, epochs, pi = (42,), 2, .25
        print("SMOKE: small synthetic data, 2 epochs, pi=.25", flush=True)
    else:
        if args.data_dir is None:
            parser.error("Provide --data-dir or --smoke or --self-test")
        matrices = core.load_matrices(args.data_dir)
        seeds, epochs, pi = tuple(args.seeds), args.epochs, args.pi
    _, ls, ms = matrices
    sim = core.build_similarity_views(ls, ms)
    axes = ("miRNA", "lncRNA") if args.axis == "both" else (args.axis,)
    if args.output_csv is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = Path("results") / f"cold_rna_final_audit_{stamp}.csv"
    else:
        output = args.output_csv
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["seed", "axis", "arm", "pi", "rho", "held_fraction", "held_nodes",
              "epoch", "tune_ap", "report_ap", "report_auroc", "recall_100", "recall_500",
              "within_warm_auc", "warm_groups_mixed", "warm_groups_varying",
              "warm_groups_total", "score_span", "clip_rate", "updates",
              "train_p", "train_u", "tune_p", "tune_u", "report_p", "report_u",
              "prevalence", "elapsed_s", "notes"]
    with output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for seed in seeds:
            for axis in axes:
                run_trial(core, matrices, sim, seed, axis, args.held_fraction, pi,
                          epochs, device, tuple(dict.fromkeys(args.arms)), writer, f)
    print(f"CSV saved: {output}", flush=True)
    print("Interpretation: val_report proxy, transductive LS/MS, NOT biological truth or fully inductive generalization.", flush=True)


if __name__ == "__main__":
    main()
