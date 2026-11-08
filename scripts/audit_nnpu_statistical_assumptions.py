"""Audit marginal versus conditional-U nnPU and run a validation-only control.

Requires NumPy, scikit-learn and PyTorch. Pass the supplied source ZIP or a
directory containing its modules. By default only synthetic data are used.
"""
import argparse
import csv
from datetime import datetime, timezone
import os
from collections import defaultdict
import importlib.util
from itertools import cycle, product
import math
import time
from pathlib import Path
import sys
import types
import zipfile

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch.nn.functional import softplus
from torch.utils.data import DataLoader


SEEDS = (42, 123, 2026)
BATCH = 1024
RELATIVE_POSTERIOR = np.array([.08, .25, .45, .75, 1., 1.28, 1.64, 2.55])


def source_module(source, name):
    """Load the requested original module in isolation, with its own filename."""
    if source.is_dir():
        candidates = [source / folder / f"{name}.py"
                      for folder in ("", "src/lmi_pu", "lmi_pu")]
        path = next((path for path in candidates if path.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"{name}.py under {source}")
        spec = importlib.util.spec_from_file_location(f"audit_original_{name}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    with zipfile.ZipFile(source) as archive:
        filename = f"{name}.py"
        code = compile(archive.read(filename), f"{source}/{filename}", "exec")
    module = types.ModuleType(f"audit_original_{name}")
    sys.modules[module.__name__] = module
    exec(code, module.__dict__)
    return module


def conditional_terms(p, u, pi, rho):
    if not 0 < rho <= pi < 1:
        raise ValueError("Require 0 < rho <= pi < 1 on the same pair population")
    positive = pi * softplus(-p).mean()
    negative = (1 - rho) * softplus(u).mean() - (pi - rho) * softplus(p).mean()
    return positive, negative


def conditional_nnpu(p, u, pi, rho):
    positive, negative = conditional_terms(p, u, pi, rho)
    # Match the existing gradient policy with beta=0 and gamma=1.
    loss = -negative if negative.detach().item() < 0 else positive + negative
    return loss, negative.detach()


def rn(p, u):
    return .5 * (softplus(-p).mean() + softplus(u).mean())


def numerical_checks(legacy, evaluation):
    def sp(x):
        return math.log1p(math.exp(x))

    def sigmoid(x):
        return 1 / (1 + math.exp(-x))

    def check_gradient(name, fn, x, expected_value, expected_grad):
        x = torch.tensor(x, dtype=torch.float64, requires_grad=True)
        value, negative = fn(x)
        assert not negative.requires_grad
        grad, = torch.autograd.grad(value, x)
        delta = 1e-6 * torch.eye(len(x), dtype=x.dtype)
        central = torch.stack([(fn(x + d)[0] - fn(x - d)[0]) / 2e-6 for d in delta])
        torch.testing.assert_close(grad, central, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(grad.numpy(), expected_grad, rtol=1e-12, atol=1e-12)
        assert math.isclose(value.item(), expected_value, abs_tol=1e-12)
        print(f"{name}: train={value.item():.9f}, negative={negative.item():.9f}, "
              f"gradient={grad.tolist()}, max FD error={(grad-central).abs().max().item():.2g}")
        return value.item()

    pi = .25
    g = lambda x: legacy(x[:1], x[1:], pi)
    check_gradient("D classic normal", g, [.3, -.2],
                   pi * sp(-.3) + sp(-.2) - pi * sp(.3), [-pi, sigmoid(-.2)])
    neg = sp(-4) - pi * sp(5)
    train_value = check_gradient("D classic correction", g, [5, -4], -neg,
                                 [pi * sigmoid(5), -sigmoid(-4)])
    val_value = pi * sp(-5) + max(0, neg)
    assert not math.isclose(train_value, val_value)
    print(f"D same correction tensor, clipped validation={val_value:.9f}")
    tolerated = lambda x: legacy(x[:1], x[1:], pi, beta=2.)
    check_gradient("D beta tolerance", tolerated, [5, -4], pi * sp(-5) + neg,
                   [-pi, sigmoid(-4)])
    scaled = lambda x: legacy(x[:1], x[1:], pi, gamma=.4)
    check_gradient("D gamma=.4", scaled, [5, -4], -.4 * neg,
                   [.4 * pi * sigmoid(5), -.4 * sigmoid(-4)])
    rho = .125
    h = lambda x: conditional_nnpu(x[:1], x[1:], pi, rho)
    conditional_neg = (1 - rho) * sp(-4) - (pi - rho) * sp(5)
    check_gradient("D conditional correction", h, [5, -4], -conditional_neg,
                   [(pi - rho) * sigmoid(5), -(1 - rho) * sigmoid(-4)])
    for label, fn in (("classic", g), ("conditional", h)):
        x = torch.nn.Parameter(torch.tensor([5., -4.], dtype=torch.float64))
        opt = torch.optim.SGD([x], lr=.1)
        loss, before = fn(x)
        loss.backward()
        opt.step()
        after = fn(x)[1]
        assert before < after < 0
        print(f"D {label} SGD negative risk: {before.item():.9f} -> {after.item():.9f}")

    p = torch.tensor([2.], dtype=torch.float64)
    u = torch.tensor([2.] + [-1.] * 6, dtype=torch.float64)
    marg = torch.cat((p, u))
    oracle = pi * sp(-2) + .75 * sp(-1)
    wrong = legacy(p, u, pi)[0].item()
    classical = legacy(p, marg, pi)[0].item()
    corrected = conditional_nnpu(p, u, pi, rho)[0].item()
    assert math.isclose(oracle, classical) and math.isclose(oracle, corrected)
    assert not math.isclose(oracle, wrong)
    assert conditional_terms(p, u, rho, rho)[1].item() == ((1-rho)*softplus(u).mean()).item()
    print(f"B exact 8 pairs: oracle={oracle:.9f}, marginal={classical:.9f}, "
          f"corrected={corrected:.9f}, legacy on conditional U={wrong:.9f}")

    p, u = torch.tensor([20.]), torch.tensor([19.])
    raw = evaluation.compute_legacy_proxy_metrics(p.numpy(), u.numpy())
    squashed = evaluation.compute_legacy_proxy_metrics(p.sigmoid().numpy(), u.sigmoid().numpy())
    for name in ("proxy_aupr", "proxy_auroc"):
        assert raw[name] == 1. and squashed[name] == .5
    print("Float32 ranking repro: AP and AUROC 1.0 (raw), 0.5 (sigmoid)")


def draw(seed, n, eta, prop):
    rng = np.random.default_rng(seed)
    x = rng.integers(len(eta), size=n)
    y = rng.random(n) < eta[x]
    s = y & (rng.random(n) < prop[x])
    marginal = rng.integers(len(eta), size=n)
    return tuple(torch.from_numpy(a) for a in (x[s], x[~s], marginal, x[y], x[~y]))


def population_metrics(logits, eta, prop):
    z = np.asarray(logits)
    risk = np.mean(eta * np.logaddexp(0, -z) + (1 - eta) * np.logaddexp(0, z))
    scores = np.tile(z, 2)
    labels = np.repeat([1, 0], z.size)
    true_weights = np.r_[eta, 1 - eta]
    annotated = eta * prop
    return np.array([risk, average_precision_score(labels, scores, sample_weight=true_weights),
                     roc_auc_score(labels, scores, sample_weight=true_weights),
                     average_precision_score(labels, scores, sample_weight=np.r_[annotated, 1 - annotated])])


def fixed_population_gaps(eta, prop):
    pi, rho = eta.mean(), np.mean(eta * prop)
    z = np.linspace(-2.5, 1.5, len(eta))
    pos, neg = np.logaddexp(0, -z), np.logaddexp(0, z)
    p_mass = eta * prop / rho
    u_mass = (1 - eta * prop) / (1 - rho)
    oracle = np.mean(eta * pos + (1 - eta) * neg)
    pos_p = np.mean(p_mass * pos)
    neg_p = np.mean(p_mass * neg)
    classic = pi * pos_p + neg.mean() - pi * neg_p
    old = pi * pos_p + np.mean(u_mass * neg) - pi * neg_p
    fixed = pi * pos_p + (1 - rho) * np.mean(u_mass * neg) - (pi - rho) * neg_p
    return np.array([classic, old, fixed]) - oracle


def synthetic(legacy):
    cases = [(pi, c, n, False) for pi, c, n in product((.05, .25), (.20, .85), (2000, 30000))]
    cases.append((.25, .0, 30000, True))
    for pi, c, n, biased in cases:
        eta = pi * RELATIVE_POSTERIOR
        # Alternating strata are high-degree. Prefer them during ascertainment.
        prop = np.where(np.arange(len(eta)) % 2 == 0, .85, .10) if biased else np.full_like(eta, c)
        rho = np.mean(eta * prop)
        assert np.isclose(eta.mean(), pi)
        gaps = fixed_population_gaps(eta, prop)
        if biased:
            assert abs(gaps[2]) > .01
        else:
            np.testing.assert_allclose(gaps[[0, 2]], 0, atol=1e-12)
        print(f"ABC {('degree-biased' if biased else 'SCAR')} pi={pi:.2f} "
              f"c_mean={rho/pi:.3f} n={n} rho={rho:.4f} "
              f"fixed-score risk bias (classic/legacy/corrected)={gaps.round(6).tolist()}")
        metrics = defaultdict(list)
        for seed in SEEDS:
            p, u, m, true_p, true_n = draw(seed, n, eta, prop)
            arms = {
                "classic": lambda z: legacy(z[p], z[m], pi),
                "legacy": lambda z: legacy(z[p], z[u], pi),
                "corrected": lambda z: conditional_nnpu(z[p], z[u], pi, rho),
                "RN": lambda z: (rn(z[p], z[u]), None),
                "oracle": lambda z: (pi * softplus(-z[true_p]).mean()
                                    + (1 - pi) * softplus(z[true_n]).mean(), None),
            }
            for name, objective in arms.items():
                z = torch.nn.Parameter(torch.zeros(len(eta), dtype=torch.float64))
                opt = torch.optim.Adam([z], lr=.06)
                corrections = 0
                for _ in range(350):
                    opt.zero_grad()
                    loss, negative = objective(z)
                    loss.backward()
                    opt.step()
                    corrections += int(negative is not None and negative.item() < 0)
                assert torch.isfinite(z).all()
                metrics[name].append(np.r_[population_metrics(z.detach().numpy(), eta, prop),
                                           corrections / 350])
        print("  means: true log loss / true AP / true AUROC / annotation AP / correction fraction")
        for name, rows in metrics.items():
            print(f"  {name:10s} " + " ".join(f"{v:.6f}" for v in np.mean(rows, axis=0)))
        bayes = population_metrics(np.log(eta / (1 - eta)), eta, prop)
        print("  Bayes      " + " ".join(f"{v:.6f}" for v in bayes))


def resolve_device(choice):
    """Resolve the requested compute device without silently ignoring explicit CUDA."""
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return torch.device(choice)


def unique_csv_path(requested):
    """Always create a NEW CSV; never overwrite an earlier experiment."""
    if requested is not None:
        return requested
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return Path("results") / f"nnpu_conditional_u_control_{timestamp}.csv"


def validation_control(matrices, core, evaluation, legacy, seeds, priors, epochs,
                       device, output_csv):
    ml, ls, ms = matrices
    mi_sim, lnc_sim = core.build_similarity_views(ls, ms)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "seed", "model", "pi", "rho_train", "device", "train_P", "train_U",
        "tune_P", "tune_U", "report_P", "report_U", "selected_epoch",
        "best_tune_proxy_aupr", "report_proxy_aupr", "report_proxy_auroc",
        "correction_rate", "optimizer_updates", "paired_delta_ap_vs_legacy",
        "elapsed_seconds", "notes",
    ]
    # Opening with 'x' prevents clobbering previous results, even for an explicit path.
    with output_csv.open("x", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        csv_file.flush()
        for seed in seeds:
            run_seed(seed, ml, mi_sim, lnc_sim, core, evaluation, legacy,
                     priors, epochs, device, writer, csv_file)
    print(f"Results saved to: {output_csv}", flush=True)


def run_seed(seed, ml, mi_sim, lnc_sim, core, evaluation, legacy,
             priors, epochs, device, writer, csv_file):
    split = core.split_pair_indices(ml, seed)
    train = split["pos_train"], split["unl_train"]
    rng = np.random.default_rng(seed)
    halves = [np.array_split(rng.permutation(split[key]), [len(split[key]) // 2])
              for key in ("pos_val", "unl_val")]
    tune, report = (halves[0][0], halves[1][0]), (halves[0][1], halves[1][1])
    rho = len(train[0]) / sum(map(len, train))
    if any(not rho <= pi < 1 for pi in priors):
        raise ValueError(f"All priors must satisfy rho_train={rho:.6f} <= pi < 1")
    if min(map(len, (*train, *tune, *report))) == 0:
        raise ValueError("The train and validation partitions each require P and U")
    # Only training P enters the interaction view. Materialize pair features on demand.
    train_ml = np.zeros(ml.shape, dtype=np.float64, order="C")
    train_ml.ravel()[train[0]] = 1
    mi_ml, lnc_ml = core.build_ml_view(train_ml)
    mi = np.column_stack((mi_sim, mi_ml)).astype(np.float32)
    lnc = np.column_stack((lnc_sim, lnc_ml)).astype(np.float32)
    degree_mi, degree_lnc = train_ml.sum(axis=1), train_ml.sum(axis=0)

    def features(ids):
        # DataLoader IDs are CPU tensors. Keep pair indexing off the GPU,
        # then transfer only the small float32 feature batch to the model device.
        if isinstance(ids, torch.Tensor):
            ids = ids.detach().cpu().numpy()
        i, j = divmod(np.asarray(ids, dtype=np.int64), ml.shape[1])
        x = np.column_stack((mi[i], lnc[j]))
        return torch.from_numpy(x).to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def logits(model, ids):
        # Evaluation consumes NumPy arrays; avoid .numpy() on CUDA tensors.
        chunks = []
        for part in np.array_split(np.asarray(ids, dtype=np.int64),
                                   max(1, math.ceil(len(ids) / 4096))):
            chunks.append(model(features(part)).detach().cpu())
        return torch.cat(chunks).numpy()

    def metrics(scores):
        result = evaluation.compute_legacy_proxy_metrics(*scores)
        return result["proxy_aupr"], result["proxy_auroc"]

    print(f"Validation control seed={seed} device={device} "
          f"rho_train={rho:.6f}, train={tuple(map(len, train))}, "
          f"tune={tuple(map(len, tune))}, report={tuple(map(len, report))}", flush=True)
    arms = [("RN", None)] + [(method, pi) for pi in priors
                             for method in ("legacy", "corrected")]
    reporting = {}
    for method, pi in arms:
        arm_start = time.perf_counter()
        # core.make_model re-seeds the RNG identically for every arm.
        # Separate, identically-seeded DataLoader generators also preserve
        # the P and U batch permutations across legacy and corrected arms.
        model = core.make_model(mi.shape[1] + lnc.shape[1], seed, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-5)
        p_loader, u_loader = [DataLoader(ids, batch_size=BATCH, shuffle=True,
                                        generator=torch.Generator().manual_seed(s))
                              for ids, s in zip(train, (seed + 1, seed))]
        best_ap, best_epoch, best_state, corrections, updates = -1., 0, None, 0, 0
        for epoch in range(1, epochs + 1):
            model.train()
            for u_ids, p_ids in zip(u_loader, cycle(p_loader)):
                optimizer.zero_grad()
                p, u = model(features(p_ids)), model(features(u_ids))
                if method == "RN":
                    loss, neg = rn(p, u), None
                elif method == "legacy":
                    loss, neg = legacy(p, u, pi)
                else:
                    loss, neg = conditional_nnpu(p, u, pi, rho)
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"Nonfinite {method} loss at seed {seed}, epoch {epoch}")
                corrections += int(neg is not None and neg.item() < 0)
                updates += 1
                loss.backward()
                optimizer.step()
            model.eval()
            ap, _ = metrics([logits(model, ids) for ids in tune])
            if ap > best_ap:
                best_ap, best_epoch = ap, epoch
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            print(f"    seed={seed} {method} pi={pi} "
                  f"epoch={epoch:2d}/{epochs} tune_AP={ap:.6f} "
                  f"best_epoch={best_epoch} best_AP={best_ap:.6f}", flush=True)
        model.load_state_dict(best_state)
        ap, auc = metrics([logits(model, ids) for ids in report])
        reporting[method, pi] = ap
        delta = (ap - reporting["legacy", pi]) if method == "corrected" else ""
        writer.writerow({
            "seed": seed, "model": method, "pi": "" if pi is None else pi,
            "rho_train": rho, "device": str(device),
            "train_P": len(train[0]), "train_U": len(train[1]),
            "tune_P": len(tune[0]), "tune_U": len(tune[1]),
            "report_P": len(report[0]), "report_U": len(report[1]),
            "selected_epoch": best_epoch, "best_tune_proxy_aupr": best_ap,
            "report_proxy_aupr": ap, "report_proxy_auroc": auc,
            "correction_rate": corrections / updates, "optimizer_updates": updates,
            "paired_delta_ap_vs_legacy": delta,
            "elapsed_seconds": round(time.perf_counter() - arm_start, 3),
            "notes": ("Fixed numerical pi across legacy and corrected arms; "
                      "not necessarily the same prevalence interpretation"),
        })
        csv_file.flush()
        print(f"  {method:9s} pi={pi} epoch={best_epoch} updates={updates} "
              f"correction={corrections/updates:.4f} report_AP={ap:.6f} "
              f"AUROC={auc:.6f} paired_delta={delta}", flush=True)

    i, j = divmod(np.concatenate(report), ml.shape[1])
    svd = np.einsum("ij,ij->i", mi_ml[i], lnc_ml[j])
    degree = np.log1p(degree_mi[i]) + np.log1p(degree_lnc[j])
    for label, scores in (("SVD", svd), ("degree", degree)):
        ap, auc = metrics(np.split(scores, [len(report[0])]))
        writer.writerow({"seed": seed, "model": label, "rho_train": rho,
                         "device": str(device), "train_P": len(train[0]),
                         "train_U": len(train[1]), "tune_P": len(tune[0]),
                         "tune_U": len(tune[1]), "report_P": len(report[0]),
                         "report_U": len(report[1]), "report_proxy_aupr": ap,
                         "report_proxy_auroc": auc,
                         "notes": "Train-only feature baseline; report pool only"})
        csv_file.flush()
        print(f"  {label:9s} report_AP={ap:.6f} AUROC={auc:.6f}", flush=True)
    for pi in priors:
        delta = reporting["corrected", pi] - reporting["legacy", pi]
        print(f"  paired corrected - legacy AP, pi={pi}: {delta:+.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Source ZIP or checkout")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--data-dir", type=Path, help="Directory with the three SPMLMI matrices")
    mode.add_argument("--control-smoke", action="store_true", help="Run the control on a toy matrix")
    parser.add_argument("--prior", type=float, nargs="+", default=[.05, .10, .15],
                        help="Fixed numerical pi settings; all must be >= train rho")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Device for validation model training (default: auto)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS),
                        help="One or more seeds for real-data validation (default: 42 123 2026)")
    parser.add_argument("--output-csv", type=Path,
                        help="New CSV file for validation summaries; refuses to overwrite")
    args = parser.parse_args()
    if args.epochs < 1 or not args.prior or len(set(args.prior)) != len(args.prior):
        parser.error("Use positive epochs and distinct priors")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide one or more distinct seeds")
    if any(not 0 < p < 1 or not math.isfinite(p) for p in args.prior):
        parser.error("Priors must be finite and between zero and one")
    # Required by deterministic CUDA cuBLAS algorithms on supported PyTorch builds.
    # Must be set before the first CUDA context is initialized.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = resolve_device(args.device)
    print(f"Compute device: {device}", flush=True)
    legacy = source_module(args.source, "pu_loss").nnpu_risk
    evaluation = source_module(args.source, "evaluation")
    if args.data_dir or args.control_smoke:
        core = source_module(args.source, "benchmark_core")
        output_csv = unique_csv_path(args.output_csv)
        if args.control_smoke:
            print("SYNTHETIC VALIDATION CONTROL SMOKE")
            rng = np.random.default_rng(8)
            a, b = rng.normal(size=(38, 8)), rng.normal(size=(47, 8))
            ml = (rng.random((len(a), len(b))) < .10).astype(float)
            validation_control((ml, b @ b.T, a @ a.T), core, evaluation, legacy,
                               args.seeds[:1], (.15,), 2, device, output_csv)
        else:
            validation_control(core.load_matrices(args.data_dir), core, evaluation, legacy,
                               args.seeds, args.prior, args.epochs, device, output_csv)
    else:
        numerical_checks(legacy, evaluation)
        synthetic(legacy)


if __name__ == "__main__":
    main()
