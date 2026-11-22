"""Exploratory held-profile permutation control. Fixed k=10, 200 random permutations."""
import argparse
import csv
from datetime import datetime, timezone
import importlib.util
from pathlib import Path
import numpy as np

B = 200


def load(path):
    spec = importlib.util.spec_from_file_location("permutation_dependency", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def permutations(seed, axis, size):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 701 if axis == "miRNA" else 709]))
    return [rng.permutation(size) for _ in range(B)]


def evaluate(audit, profiles, held, ids, n_lnc, axis, n_p, order):
    i, j = divmod(ids, n_lnc)
    cold, warm = (i, j) if axis == "miRNA" else (j, i)
    scores = profiles[order[np.searchsorted(held, cold)], warm]
    ap, auc = audit.metrics(scores[:n_p], scores[n_p:])
    labels = np.r_[np.ones(n_p, dtype=np.int8), np.zeros(len(ids)-n_p, dtype=np.int8)]
    within = audit.within_warm_auc(scores, labels, warm)[0]
    return np.array([ap, auc, within])


def self_test(transfer, audit, core):
    transfer.ARGS = argparse.Namespace(repo=ARGS.repo)
    transfer.self_test(audit)
    rng = np.random.default_rng(810)
    ml = (rng.random((70, 75)) < .16).astype(float)
    a, b = rng.normal(size=(70, 9)), rng.normal(size=(75, 9))
    ls, ms = b @ b.T, a @ a.T
    sim = core.build_similarity_views(ls, ms)
    for axis in ("miRNA", "lncRNA"):
        trial = audit.make_trial(core, ml, sim, 42, axis, .2)
        held = trial["held"]
        train = np.zeros_like(ml)
        train.ravel()[trial["train"][0]] = 1
        similarity = ms if axis == "miRNA" else ls
        original, _ = transfer.transfer(train, similarity, held, axis)
        profiles = (original if axis == "miRNA" else original.T)[held]
        ids = np.concatenate(trial["report"])
        n_p = len(trial["report"][0])
        identity = np.arange(len(held))
        obs = evaluate(audit, profiles, held, ids, 75, axis, n_p, identity)
        direct = original.ravel()[ids]
        np.testing.assert_array_equal(obs[:2], audit.metrics(direct[:n_p], direct[n_p:]))
        orders = permutations(42, axis, len(held))
        np.testing.assert_array_equal(orders, permutations(42, axis, len(held)))
        for order in orders:
            np.testing.assert_array_equal(np.sort(order), identity)
        # Row permutation of held-to-warm similarity must equal cached score permutation.
        order = orders[0]
        shuffled = similarity.copy()
        warm = np.setdiff1d(np.arange(len(similarity)), held)
        shuffled[np.ix_(held, warm)] = similarity[np.ix_(held[order], warm)]
        recomputed, _ = transfer.transfer(train, shuffled, held, axis)
        np.testing.assert_array_equal((recomputed if axis == "miRNA" else recomputed.T)[held], profiles[order])
        constant = evaluate(audit, np.zeros_like(profiles), held, ids, 75, axis, n_p, order)
        np.testing.assert_allclose(constant, [n_p / len(ids), .5, .5])
    print("PASS: identity, explicit profile shuffle equivalence, score alignment, "
          "split isolation, reproducibility, constant controls")


def main():
    global ARGS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--audit", type=Path, default=Path("scripts/cold_rna_final_audit.py"))
    parser.add_argument("--transfer", type=Path, default=Path("scripts/cold_rna_similarity_transfer.py"))
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-csv", type=Path)
    ARGS = parser.parse_args()
    transfer, audit = load(ARGS.transfer), load(ARGS.audit)
    if transfer.K != 10:
        raise ValueError("Requires original fixed k=10 transfer")
    core = audit.read_core(ARGS.repo)
    if ARGS.self_test:
        self_test(transfer, audit, core)
        return
    if ARGS.data_dir is None:
        parser.error("--data-dir required")
    ml, ls, ms = core.load_matrices(ARGS.data_dir)
    for name, matrix in (("LS", ls), ("MS", ms)):
        print(name, "shape", matrix.shape, "range", (matrix.min(), matrix.max()),
              "max asymmetry", np.abs(matrix-matrix.T).max(),
              "diagonal range", (matrix.diagonal().min(), matrix.diagonal().max()))
    print("EXPLORATORY transductive annotation recovery. LS/MS identity and provenance "
          "UNVERIFIED. Null assumes exchangeable held profiles. 200 permutations; "
          "95% central null percentile interval; upper-tail p=(1+count(null>=observed))/201.")
    sim = core.build_similarity_views(ls, ms)
    rows = []
    for seed in (42, 123, 2026):
        for axis in ("miRNA", "lncRNA"):
            trial = audit.make_trial(core, ml, sim, seed, axis, .2)
            held = trial["held"]
            train = np.zeros_like(ml)
            train.ravel()[trial["train"][0]] = 1
            ids = np.concatenate(trial["report"])
            n_p = len(trial["report"][0])
            original, _ = transfer.transfer(train, ms if axis == "miRNA" else ls, held, axis)
            profiles = (original if axis == "miRNA" else original.T)[held]
            obs = evaluate(audit, profiles, held, ids, ml.shape[1], axis, n_p, np.arange(len(held)))
            direct = original.ravel()[ids]
            np.testing.assert_array_equal(obs[:2], audit.metrics(direct[:n_p], direct[n_p:]))
            i, j = divmod(ids, ml.shape[1])
            warm_ids = j if axis == "miRNA" else i
            degree_by_warm = trial["lnc_degree"] if axis == "miRNA" else trial["mi_degree"]
            degree = np.log1p(degree_by_warm[warm_ids])
            degree_metrics = audit.metrics(degree[:n_p], degree[n_p:])
            null = []
            for order in permutations(seed, axis, len(held)):
                null.append(evaluate(audit, profiles, held, ids, ml.shape[1], axis, n_p, order))
                np.testing.assert_array_equal(degree, np.log1p(degree_by_warm[warm_ids]))
            null = np.array(null)
            for col, metric in enumerate(("proxy_ap", "proxy_auroc", "within_warm_auc")):
                values = null[:, col]
                if not np.isfinite(values).all() or not np.isfinite(obs[col]):
                    raise ValueError("Undefined permutation metric")
                lo, hi = np.percentile(values, [2.5, 97.5])
                row = dict(seed=seed, axis=axis, metric=metric, observed=obs[col],
                           null_mean=values.mean(), null_p025=lo, null_p975=hi,
                           p_upper=(1+np.count_nonzero(values >= obs[col]))/(B+1),
                           permutations=B, k=10, degree_unchanged=True,
                           degree_ap=degree_metrics[0], degree_auroc=degree_metrics[1],
                           report_p=n_p, report_u=len(ids)-n_p,
                           notes="EXPLORATORY; transductive; provenance/alignment UNVERIFIED")
                rows.append(row)
                print(seed, axis, metric, "observed", round(obs[col], 6),
                      "null", round(values.mean(), 6), "p", round(row["p_upper"], 6))
    path = ARGS.output_csv or Path("results") / (
        "cold_rna_similarity_permutation_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("CSV:", path)


if __name__ == "__main__":
    main()
