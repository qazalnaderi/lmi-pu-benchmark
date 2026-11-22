"""Fixed top-10 similarity transfer. Transductive interaction-cold proxy evaluation."""
import argparse
import csv
from datetime import datetime, timezone
import importlib.util
from pathlib import Path
import sys
import numpy as np

K = 10
METRICS = ("report_ap", "report_auroc", "recall_100", "recall_500", "within_warm_auc")


def load_audit(path):
    spec = importlib.util.spec_from_file_location("cold_transfer_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def transfer(train, similarity, held, axis):
    """Only positive finite weights. Ties favor lower node ID. Empty rows score zero."""
    oriented = train if axis == "miRNA" else train.T
    if similarity.shape != (len(oriented), len(oriented)):
        raise ValueError("Similarity axis does not match interaction axis")
    if np.any(oriented[held]):
        raise ValueError("Held entities have training interactions")
    warm = np.setdiff1d(np.arange(len(oriented)), held)
    scores = np.zeros_like(oriented, dtype=float)
    counts = []
    for node in held:
        weights = similarity[node, warm]
        valid = np.isfinite(weights) & (weights > 0)
        candidates = warm[valid]
        order = np.lexsort((candidates, -weights[valid]))[:K]
        neighbors = candidates[order]
        counts.append(len(neighbors))
        if len(neighbors):
            w = similarity[node, neighbors].astype(float)
            w = w / w.max()
            w /= w.sum()
            scores[node] = w @ oriented[neighbors]
    return (scores if axis == "miRNA" else scores.T), counts


def self_test(audit):
    train = np.array([[0, 0], [1, 0], [0, 1], [0, 0]], dtype=float)
    sim = np.eye(4)
    sim[0] = [100, 3, 1, 99]
    sim[3] = [99, -1, 0, 100]
    scores, counts = transfer(train, sim, np.array([0, 3]), "miRNA")
    np.testing.assert_allclose(scores[0], [.75, .25])
    np.testing.assert_array_equal(scores[3], 0)
    assert counts == [2, 0]
    other, _ = transfer(train.T, sim, np.array([0, 3]), "lncRNA")
    np.testing.assert_array_equal(other, scores.T)
    try:
        transfer(np.ones_like(train), sim, np.array([0]), "miRNA")
    except ValueError:
        pass
    else:
        raise AssertionError("Contaminated training matrix accepted")
    assert audit.within_warm_auc([1, 0, 4, 3], [1, 0, 1, 0], [0, 0, 1, 1])[0] == 1
    assert audit.within_warm_auc([0, 1], [1, 0], [0, 0])[0] == 0
    assert audit.within_warm_auc([1, 1], [1, 0], [0, 0])[0] == .5
    # Real trial construction, synthetic labels only. Reference feature fitting is reused.
    core = audit.read_core(ARGS.repo)
    rng = np.random.default_rng(810)
    ml = (rng.random((70, 75)) < .16).astype(float)
    a, b = rng.normal(size=(70, 9)), rng.normal(size=(75, 9))
    ls, ms = b @ b.T, a @ a.T
    sim_views = core.build_similarity_views(ls, ms)
    for axis in ("miRNA", "lncRNA"):
        trial = audit.make_trial(core, ml, sim_views, 42, axis, .2)
        matrix = np.zeros(ml.shape)
        matrix.ravel()[trial["train"][0]] = 1
        ids = np.concatenate(trial["report"])
        assert not matrix.ravel()[ids].any()
        result, _ = transfer(matrix, ms if axis == "miRNA" else ls, trial["held"], axis)
        changed = ml.copy()
        changed.ravel()[ids] = 1 - changed.ravel()[ids]
        # Changing reporting annotations cannot change a scorer built from retained training.
        matrix2 = np.zeros(ml.shape)
        matrix2.ravel()[trial["train"][0]] = changed.ravel()[trial["train"][0]]
        result2, _ = transfer(matrix2, ms if axis == "miRNA" else ls, trial["held"], axis)
        np.testing.assert_array_equal(result, result2)
        i, j = divmod(ids, ml.shape[1])
        np.testing.assert_array_equal(i * ml.shape[1] + j, ids)
    print("PASS: axes, scores, neighbor exclusion, empty fallback, held-edge rejection, "
          "report-label isolation, pair indexing, within-warm AUROC")


def main():
    global ARGS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--audit", type=Path, default=Path("scripts/cold_rna_final_audit.py"))
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-csv", type=Path)
    ARGS = parser.parse_args()
    audit = load_audit(ARGS.audit)
    if ARGS.self_test:
        self_test(audit)
        return
    if ARGS.data_dir is None:
        parser.error("--data-dir is required")
    core = audit.read_core(ARGS.repo)
    ml, ls, ms = core.load_matrices(ARGS.data_dir)
    views = core.build_similarity_views(ls, ms)
    print("Transductive interaction-cold; annotation proxies. Exact LS/MS provenance and "
          "identifier alignment UNVERIFIED. k=10; finite positive weights normalized "
          "to sum one; negatives/zeros excluded; no eligible neighbors => zero scores. "
          "Warm neighbors are all non-held entities, including zero-degree entities.")
    rows = []
    for seed in (42, 123, 2026):
        for axis in ("miRNA", "lncRNA"):
            trial = audit.make_trial(core, ml, views, seed, axis, .2)
            train = np.zeros(ml.shape)
            train.ravel()[trial["train"][0]] = 1
            scores, counts = transfer(train, ms if axis == "miRNA" else ls, trial["held"], axis)
            ids = np.concatenate(trial["report"])
            i, j = divmod(ids, ml.shape[1])
            degree = np.log1p(trial["lnc_degree"][j] if axis == "miRNA" else trial["mi_degree"][i])
            for arm, s in (("similarity_transfer", scores[i, j]),
                           ("warm_degree", degree), ("svd_direct", np.zeros(len(ids)))):
                p, u = np.split(s, [len(trial["report"][0])])
                row = audit.score_diagnostics(trial, arm, p, u)
                row.update(seed=seed, axis=axis, k=K, held_nodes=len(trial["held"]),
                           empty_neighbors=counts.count(0), min_neighbors=min(counts),
                           report_p=len(p), report_u=len(u),
                           notes="Transductive; annotation proxies; LS/MS provenance/alignment UNVERIFIED")
                rows.append(row)
            r = rows[-3]
            print(f"{seed} cold-{axis}: AP={r['report_ap']:.6f} "
                  f"AUROC={r['report_auroc']:.6f} WithinWarm={r['within_warm_auc']:.6f} "
                  f"varying={r['warm_groups_varying']}/{r['warm_groups_total']} "
                  f"empty_neighbors={r['empty_neighbors']}")
    path = ARGS.output_csv or Path("results") / (
        "cold_rna_similarity_transfer_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for axis in ("miRNA", "lncRNA"):
        for arm in ("similarity_transfer", "warm_degree", "svd_direct"):
            group = [r for r in rows if r["axis"] == axis and r["arm"] == arm]
            print(axis, arm, "three-seed means", " ".join(
                f"{key}={np.mean([r[key] for r in group]):.6f}" for key in METRICS))
    print("CSV:", path)


if __name__ == "__main__":
    main()
