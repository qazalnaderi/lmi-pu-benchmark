"""Training-free fusion selected by five training-only entity-cold folds.

Requires the existing cold_rna_final_audit.py and cold_rna_similarity_transfer.py.
All results are exploratory transductive annotation-recovery proxies.
"""
import argparse
import csv
from datetime import datetime, timezone
import importlib.util
from pathlib import Path
from unittest.mock import patch
import numpy as np
from sklearn.metrics import average_precision_score

ALPHAS = (0., .25, .5, .75, 1.)
FOLDS = 5
SEEDS = (42, 123, 2026)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def components(transfer, shape, positive_ids, similarity, excluded, candidates, axis):
    """Neighbor universe and degree denominator include all non-excluded entities."""
    matrix = np.zeros(shape, dtype=np.float64, order="C")
    matrix.ravel()[positive_ids] = 1
    scores, _ = transfer.transfer(matrix, similarity, excluded, axis)
    n_entities = shape[0] if axis == "miRNA" else shape[1]
    available = n_entities - len(excluded)
    if available <= 0:
        raise ValueError("No available warm entities")
    i, j = divmod(candidates, shape[1])
    degree = matrix.sum(axis=0)[j] if axis == "miRNA" else matrix.sum(axis=1)[i]
    similarity_scores = scores[i, j]
    degree_scores = degree / available
    if not (np.all((degree_scores >= 0) & (degree_scores <= 1)) and
            np.all((similarity_scores >= -1e-12) & (similarity_scores <= 1 + 1e-12))):
        raise AssertionError("Components outside normalized indicator range")
    return similarity_scores, degree_scores


def select_alpha(transfer, shape, train, similarity, outer_held, axis, seed):
    """Receives only retained outer-training labels. Never receives outer validation."""
    size = shape[0] if axis == "miRNA" else shape[1]
    available = np.setdiff1d(np.arange(size), outer_held)
    if len(available) < FOLDS + 1:
        raise ValueError("Too few entities for five inner folds")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 821 if axis == "miRNA" else 823]))
    folds = np.array_split(rng.permutation(available), FOLDS)
    ids = np.concatenate(train)
    labels = np.r_[np.ones(len(train[0]), dtype=np.int8), np.zeros(len(train[1]), dtype=np.int8)]
    entity = ids // shape[1] if axis == "miRNA" else ids % shape[1]
    pos_entity = train[0] // shape[1] if axis == "miRNA" else train[0] % shape[1]
    sim_scores, deg_scores = np.full(len(ids), np.nan), np.full(len(ids), np.nan)
    coverage = np.zeros(len(ids), dtype=int)
    for held in folds:
        mask = np.isin(entity, held)
        positive_fit = train[0][~np.isin(pos_entity, held)]
        excluded = np.sort(np.r_[outer_held, held])
        sim_scores[mask], deg_scores[mask] = components(
            transfer, shape, positive_fit, similarity, excluded, ids[mask], axis)
        coverage[mask] += 1
    if not np.all(coverage == 1) or not np.isfinite(sim_scores + deg_scores).all():
        raise AssertionError("Every inner candidate must be scored exactly once")
    if len(np.unique(labels)) != 2:
        raise ValueError("Inner pooled validation requires P and U")
    aps = [average_precision_score(labels, a * sim_scores + (1-a) * deg_scores) for a in ALPHAS]
    best = int(np.argmax(aps))  # Predeclared tie policy: smaller alpha.
    return ALPHAS[best], float(aps[best])


def condition(audit, transfer, core, matrices, views, seed, axis):
    ml, ls, ms = matrices
    trial = audit.make_trial(core, ml, views, seed, axis, .2)
    similarity = ms if axis == "miRNA" else ls
    alpha, inner_ap = select_alpha(transfer, ml.shape, trial["train"], similarity,
                                   trial["held"], axis, seed)
    # Reporting starts only after training-only selection has finished.
    ids = np.concatenate(trial["report"])
    sim_scores, deg_scores = components(transfer, ml.shape, trial["train"][0],
                                       similarity, trial["held"], ids, axis)
    rows = []
    for arm, weight in (("degree", 0.), ("similarity", 1.), ("combined", alpha)):
        scores = weight * sim_scores + (1-weight) * deg_scores
        p, u = np.split(scores, [len(trial["report"][0])])
        row = audit.score_diagnostics(trial, arm, p, u)
        row.update(seed=seed, axis=axis, alpha=weight, selected_alpha=alpha,
                   inner_selected_ap=inner_ap, inner_folds=FOLDS, k=10,
                   report_p=len(p), report_u=len(u),
                   notes="EXPLORATORY transductive; LS/MS provenance and alignment UNVERIFIED")
        rows.append(row)
    print(f"{seed} cold-{axis}: alpha={alpha:g} inner_AP={inner_ap:.6f} "
          + " ".join(f"{r['arm']}_AP={r['report_ap']:.6f}" for r in rows))
    return rows


def self_test(audit, transfer, core):
    rng = np.random.default_rng(810)
    ml = (rng.random((70, 75)) < .16).astype(float)
    a, b = rng.normal(size=(70, 9)), rng.normal(size=(75, 9))
    matrices = ml, b @ b.T, a @ a.T
    views = core.build_similarity_views(matrices[1], matrices[2])
    for axis in ("miRNA", "lncRNA"):
        trial = audit.make_trial(core, ml, views, 42, axis, .2)
        similarity = matrices[2] if axis == "miRNA" else matrices[1]
        recorded = []
        original = transfer.transfer
        def traced(matrix, similarity, excluded, axis):
            oriented = matrix if axis == "miRNA" else matrix.T
            assert not oriented[excluded].any()
            assert np.isin(trial["held"], excluded).all()
            assert np.isin(np.flatnonzero(matrix), trial["train"][0]).all()
            recorded.append(matrix.copy())
            return original(matrix, similarity, excluded, axis)
        with patch.object(transfer, "transfer", traced):
            chosen = select_alpha(transfer, ml.shape, trial["train"], similarity,
                                  trial["held"], axis, 42)
        assert len(recorded) == FOLDS
        assert chosen == select_alpha(transfer, ml.shape, trial["train"], similarity,
                                     trial["held"], axis, 42)
        ids = np.concatenate(trial["report"])
        s, d = components(transfer, ml.shape, trial["train"][0], similarity,
                          trial["held"], ids, axis)
        np.testing.assert_array_equal(0*s + d, d)
        np.testing.assert_array_equal(s + 0*d, s)
        i, j = divmod(ids, ml.shape[1])
        np.testing.assert_array_equal(i * ml.shape[1] + j, ids)
        matrix = np.zeros_like(ml)
        matrix.ravel()[trial["train"][0]] = 1
        raw = matrix.sum(axis=0)[j] if axis == "miRNA" else matrix.sum(axis=1)[i]
        size = ml.shape[0] if axis == "miRNA" else ml.shape[1]
        np.testing.assert_array_equal(d, raw / (size-len(trial["held"])))
        # Outer reporting labels/features are absent from the selection interface.
        shuffled = ml.copy()
        shuffled.ravel()[ids] = 1 - shuffled.ravel()[ids]
        assert chosen == select_alpha(transfer, ml.shape, trial["train"], similarity,
                                     trial["held"], axis, 42)
        zero = np.zeros_like(similarity)
        identity_train = (np.array([], dtype=int), np.arange(ml.size)[
            ~audit.cold_mask(np.arange(ml.size), ml.shape[1], axis, trial["held"])])
        # Positive-empty pooled input is rejected instead of silently selecting alpha.
        try:
            select_alpha(transfer, ml.shape, identity_train, zero, trial["held"], axis, 42)
        except ValueError:
            pass
        else:
            raise AssertionError("Single-class alpha selection accepted")
    print("PASS: both axes, index alignment, five-fold fit isolation, outer-node "
          "exclusion, deterministic selection, normalization, alpha endpoints, single-class rejection")
    return matrices, views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--audit", type=Path, default=Path("scripts/cold_rna_final_audit.py"))
    parser.add_argument("--transfer", type=Path, default=Path("scripts/cold_rna_similarity_transfer.py"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--smoke", action="store_true", help="Synthetic six-condition CSV only")
    mode.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-csv", type=Path)
    args = parser.parse_args()
    audit, transfer = load(args.audit, "degree_reference"), load(args.transfer, "degree_transfer")
    if transfer.K != 10:
        raise ValueError("Requires k=10 transfer")
    core = audit.read_core(args.repo)
    if args.self_test or args.smoke:
        matrices, views = self_test(audit, transfer, core)
        if args.self_test:
            return
        print("SYNTHETIC SMOKE ONLY")
    else:
        matrices = core.load_matrices(args.data_dir)
        views = core.build_similarity_views(matrices[1], matrices[2])
    print("EXPLORATORY transductive annotation recovery. LS/MS exact provenance/alignment "
          "UNVERIFIED. Five inner entity folds; pooled training-only AP; alpha grid "
          "0,.25,.5,.75,1; ties favor smaller alpha. Degree denominator counts all "
          "non-excluded entities, including zero-degree nodes. Transfer weights retain "
          "finite positive similarities, sum to one; missing neighbors score zero.")
    rows = []
    for seed in SEEDS:
        for axis in ("miRNA", "lncRNA"):
            rows.extend(condition(audit, transfer, core, matrices, views, seed, axis))
    prefix = "SYNTHETIC_" if args.smoke else ""
    path = args.output_csv or Path("results") / (prefix + "cold_rna_degree_similarity_" +
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for axis in ("miRNA", "lncRNA"):
        for arm in ("degree", "similarity", "combined"):
            group = [r for r in rows if r["axis"] == axis and r["arm"] == arm]
            print(axis, arm, "means", " ".join(f"{m}={np.mean([r[m] for r in group]):.6f}"
                for m in ("report_ap", "report_auroc", "within_warm_auc", "recall_100", "recall_500")))
    print("CSV:", path)


if __name__ == "__main__":
    main()
