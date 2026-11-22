"""Synthetic tests only. No real data is touched. Run:
python -m unittest discover -s scripts/pu_cold -p "test_*.py" -v"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import pu_cold_features as F
import pu_cold_losses as L
import pu_cold_model as M
import pu_cold_gate as G

D = 65


def synth(n_q=60, n_t=40, n_clusters=4, c_label=0.5, seed=0):
    """Clustered RNAs; A_true by cluster affinity; labeled A = SCAR subsample of A_true."""
    r = np.random.default_rng(seed)
    cq, ct = r.integers(0, n_clusters, n_q), r.integers(0, n_clusters, n_t)
    cent = r.normal(0, 1, (n_clusters, D))
    Xq = cent[cq] + 0.3 * r.normal(size=(n_q, D))
    Xt = cent[ct] + 0.3 * r.normal(size=(n_t, D))
    aff = r.uniform(0.02, 0.05, (n_clusters, n_clusters))
    aff[np.arange(n_clusters), np.arange(n_clusters)] = 0.5
    A_true = (r.uniform(size=(n_q, n_t)) < aff[cq][:, ct]).astype(int)
    A = A_true * (r.uniform(size=A_true.shape) < c_label)
    return Xq, Xt, A, A_true


class TestAlignment(unittest.TestCase):
    def test_loader_missing_never_imputed_and_alignment(self):
        r = np.random.default_rng(1)
        ids = [f"mir{i}" for i in range(20)]
        X = r.normal(size=(20, D)) + 5
        df = pd.DataFrame(X, columns=[f"f{j}" for j in range(D)])
        df.insert(0, "rna_id", ids)
        df.iloc[3, 1:] = np.nan          # unresolved (NaN)
        df.iloc[7, 1:] = 0.0             # suspected silent zero-imputation
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "f.csv"
            df.to_csv(p, index=False)
            seq = F.load_sequence_features(p, "rna_id", D, extra_missing_ids=["mir11"])
            self.assertEqual(set(seq.reasons), {"mir3", "mir7", "mir11"})
            self.assertTrue(np.isnan(seq.X[[3, 7, 11]]).all())      # NaN, not 0 / mean
            self.assertTrue(np.isfinite(seq.X[~seq.missing]).all())
            with self.assertRaises(ValueError):
                F.load_sequence_features(p, "rna_id", D + 1)        # wrong dim
            # matrix order is a shuffled subset incl. an id absent from the table
            order = ["mir5", "mir0", "mir3", "ghost", "mir19", "mir7"]
            Xa, miss = F.align_features_to_ids(seq, order)
            self.assertEqual(list(miss), [False, False, True, True, False, True])
            np.testing.assert_allclose(Xa[0], X[5], rtol=1e-12)
            np.testing.assert_allclose(Xa[1], X[0], rtol=1e-12)
            np.testing.assert_allclose(Xa[4], X[19], rtol=1e-12)
            self.assertTrue(np.isnan(Xa[[2, 3, 5]]).all())

    def test_missing_excluded_from_pool_and_model_input(self):
        Xq, Xt, A, _ = synth()
        qv = np.ones(60, bool); qv[[2, 9, 15]] = False; Xq[~qv] = np.nan
        tv = np.ones(40, bool); tv[[4, 30]] = False; Xt[~tv] = np.nan
        train = np.arange(0, 45)
        allowed = np.zeros_like(A, bool)
        allowed[train] = True
        training_view = A.copy(); training_view[~allowed] = 0
        prep = M.prepare_training(training_view, Xq, Xt, qv, tv, train, allowed,
                                  n_folds=5, k=5, seed=0)
        pool = prep["pool"]
        self.assertFalse(np.isin(pool.q, [2, 9, 15]).any())
        self.assertFalse(np.isin(pool.t, [4, 30]).any())
        x = prep["store"].gather(pool.q[:500], pool.t[:500])
        self.assertTrue(np.isfinite(x).all())
        with self.assertRaises(ValueError):                         # a missing RNA must be refused
            prep["store"].gather(np.array([2]), np.array([0]))


class TestOOFIsolation(unittest.TestCase):
    def setUp(self):
        self.Xq, self.Xt, self.A, _ = synth(seed=3)
        self.qv = np.ones(60, bool)
        self.train = np.arange(0, 45)
        self.test = np.arange(45, 60)
        sq = F.Standardizer.fit(self.Xq[self.train])
        self.Z = sq.transform(self.Xq)
        self.k = 5

    def oof(self, A):
        return F.build_oof_features(A, self.Z, self.qv, self.train, 5, self.k, seed=7)

    def test_folds_partition(self):
        folds = F.make_folds(self.train, 5, 7)
        allq = np.concatenate(folds)
        self.assertEqual(sorted(allq), list(self.train))
        self.assertTrue(all(len(f) > 0 for f in folds))

    def test_self_in_reference_raises(self):
        with self.assertRaises(F.LeakageError):
            F.reference_features(self.A, self.Z, self.qv, np.array([1, 2]), np.array([2, 3, 4]), 3)

    def test_own_row_cannot_influence_own_features(self):
        POP, ST, fold_of, folds = self.oof(self.A)
        rng = np.random.default_rng(0)
        for f, qf in enumerate(folds):
            A2 = self.A.copy()
            A2[qf] = rng.integers(0, 2, A2[qf].shape)       # scramble the fold's OWN labels
            POP2, ST2, _, _ = self.oof(A2)
            np.testing.assert_array_equal(POP[qf], POP2[qf])
            np.testing.assert_array_equal(ST[qf], ST2[qf])

    def test_single_candidate_flip(self):
        POP, ST, fold_of, folds = self.oof(self.A)
        q, t = [(i, j) for i, j in zip(*np.where(self.A[self.train] == 1))][0]
        A2 = self.A.copy(); A2[q, t] = 0
        POP2, ST2, _, _ = self.oof(A2)
        np.testing.assert_array_equal(POP[q], POP2[q])        # candidate's own query: unchanged
        np.testing.assert_array_equal(ST[q], ST2[q])
        other = fold_of != fold_of[q]
        other &= fold_of >= 0
        changed = (np.nan_to_num(POP[other]) != np.nan_to_num(POP2[other])).any() or \
                  (np.nan_to_num(ST[other]) != np.nan_to_num(ST2[other])).any()
        self.assertTrue(changed, "dependence must be live for other-fold queries (test not vacuous)")

    def test_matches_bruteforce(self):
        POP, ST, fold_of, folds = self.oof(self.A)
        for q in self.train[:10]:
            ref = np.array([r for r in self.train if fold_of[r] != fold_of[q]])
            S = np.clip(F.cosine_sim(self.Z[[q]], self.Z[ref])[0], 0, None)
            top = np.argsort(-S)[:self.k]
            exp = (S[top] @ self.A[ref][top]) / (S[top].sum() + 1e-8)
            np.testing.assert_allclose(ST[q], exp, atol=1e-9)
            np.testing.assert_allclose(POP[q], self.A[ref].mean(0), atol=1e-12)

    def test_naive_self_inclusion_is_detectably_leaky(self):
        """Canary: with self in the reference set and k=1, similarity transfer reproduces the label."""
        q = 3
        S = F.cosine_sim(self.Z[[q]], self.Z[self.train])[0]
        naive = self.A[self.train][np.argmax(S)]
        np.testing.assert_array_equal(naive, self.A[q])        # perfect (leaky) recovery
        POP, ST, _, _ = self.oof(self.A)
        self.assertFalse(np.array_equal(np.round(ST[q]), self.A[q]))   # OOF does not

    def test_test_rows_never_read(self):
        POP, ST, _, _ = self.oof(self.A)
        A2 = self.A.copy(); A2[self.test] = np.random.default_rng(1).integers(0, 2, A2[self.test].shape)
        POP2, ST2, _, _ = self.oof(A2)
        np.testing.assert_array_equal(np.nan_to_num(ST), np.nan_to_num(ST2))
        c1 = F.build_cold_features(self.A, self.Z, self.qv, self.train, self.test, self.k)
        c2 = F.build_cold_features(A2, self.Z, self.qv, self.train, self.test, self.k)
        np.testing.assert_array_equal(c1[0], c2[0]); np.testing.assert_array_equal(c1[1], c2[1])


class TestLosses(unittest.TestCase):
    def pool_logits(self, seed, N=40000, pi=0.2, c=0.5):
        r = np.random.default_rng(seed)
        y = r.uniform(size=N) < pi
        f = np.where(y, 1.0, -1.0) * 1.2 + r.normal(0, 1.5, N)      # fixed scorer
        lab = y & (r.uniform(size=N) < c)
        return f, y, lab

    def test_corrected_risk_unbiased_and_uncorrected_biased(self):
        pi, c = 0.2, 0.5
        errs_c, errs_u = [], []
        for s in range(60):
            f, y, lab = self.pool_logits(s, pi=pi, c=c)
            R_true = np.where(y, L.softplus(-f), L.softplus(f)).mean()
            lp, lu = f[lab], f[~lab]
            annotation_rate = len(lp) / len(f)
            pi_emp = y.mean()
            crit = L.CorrectedConditionalUnnPU(pi_emp, annotation_rate)
            pos, neg = crit.parts(lp, lu)
            errs_c.append(pos + neg - R_true)
            errs_u.append(L.uncorrected_unnpu_risk(lp, lu, pi_emp) - R_true)
        self.assertLess(abs(np.mean(errs_c)), 0.01)
        self.assertGreater(abs(np.mean(errs_u)), 0.03)
        self.assertLess(abs(np.mean(errs_c)), abs(np.mean(errs_u)) / 4)
        print(f"\n  mean bias corrected={np.mean(errs_c):+.5f}  uncorrected={np.mean(errs_u):+.5f}")

    def test_no_hidden_positives_reduces_to_weighted_bce(self):
        r = np.random.default_rng(0)
        lp, lu = r.normal(1, 1, 50), r.normal(-1, 1, 200)
        rho = 50 / (50 + 200)
        a = L.CorrectedConditionalUnnPU(rho, rho)
        b = L.WeightedBCE(rho)
        la, ga, gua, _ = a(lp, lu)
        lb, gb, gub, _ = b(lp, lu)
        self.assertAlmostEqual(la, lb, places=10)
        np.testing.assert_allclose(ga, gb, atol=1e-12); np.testing.assert_allclose(gua, gub, atol=1e-12)

    def test_assumption_validation(self):
        with self.assertRaises(ValueError):
            L.CorrectedConditionalUnnPU(0.05, annotation_rate=0.25)
        with self.assertRaises(ValueError):
            L.CorrectedConditionalUnnPU(1.0, annotation_rate=0.25)

    def test_weighted_bce_matches_manual(self):
        lp, lu = np.array([0.3, -1.0]), np.array([0.5, 2.0, -0.7])
        w = 0.3
        exp = w * np.mean(np.log1p(np.exp(-lp))) + (1 - w) * np.mean(np.log1p(np.exp(lu)))
        self.assertAlmostEqual(L.WeightedBCE(w)(lp, lu)[0], exp, places=12)

    def test_nonneg_clipping_branch(self):
        lp = np.full(10, 8.0)            # P scored high, U scored low -> E_P[l(-)] large -> neg part < 0
        lu = np.full(40, -8.0)
        crit = L.CorrectedConditionalUnnPU(0.6, annotation_rate=0.2, gamma=0.5)
        loss, gp, gu, info = crit(lp, lu)
        pos, neg = crit.parts(lp, lu)
        self.assertTrue(info["clipped"]); self.assertLess(neg, 0)
        self.assertAlmostEqual(loss, -0.5 * neg, places=12)

    def test_gradients_finite_difference(self):
        r = np.random.default_rng(2)
        lp, lu = r.normal(0.3, 1, 7), r.normal(-0.3, 1, 11)
        for crit in (L.CorrectedConditionalUnnPU(0.4, 0.25), L.WeightedBCE(0.4)):
            _, gp, gu, info = crit(lp, lu)
            for arr, g in ((lp, gp), (lu, gu)):
                for i in range(len(arr)):
                    e = np.zeros_like(arr); e[i] = 1e-6
                    if arr is lp:
                        num = (crit(lp + e, lu)[0] - crit(lp - e, lu)[0]) / 2e-6
                    else:
                        num = (crit(lp, lu + e)[0] - crit(lp, lu - e)[0]) / 2e-6
                    self.assertAlmostEqual(num, g[i], places=6)


class TestModelComparability(unittest.TestCase):
    def setUp(self):
        Xq, Xt, A, self.A_true = synth(seed=5)
        self.A = A
        self.qv = np.ones(60, bool); self.tv = np.ones(40, bool)
        self.train = np.arange(0, 45)
        self.allowed = np.zeros_like(A, bool)
        self.allowed[self.train] = True
        self.A_train = A.copy(); self.A_train[~self.allowed] = 0
        self.prep = M.prepare_training(self.A_train, Xq, Xt, self.qv, self.tv,
                                       self.train, self.allowed, 5, 5, 0)
        self.budget = M.TrainBudget(steps=60, n_pos_batch=16, rho_batch=3, hidden=16, seed=11)

    def test_model_gradients_finite_difference(self):
        m = M.PairMLP(7, 5, seed=0)
        r = np.random.default_rng(0)
        x = r.normal(size=(6, 7)); w = r.normal(size=6)
        f = lambda: (m.forward(x) * w).sum()
        z, cache = m.forward(x, cache=True)
        grads = m.backward(cache, w)
        for p, g in zip(m.params(), grads):
            idx = tuple(0 for _ in p.shape)
            old = p[idx]; p[idx] = old + 1e-6; a = f(); p[idx] = old - 1e-6; b = f(); p[idx] = old
            self.assertAlmostEqual((a - b) / 2e-6, g[idx], places=5)

    def test_matched_fit_identical_init_schedule_budget(self):
        pool = self.prep["pool"]
        nn = L.CorrectedConditionalUnnPU(min(0.9, pool.annotation_rate * 1.5), pool.annotation_rate)
        wb = L.WeightedBCE(0.5)
        ma, mb, fp = M.fit_matched(self.prep["store"], pool, self.budget, nn, wb)
        self.assertTrue(fp["init_equal"])
        self.assertEqual(fp["opt_steps_a"], fp["opt_steps_b"], self.budget.steps)
        self.assertEqual([p.shape for p in ma.params()], [p.shape for p in mb.params()])
        print(f"\n  fingerprint: {fp}")

    def test_equivalence_when_losses_coincide(self):
        """nnPU with pi=annotation_rate == weighted BCE with w=annotation_rate.
        Same init and batches -> identical weights."""
        pool = self.prep["pool"]
        a = L.CorrectedConditionalUnnPU(pool.annotation_rate, pool.annotation_rate)
        b = L.WeightedBCE(pool.annotation_rate)
        ma, mb, fp = M.fit_matched(self.prep["store"], pool, self.budget, a, b)
        for p, q in zip(ma.params(), mb.params()):
            np.testing.assert_allclose(p, q, atol=1e-8)

    def test_sensitivity_when_losses_differ(self):
        pool = self.prep["pool"]
        a = L.CorrectedConditionalUnnPU(min(0.9, pool.annotation_rate * 2), pool.annotation_rate)
        b = L.WeightedBCE(pool.annotation_rate)
        ma, mb, _ = M.fit_matched(self.prep["store"], pool, self.budget, a, b)
        self.assertGreater(max(np.abs(p - q).max() for p, q in zip(ma.params(), mb.params())), 1e-4)

    def test_matched_all_three_objectives(self):
        pool = self.prep["pool"]
        rho = pool.annotation_rate
        pi = min(0.90, rho * 1.20)
        arms = [L.make_objective(arm, rho, pi) for arm in
                ("rn_balanced", "weighted_pi", "corrected_pi")]
        x, y, xy = M.fit_matched(self.prep["store"], pool, self.budget, arms[0], arms[1])
        y_again, z, yz = M.fit_matched(self.prep["store"], pool, self.budget, arms[1], arms[2])
        for pa, pb in zip(y.params(), y_again.params()):
            np.testing.assert_array_equal(pa, pb)
        self.assertEqual(xy["init_sha"], yz["init_sha"])
        self.assertEqual(xy["schedule_sha"], yz["schedule_sha"])
        self.assertEqual(xy["opt_steps_a"], yz["opt_steps_a"])

    def test_pool_stats(self):
        p = self.prep["pool"]
        self.assertAlmostEqual(p.annotation_rate, p.n_pos / (p.n_pos + p.n_unl), places=12)
        self.assertAlmostEqual(p.unlabeled_to_positive_ratio, p.n_unl / p.n_pos, places=12)

    def test_smoke_cold_scoring_no_claims(self):
        """Plumbing only: scores finite; AUC printed on SYNTHETIC data, not evidence of anything."""
        pool = self.prep["pool"]
        nn = L.CorrectedConditionalUnnPU(min(0.9, pool.annotation_rate * 1.6), pool.annotation_rate)
        wb = L.WeightedBCE(0.5)
        budget = M.TrainBudget(steps=300, n_pos_batch=32, rho_batch=4, hidden=32, seed=1)
        ma, mb, _ = M.fit_matched(self.prep["store"], pool, budget, nn, wb)
        test = np.arange(45, 60)
        A_scr = self.A.copy(); A_scr[test] = 1 - A_scr[test]     # test labels scrambled: must not matter
        cs = M.cold_store(self.prep, A_scr, self.qv, self.train, test)
        for name, m in (("nnPU", ma), ("wBCE", mb)):
            sc = M.score_cold(m, cs, test, self.tv)
            s = np.concatenate([v[1] for v in sc.values()])
            y = np.concatenate([self.A_true[q, v[0]] for q, v in sc.items()])
            self.assertTrue(np.isfinite(s).all())
            r = pd.Series(s).rank().to_numpy()
            auc = (r[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum()))
            print(f"\n  synthetic smoke AUC ({name}) = {auc:.3f}  [plumbing check only]")


class TestGate(unittest.TestCase):
    def test_gate_blocks_unverified_and_forbidden(self):
        with tempfile.TemporaryDirectory() as d:
            att = Path(d) / "att.json"
            G.write_template(att)
            ok, notes = G.check_alignment_gate(att, ["a"])
            self.assertFalse(ok)
            with self.assertRaises(PermissionError):
                G.refuse_forbidden_path("data/original_test_labels.csv")
            with self.assertRaises(PermissionError):
                G.refuse_forbidden_path("results/val_report.json")
            G.refuse_forbidden_path("results/sequence_features/spmlmi_sequence_3mer_features.csv")
            self.assertFalse(G.check_alignment_gate(Path(d) / "none.json", [])[0])

    def test_gate_passes_only_with_matching_hashes(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            M_ = (np.random.default_rng(0).uniform(size=(5, 4)) < 0.4).astype(int)
            np.save(d / "m.npy", M_)
            (d / "rows.txt").write_text("\n".join(f"r{i}" for i in range(5)))
            (d / "cols.txt").write_text("\n".join(f"c{i}" for i in range(4)))
            (d / "evidence.txt").write_text("Synthetic independent axis identity manifest (TEST ONLY)")
            att = {"status": "VERIFIED", "matrix_path": str(d / "m.npy"),
                   "matrix_sha256": G.sha256_file(d / "m.npy"), "row_ids_path": str(d / "rows.txt"),
                   "row_ids_sha256": G.sha256_file(d / "rows.txt"),
                   "col_ids_path": str(d / "cols.txt"),
                   "col_ids_sha256": G.sha256_file(d / "cols.txt"),
                   "evidence_path": str(d / "evidence.txt"),
                   "evidence_sha256": G.sha256_file(d / "evidence.txt"),
                   "verified_by": "Synthetic verifier", "verification_method": "Synthetic independent matching",
                   "n_rows": 5, "n_cols": 4}
            (d / "att.json").write_text(json.dumps(att))
            self.assertTrue(G.check_alignment_gate(d / "att.json", ["r0"])[0])
            (d / "rows.txt").write_text("\n".join(f"r{i}" for i in [1, 0, 2, 3, 4]))   # reordered
            self.assertFalse(G.check_alignment_gate(d / "att.json", ["r0"])[0])


class TestCorrectedResearchControls(unittest.TestCase):
    def test_prior_convention_not_bce_half(self):
        rho = 0.0477
        lp = np.array([-1.3, 0.4, 2.2]); lu = np.array([-3.0, -0.2, 1.1, 3.0])
        corrected = L.CorrectedConditionalUnnPU(rho, rho)(lp, lu)
        weighted = L.make_objective("weighted_rho", rho)(lp, lu)
        balanced = L.make_objective("rn_balanced", rho)(lp, lu)
        np.testing.assert_allclose(corrected[0], weighted[0], atol=1e-12)
        np.testing.assert_allclose(corrected[1], weighted[1], atol=1e-12)
        np.testing.assert_allclose(corrected[2], weighted[2], atol=1e-12)
        self.assertGreater(abs(corrected[0] - balanced[0]), 0.05)
        np.testing.assert_raises(ValueError, L.CorrectedConditionalUnnPU, 0.03, rho)

    def test_all_four_named_arms(self):
        rho, pi = 0.0477, 0.05
        arms = {a: L.make_objective(a, rho, pi) for a in
                ("rn_balanced", "weighted_rho", "weighted_pi", "corrected_pi")}
        self.assertEqual(arms["rn_balanced"].w, 0.5)
        self.assertEqual(arms["weighted_rho"].w, rho)
        self.assertEqual(arms["weighted_pi"].w, pi)
        self.assertEqual(arms["corrected_pi"].annotation_rate, rho)
        with self.assertRaises(ValueError):
            L.make_objective("unknown", rho, pi)

    def test_training_pool_blocks_heldout_positive_and_mask(self):
        Xq, Xt, A, _ = synth(seed=8)
        train = np.arange(0, 45)
        allowed = np.zeros_like(A, bool); allowed[train] = True
        with self.assertRaises(F.LeakageError):
            F.build_pool(A, train, np.ones(60, bool), np.ones(40, bool), allowed)
        masked = A.copy(); masked[~allowed] = 0
        with self.assertRaises(ValueError):
            F.build_pool(masked, train, np.ones(60, bool), np.ones(40, bool), None)
        mask2 = allowed.copy(); mask2[47, 2] = True
        with self.assertRaises(F.LeakageError):
            F.build_pool(masked, train, np.ones(60, bool), np.ones(40, bool), mask2)
        pool = F.build_pool(masked, train, np.ones(60, bool), np.ones(40, bool), allowed)
        self.assertEqual(pool.q.max(), 44)
        self.assertEqual(len(pool.q), allowed.sum())

    def test_real_feature_csv_auto_selects_exact_65(self):
        with tempfile.TemporaryDirectory() as d:
            df = pd.DataFrame({"original_spmlmi_id": ["m1", "m2"], "length": [22, 30],
                               **{f"kmer_{i:02d}": [0.02, 0.03] for i in range(64)},
                               "log1p_length": [3.135, 3.434]})
            path = Path(d) / "f.csv"; df.to_csv(path, index=False)
            seq = F.load_sequence_features(path, "original_spmlmi_id")
            self.assertEqual(seq.X.shape, (2, 65))
            self.assertNotIn("length", seq.feature_cols)
            self.assertEqual(seq.feature_cols[-1], "log1p_length")

    def test_preflight_inventory_reports_six_absent_not_imputed(self):
        from run_pu_cold_preflight import inspect_identifier_inventory
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "miRNA_id.txt").write_text("mir-1\nmir-2\nmir-3\n")
            (d / "lncRNA_id.txt").write_text("lnc-1\nlnc-2\n")
            df = pd.DataFrame({"original_spmlmi_id": ["mir-1", "lnc-1", "lnc-2"],
                               **{f"f{i}": [0.1, 0.2, 0.3] for i in range(D)}})
            csv = d / "features.csv"; df.to_csv(csv, index=False)
            seq = F.load_sequence_features(csv, "original_spmlmi_id")
            rep = inspect_identifier_inventory(seq, d)
            self.assertEqual(rep["missing_from_csv"], ["mir-2", "mir-3"])
            self.assertEqual(rep["missing_total_unique"], 2)
            self.assertEqual(rep["extra_feature_ids"], [])

    def test_gate_checks_both_axes_and_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            G.write_template(d / "att.json")
            tpl = __import__("json").loads((d / "att.json").read_text())
            self.assertEqual(tpl["status"], "UNVERIFIED")
            for key in ("col_ids_path", "evidence_path", "verification_method"):
                self.assertIn(key, tpl)
            self.assertFalse(G.check_alignment_gate(d / "att.json", ["x"])[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
