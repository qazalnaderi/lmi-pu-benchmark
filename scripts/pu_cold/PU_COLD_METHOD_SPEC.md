# PU-Cold prototype — corrected, reviewed specification (v0.2)

**Scope:** synthetic-tested *prototype only*. Real ML training is intentionally **not wired**. The identifier alignment of SPMLMI ML with its RNA ID lists is **UNVERIFIED**. Neither synthetic predictive accuracy nor numerical matrix plausibility establishes biological validity.

## A. Definitions / population

For a **defined set of allowed training candidate pairs** (never test/`val_report`), let `P` be annotated positives, `U` all remaining eligible unlabeled pairs. `U` is not a verified negative class.

- `rho = annotation_rate = N_P / (N_P + N_U)` is the **observed positive-annotation fraction**. Around 0.0477 for the original whole SPMLMI population; the fraction within a new training pool will differ.
- `unlabeled_to_positive_ratio = N_U / N_P = (1-rho)/rho` is a distinct statistic. Never call it `rho`.
- `pi` is an **assumed** prevalence of true biological positives in the same candidate population, with `rho <= pi < 1`. It cannot be identified from SPMLMI annotations alone.

Assuming no annotated false positives and SCAR-like selection, a conditional-U risk is:

\[
R = \pi\,\mathbb{E}_{P}[\operatorname{softplus}(-f)]
+ (1-\rho)\,\mathbb{E}_{U}[\operatorname{softplus}(f)]
- (\pi-\rho)\,\mathbb{E}_{P}[\operatorname{softplus}(f)].
\]

Under non-negative correction, if the negative-risk component is below `-beta` (`beta=0`), the optimization step minimizes `-gamma * negative_risk` (`gamma=1`); otherwise it minimizes the complete risk. The returned scalar in the negative branch is an optimization surrogate, not an estimate of total risk.

At `pi=rho`, the correction term vanishes and corrected nnPU **exactly equals rho-weighted BCE in value and gradients**, not balanced BCE unless `rho=.5`.

### Named loss controls

| Arm | Loss | Meaning |
|---|---|---|
| `rn_balanced` | `0.5 E_P[l+] + 0.5 E_U[l-]` | Original RN balanced BCE |
| `weighted_rho` | `rho E_P[l+] + (1-rho) E_U[l-]` | Observation-rate-weighted BCE; special case of corrected objective at `pi=rho` |
| `weighted_pi` | `pi E_P[l+] + (1-pi) E_U[l-]` | **Strong prior-weighted control** as in prior 40-epoch comparisons (`pi=.05` predeclared) |
| `corrected_pi` | conditional-U corrected risk | Actual PU-specific arm |

These four arms share an identical architecture and training schedule. Do **not** present a comparison against `w=.5` as sufficient to demonstrate nnPU's advantage over the strongest weighted-BCE comparator.

## B. Inputs and leakage prevention

One pair input is 132D: `[z_query(65), z_target(65), pop, st]`, with train-fitted standardizers. The feature table has 64 nucleotide 3-mer fractions plus `log1p_length`; **raw `length` is metadata, not a feature**. Input features are keyed by identifiers; **never** infer matrix ordering from matching dimensions. The original sequence feature CSV contains 3406 available rows; 6 unresolved miRNAs are **absent** from the CSV, not zero-filled.

- `query` is the RNA axis held cold. For cold-miRNA, `A` is miRNA×lncRNA; for cold-lncRNA, orient `A` as lncRNA×miRNA.
- `pop[target]` equals count of retained *reference query* positives for that target divided by the number of reference queries, INCLUDING zero-degree queries. It is constant across cold queries for fixed target.
- `st[query,target]` equals normalized positive-cosine-similarity transfer from the top `k` valid reference queries, default `k=10`. If no reference has positive similarity, score zero. Unlike the earlier LS/MS baseline, this uses **cosine of standardized 65D sequence features**, so the older transfer result cannot be claimed to have been reproduced.
- Training query entities are partitioned into entity folds. Each query's `pop/st` training features come from OTHER folds' **training-positive-only** adjacency rows. Its own query row cannot contribute. At cold scoring, reference rows are all eligible training queries only.
- For future non-synthetic use, construct a **new training-only candidate mask** that excludes all Test and report pairs; construct `A_train_only` containing only positive labels for those pairs. `build_pool` now REQUIRES `allowed_pair_mask` and refuses positive labels in `A` outside that mask. **Do not pass the raw/full ML matrix** as the training adjacency.
- Missing sequences cannot enter model input; RNA IDs absent from the table or flagged missing are not filled with zeros.

## C. Training and scope

Shared NumPy 132→64→64→1 ReLU MLP and matched Adam schedule; only the loss differs. NumPy was retained because the user's ZIP contains a NumPy prototype. This is NOT a validated PyTorch port. The output of the synthetic tests is not a claim about RNA prediction.

The gate requires a human-reviewed mapping evidence artifact, BOTH axis-ID lists and matching hashes. It **cannot independently prove biology or matrix-axis correspondence**; without independent evidence leave the attestation at `UNVERIFIED`. Real training remains unwired even if a mechanically complete attestation is supplied.

**No** original Test or previously inspected `val_report` may be used in training, tuning or final confirmation. Define a fresh entity-cold validation protocol only after alignment is independently established. SCAR is questionable under biological ascertainment bias. Unlabeled pairs remain potentially positive.

## D. Baseline reconciliation and outstanding blockers

- Historical `cold_rna_final_audit.py`: `rn_balanced` uses positive weight `.5`, `weighted_pi` uses `.05`, and `corrected_pi` uses the formula above with rho observed in the training split. Our arm definitions now match these **loss semantics** (though the new MLP architecture/features differ).
- Historical Degree: counts retained training-positive interactions on the known side; our `pop` is that count divided by `n_reference_queries` (rank-preserving within one outer condition). For exact comparison use identical held nodes, candidate masks and denominators.
- Historical Similarity Transfer: uses the published `MS/LS` pairwise similarities; the new script uses sequence k-mer cosine and therefore cannot be considered the same baseline. `scripts/cold_rna_similarity_transfer.py` and `scripts/cold_rna_degree_similarity.py` were not included in the user's uploaded ZIP, so a line-by-line equality audit was **not performed**.
- Original source `src/lmi_pu/benchmark_core.py` and `cold_rna_final_audit.py` were reviewed (available in the session), but original local Windows repo and exact matrix copies are not mounted. We did NOT train on SPMLMI or invent an alignment attestation.

**GO** for synthetic development and identifier-keyed feature verification; **NO-GO** for biologically identified ML pair training until independently evidenced axis-ID mapping and source sequence provenance are sufficient.
