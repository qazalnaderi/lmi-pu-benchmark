# A Positive–Unlabeled Learning Benchmark for lncRNA–miRNA Interaction Prediction

> **Research code for studying positive–unlabeled (PU) learning and unlabeled-pair handling in lncRNA–miRNA interaction prediction.**

This repository implements a controlled benchmark for comparing learning strategies when experimentally unobserved RNA pairs cannot safely be treated as confirmed non-interactions. It includes a shared multi-view feature pipeline, an nnPU model, and controlled Random Negative, Reliable Negative, and Hard Negative baselines.

**Research status:** computational benchmark and exploratory extensions. Results are preliminary and should not be interpreted as experimentally validated interaction predictions.

---

## 1. Research problem

Long non-coding RNAs (lncRNAs) and microRNAs (miRNAs) are non-coding RNA molecules involved in the regulation of gene expression. Their interactions are relevant to post-transcriptional regulation and have been studied in relation to multiple biological processes and diseases.

Computational lncRNA–miRNA interaction (LMI) prediction can be formulated as a link-prediction task: given an lncRNA and a miRNA, estimate whether they interact.

A central difficulty is that interaction databases are incomplete:

- **Positive (P):** a pair with a recorded/known interaction.
- **Unlabeled (U):** a pair without a recorded interaction.

An unlabeled pair is not necessarily a biological negative. It may simply not have been experimentally investigated or reported. Treating every U pair as a confirmed negative can introduce label noise and bias model training.

This repository investigates how different strategies for handling U pairs affect ranking of held-out known-positive interactions.

## 2. Research questions

The current benchmark is designed around the following questions:

1. How does nnPU learning compare with conventional training strategies that temporarily use U pairs as pseudo-negatives?
2. Does selecting likely reliable or challenging unlabeled pairs improve known-positive ranking?
3. How sensitive is nnPU performance to the assumed positive-class prior?
4. How much can be concluded from conventional closed-world metrics when the candidate set contains unlabeled rather than verified negative pairs?
5. How should evaluation be designed so that held-out interaction labels do not leak into learned features?

These questions are evaluated computationally. They do not establish biological binding or causal effects.

## 3. Dataset and representation

The primary benchmark uses the SPMLMI matrix representation:

- `ML_matrix.txt`: binary lncRNA–miRNA interaction/annotation matrix. A value of `1` denotes a known positive; `0` denotes an unlabeled pair.
- `LS.txt`: lncRNA similarity matrix.
- `MS.txt`: miRNA similarity matrix.

For the interaction matrix $ML \\in \\{0,1\\}^{n_{miRNA}\\times n_{lncRNA}}$, rows and columns represent the two RNA types. Similarity matrices provide additional information about relationships among RNAs of the same type.

### Dataset source and attribution

The matrices used in this benchmark are from the authors' public **[SPMLMI repository](https://github.com/xumingmin/SPMLMI)**. Please consult the original publication for the dataset provenance and cite it when using these data:

> Xu et al. (2021). *SPMLMI: predicting lncRNA–miRNA interactions in humans using a structural perturbation method*. PeerJ. [https://doi.org/10.7717/peerj.11426](https://doi.org/10.7717/peerj.11426).

The upstream repository provides the `ML_matrix`, `LS`, and `MS` data files used by this project. The upstream dataset is not redistributed in this repository; download it from the original source and retain its original attribution and applicable license terms.

The code expects these three files directly under:

```text
data/raw/spmlmi/data.part1/data/
```

The dataset itself is not included in this repository archive. Obtain it from its original source and comply with the source dataset's terms and citation requirements.

### Important annotation distinction

The benchmark distinguishes **known positives** from **unlabeled candidates**. It does not claim that all zero entries in `ML_matrix.txt` are experimentally confirmed negatives.

## 4. Shared multi-view feature pipeline

All four controlled methods use the same pair representation and shared benchmark infrastructure.

### 4.1 Similarity views

Truncated SVD is applied to the two similarity matrices:

- `LS` → 32-dimensional lncRNA similarity embedding.
- `MS` → 32-dimensional miRNA similarity embedding.

These are label-free similarity views.

### 4.2 Interaction view

The interaction matrix contains labels, so using the complete matrix to learn embeddings could leak validation or test positives into the features.

To prevent this, for each seed the pipeline:

1. Splits positive and unlabeled pair indices into train, validation, and test partitions.
2. Constructs `ML_train_only`, containing only positive interactions assigned to the training partition.
3. Fits a 16-dimensional Truncated SVD representation using this training-only matrix.
4. Asserts that validation and test positive positions are zero in the matrix used to fit this SVD.

This produces 16-dimensional miRNA and lncRNA interaction-derived embeddings. The learned node embeddings can then be used to construct pair features for each split.

### 4.3 Pair representation

For a candidate pair $(m,l)$, the feature vector concatenates:

$$
x_{m,l} =
[z^{sim}_{m}, z^{ML}_{m}, z^{sim}_{l}, z^{ML}_{l}]
$$

The resulting representation has:

$$
32 + 16 + 32 + 16 = 96
$$

features per candidate pair.

### 4.4 Classifier

The shared pair classifier is a small multilayer perceptron:

```text
96 input features → 64 hidden units → 1 output logit
```

The shared implementation is in `src/lmi_pu/benchmark_core.py`.

## 5. Compared learning strategies

The controlled benchmark compares four strategies. They share the dataset, pair splits, feature construction, classifier architecture, and main optimization schedule. Their treatment of unlabeled training pairs differs.

| Method | Training strategy | Role of U |
|---|---|---|
| nnPU | Non-negative Positive–Unlabeled risk | Uses U without declaring every U pair negative |
| Random Negative (RN) | Balanced binary cross-entropy | Random U training pairs are treated as pseudo-negatives |
| Reliable Negative (RelN) | Train a preliminary RN model, select low-scoring U training pairs, and retrain | Selected U pairs are treated as more reliable pseudo-negatives |
| Hard Negative (HardN) | Train an nnPU scorer, mine selected U training pairs, and retrain | Selects challenging/high-scoring or uncertain U pairs as pseudo-negatives |

### nnPU

The nnPU objective estimates positive and negative risk from positive and unlabeled samples, using an assumed positive-class prior \(\pi\). Its non-negative correction prevents the estimated negative-risk component from becoming arbitrarily negative during optimization.

The benchmark evaluates pre-declared priors:

\[
\pi \in \{0.05,\;0.10,\;0.15\}
\]

These values are experimental assumptions, not ground-truth prevalence estimates.

### Controlled baseline details

- **RN:** uses balanced positive/pseudo-negative BCE.
- **RelN:** mines low-scoring U pairs using an initial RN ranker. The selected pool is smaller than the full U training pool and is repeated to maintain the configured optimizer-step budget.
- **HardN:** uses an initial nnPU model to mine U training pairs using high-score or uncertainty strategies. The second-stage classifier is trained with BCE. The additional scoring stage and reduced unique-U coverage are methodological differences and should be considered when interpreting comparisons.

The implementations are in `scripts/multiview_nnpu.py` and the `scripts/run_*_controlled.py` files.

## 6. Experimental protocol

The main controlled benchmark uses:

- **Seeds:** 42, 123, and 2026.
- **Pair-level split:** 70% train, 15% validation, 15% test.
- Positive and unlabeled pair indices are split separately.
- **Batch size:** 1,024.
- **Training epochs:** 15.
- **Optimizer:** Adam.
- **Learning rate:** \(10^{-3}\).
- **Weight decay:** \(10^{-5}\).
- **Evaluation cutoffs:** \(K \in \{10,50,100,500\}\).

The same seed-specific split and shared pair features are used across the controlled methods.

### Scope of the split

This is a **pair-wise split**, not an entity-cold split. The same miRNA or lncRNA may occur in both training and held-out pairs. Therefore, these experiments measure ranking of held-out pairs among the benchmark candidates; they do not establish generalization to entirely unseen RNA entities.

### Checkpoint selection

Checkpoints are selected using the validation objective appropriate to each method. The nnPU prior is specified before each run; test metrics are not used to select the prior or checkpoint.

## 7. Evaluation

Because U pairs are not confirmed negatives, the primary metrics evaluate how highly the held-out known positives rank among the unlabeled candidates.

### Primary open-world ranking metrics

- **Recall@K:** fraction of held-out known positives appearing among the top K candidates.
- **Mean positive percentile rank:** average percentile position of known positives in the combined positive/unlabeled ranking. Higher is better.
- **Median positive percentile rank:** median percentile position of known positives. Higher is better.

### Legacy closed-world proxy metrics

The repository also reports proxy AUPR and proxy AUROC for comparison with earlier LMI literature. For these two metrics only, U candidates are temporarily assigned label 0.

**These proxy metrics are not evaluation against verified biological negatives.** They must not be interpreted as ground-truth-negative AUPR or AUROC.

## 8. Preliminary controlled benchmark results

The table below reports the mean and sample standard deviation across seeds **42, 123, and 2026**, using the saved controlled summaries. For nnPU, the table reports the pre-declared \(\pi=0.05\) configuration; the other prior settings are retained in the result files.

| Method | Recall@500 ↑ | Mean positive percentile ↑ | Proxy AUPR* | Proxy AUROC* |
|---|---:|---:|---:|---:|
| nnPU (\(\pi=0.05\)) | 0.0842 ± 0.0005 | 82.67 ± 0.44 | 0.4719 ± 0.0090 | 0.8430 ± 0.0046 |
| Random Negative | 0.0838 ± 0.0004 | 92.95 ± 0.29 | 0.7595 ± 0.0122 | 0.9510 ± 0.0030 |
| Reliable Negative | 0.0154 ± 0.0026 | 70.24 ± 0.55 | 0.1101 ± 0.0042 | 0.7125 ± 0.0058 |
| Hard Negative | 0.0822 ± 0.0008 | 84.54 ± 0.76 | 0.4352 ± 0.0253 | 0.8627 ± 0.0080 |

\* Proxy metrics temporarily treat U as label 0 and are included only for historical comparison. They are not ground-truth-negative metrics.

### Interpretation

The current results do **not** show that nnPU is uniformly superior to all baselines.

- nnPU (\(\pi=0.05\)) has the highest mean Recall@500 in this comparison, although its margin over RN is small.
- RN has a higher mean positive percentile rank and higher legacy proxy AUPR/AUROC.
- Hard Negative is below nnPU and RN on the reported primary ranking summaries.
- Reliable Negative performs substantially worse in this particular controlled setup.

These findings motivate further investigation rather than a claim of a universally best method. In particular, the high RN proxy scores should be interpreted cautiously because the proxy labels all U pairs as negative.

The complete per-seed and per-prior outputs are stored under `results/`.

## 9. Additional exploratory work

The repository also contains exploratory work beyond the four-method pair-wise benchmark. These tracks are not merged into the main result table because they have different protocols and validation limitations.

### 9.1 Sequence-derived features

An exploratory sequence feature pipeline builds 65 features per RNA:

- 64 relative frequencies of overlapping nucleotide 3-mers.
- One `log1p(sequence length)` feature.

The saved feature inventory contains 3,406 rows from 3,412 listed identifiers; six miRNA identifiers are unresolved and are not silently zero-filled.

The accompanying notes explicitly state that sequence feature rows have **not** been independently aligned to the rows and columns of the SPMLMI interaction matrix. These features must not be described as validated interaction-model inputs until the matrix-to-identifier mapping is independently established.

### 9.2 PU-Cold prototype

A PU-Cold prototype explores entity-cold validation, sequence-derived features, popularity/transfer features, and PU-specific objectives.

Its current alignment attestation is `UNVERIFIED`, and the preflight report records that the alignment gate has not passed. The method specification also states that real ML training is not wired into this prototype.

Accordingly, PU-Cold is a research prototype, not a validated result of the main benchmark. The reserved new test partitions have not been scored in the saved pilot protocols.

### 9.3 Cold-RNA and similarity audits

Additional scripts investigate cold-RNA evaluation, degree/popularity baselines, similarity transfer, and permutation controls. Their outputs use separate experimental protocols. Some historical audits are explicitly marked exploratory and use transductive similarity matrices.

They should be reported separately from the controlled pair-wise benchmark and not combined into one performance table.

## 10. Repository structure

```text
.
├── results/
│   ├── multiview_nnpu/
│   ├── random_negative_controlled/
│   ├── reliable_negative_controlled/
│   ├── hard_negative_controlled/
│   ├── sequence_features/
│   ├── pu_cold/
│   └── ...
├── scripts/
│   ├── multiview_nnpu.py
│   ├── run_random_negative_controlled.py
│   ├── run_reliable_negative_controlled.py
│   ├── run_hard_negative_controlled.py
│   ├── cold_start_nnpu.py
│   ├── ...
│   └── pu_cold/
├── src/
│   └── lmi_pu/
│       ├── benchmark_core.py
│       ├── evaluation.py
│       ├── pu_loss.py
│       └── result_utils.py
├── requirements.txt
└── README.md
```

## 11. Installation and execution

Create and activate a Python environment, then install the project dependencies.

```bash
python -m venv .venv
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the listed requirements and the runtime packages used by the training scripts:

```bash
pip install -r requirements.txt
pip install torch tqdm
```

Place the SPMLMI matrix files in the expected data directory, then run the main experiment:

```bash
python scripts/multiview_nnpu.py
```

Run the controlled baselines:

```bash
python scripts/run_random_negative_controlled.py
python scripts/run_reliable_negative_controlled.py
python scripts/run_hard_negative_controlled.py
```

The scripts save per-seed results and summary JSON files under `results/`. Check each script's command-line help for supported run-time options.

## 12. Reproducibility and methodological safeguards

The benchmark code includes several safeguards:

- Explicit loading of the three named matrix files from one configured directory.
- Validation of matrix dimensionality, finite values, and binary interaction labels.
- Deterministic pair splitting for each seed.
- Shared feature construction and pair indexing across controlled methods.
- Training-only construction of the interaction-matrix view.
- Assertions that validation/test positive positions are absent from the matrix used to fit interaction-derived SVD features.
- Separate open-world ranking and legacy proxy evaluation functions.
- Saved per-seed JSON outputs and aggregate summaries.

Reproducibility still depends on obtaining the same source dataset, compatible software versions, and the same execution environment. The raw dataset is not bundled here.

## 13. Limitations

The current work has several limitations:

1. **Incomplete labels:** U pairs are not verified negatives. This limits what conventional binary metrics can establish.
2. **Prior uncertainty:** nnPU depends on an assumed class prior; the tested values are sensitivity settings, not measured biological prevalence.
3. **Pair-wise evaluation:** the main benchmark does not test generalization to unseen miRNAs or lncRNAs.
4. **Similarity provenance:** the interpretation of similarity views depends on the provenance and construction of the supplied matrices.
5. **Identifier alignment:** sequence-derived and PU-Cold experiments remain blocked from biological claims until independent matrix-to-RNA identifier alignment is verified.
6. **No experimental validation:** predicted scores are computational hypotheses and require independent biological evidence.

## 14. Planned next steps

- Complete an independent audit of matrix provenance and RNA identifier alignment.
- Establish a separate entity-cold validation protocol with a reserved, untouched test set.
- Revisit sequence-derived features only after identifier alignment is verified.
- Expand prior-sensitivity experiments and report uncertainty across additional independent seeds where computationally feasible.
- Add ablations that isolate the contribution of each feature view.
- Compare methods under matched candidate sets, optimization budgets, and clearly documented mining coverage.
- Validate top-ranked candidate interactions against independent experimental resources where available.
- Prepare a manuscript with a clearly stated research question, transparent limitations, and reproducible supplementary results.

## 15. References

- Kiryo, R., Niu, G., du Plessis, M. C., and Sugiyama, M. (2017). **Positive-Unlabeled Learning with Non-Negative Risk Estimator.** Advances in Neural Information Processing Systems (NeurIPS).

Add the complete bibliographic citation for the SPMLMI dataset/source paper and the project-specific LMI literature used to define the benchmark before submitting a manuscript or formal research report.

---

## Research integrity note

This repository is a computational research benchmark. Reported values are preliminary results from the saved experimental runs, not evidence of experimentally confirmed RNA binding. The distinction between known positives, unlabeled candidates, and verified negatives is maintained throughout the evaluation and should be preserved in any reuse of these results.
