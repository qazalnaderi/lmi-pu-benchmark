"""Reproducible identifier-keyed 3-mer features for SPMLMI RNA sequences.

This script deliberately DOES NOT join identifiers to ML/LS/MS positions: that
mapping remains unverified. Missing/ambiguous sequences never get zero vectors.

Usage:
  python build_spmlmi_3mer_features.py --self-test
  python build_spmlmi_3mer_features.py \
      --coverage results/spmlmi_sequence_coverage.csv \
      --out-dir results/sequence_features
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ALPHABET = "ACGU"
KMERS = ["".join(p) for p in itertools.product(ALPHABET, repeat=3)]
KMER_INDEX = {k: i for i, k in enumerate(KMERS)}
FEATURE_NAMES = [f"kmer_{k}" for k in KMERS] + ["log1p_length"]


def features(sequence: str) -> list[float]:
    seq = sequence.upper()
    if len(seq) < 3 or not set(seq) <= set(ALPHABET):
        raise ValueError("Sequence must have at least three A/C/G/U characters")
    counts = [0] * 64
    for i in range(len(seq) - 2):
        counts[KMER_INDEX[seq[i:i+3]]] += 1
    denom = len(seq) - 2
    return [n / denom for n in counts] + [math.log1p(len(seq))]


def self_test() -> None:
    x = features("AAAC")
    assert len(x) == 65
    assert x[KMER_INDEX["AAA"]] == 0.5
    assert x[KMER_INDEX["AAC"]] == 0.5
    assert abs(sum(x[:64]) - 1.0) < 1e-12
    assert abs(x[-1] - math.log1p(4)) < 1e-12
    y = features("ACGUACG")
    assert abs(sum(y[:64]) - 1.0) < 1e-12
    assert y[KMER_INDEX["ACG"]] == 2/5
    try:
        features("NNNN")
        raise AssertionError("Invalid sequence was accepted")
    except ValueError:
        pass
    print("PASS: 65-dimensional features; 64 3-mer frequencies; log1p length; invalid sequence rejection")


def build(coverage: Path, out_dir: Path) -> None:
    with coverage.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or len(rows) != 3412:
        raise ValueError(f"Expected all 3,412 SPMLMI identifier records; got {len(rows)}")
    ids = set()
    matched = []
    unresolved = []
    source_counts = Counter()
    id_counts = Counter()
    dup = defaultdict(list)
    for row in rows:
        rna_type = row["rna_type"]
        identifier = row["original_spmlmi_id"]
        if rna_type not in ("miRNA", "lncRNA"):
            raise ValueError(f"Unknown RNA type for {identifier}")
        key = (rna_type, identifier)
        if key in ids:
            raise ValueError(f"Duplicate identifier: {key}")
        ids.add(key)
        id_counts[rna_type] += 1
        seq = row["sequence"]
        if not seq:
            if row["match_type"] not in ("ambiguous", "missing"):
                raise ValueError(f"Unexpected absent sequence: {identifier}")
            unresolved.append({
                "rna_type": rna_type,
                "original_spmlmi_id": identifier,
                "match_type": row["match_type"],
                "candidates": row.get("candidates", ""),
            })
            continue
        if row["match_type"] not in ("exact", "version-normalized"):
            raise ValueError(f"Sequence with ambiguous match: {identifier}")
        if seq != seq.upper() or not set(seq) <= set(ALPHABET):
            raise ValueError(f"Unnormalized/non-ACGU sequence: {identifier}")
        if hashlib.sha256(seq.encode()).hexdigest() != row["sequence_sha256"]:
            raise ValueError(f"Sequence hash mismatch: {identifier}")
        if int(row["length"]) != len(seq):
            raise ValueError(f"Length mismatch: {identifier}")
        vec = features(seq)
        if abs(sum(vec[:64]) - 1.0) > 1e-10:
            raise ValueError(f"3-mer normalization failure: {identifier}")
        matched.append({
            "rna_type": rna_type,
            "original_spmlmi_id": identifier,
            "match_type": row["match_type"],
            "source_database": row["source_database"],
            "provenance_tier": row["provenance_tier"],
            "sequence_sha256": row["sequence_sha256"],
            "length": len(seq),
            **{name: format(value, ".12g") for name, value in zip(FEATURE_NAMES, vec)}
        })
        source_counts[(rna_type, row["provenance_tier"])] += 1
        dup[(rna_type, row["sequence_sha256"])].append(identifier)
    if id_counts != Counter(miRNA=262, lncRNA=3150):
        raise ValueError(f"Unexpected identifier coverage: {id_counts}")
    if len(matched) != 3406 or len(unresolved) != 6:
        raise ValueError(f"Unexpected sequence counts: matched={len(matched)}, missing={len(unresolved)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    feature_csv = out_dir / "spmlmi_sequence_3mer_features.csv"
    with feature_csv.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(matched[0]))
        writer.writeheader()
        writer.writerows(matched)
    unresolved_csv = out_dir / "spmlmi_sequence_unresolved.csv"
    with unresolved_csv.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(unresolved[0]))
        writer.writeheader()
        writer.writerows(unresolved)
    duplicate_groups = {t: [g for (typ, _), g in dup.items() if typ == t and len(g)>1]
                        for t in ("miRNA", "lncRNA")}
    manifest = {
        "feature_spec": "64 overlapping RNA 3-mer relative frequencies in lexicographic A,C,G,U order + natural log(1 + sequence length)",
        "feature_count": 65,
        "observed_source_rows": len(rows),
        "features_written": len(matched),
        "unresolved_count": len(unresolved),
        "by_rna_type": dict(Counter(row["rna_type"] for row in matched)),
        "provenance_tier_counts": {f"{t}:{tier}": cnt for (t, tier), cnt in sorted(source_counts.items())},
        "duplicate_sequence_groups_by_type": {t: len(gs) for t, gs in duplicate_groups.items()},
        "duplicate_sequence_ids_by_type": {t: sum(len(g) for g in gs) for t, gs in duplicate_groups.items()},
        "original_coverage_file_sha256": hashlib.sha256(coverage.read_bytes()).hexdigest(),
        "matrix_row_identifier_alignment": "UNVERIFIED. DO NOT join features to ML/LS/MS by supplementary row position.",
        "safety_constraints": [
            "Unresolved miRNAs omitted, not converted to all-zero vectors",
            "No interaction labels or Test data used",
            "Feature output indexed by original RNA identifier and type only",
            "Secondary source biological provenance still needs independent confirmation"
        ],
    }
    manifest_file = out_dir / "spmlmi_sequence_3mer_manifest.json"
    with manifest_file.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Feature table: {feature_csv}")
    print(f"Unresolved IDs: {unresolved_csv}")
    print(f"Manifest: {manifest_file}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coverage", type=Path)
    p.add_argument("--out-dir", type=Path, default=Path("results/sequence_features"))
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.coverage:
        p.error("--coverage is required unless --self-test is used")
    build(args.coverage, args.out_dir)


if __name__ == "__main__":
    main()
