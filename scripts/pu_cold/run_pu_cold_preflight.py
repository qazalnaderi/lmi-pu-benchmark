"""Safe preflight; never trains or loads interaction matrices without attestation.

Example (preflight should conclude NO-GO until independent RNA mapping is proven):
  python scripts/pu_cold/run_pu_cold_preflight.py \
    --features results/sequence_features/spmlmi_sequence_3mer_features.csv \
    --ids-dir D:/SPMLMI-original/Supplementary --write-template
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from pu_cold_features import load_sequence_features
from pu_cold_gate import check_alignment_gate, refuse_forbidden_path, write_template


def inspect_identifier_inventory(seq, ids_dir):
    """Inventory identifiers independently from their (still unverified) ML ordering."""
    if ids_dir is None:
        return {"status": "NOT_PROVIDED", "note": "Cannot identify CSV-absent RNAs without ID lists"}
    ids_dir = Path(ids_dir)
    names = ("miRNA_id.txt", "lncRNA_id.txt")
    expected = {}
    for n in names:
        file = ids_dir / n
        if not file.is_file():
            raise FileNotFoundError(f"Expected identifier file: {file}")
        records = [s.strip() for s in file.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
        if len(records) != len(set(records)):
            raise ValueError(f"Duplicate identifiers in {file}")
        expected[n] = records
    full_ids = expected[names[0]] + expected[names[1]]
    if len(full_ids) != len(set(full_ids)):
        raise ValueError("Identifier overlap between miRNA and lncRNA lists")
    feature_ids = set(seq.ids)
    missing_from_csv = [rna for rna in full_ids if rna not in feature_ids]
    other_missing = [rna for rna in full_ids if rna in seq.reasons]
    extra = sorted(feature_ids - set(full_ids))
    return {
        "status": "IDENTIFIER_INVENTORY_ONLY_NOT_MATRIX_ALIGNMENT",
        "expected_total": len(full_ids),
        "expected_miRNA": len(expected[names[0]]),
        "expected_lncRNA": len(expected[names[1]]),
        "feature_csv_rows": len(seq.ids),
        "missing_from_csv": missing_from_csv,
        "missing_in_csv": other_missing,
        "missing_total_unique": len(set(missing_from_csv + other_missing)),
        "extra_feature_ids": extra,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--id-col", default="original_spmlmi_id")
    ap.add_argument("--expected-dim", type=int, default=65)
    ap.add_argument("--feature-cols", nargs="*", default=None)
    ap.add_argument("--missing-col", default=None)
    ap.add_argument("--missing-ids", nargs="*", default=[], help="additional unresolved ids")
    ap.add_argument("--ids-dir", default=None, help="folder containing original miRNA_id.txt and lncRNA_id.txt")
    ap.add_argument("--attestation", default="results/pu_cold/alignment_attestation.json")
    ap.add_argument("--out-dir", default="results/pu_cold")
    ap.add_argument("--write-template", action="store_true")
    a = ap.parse_args()
    for path in (a.features, a.attestation, a.out_dir):
        refuse_forbidden_path(path)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.write_template and not Path(a.attestation).exists():
        write_template(a.attestation)
        print(f"wrote UNVERIFIED template -> {a.attestation}")

    seq = load_sequence_features(a.features, a.id_col, a.expected_dim, a.feature_cols,
                                 a.missing_col, a.missing_ids)
    inventory = inspect_identifier_inventory(seq, a.ids_dir)
    rep = {"n_sequence_rows": len(seq.ids), "dim": int(seq.X.shape[1]),
           "n_missing_inside_csv": int(seq.missing.sum()), "missing_reasons": seq.reasons,
           "finite_rows_ok": bool(np.isfinite(seq.X[~seq.missing]).all()),
           "inventory": inventory}
    ok, notes = check_alignment_gate(a.attestation, seq.ids)
    rep["alignment_gate"] = {"passed": ok, "notes": notes}
    (out / "preflight_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "missing_reasons"}, indent=2))
    print("ALIGNMENT GATE:", "PASS" if ok else "FAIL")
    if not ok:
        print("NO-GO: real interaction pairs were NOT loaded or used.")
        sys.exit(2)
    print("Identity attestation passes mechanical checks. Training remains intentionally unavailable.")

if __name__ == "__main__":
    main()
