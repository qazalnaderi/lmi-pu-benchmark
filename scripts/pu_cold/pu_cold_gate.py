"""Preflight alignment guard. A signed assertion is NOT itself biological proof.

An attestation is only an auditable record after independent mapping evidence has
actually been checked by a human researcher. This module verifies hashes, both
RNA axes and a provenance evidence file; it cannot certify their scientific truth.
It does not launch real-data training.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

FORBIDDEN = re.compile(r"(^|[\\/_.\-])(test|val_report)([\\/_.\-]|$)", re.I)


def refuse_forbidden_path(p):
    if FORBIDDEN.search(str(p)):
        raise PermissionError(f"path looks like original Test / val_report data, refused: {p}")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_matrix(p):
    p = Path(p)
    if p.suffix == ".npy":
        return np.load(p, allow_pickle=False)
    return np.loadtxt(p, delimiter="," if p.suffix == ".csv" else None)


def write_template(path):
    tpl = {
        "status": "UNVERIFIED", "matrix_path": "", "matrix_sha256": "",
        "row_ids_path": "", "row_ids_sha256": "",
        "col_ids_path": "", "col_ids_sha256": "",
        "evidence_path": "", "evidence_sha256": "",
        "n_rows": None, "n_cols": None,
        "verified_by": "", "verification_method": "",
        "note": "Independent evidence must establish matrix row/column position to RNA ID. "
                "Matching sizes and hashes alone never establish alignment."
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tpl, indent=2), encoding="utf-8")


def _read_ids(path):
    return [ln.strip() for ln in Path(path).read_text(encoding="utf-8-sig").splitlines() if ln.strip()]


def check_alignment_gate(attestation_path, feature_ids):
    """Return (pass_boolean, diagnostic_notes). Not an independent identity audit."""
    p = Path(attestation_path)
    if not p.exists():
        return False, [f"attestation file not found: {p}"]
    try:
        a = json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        return False, [f"unreadable attestation: {exc}"]
    notes = []
    if a.get("status") != "VERIFIED":
        notes.append("status not VERIFIED")
    for key in ("matrix_path", "row_ids_path", "col_ids_path", "evidence_path",
                "verified_by", "verification_method"):
        if not a.get(key):
            notes.append(f"{key} absent; independent alignment evidence required")
    paths = ("matrix_path", "row_ids_path", "col_ids_path", "evidence_path")
    for key in paths:
        if a.get(key):
            refuse_forbidden_path(a[key])
    if notes:
        return False, notes
    for pk, hk in (("matrix_path", "matrix_sha256"),
                   ("row_ids_path", "row_ids_sha256"),
                   ("col_ids_path", "col_ids_sha256"),
                   ("evidence_path", "evidence_sha256")):
        if not Path(a[pk]).is_file():
            notes.append(f"{pk} file missing")
        elif not a.get(hk) or sha256_file(a[pk]) != a[hk]:
            notes.append(f"{hk} mismatch or missing")
    if notes:
        return False, notes
    try:
        M = _load_matrix(a["matrix_path"])
        rows = _read_ids(a["row_ids_path"])
        cols = _read_ids(a["col_ids_path"])
    except (OSError, ValueError) as exc:
        return False, [f"failed to parse matrix/id list: {exc}"]
    if M.ndim != 2:
        return False, ["matrix not two-dimensional"]
    if M.shape != (len(rows), len(cols)) or M.shape != (a.get("n_rows"), a.get("n_cols")):
        notes.append(f"dimension mismatch: matrix={M.shape}, ids={(len(rows), len(cols))}")
    if len(rows) != len(set(rows)) or len(cols) != len(set(cols)):
        notes.append("duplicated RNA IDs in attested axis list")
    if not np.isfinite(M).all() or not np.isin(M, (0, 1)).all():
        notes.append("interaction matrix is not finite binary")
    fid = set(map(str, feature_ids))
    missing = sorted((set(rows) | set(cols)) - fid)
    if missing:
        notes.append(f"INFO {len(missing)} axis RNA IDs lack sequence features (must be excluded)")
    return not any(not x.startswith("INFO") for x in notes), notes
