"""Read-only numeric and identifier audit. Positional consistency cannot certify identity."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def inspect(root, ids_root, reference):
    report = {"identity_alignment": "UNVERIFIED", "matrices": {}, "identifiers": {}}
    shapes = {}
    for name in ("ML_matrix.txt", "LS.txt", "MS.txt"):
        path = root / name
        matrix = np.loadtxt(path)
        finite = np.isfinite(matrix)
        values = matrix[finite]
        item = {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "shape": list(matrix.shape), "all_finite": bool(finite.all()),
                "quantiles": np.quantile(values, [0, .01, .25, .5, .75, .99, 1]).tolist()
                if values.size else [], "negative_fraction": float(np.mean(matrix < 0)),
                "zero_fraction": float(np.mean(matrix == 0))}
        if matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1]:
            block = matrix[:100, :100]
            eig = np.linalg.eigvalsh((block + block.T) / 2)
            item.update(max_asymmetry=float(np.max(np.abs(matrix-matrix.T))),
                        first100_min_eigenvalue=float(eig.min()),
                        first100_negative_eigenvalues_below_minus001=int(np.count_nonzero(eig < -.001)),
                        diagonal_range=[float(matrix.diagonal().min()), float(matrix.diagonal().max())],
                        outside_pearson_range=int(np.count_nonzero((matrix < -1-1e-8) | (matrix > 1+1e-8))))
        if name == "ML_matrix.txt":
            item["binary"] = bool(np.isin(matrix, (0, 1)).all())
            item["positive_count"] = int(np.count_nonzero(matrix == 1))
        if reference:
            other = reference / name
            item["reference_byte_equal"] = other.read_bytes() == path.read_bytes()
            item["reference_numeric_equal"] = bool(np.array_equal(matrix, np.loadtxt(other)))
        report["matrices"][name] = item
        shapes[name] = matrix.shape
    ml = shapes["ML_matrix.txt"]
    report["dimension_consistent"] = bool(len(ml) == 2 and shapes["MS.txt"] == (ml[0], ml[0])
                                         and shapes["LS.txt"] == (ml[1], ml[1]))
    if ids_root:
        for name, expected in (("miRNA_id.txt", ml[0]), ("lncRNA_id.txt", ml[1])):
            path = ids_root / name
            ids = path.read_text(encoding="utf-8-sig").splitlines()
            report["identifiers"][name] = dict(path=str(path.resolve()), count=len(ids),
                unique=len(set(ids)), nonempty=all(bool(x.strip()) for x in ids),
                expected_count=expected, first=ids[:3], last=ids[-3:],
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    report["identity_requirement"] = ("Independent ordered axis IDs or construction mapping tying each numeric "
        "matrix to its IDs. Equal dimensions, ID counts and numeric reference copies do not establish this.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--ids-dir", type=Path)
    parser.add_argument("--reference-data-dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.data_dir, args.ids_dir, args.reference_data_dir), indent=2))
