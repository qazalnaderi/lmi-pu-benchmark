from pathlib import Path
import numpy as np


DATA_ROOT = Path("data/raw/spmlmi")


def find_file(filename: str) -> Path:
    matches = list(DATA_ROOT.rglob(filename))

    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} under {DATA_ROOT.resolve()}"
        )

    if len(matches) > 1:
        print(f"Warning: multiple {filename} files found.")
        for path in matches:
            print("  ", path)

    return matches[0]


def get_text_matrix_shape(path: Path) -> tuple[int, int]:
    rows = 0
    cols = None

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            values = line.split()

            if cols is None:
                cols = len(values)
            elif len(values) != cols:
                raise ValueError(
                    f"Inconsistent number of columns in {path}"
                )

            rows += 1

    if cols is None:
        raise ValueError(f"{path} is empty.")

    return rows, cols


def main():
    print("=" * 60)
    print("SPMLMI DATASET INSPECTION")
    print("=" * 60)

    ml_path = find_file("ML_matrix.txt")
    ls_path = find_file("LS.txt")
    ms_path = find_file("MS.txt")

    print("\nFiles:")
    print(f"ML matrix : {ml_path}")
    print(f"LS matrix : {ls_path}")
    print(f"MS matrix : {ms_path}")

    print("\nReading matrix dimensions...")

    ls_shape = get_text_matrix_shape(ls_path)
    ms_shape = get_text_matrix_shape(ms_path)

    print(f"LS shape: {ls_shape}")
    print(f"MS shape: {ms_shape}")

    print("\nLoading interaction matrix...")

    ml = np.loadtxt(ml_path)

    print(f"ML_matrix shape: {ml.shape}")

    unique_values, counts = np.unique(
        ml,
        return_counts=True
    )

    print("\nValues inside ML_matrix:")

    for value, count in zip(unique_values, counts):
        print(f"{value}: {count}")

    positives = int(np.sum(ml == 1))
    zeros = int(np.sum(ml == 0))
    total = ml.size

    print("\nInteraction statistics:")
    print(f"Total possible pairs : {total:,}")
    print(f"Known positives      : {positives:,}")
    print(f"Unlabeled / zeros    : {zeros:,}")

    density = positives / total

    print(f"Positive density     : {density:.6f}")
    print(f"Positive percentage  : {density * 100:.4f}%")

    print("\nInferring matrix orientation...")

    n_lnc = ls_shape[0]
    n_mirna = ms_shape[0]

    if ls_shape[0] != ls_shape[1]:
        print("WARNING: LS is not square.")

    if ms_shape[0] != ms_shape[1]:
        print("WARNING: MS is not square.")

    if ml.shape == (n_lnc, n_mirna):
        print("Rows    = lncRNAs")
        print("Columns = miRNAs")

    elif ml.shape == (n_mirna, n_lnc):
        print("Rows    = miRNAs")
        print("Columns = lncRNAs")

    else:
        print(
            "WARNING: ML_matrix dimensions do not match "
            "LS/MS dimensions."
        )

    print("\nDataset summary:")
    print(f"lncRNAs : {n_lnc:,}")
    print(f"miRNAs  : {n_mirna:,}")

    print("\nInspection completed successfully.")


if __name__ == "__main__":
    main()