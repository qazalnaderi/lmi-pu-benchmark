import subprocess
import re
from pathlib import Path
import sys

SEEDS = [
    42,
    123,
    2026,
]


TARGET_SCRIPT = (
    "scripts/compare_rn_vs_nnpu.py"
)


RESULTS = []


def run_seed(seed):

    print("\n")
    print("=" * 80)
    print(f"RUNNING SEED {seed}")
    print("=" * 80)

    result = subprocess.run(
    [
        sys.executable,
        TARGET_SCRIPT,
        "--seed",
        str(seed),
    ],
    capture_output=True,
    text=True,
)

    print(result.stdout)

    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(
            f"Seed {seed} failed"
        )

    output = result.stdout

    rn_match = re.search(
        r"Random Negative.*?Test AUPR:\s*([0-9.]+)",
        output,
        re.S,
    )

    pu_match = re.search(
        r"nnPU.*?Test AUPR:\s*([0-9.]+)",
        output,
        re.S,
    )

    if not rn_match or not pu_match:
        raise RuntimeError(
            "Could not parse results"
        )

    rn_aupr = float(
        rn_match.group(1)
    )

    pu_aupr = float(
        pu_match.group(1)
    )

    RESULTS.append(
        {
            "seed": seed,
            "random_negative": rn_aupr,
            "nnpu": pu_aupr,
            "delta": pu_aupr - rn_aupr,
        }
    )


def main():

    for seed in SEEDS:
        run_seed(seed)

    print("\n")
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    print()

    rn_values = []
    pu_values = []
    delta_values = []

    for r in RESULTS:

        print(
            f"Seed {r['seed']}"
        )

        print(
            f"  Random Negative AUPR: "
            f"{r['random_negative']:.4f}"
        )

        print(
            f"  nnPU AUPR: "
            f"{r['nnpu']:.4f}"
        )

        print(
            f"  Delta: "
            f"{r['delta']:+.4f}"
        )

        print()

        rn_values.append(
            r["random_negative"]
        )

        pu_values.append(
            r["nnpu"]
        )

        delta_values.append(
            r["delta"]
        )


    print("=" * 80)
    print("MEAN RESULTS")
    print("=" * 80)

    print(
        f"Random Negative mean AUPR: "
        f"{sum(rn_values)/len(rn_values):.4f}"
    )

    print(
        f"nnPU mean AUPR: "
        f"{sum(pu_values)/len(pu_values):.4f}"
    )

    print(
        f"Mean Delta: "
        f"{sum(delta_values)/len(delta_values):+.4f}"
    )


if __name__ == "__main__":
    main()