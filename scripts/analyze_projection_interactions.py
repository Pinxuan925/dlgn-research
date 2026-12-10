"""Post-hoc initial-function diagnostics, separate from frozen outcome tests."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, default=ROOT / "results/projection_control_2026-10-17")
    args = parser.parse_args()
    gates = pd.read_csv(args.result_dir / "gates.csv")
    initial = gates[gates.step == 0].copy()
    ids = ["cohort", "arm", "seed", "layer", "node"]
    for column in [f"p_{j}" for j in range(16)]:
        assert (initial.groupby(ids)[column].nunique() == 1).all()
    initial = initial.drop_duplicates(ids)
    contrast = np.array([((j >> 0) & 1)-((j >> 1) & 1)-((j >> 2) & 1)+((j >> 3) & 1)
                         for j in range(16)], dtype=float)
    initial["beta"] = initial[[f"p_{j}" for j in range(16)]].to_numpy() @ contrast
    rows = []
    for (cohort, arm, seed), group in initial.groupby(["cohort", "arm", "seed"]):
        assert len(group) == 7
        product = float(np.prod(group.beta.to_numpy()))
        coefficient = product / 256
        rows.append(dict(cohort=cohort, arm=arm, seed=seed,
                         full_input_monomial_coefficient=product,
                         parity_character_coefficient=coefficient,
                         log10_absolute_parity_coefficient=np.log10(abs(coefficient)) if coefficient else -np.inf,
                         mean_absolute_local_beta=group.beta.abs().mean()))
    runs = pd.DataFrame(rows)
    runs.to_csv(args.result_dir / "initial_interaction_diagnostics.csv", index=False)
    summary = runs.groupby(["cohort", "arm"], as_index=False).agg(
        n=("seed", "size"), median_log10_abs_parity_component=("log10_absolute_parity_coefficient", "median"),
        median_mean_abs_local_beta=("mean_absolute_local_beta", "median"))
    summary.to_csv(args.result_dir / "initial_interaction_summary.csv", index=False)
    print(summary.to_string(index=False))
    print("Post-hoc analytic initial-function diagnostics saved; no convergence claim")


if __name__ == "__main__":
    main()
