from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dlgn_trainability.circuits import (  # noqa: E402
    load_circuit_config,
    run_circuit_condition,
    save_circuit_results,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "circuit_primary.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "circuits")
    args = parser.parse_args()
    config = load_circuit_config(args.config)

    started = time.perf_counter()
    run_frames = []
    trajectory_frames = []
    for depth in config.depths:
        for target_code in config.target_gate_codes:
            print(f"Running depth={depth}, target_gate={target_code}")
            runs, trajectory = run_circuit_condition(config, depth, target_code)
            run_frames.append(runs)
            trajectory_frames.append(trajectory)
    all_runs = pd.concat(run_frames, ignore_index=True)
    all_trajectory = pd.concat(trajectory_frames, ignore_index=True)
    elapsed = time.perf_counter() - started
    save_circuit_results(config, all_runs, all_trajectory, args.output_dir, elapsed)
    print(f"Saved {len(all_runs)} runs to {args.output_dir}")
    print(
        all_runs.groupby(["depth", "target_family"])[
            ["exact_functional_recovery", "exact_structure_recovery"]
        ].mean()
    )
    print(f"Elapsed seconds: {elapsed:.3f}")


if __name__ == "__main__":
    main()

