from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dlgn_trainability.soft_gate import (  # noqa: E402
    load_soft_config,
    run_soft_gate_condition,
    save_soft_results,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "soft_gate_primary.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "soft_gate")
    args = parser.parse_args()

    config = load_soft_config(args.config)
    started = time.perf_counter()
    run_frames = []
    trajectory_frames = []
    for alpha in config.beta_alphas:
        print(f"Running beta(alpha={alpha})")
        runs, trajectory = run_soft_gate_condition(config, alpha)
        run_frames.append(runs)
        trajectory_frames.append(trajectory)
    all_runs = pd.concat(run_frames, ignore_index=True)
    all_trajectory = pd.concat(trajectory_frames, ignore_index=True)
    elapsed = time.perf_counter() - started
    save_soft_results(config, all_runs, all_trajectory, args.output_dir, elapsed)
    print(f"Saved {len(all_runs)} runs to {args.output_dir}")
    print(all_runs.groupby("beta_alpha")["exact_discrete_recovery"].mean())
    print(f"Elapsed seconds: {elapsed:.3f}")


if __name__ == "__main__":
    main()

