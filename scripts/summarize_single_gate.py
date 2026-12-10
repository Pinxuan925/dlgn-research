from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dlgn_trainability.report import (  # noqa: E402
    create_figures,
    gate_summary,
    write_markdown_report,
)


def main() -> None:
    result_dir = ROOT / "results" / "single_gate"
    runs_path = result_dir / "runs.csv"
    trajectory_path = result_dir / "trajectory.csv"
    if not runs_path.exists() or not trajectory_path.exists():
        raise SystemExit("Run scripts/run_single_gate_benchmark.py first.")

    runs = pd.read_csv(runs_path)
    trajectory = pd.read_csv(trajectory_path)
    summary = gate_summary(runs)
    summary.to_csv(result_dir / "gate_summary.csv", index=False)
    create_figures(summary, trajectory, result_dir / "figures")
    write_markdown_report(summary, runs, result_dir / "REPORT.md")
    print(f"Wrote summary, report, and figures to {result_dir}")


if __name__ == "__main__":
    main()

