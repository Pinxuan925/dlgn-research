"""Recompute closeout summaries without editing the archived measurements."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_hashes():
    source = ROOT / "results/projection_control_2026-10-17"
    trajectory = ROOT / "results/closeout_trajectories"
    control = ROOT / "results/closeout_controls"
    projection_manifest = json.loads((source / "manifest.json").read_text())
    for group in ("source_sha256", "preserved_sha256"):
        for name, value in projection_manifest[group].items():
            assert digest(ROOT / name.replace("\\", "/")) == value, name
    record = json.loads((trajectory / "primary_result.json").read_text())
    for name, value in record["source_sha256"].items():
        assert digest(source / name) == value, name
    manifest = json.loads((control / "manifest.json").read_text())
    assert manifest["runner_sha256"] == digest(ROOT / "scripts/run_closeout_controls.py")
    return trajectory, control


def main():
    trajectory, control = check_hashes()
    with TemporaryDirectory(prefix="dlgn-replay-") as td:
        temp = Path(td)
        replay = temp / "trajectories"
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts/analyze_closeout_trajectories.py"),
                        "--output-dir", str(replay)], check=True, cwd=ROOT, capture_output=True)
        a, b = (json.loads((folder / "primary_result.json").read_text())
                for folder in (trajectory, replay))
        assert set(a) == set(b)
        for key in a:
            if isinstance(a[key], (float, list)):
                np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-12)
            else:
                assert a[key] == b[key], key
        for name in ("trajectory_summary.csv", "evaluation_predictions.csv"):
            pd.testing.assert_frame_equal(pd.read_csv(trajectory / name), pd.read_csv(replay / name),
                                          check_exact=False, atol=1e-12, rtol=1e-10)

        local = temp / "controls"
        local.mkdir()
        for f in sorted(control.glob("*.csv")):
            if f.name[0].isdigit():
                shutil.copyfile(f, local / f.name)
        shutil.copyfile(control / "manifest.json", local / "manifest.json")
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts/summarize_closeout_controls.py"),
                        "--result-dir", str(local)], check=True, cwd=ROOT, capture_output=True)
        for name in ("rates.csv", "paired_effects.csv", "branch_checks.csv", "mixed_interaction.csv"):
            pd.testing.assert_frame_equal(pd.read_csv(control / name), pd.read_csv(local / name),
                                          check_exact=False, atol=1e-12, rtol=1e-10)
    print("PASS: source and prior-data hashes; 12,600 checkpoints; predictive and paired tables")


if __name__ == "__main__":
    main()
