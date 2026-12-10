"""Run the frozen second-report protocol without touching primary results."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dlgn_trainability.circuits import CircuitConfig
from dlgn_trainability.followup import run_followup_condition


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/circuit_followup_2026-10-17.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/followup_2026-10-17")
    args = parser.parse_args()
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    if args.output_dir.exists():
        raise FileExistsError("Use a fresh output directory; never overwrite a completed or partial run")
    args.output_dir.mkdir(parents=True)
    baseline = ROOT / "results/circuits/runs.csv"
    source_files = [args.config, Path(__file__), ROOT / "docs/FOLLOWUP_DESIGN_2026-10-17.md"]
    source_files += [ROOT / "src/dlgn_trainability" / name for name in
                     ("gates.py", "circuits.py", "followup.py")]
    manifest = {"date": raw["date"], "config": raw, "python": platform.python_version(),
                "torch": torch.__version__, "pandas": pd.__version__,
                "torch_num_threads": torch.get_num_threads(),
                "source_sha256": {str(p.relative_to(ROOT)): fingerprint(p) for p in source_files},
                "original_runs_sha256": fingerprint(baseline), "status": "running"}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    started = time.perf_counter()
    point_frames, gate_frames, hybrid_frames, replay_checks = [], [], [], []
    arms = [("old_seed_replay", raw["old_seed_start"], raw["baseline_steps"], 1.0),
            ("new_seed_baseline", raw["new_seed_start"], raw["extended_steps"], 1.0),
            ("new_seed_small_init", raw["new_seed_start"], raw["extended_steps"], 0.1)]
    reference = pd.read_csv(baseline)
    for arm, seed_start, steps, init_std in arms:
        config = CircuitConfig(seed_start=seed_start, num_seeds=raw["num_seeds"], steps=steps,
                               learning_rate=raw["learning_rate"], temperature=raw["temperature"],
                               init_std=init_std, depths=tuple(raw["depths"]),
                               target_gate_codes=tuple(raw["target_gate_codes"]),
                               checkpoints=tuple(raw["checkpoints"]), dtype=raw["dtype"])
        for depth in config.depths:
            for code in config.target_gate_codes:
                print(f"START {arm}: depth={depth}, gate={code}, seeds={config.num_seeds}, steps={steps}", flush=True)
                points, gates, hybrids = run_followup_condition(
                    config, depth, code, arm, args.output_dir / "checkpoints",
                    tuple(raw["hybrid_checkpoints"]))
                folder = args.output_dir / "conditions" / f"{arm}_d{depth}_g{code}"
                folder.mkdir(parents=True)
                points.to_csv(folder / "endpoints.csv", index=False)
                gates.to_csv(folder / "gates.csv", index=False)
                hybrids.to_csv(folder / "hybrids.csv", index=False)
                point_frames.append(points)
                gate_frames.append(gates)
                hybrid_frames.append(hybrids)
                if arm == "old_seed_replay":
                    actual = points[points.step == steps].sort_values("seed").reset_index(drop=True)
                    old = reference[(reference.depth == depth) & (reference.target_gate_code == code)]
                    old = old.sort_values("seed").reset_index(drop=True)
                    columns = {"soft_accuracy": "soft_accuracy", "hard_accuracy": "discrete_accuracy",
                               "loss": "final_loss", "mean_layer_entropy": "mean_gate_entropy"}
                    for new_name, old_name in columns.items():
                        pd.testing.assert_series_equal(actual[new_name], old[old_name], check_names=False,
                                                       check_exact=False, rtol=1e-10, atol=1e-12)
                    assert actual.hard_exact.tolist() == old.exact_functional_recovery.tolist()
                    replay_checks.append({"depth": depth, "target_code": code,
                                          "runs": len(old), "passed": True})
                final = points[points.step == steps]
                print(f"DONE {arm} d{depth} g{code}: hard={final.hard_exact.mean():.3f}, "
                      f"soft={final.soft_exact.mean():.3f}, elapsed={time.perf_counter()-started:.1f}s", flush=True)
    pd.concat(point_frames, ignore_index=True).to_csv(args.output_dir / "endpoints.csv", index=False)
    pd.concat(gate_frames, ignore_index=True).to_csv(args.output_dir / "gates.csv", index=False)
    pd.concat(hybrid_frames, ignore_index=True).to_csv(args.output_dir / "hybrids.csv", index=False)
    pd.DataFrame(replay_checks).to_csv(args.output_dir / "replay_checks.csv", index=False)
    if fingerprint(baseline) != manifest["original_runs_sha256"]:
        raise AssertionError("Original runs changed during follow-up")
    manifest.update(status="complete", elapsed_seconds=time.perf_counter()-started,
                    unique_training_trajectories=sum(raw["num_seeds"] * len(raw["depths"]) *
                                                     len(raw["target_gate_codes"]) for _ in arms))
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Completed {manifest['unique_training_trajectories']} trajectories", flush=True)


if __name__ == "__main__":
    main()
