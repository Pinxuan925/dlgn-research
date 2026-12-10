"""Fixed projection and confidence-matched initialization experiment."""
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
from dlgn_trainability.projection_control import (
    initial_activation_profile, make_control_logits, run_control_condition,
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/projection_control_2026-10-17.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/projection_control_2026-10-17")
    args = parser.parse_args()
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    if args.output_dir.exists():
        raise FileExistsError("A fresh output directory is required")
    args.output_dir.mkdir(parents=True)
    protected = [ROOT / "results/circuits/runs.csv"]
    protected += [ROOT / "results/followup_2026-10-17" / f for f in
                  ("manifest.json", "endpoints.csv", "gates.csv", "hybrids.csv")]
    sources = [args.config, Path(__file__), ROOT / "docs/PROJECTION_CONTROL_DESIGN.md"]
    sources += [ROOT / "src/dlgn_trainability" / f for f in
                ("gates.py", "circuits.py", "followup.py", "projection_control.py")]
    manifest = dict(date=raw["date"], config=raw, python=platform.python_version(),
                    torch=torch.__version__, pandas=pd.__version__,
                    torch_num_threads=torch.get_num_threads(), status="running",
                    source_sha256={str(p.relative_to(ROOT)): sha(p) for p in sources},
                    preserved_sha256={str(p.relative_to(ROOT)): sha(p) for p in protected})
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    previous = pd.read_csv(ROOT / "results/followup_2026-10-17/endpoints.csv")
    previous_gates = pd.read_csv(ROOT / "results/followup_2026-10-17/gates.csv")
    selected = previous[(previous.arm == "new_seed_baseline") & (previous.depth == raw["depth"])].copy()
    selected_gates = previous_gates[(previous_gates.arm == "new_seed_baseline") &
                                    (previous_gates.depth == raw["depth"])].copy()
    assert selected.seed.nunique() == raw["num_seeds"]
    assert selected.seed.min() == raw["paired_seed_start"]
    for data in (selected, selected_gates):
        data["arm"], data["cohort"] = "standard", "paired_30000"
    point_frames, gate_frames = [selected], [selected_gates]
    profile_frames, hybrid_frames = [], []
    started = time.perf_counter()
    new_count = 0
    for cohort, seed_start, arms in (
        ("paired_30000", raw["paired_seed_start"], ("projection", "random_gate_bias")),
        ("confirmation_40000", raw["confirmation_seed_start"], ("standard", "projection", "random_gate_bias")),
    ):
        for arm in arms:
            config = CircuitConfig(seed_start=seed_start, num_seeds=raw["num_seeds"], steps=raw["steps"],
                                   learning_rate=raw["learning_rate"], temperature=raw["temperature"],
                                   init_std=1.0 if arm == "standard" else raw["noise_std"],
                                   depths=(raw["depth"],), target_gate_codes=tuple(raw["target_gate_codes"]),
                                   checkpoints=tuple(raw["checkpoints"]), dtype=raw["dtype"])
            for code in config.target_gate_codes:
                print(f"START {cohort} {arm}: gate={code}, steps={config.steps}", flush=True)
                snapshots = args.output_dir / "checkpoints" / cohort
                points, gates, hybrids, profile = run_control_condition(
                    config, raw["depth"], code, arm, snapshots,
                    raw["preferred_probability_without_noise"], raw["projection_choice_seed_offset"],
                    raw["random_gate_choice_seed_offset"], tuple(raw["hybrid_checkpoints"]))
                for frame in (points, gates, hybrids):
                    frame["cohort"] = cohort
                profile["arm"], profile["cohort"] = arm, cohort
                profile["target_gate_code"] = code
                folder = args.output_dir / "conditions" / f"{cohort}_{arm}_g{code}"
                folder.mkdir(parents=True)
                for frame, name in ((points, "endpoints"), (gates, "gates"),
                                    (hybrids, "hybrids"), (profile, "initial_activation_profile")):
                    frame.to_csv(folder / f"{name}.csv", index=False)
                point_frames.append(points)
                gate_frames.append(gates)
                hybrid_frames.append(hybrids)
                profile_frames.append(profile)
                new_count += config.num_seeds
                final = points[points.step == raw["steps"]]
                print(f"DONE {cohort} {arm} g{code}: hard={final.hard_exact.mean():.3f}, "
                      f"soft={final.soft_exact.mean():.3f}, elapsed={time.perf_counter()-started:.1f}s", flush=True)
    # Recompute only initial activations for the borrowed standard arm, not training.
    config = CircuitConfig(seed_start=raw["paired_seed_start"], num_seeds=raw["num_seeds"],
                           steps=raw["steps"], init_std=1.)
    initial = make_control_logits(config, raw["depth"], torch.float64, "standard")
    for code in raw["target_gate_codes"]:
        profile = initial_activation_profile(config, raw["depth"], initial)
        profile["arm"], profile["cohort"], profile["target_gate_code"] = "standard", "paired_30000", code
        profile_frames.append(profile)
    for frames, name in ((point_frames, "endpoints"), (gate_frames, "gates"),
                         (hybrid_frames, "hybrids"), (profile_frames, "initial_activation_profile")):
        pd.concat(frames, ignore_index=True).to_csv(args.output_dir / f"{name}.csv", index=False)
    for path in protected:
        assert sha(path) == manifest["preserved_sha256"][str(path.relative_to(ROOT))]
    manifest.update(status="complete", new_training_trajectories=new_count,
                    reused_standard_trajectories=300, elapsed_seconds=time.perf_counter()-started)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Completed {new_count} new trajectories; all original data unchanged", flush=True)


if __name__ == "__main__":
    main()
