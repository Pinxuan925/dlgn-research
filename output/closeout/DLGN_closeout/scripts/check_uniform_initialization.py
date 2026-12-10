"""Post-experiment explanatory control, explicitly separate from the frozen sweep."""
from pathlib import Path
import sys

import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dlgn_trainability.circuits import (CircuitConfig, _make_logits, exhaustive_inputs,
                                      soft_tree_forward, target_tree_output)
from dlgn_trainability.gates import GATE_NAMES, gate_table


def gradient_control(depth, target_code, std, num_seeds=100):
    config = CircuitConfig(seed_start=30000, num_seeds=num_seeds, steps=1, init_std=std)
    layers = _make_logits(config, depth, torch.float64)
    inputs = exhaustive_inputs(2**depth, torch.float64)
    tables = gate_table(dtype=torch.float64)
    target = target_tree_output(inputs, depth, target_code, tables)
    output = soft_tree_forward(inputs, layers, tables, 1.)
    losses = F.binary_cross_entropy(output, target.expand_as(output), reduction="none").mean(-1)
    losses.sum().backward()
    rows = []
    for si in range(num_seeds):
        row = dict(seed=30000+si, depth=depth, target_family=GATE_NAMES[target_code], init_std=std,
                   mean_label=float(target.mean()), loss=float(losses[si].detach()),
                   min_output=float(output[si].detach().min()), max_output=float(output[si].detach().max()))
        for li, layer in enumerate(layers, start=1):
            row[f"layer_{li}_gradient_norm"] = float(layer.grad[si].norm(dim=-1).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    frames = [gradient_control(depth, code, std, 1 if std == 0 else 100)
              for depth in (1, 2, 3) for code in (6, 8, 14) for std in (0., .01, .1, 1.)]
    measurements = pd.concat(frames, ignore_index=True)
    folder = ROOT / "results/followup_2026-10-17"
    measurements.to_csv(folder / "initialization_gradient_controls.csv", index=False)
    cols = [c for c in measurements if c.endswith("gradient_norm")] + ["loss", "mean_label"]
    summary = measurements.groupby(["depth", "target_family", "init_std"], as_index=False)[cols].median()
    summary.to_csv(folder / "initialization_gradient_control_summary.csv", index=False)
    zero = measurements[measurements.init_std == 0]
    for _, row in zero.iterrows():
        assert row.min_output == .5 and row.max_output == .5
        if row.depth >= 2 and row.target_family == "XOR":
            assert all(row[f"layer_{li}_gradient_norm"] == 0 for li in range(1, int(row.depth)+1))
        elif row.depth >= 2:
            assert row[f"layer_{int(row.depth)}_gradient_norm"] > 0
    print(zero.to_string(index=False))
    print("Uniform gate identity and parity stationary-gradient controls passed")


if __name__ == "__main__":
    main()
