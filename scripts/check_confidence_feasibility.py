"""Check eligibility and intervention magnitude on saved probabilities only."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import entr

from analyze_closeout_trajectories import ROOT, SOURCE, forward

sys.path.insert(0, str(ROOT / "src"))
from dlgn_trainability.confidence_control import boost_selected_pair


def main():
    gates = pd.read_csv(SOURCE / "gates.csv").query("arm == 'standard' and target_family == 'XOR' and step == 100")
    ids = ["cohort", "seed"]
    gates = gates.sort_values(ids + ["layer", "node"])
    keys = gates.iloc[::7][ids].reset_index(drop=True)
    p = gates[[f"p_{i}" for i in range(16)]].to_numpy().reshape(-1, 7, 16)
    modified = boost_selected_pair(p)
    truth = (np.arange(16)[:, None] >> np.arange(4)[None, :]) & 1
    bits = (np.arange(256)[:, None] >> np.arange(8)[None, :]) & 1
    target = bits.sum(-1) % 2
    np.testing.assert_allclose(p @ truth, modified @ truth, atol=1e-12, rtol=0)
    before, after = forward(bits, p @ truth), forward(bits, modified @ truth)
    np.testing.assert_allclose(before, after, atol=1e-12, rtol=0)
    hard = forward(bits, truth[p.argmax(-1)])
    np.testing.assert_array_equal(hard, forward(bits, truth[modified.argmax(-1)]))
    keys["already_exact"] = (hard == target).all(-1)
    keys["top_probability_increase"] = (modified.max(-1)-p.max(-1)).mean(-1)
    keys["entropy_change"] = (entr(modified).sum(-1)-entr(p).sum(-1)).mean(-1)
    summary = keys[~keys.already_exact].groupby("cohort").agg(
        seeds=("seed", "size"), median_top_probability_increase=("top_probability_increase", "median"),
        median_entropy_change=("entropy_change", "median"))
    result = dict(cohorts=summary.to_dict(orient="index"),
                  max_forward_change=float(abs(before-after).max()),
                  passes_magnitude_gate=bool((summary.median_top_probability_increase >= .05).all()))
    out = ROOT / "results/closeout_trajectories"
    keys.to_csv(out / "confidence_feasibility.csv", index=False)
    (out / "confidence_feasibility.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
