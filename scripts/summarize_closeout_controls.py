"""Validate and summarise the frozen closeout experiment."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_circuit_followup import exact_paired_p, wilson
from analyze_closeout_trajectories import ROOT


def contrast(a, b, cohort, name, rng, seeds=None):
    p = a.set_index("seed").hard_exact.rename("a").to_frame().join(
        b.set_index("seed").hard_exact.rename("b"), how="inner", validate="one_to_one")
    if seeds is not None:
        p = p.loc[seeds]
    differences = p.b.astype(int).to_numpy()-p.a.astype(int).to_numpy()
    wins, losses = int((differences > 0).sum()), int((differences < 0).sum())
    draws = rng.choice(differences, size=(5000, len(differences)), replace=True).mean(-1)
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(cohort=cohort, comparison=name, n=len(p), control_success=int(p.a.sum()),
                treatment_success=int(p.b.sum()), difference=float(differences.mean()), wins=wins,
                losses=losses, bootstrap_low=lo, bootstrap_high=hi,
                paired_exact_p=exact_paired_p(wins, losses))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, default=ROOT / "results/closeout_controls")
    args = parser.parse_args()
    d = args.result_dir
    manifest = json.loads((d / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert hashlib.sha256((ROOT / "results/projection_control_2026-10-17/endpoints.csv").read_bytes()).hexdigest() == manifest["prior_endpoints_sha256"]
    files = sorted(d.glob("*_parity_*.csv")) + sorted(d.glob("*_mixed_*.csv"))
    assert len(files) == 14
    data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    assert not data.duplicated(["cohort", "topology", "target", "arm", "seed", "step"]).any()
    assert (data.groupby(["cohort", "topology", "target", "arm", "step"]).size() == 100).all()
    assert (data.loc[data.target == "parity", "target_alignment"] - data.loc[data.target == "parity", "parity_alignment"]).abs().max() <= 1e-12
    final = data[data.step == 3000]
    rates = final.groupby(["cohort", "topology", "target", "arm"], as_index=False).agg(
        n=("seed", "size"), hard_success=("hard_exact", "sum"), soft_success=("soft_exact", "sum"),
        median_final_loss=("loss", "median"))
    intervals = [wilson(r.hard_success, r.n) for r in rates.itertuples()]
    rates[["wilson_low", "wilson_high"]] = intervals
    rates.to_csv(d / "rates.csv", index=False)
    rng = np.random.default_rng(33271)
    rows, checks, interaction = [], [], []
    for cohort, group in final.groupby("cohort"):
        def get(t, a, w="balanced"):
            return group[(group.target == t) & (group.arm == a) & (group.topology == w)]

        elig = pd.read_csv(d / f"{cohort}_eligibility.csv")
        kept = elig.loc[elig.eligible, "seed"]
        assert set(elig.seed) == set(range(cohort, cohort + 100))
        assert elig.maximum_forward_change.max() <= 1e-12
        start = data[(data.cohort == cohort) & (data.topology == "balanced") &
                     (data.target == "parity") & (data.step == 100)]
        base = start[start.arm == "standard"].sort_values("seed")
        np.testing.assert_array_equal(elig.eligible, ~base.hard_exact)
        for arm in ("reset", "boosted"):
            other = start[start.arm == arm].sort_values("seed")
            np.testing.assert_array_equal(base.hard_exact, other.hard_exact)
            np.testing.assert_allclose(base.loss, other.loss, atol=1e-12, rtol=0)
            np.testing.assert_allclose(base.target_alignment, other.target_alignment, atol=1e-12, rtol=0)
        checks.append(dict(cohort=cohort, eligible=len(kept),
            median_probability_shift=float(elig.loc[elig.eligible, "top_probability_increase"].median()),
            maximum_forward_change=float(elig.maximum_forward_change.max())))
        rows.extend([
            contrast(get("parity", "reset"), get("parity", "boosted"), cohort, "boosted minus reset", rng, kept),
            contrast(get("parity", "standard"), get("parity", "reset"), cohort, "reset minus continuation", rng, kept),
            contrast(get("parity", "standard"), get("parity", "standard", "unbalanced"), cohort, "unbalanced minus balanced parity", rng),
            contrast(get("parity", "standard"), get("mixed", "standard"), cohort, "mixed minus parity standard", rng),
            contrast(get("parity", "standard"), get("parity", "random"), cohort, "random minus standard parity", rng),
            contrast(get("mixed", "standard"), get("mixed", "random"), cohort, "random minus standard mixed", rng),
        ])
        end = group[group.topology == "balanced"].pivot(index="seed", columns=["target", "arm"], values="hard_exact")
        d4 = (end[("mixed", "random")].astype(int)-end[("mixed", "standard")].astype(int)-
              end[("parity", "random")].astype(int)+end[("parity", "standard")].astype(int)).to_numpy()
        lo, hi = np.quantile(rng.choice(d4, size=(5000, len(d4)), replace=True).mean(-1), [.025,.975])
        interaction.append(dict(cohort=cohort, n=len(d4), difference_in_differences=d4.mean(),
                                bootstrap_low=lo, bootstrap_high=hi))
    paired = pd.DataFrame(rows)
    paired.to_csv(d / "paired_effects.csv", index=False)
    pd.DataFrame(checks).to_csv(d / "branch_checks.csv", index=False)
    pd.DataFrame(interaction).to_csv(d / "mixed_interaction.csv", index=False)
    print(rates.to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
