"""Paired outcomes and confidence-matched checks for the projection experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_circuit_followup import exact_paired_p, wilson


def holm(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    result = np.zeros(len(values))
    running = 0.
    for rank, index in enumerate(order):
        running = max(running, (len(values)-rank)*values[index])
        result[index] = min(1., running)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, default=ROOT / "results/projection_control_2026-10-17")
    args = parser.parse_args()
    folder = args.result_dir
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    points = pd.read_csv(folder / "endpoints.csv")
    gates = pd.read_csv(folder / "gates.csv")
    profile = pd.read_csv(folder / "initial_activation_profile.csv")
    assert not points.duplicated(["cohort", "arm", "seed", "target_family", "step"]).any()
    summaries = []
    for keys, group in points.groupby(["cohort", "arm", "target_family", "step"]):
        n, successes = len(group), int(group.hard_exact.sum())
        low, high = wilson(successes, n)
        row = dict(zip(["cohort", "arm", "target_family", "step"], keys), n=n,
                   hard_successes=successes, hard_rate=successes/n,
                   wilson_95_low=low, wilson_95_high=high, soft_successes=int(group.soft_exact.sum()),
                   mean_loss=group.loss.mean(), mean_soft_balanced_accuracy=group.soft_balanced_accuracy.mean())
        for category in ("both_correct", "soft_only_correct", "hard_only_correct", "neither_correct"):
            row[category] = int((group.category == category).sum())
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(folder / "endpoint_summary.csv", index=False)

    rows = []
    for (cohort, family, step), group in points[points.step.isin([600, 3000])].groupby(
            ["cohort", "target_family", "step"]):
        projection = group[group.arm == "projection"]
        for comparator in ("standard", "random_gate_bias"):
            baseline = group[group.arm == comparator]
            pair = projection[["seed", "hard_exact"]].merge(baseline[["seed", "hard_exact"]],
                        on="seed", suffixes=("_projection", "_baseline"), validate="one_to_one")
            assert len(pair) == len(projection) == len(baseline) == 100
            wins = int((pair.hard_exact_projection & ~pair.hard_exact_baseline).sum())
            losses = int((~pair.hard_exact_projection & pair.hard_exact_baseline).sum())
            rows.append(dict(cohort=cohort, target_family=family, step=step, comparator=comparator,
                             n=len(pair), projection_successes=int(pair.hard_exact_projection.sum()),
                             comparator_successes=int(pair.hard_exact_baseline.sum()),
                             difference=pair.hard_exact_projection.mean()-pair.hard_exact_baseline.mean(),
                             rescued=wins, lost=losses,
                             exact_two_sided_p=exact_paired_p(wins, losses)))
    comparisons = pd.DataFrame(rows)
    comparisons["holm_primary_p"] = np.nan
    for cohort in comparisons.cohort.unique():
        selected = (comparisons.cohort == cohort) & (comparisons.step == 3000)
        assert selected.sum() == 6
        comparisons.loc[selected, "holm_primary_p"] = holm(comparisons.loc[selected, "exact_two_sided_p"])
    comparisons.to_csv(folder / "paired_comparisons.csv", index=False)

    initial = gates[gates.step == 0]
    key = ["cohort", "target_family", "seed", "layer", "node"]
    selected = initial[initial.arm == "projection"].merge(initial[initial.arm == "random_gate_bias"],
                                                         on=key, suffixes=("_projection", "_random"),
                                                         validate="one_to_one")
    assert len(selected) == 2 * 3 * 100 * 7
    assert selected.selected_gate_projection.isin([10, 12]).all()
    confidence_rows = []
    for cohort, group in selected.groupby("cohort"):
        entropy_diff = (group.entropy_projection-group.entropy_random).abs().max()
        top_diff = (group.top_probability_projection-group.top_probability_random).abs().max()
        assert entropy_diff < 1e-12 and top_diff < 1e-12
        confidence_rows.append(dict(cohort=cohort, gates_checked=len(group),
                                    maximum_entropy_difference=entropy_diff,
                                    maximum_top_probability_difference=top_diff, passed=True))
    pd.DataFrame(confidence_rows).to_csv(folder / "confidence_matching_checks.csv", index=False)

    # Initial activation profiles do not depend on the target; retain one copy
    # per seed/layer, checking that target-specific copies are identical.
    ids = ["cohort", "arm", "seed", "layer"]
    for column in ("activation_variance", "mean_gate_entropy", "mean_top_probability"):
        assert (profile.groupby(ids)[column].nunique() == 1).all()
    profile = profile.drop_duplicates(ids)
    profile_summary = profile.groupby(["cohort", "arm", "layer"], as_index=False).agg(
        n=("seed", "size"), median_activation_variance=("activation_variance", "median"),
        mean_activation_variance=("activation_variance", "mean"),
        mean_gate_entropy=("mean_gate_entropy", "mean"),
        mean_top_probability=("mean_top_probability", "mean"))
    profile_summary.to_csv(folder / "initial_profile_summary.csv", index=False)
    initial_points = points[points.step == 0].groupby(["cohort", "arm", "target_family"], as_index=False).agg(
        median_input_gradient=("layer_1_gradient_norm", "median"),
        median_output_gradient=("layer_3_gradient_norm", "median"))
    initial_points.to_csv(folder / "initial_gradient_summary.csv", index=False)

    display = summary[summary.step.isin([600, 3000])]
    text = ["# Projection-biased initialization control", "",
            "Configuration fixed before training; 1500 new trajectories and 300 reused standard trajectories.",
            "Every condition uses depth 3, 100 seeds, full truth tables, and unchanged training settings.", "",
            "## Outcomes", "", display.to_markdown(index=False, floatfmt=".5g"), "",
            "## Paired comparisons", "",
            "Positive difference means projection is better. Rescued/lost use matched seeds.",
            "Holm primary p-values adjust the six family/comparator tests within each cohort at 3000 steps; 600-step values are secondary.", "",
            comparisons.to_markdown(index=False, floatfmt=".5g"), "",
            "## Initial activation and confidence measurements", "",
            profile_summary.to_markdown(index=False, floatfmt=".5g"), "",
            "Variance is a sensitivity diagnostic, not mutual information or target relevance.", "",
            "## Confidence-matching checks", "",
            pd.DataFrame(confidence_rows).to_markdown(index=False, floatfmt=".5g"), "",
            "Projection transmits a selected input at each node; it does not preserve every original bit.",
            "The intervention changes initial preferred functions and gradients together. It is not an isolated test of gradient magnitude.", ""]
    (folder / "ANALYSIS.md").write_text("\n".join(text), encoding="utf-8")
    print(display[["cohort", "arm", "target_family", "step", "hard_successes", "soft_successes"]].to_string(index=False))
    print("All confidence-matching checks passed; analysis saved")


if __name__ == "__main__":
    main()
