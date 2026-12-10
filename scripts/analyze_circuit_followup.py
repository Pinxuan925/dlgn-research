"""Analyze follow-up CSVs. No training and no changes to primary results."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ["arm", "depth", "target_family"]


def wilson(k, n):
    z = 1.959963984540054
    denom = 1 + z*z/n
    center = (k/n + z*z/(2*n)) / denom
    delta = z * math.sqrt((k/n)*(1-k/n)/n + z*z/(4*n*n)) / denom
    return center-delta, center+delta


def exact_paired_p(wins, losses):
    n = wins + losses
    return min(1., 2 * sum(math.comb(n, j) for j in range(min(wins, losses)+1)) / (2**n)) if n else 1.


def auc(labels, values):
    """Larger values predict success; average ranks give half credit to ties."""
    labels = np.asarray(labels, dtype=bool)
    n1, n0 = labels.sum(), (~labels).sum()
    if not n1 or not n0:
        return float("nan")
    ranks = pd.Series(values).rank(method="average").to_numpy()
    return float((ranks[labels].sum() - n1*(n1+1)/2) / (n1*n0))


def paired_record(frame, first, second, first_name, second_name, on, common):
    a, b = first[on + ["hard_exact"]], second[on + ["hard_exact"]]
    matched = a.merge(b, on=on, suffixes=("_a", "_b"), validate="one_to_one")
    if len(matched) != len(a) or len(matched) != len(b):
        raise AssertionError("Unmatched paired observations")
    x, y = matched.hard_exact_a, matched.hard_exact_b
    wins, losses = int((~x & y).sum()), int((x & ~y).sum())
    return dict(common, comparison=f"{second_name} minus {first_name}", n=len(matched),
                first_rate=x.mean(), second_rate=y.mean(), difference=y.mean()-x.mean(),
                rescued=wins, lost=losses, unchanged=int((x == y).sum()),
                exact_two_sided_p=exact_paired_p(wins, losses))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, default=ROOT / "results/followup_2026-10-17")
    args = parser.parse_args()
    folder = args.result_dir
    if json.loads((folder / "manifest.json").read_text())["status"] != "complete":
        raise RuntimeError("Training must complete before analysis")
    points = pd.read_csv(folder / "endpoints.csv")
    gates = pd.read_csv(folder / "gates.csv")
    hybrids = pd.read_csv(folder / "hybrids.csv")
    if points.duplicated(KEY + ["seed", "step"]).any():
        raise AssertionError("Duplicate endpoint keys")
    categories = ["both_correct", "soft_only_correct", "hard_only_correct", "neither_correct"]
    rows = []
    for names, group in points.groupby(KEY + ["step"]):
        n, k = len(group), int(group.hard_exact.sum())
        low, high = wilson(k, n)
        row = dict(zip(KEY + ["step"], names), n=n, hard_successes=k,
                   hard_rate=k/n, wilson_low=low, wilson_high=high,
                   soft_successes=int(group.soft_exact.sum()),
                   mean_soft_balanced_accuracy=group.soft_balanced_accuracy.mean(),
                   mean_hard_balanced_accuracy=group.hard_balanced_accuracy.mean(),
                   mean_loss=group.loss.mean())
        row.update({cat: int((group.category == cat).sum()) for cat in categories})
        assert sum(row[cat] for cat in categories) == n
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(folder / "endpoint_summary.csv", index=False)

    paired = []
    for names, group in points[points.arm != "old_seed_replay"].groupby(KEY):
        for budget in (1200, 3000):
            paired.append(paired_record(group, group[group.step == 600], group[group.step == budget],
                                        "600 steps", f"{budget} steps", ["seed"], dict(zip(KEY, names))))
    for (depth, family), group in points[points.arm != "old_seed_replay"].groupby(["depth", "target_family"]):
        for budget in (600, 3000):
            selected = group[group.step == budget]
            paired.append(paired_record(selected, selected[selected.arm == "new_seed_baseline"],
                                        selected[selected.arm == "new_seed_small_init"], "init std 1.0",
                                        "init std 0.1", ["seed"],
                                        dict(arm="initialization_comparison", depth=depth,
                                             target_family=family, step=budget)))
    paired = pd.DataFrame(paired)
    paired.to_csv(folder / "paired_comparisons.csv", index=False)

    # Match step-zero statistics to later success within arm/task, not across families.
    initial = points[points.step == 0].copy()
    initial["input_gradient"] = initial.layer_1_gradient_norm
    initial["output_gradient"] = [row[f"layer_{int(row['depth'])}_gradient_norm"]
                                   for _, row in initial.iterrows()]
    initial["input_output_ratio"] = initial.input_gradient / initial.output_gradient
    comparisons, discrimination = [], []
    for endpoint_step in (600, 3000):
        outcome = points[points.step == endpoint_step][KEY + ["seed", "hard_exact"]]
        matched = initial.drop(columns="hard_exact").merge(outcome, on=KEY + ["seed"], validate="one_to_one")
        for names, group in matched.groupby(KEY):
            for feature in ("input_gradient", "output_gradient", "input_output_ratio"):
                discrimination.append(dict(zip(KEY, names), step=endpoint_step, feature=feature,
                                           n=len(group), successes=int(group.hard_exact.sum()),
                                           in_sample_auc_larger_predicts_success=auc(group.hard_exact, group[feature])))
            for success, subset in group.groupby("hard_exact"):
                comparisons.append(dict(zip(KEY, names), step=endpoint_step, success=success, n=len(subset),
                                        median_initial_input_gradient=subset.input_gradient.median(),
                                        median_initial_output_gradient=subset.output_gradient.median(),
                                        median_initial_input_output_ratio=subset.input_output_ratio.median()))
    pd.DataFrame(comparisons).to_csv(folder / "initial_gradients_by_outcome.csv", index=False)
    discrimination = pd.DataFrame(discrimination)
    discrimination.to_csv(folder / "initial_gradient_discrimination.csv", index=False)

    # Label every earlier checkpoint by final (3000, or 600 replay) hard outcome.
    final = points.sort_values("step").groupby(KEY + ["seed"], as_index=False).tail(1)
    labeled_gates = gates.merge(final[KEY + ["seed", "hard_exact", "category"]],
                               on=KEY + ["seed"], validate="many_to_one")
    progress = labeled_gates.groupby(KEY + ["step", "layer", "hard_exact"], as_index=False).agg(
        gate_observations=("seed", "size"), mean_entropy=("entropy", "mean"),
        mean_top_probability=("top_probability", "mean"),
        mean_top_two_margin=("top_two_margin", "mean"), mean_gradient=("gradient_norm", "mean"),
        mean_last_update=("last_update_norm", "mean"),
        fraction_changed_since_checkpoint=("changed_since_checkpoint", "mean"))
    progress.to_csv(folder / "gate_trajectories_by_final_outcome.csv", index=False)

    soft_anchor = hybrids[hybrids.hard_mask == 0][KEY + ["seed", "step", "exact"]]
    hybrid_labeled = hybrids.merge(soft_anchor, on=KEY + ["seed", "step"], suffixes=("", "_soft"),
                                   validate="many_to_one")
    hybrid_labeled["lost_from_soft"] = hybrid_labeled.exact_soft & ~hybrid_labeled.exact
    hybrid_labeled["rescued_from_soft"] = ~hybrid_labeled.exact_soft & hybrid_labeled.exact
    hsummary = hybrid_labeled.groupby(KEY + ["step", "hard_mask", "hard_layers"],
                                      dropna=False, as_index=False).agg(
        n=("seed", "size"), exact_successes=("exact", "sum"), exact_rate=("exact", "mean"),
        lost_from_soft=("lost_from_soft", "sum"), rescued_from_soft=("rescued_from_soft", "sum"),
        mean_balanced_accuracy=("balanced_accuracy", "mean"))
    hsummary.to_csv(folder / "hybrid_summary.csv", index=False)

    # Fixed illustrative selection, not cherry-picked as statistical evidence.
    examples = final.sort_values("seed").groupby(KEY + ["category"], as_index=False).head(2)
    examples.to_csv(folder / "example_seeds.csv", index=False)
    example_gates = labeled_gates.merge(examples[KEY + ["seed"]], on=KEY + ["seed"], validate="many_to_one")
    example_gates.to_csv(folder / "example_gate_trajectories.csv", index=False)

    report = ["# Circuit follow-up: measured results", "",
              "Run date: 17 October 2026. Original results are unchanged. New results use seeds 30000–30099.", "",
              "## Recovery and failure categories", "",
              "Soft exact means all thresholded truth-table outputs are correct, not zero continuous error.",
              "Soft-only correct is rounding-associated loss; neither-correct includes continuous classification failure but does not rule out additional rounding damage.", "",
              summary[summary.step.isin([600, 3000])].to_markdown(index=False, floatfmt=".4g"), "",
              "## Paired budget and initialization comparisons", "",
              "Rescued/lost are seed-matched discordant outcomes. P-values are exact two-sided binomial values on discordant pairs, unadjusted across exploratory comparisons.", "",
              paired.to_markdown(index=False, floatfmt=".4g"), "",
              "## Initial gradient discrimination", "",
              "Rank AUC > 0.5 means larger initial values tend to accompany later success in the same task. These are in-sample descriptive comparisons, not validated predictors or causal effects.", "",
              discrimination[(discrimination.step == 3000) & (discrimination.feature == "input_output_ratio")].to_markdown(index=False, floatfmt=".4g"), "",
              "## Reproduction checks", "", pd.read_csv(folder / "replay_checks.csv").to_markdown(index=False), "",
              "## Saved analysis tables", "",
              "- endpoint_summary.csv: exact recovery, intervals, four failure categories.",
              "- paired_comparisons.csv: matched budget/initialization transitions.",
              "- initial_gradients_by_outcome.csv and initial_gradient_discrimination.csv.",
              "- gate_trajectories_by_final_outcome.csv: gradients, entropy, confidence, gate changes and latest Adam update.",
              "- hybrid_summary.csv: all soft/hard layer masks at frozen trained parameters.",
              "- example_seeds.csv and example_gate_trajectories.csv: first two seeds per outcome category.",
              "- checkpoints/: tensor snapshots enabling independent forward checks.", "",
              "A hybrid layer intervention changes inference, not the learned parameters. Initialization changes both initial gate probabilities and optimization dynamics. Neither intervention alone proves that small initial gradients cause failure.", ""]
    (folder / "ANALYSIS.md").write_text("\n".join(report), encoding="utf-8")
    print(summary[summary.step.isin([600, 3000])][KEY + ["step", "hard_successes", "soft_successes"]].to_string(index=False))
    print("Saved follow-up analysis tables and ANALYSIS.md")


if __name__ == "__main__":
    main()
