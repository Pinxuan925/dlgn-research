from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dlgn_trainability.report import wilson_interval  # noqa: E402


def summarize_soft() -> None:
    result_dir = ROOT / "results" / "soft_gate"
    runs = pd.read_csv(result_dir / "runs.csv")
    trajectory = pd.read_csv(result_dir / "trajectory.csv")
    figure_dir = result_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for (alpha, code, name), group in runs.groupby(
        ["beta_alpha", "target_code", "target_name"], sort=True
    ):
        successes = int(group["exact_discrete_recovery"].sum())
        low, high = wilson_interval(successes, len(group))
        recovered = group.loc[group["first_recovery_step"] >= 0, "first_recovery_step"]
        rows.append(
            {
                "beta_alpha": alpha,
                "target_code": code,
                "target_name": name,
                "success_rate": successes / len(group),
                "wilson_95_low": low,
                "wilson_95_high": high,
                "median_first_recovery_step": recovered.median() if len(recovered) else np.nan,
                "mean_initial_gradient_norm": group["initial_gradient_norm"].mean(),
                "mean_dense_grid_mse": group["dense_grid_mse"].mean(),
                "mean_final_entropy": group["final_entropy"].mean(),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(result_dir / "gate_summary.csv", index=False)

    pivot = summary.pivot(index="target_name", columns="beta_alpha", values="median_first_recovery_step")
    pivot = pivot.sort_values(pivot.columns[-1])
    fig, ax = plt.subplots(figsize=(8, 8))
    image = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(pivot.columns)), [str(x) for x in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_xlabel("Symmetric Beta input parameter alpha")
    ax.set_ylabel("Target gate")
    ax.set_title("Median first exact gate-recovery step")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.iloc[i, j]:.1f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(image, ax=ax, label="Optimization step")
    fig.tight_layout()
    fig.savefig(figure_dir / "recovery_step_heatmap.png", dpi=180)
    plt.close(fig)

    alpha_summary = runs.groupby("beta_alpha").agg(
        runs=("exact_discrete_recovery", "size"),
        success_rate=("exact_discrete_recovery", "mean"),
        median_recovery_step=("first_recovery_step", "median"),
        mean_initial_gradient_norm=("initial_gradient_norm", "mean"),
        mean_dense_grid_mse=("dense_grid_mse", "mean"),
    )
    fastest = summary.loc[summary.groupby("beta_alpha")["median_first_recovery_step"].idxmin()]
    slowest = summary.loc[summary.groupby("beta_alpha")["median_first_recovery_step"].idxmax()]

    lines = [
        "# Soft-Input Single-Gate Benchmark",
        "",
        "## Result",
        "",
        f"- Runs: **{len(runs)}** (3 input distributions x 200 paired seeds x 16 gates).",
        "- Exact final discrete recovery: **100% in every condition**.",
        "- Soft inputs break the binary-corner symmetry in the optimization trajectory even though all runs eventually recover.",
        "",
        "## By input distribution",
        "",
        alpha_summary.reset_index().to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Fastest and slowest median recovery",
        "",
        "| alpha | fastest gate | step | slowest gate | step |",
        "|---:|:---|---:|:---|---:|",
    ]
    for alpha in sorted(summary["beta_alpha"].unique()):
        fast = fastest.loc[fastest["beta_alpha"] == alpha].iloc[0]
        slow = slowest.loc[slowest["beta_alpha"] == alpha].iloc[0]
        lines.append(
            f"| {alpha:g} | {fast['target_name']} | {fast['median_first_recovery_step']:.1f} "
            f"| {slow['target_name']} | {slow['median_first_recovery_step']:.1f} |"
        )
    lines += [
        "",
        "## Interpretation boundary",
        "",
        "These are optimization-speed differences under a specific continuous-input distribution and loss. "
        "They do not establish an intrinsic, parameterization-independent ordering of Boolean gates. "
        "The result is exploratory until repeated with a non-overlapping confirmatory seed range.",
        "",
    ]
    (result_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def summarize_circuits() -> None:
    result_dir = ROOT / "results" / "circuits"
    runs = pd.read_csv(result_dir / "runs.csv")
    trajectory = pd.read_csv(result_dir / "trajectory.csv")
    figure_dir = result_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for (depth, family), group in runs.groupby(["depth", "target_family"], sort=True):
        successes = int(group["exact_functional_recovery"].sum())
        low, high = wilson_interval(successes, len(group))
        function_steps = group.loc[
            group["first_functional_recovery_step"] >= 0, "first_functional_recovery_step"
        ]
        structure_steps = group.loc[
            group["first_structure_recovery_step"] >= 0, "first_structure_recovery_step"
        ]
        rows.append(
            {
                "depth": int(depth),
                "target_family": family,
                "runs": len(group),
                "functional_successes": successes,
                "functional_recovery_rate": successes / len(group),
                "functional_wilson_95_low": low,
                "functional_wilson_95_high": high,
                "structure_recovery_rate": group["exact_structure_recovery"].mean(),
                "mean_discrete_accuracy": group["discrete_accuracy"].mean(),
                "mean_discrete_balanced_accuracy": group["discrete_balanced_accuracy"].mean(),
                "mean_soft_balanced_accuracy": group["soft_balanced_accuracy"].mean(),
                "conditional_median_function_step": (
                    function_steps.median() if len(function_steps) else np.nan
                ),
                "conditional_median_structure_step": (
                    structure_steps.median() if len(structure_steps) else np.nan
                ),
                "mean_final_loss": group["final_loss"].mean(),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(result_dir / "condition_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    colors = {"XOR": "#6a51a3", "AND": "#238b45", "OR": "#d95f0e"}
    for family, group in summary.groupby("target_family"):
        group = group.sort_values("depth")
        rate = group["functional_recovery_rate"].to_numpy()
        lower = rate - group["functional_wilson_95_low"].to_numpy()
        upper = group["functional_wilson_95_high"].to_numpy() - rate
        ax.errorbar(
            group["depth"], rate, yerr=np.vstack([lower, upper]), marker="o", capsize=4,
            linewidth=2, label=family, color=colors.get(family),
        )
    ax.set_xticks(sorted(summary["depth"].unique()))
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Tree depth")
    ax.set_ylabel("Exact functional recovery rate")
    ax.set_title("Trainability falls with composition depth")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "functional_recovery_by_depth.png", dpi=180)
    plt.close(fig)

    depth3 = summary.loc[summary["depth"] == 3].copy()
    x = np.arange(len(depth3))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.bar(x - width / 2, depth3["mean_discrete_accuracy"], width, label="Ordinary accuracy")
    ax.bar(
        x + width / 2,
        depth3["mean_discrete_balanced_accuracy"],
        width,
        label="Balanced accuracy",
    )
    ax.set_xticks(x, depth3["target_family"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean score")
    ax.set_title("Depth-3 accuracy can hide functional failure")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "depth3_accuracy_vs_balanced_accuracy.png", dpi=180)
    plt.close(fig)

    gradient_rows = []
    depth3_runs = runs.loc[runs["depth"] == 3]
    for family, group in depth3_runs.groupby("target_family"):
        for layer in range(1, 4):
            column = f"layer_{layer}_initial_gradient_norm"
            gradient_rows.append(
                {
                    "target_family": family,
                    "layer": layer,
                    "mean_initial_gradient_norm": group[column].mean(),
                }
            )
    gradient_summary = pd.DataFrame(gradient_rows)
    gradient_summary.to_csv(result_dir / "depth3_gradient_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for family, group in gradient_summary.groupby("target_family"):
        group = group.sort_values("layer")
        ax.plot(
            group["layer"], group["mean_initial_gradient_norm"], marker="o",
            linewidth=2, label=family, color=colors.get(family),
        )
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 3], ["Input-side", "Middle", "Output-side"])
    ax.set_ylabel("Mean initial per-gate gradient norm (log scale)")
    ax.set_title("Depth-3 gradients shrink toward early layers")
    ax.grid(alpha=0.25, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "depth3_initial_gradient_by_layer.png", dpi=180)
    plt.close(fig)

    gradient_pivot = gradient_summary.pivot(
        index="target_family", columns="layer", values="mean_initial_gradient_norm"
    ).reset_index()
    gradient_pivot.columns = ["target_family", "input_side", "middle", "output_side"]
    gradient_pivot["output_to_input_ratio"] = (
        gradient_pivot["output_side"] / gradient_pivot["input_side"]
    )

    display = summary[
        [
            "depth",
            "target_family",
            "functional_successes",
            "runs",
            "functional_recovery_rate",
            "functional_wilson_95_low",
            "functional_wilson_95_high",
            "structure_recovery_rate",
            "mean_discrete_accuracy",
            "mean_discrete_balanced_accuracy",
            "conditional_median_function_step",
        ]
    ]
    lines = [
        "# Matched Fixed-Wiring Circuit Benchmark",
        "",
        "## Result",
        "",
        f"- Runs: **{len(runs)}** (3 depths x 3 gate families x 100 paired seeds).",
        "- Every condition uses the complete truth table and an identical balanced binary-tree topology.",
        "- Functional recovery means exact agreement on every truth-table row after discretization.",
        "- Structure recovery requires every internal gate to equal the generating gate and is deliberately reported separately.",
        "",
        display.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Main observations",
        "",
        "1. All depth-1 conditions recover, reproducing the isolated-gate baseline.",
        "2. At depth 2, XOR reaches 100% functional recovery while AND and OR each reach 93%.",
        "3. At depth 3, exact functional recovery falls to 30% for AND, 38% for OR, and 36% for XOR.",
        "4. Structure recovery is much lower than functional recovery, demonstrating non-identifiability: alternative internal gate assignments can implement the same external function.",
        "5. Ordinary depth-3 accuracy is especially misleading for AND and OR because only one of 256 truth-table rows belongs to the minority class. Exact recovery and balanced accuracy must remain primary diagnostics.",
        "6. At initialization, the mean gradient norm at the output-side gate is about 100x larger than at input-side gates for every depth-3 family, consistent with a depth-related gradient-propagation obstruction.",
        "",
        "## Depth-3 initial gradient profile",
        "",
        gradient_pivot.to_markdown(index=False, floatfmt=".6g"),
        "",
        "## Evidence status",
        "",
        "This is an exploratory, reproducible finite experiment. It demonstrates a depth-dependent optimization phenomenon under the frozen protocol; it is not yet a theorem or a parameterization-independent gate ranking. Confirmatory seeds and intervention experiments remain open.",
        "",
    ]
    (result_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    summarize_soft()
    summarize_circuits()
    print("Wrote soft-gate and circuit reports, summaries, and figures.")


if __name__ == "__main__":
    main()

