"""Summary statistics and plots for the single-gate benchmark."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        raise ValueError("total must be positive")
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half_width = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return float(centre - half_width), float(centre + half_width)


def gate_summary(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (code, name), group in runs.groupby(["target_code", "target_name"], sort=True):
        successes = int(group["exact_discrete_recovery"].sum())
        total = len(group)
        low, high = wilson_interval(successes, total)
        recovered_steps = group.loc[group["first_recovery_step"] >= 0, "first_recovery_step"]
        rows.append(
            {
                "target_code": int(code),
                "target_name": name,
                "runs": total,
                "successes": successes,
                "success_rate": successes / total,
                "wilson_95_low": low,
                "wilson_95_high": high,
                "mean_final_loss": group["final_loss"].mean(),
                "mean_final_entropy": group["final_entropy"].mean(),
                "mean_initial_gradient_norm": group["initial_gradient_norm"].mean(),
                "median_first_recovery_step": (
                    float(recovered_steps.median()) if len(recovered_steps) else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def create_figures(summary: pd.DataFrame, trajectory: pd.DataFrame, figure_dir: Path) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)

    labels = [f"{row.target_code}: {row.target_name}" for row in summary.itertuples()]
    x = np.arange(len(summary))
    rates = summary["success_rate"].to_numpy()
    lower = rates - summary["wilson_95_low"].to_numpy()
    upper = summary["wilson_95_high"].to_numpy() - rates

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(x, rates, color="#35618f")
    ax.errorbar(x, rates, yerr=np.vstack([lower, upper]), fmt="none", color="black", capsize=3)
    ax.set_xticks(x, labels, rotation=60, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Exact discrete recovery rate")
    ax.set_title("Single-gate recovery on the complete binary truth table")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "success_rate_by_gate.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for code, group in trajectory.groupby("target_code"):
        ax.plot(group["step"], group["mean_target_probability"], alpha=0.75, label=str(code))
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("Optimization step")
    ax.set_ylabel("Mean probability assigned to target gate")
    ax.set_title("Target-gate probability trajectories")
    ax.grid(alpha=0.25)
    ax.legend(title="Gate code", ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "target_probability_trajectory.png", dpi=180)
    plt.close(fig)


def write_markdown_report(summary: pd.DataFrame, runs: pd.DataFrame, output_path: Path) -> None:
    overall_success = float(runs["exact_discrete_recovery"].mean())
    rate_range = (float(summary["success_rate"].min()), float(summary["success_rate"].max()))
    all_complete = bool(runs["exact_discrete_recovery"].all())
    table = summary[
        [
            "target_code",
            "target_name",
            "successes",
            "runs",
            "success_rate",
            "wilson_95_low",
            "wilson_95_high",
            "mean_initial_gradient_norm",
            "median_first_recovery_step",
        ]
    ].copy()
    for col in ["success_rate", "wilson_95_low", "wilson_95_high", "mean_initial_gradient_norm"]:
        table[col] = table[col].map(lambda value: f"{value:.6f}")

    interpretation = (
        "All runs recovered the correct discrete gate. This is consistent with the symmetry baseline, "
        "but it does not establish that deeper networks are equally trainable."
        if all_complete
        else
        "Recovery was not perfect. Gate-to-gate differences must be compared with paired tests and the "
        "symmetry prediction before being interpreted as intrinsic gate difficulty."
    )

    lines = [
        "# Single-Gate Binary Benchmark Report",
        "",
        "## Status",
        "",
        f"- Total runs: **{len(runs)}**",
        f"- Overall exact discrete recovery: **{overall_success:.4f}**",
        f"- Range across the 16 target gates: **{rate_range[0]:.4f}–{rate_range[1]:.4f}**",
        "- Primary endpoint: exact equality of the discretized gate and the target truth table.",
        "",
        "## Gate-level results",
        "",
        table.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        interpretation,
        "",
        "This benchmark uses only binary corner inputs. It is a correctness and symmetry baseline. "
        "The next scientific gate is to test soft inputs and controlled multi-gate compositions, "
        "where the continuous extensions and gradient paths can differ.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")

