"""Check frozen-control counts, reported outcome rows and math delimiters."""
import argparse
import json
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, default=ROOT / "results/projection_control_2026-10-17")
    args = parser.parse_args()
    folder = args.result_dir
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["new_training_trajectories"] == 1500
    summary = pd.read_csv(folder / "endpoint_summary.csv")
    matching = pd.read_csv(folder / "confidence_matching_checks.csv")
    assert len(matching) == 2 and matching.passed.all() and matching.gates_checked.sum() == 4200
    comparisons = pd.read_csv(folder / "paired_comparisons.csv")
    primary = comparisons[comparisons.step == 3000]
    assert len(primary) == 12 and primary.holm_primary_p.notna().all()
    verify = pd.read_csv(folder / "independent_verification.csv")
    assert len(verify) == 240 and verify.passed.all()
    assert verify.groupby(["cohort", "snapshot"]).ngroups == 30
    assert verify.exact_classification_disagreements.sum() == 0
    note = ROOT / "output/DLGN_report2_2026-10-17.md"
    text = note.read_text(encoding="utf-8")
    for cohort, display_name in (("paired_30000", "30000–30099"),
                                 ("confirmation_40000", "40000–40099")):
        for family in ("XOR", "AND", "OR"):
            group = summary[(summary.cohort == cohort) & (summary.target_family == family) & (summary.step == 3000)]
            expected = [int(group[group.arm == arm].hard_successes.iloc[0])
                        for arm in ("standard", "projection", "random_gate_bias")]
            report_row = f"| {display_name} | {family} | {expected[0]}% | {expected[1]}% | {expected[2]}% |"
            assert report_row in text, report_row
    for file in (note, ROOT / "docs/PROJECTION_INTERACTION_NOTE.md"):
        body = file.read_text(encoding="utf-8")
        displays = re.findall(r"(?ms)^\$\$\n(.*?)^\$\$$", body)
        remaining = re.sub(r"(?ms)^\$\$\n(.*?)^\$\$$", "", body)
        inline = re.findall(r"\$([^$\n]+)\$", remaining)
        assert "$" not in re.sub(r"\$([^$\n]+)\$", "", remaining)
        for formula in displays + inline:
            assert formula.count("{") == formula.count("}"), formula
        print(f"{file.name}: {len(displays)} display, {len(inline)} inline formulas checked")
    print("Report tables, control counts, confidence matching and independent-check records passed")


if __name__ == "__main__":
    main()
