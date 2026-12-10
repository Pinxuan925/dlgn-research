"""Consistency audit of the second-note deliverables, not another training run."""
from pathlib import Path
import json
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results/followup_2026-10-17"


def check_math(path):
    text = path.read_text(encoding="utf-8")
    display = re.findall(r"(?ms)^\$\$\n(.*?)^\$\$$", text)
    rest = re.sub(r"(?ms)^\$\$\n(.*?)^\$\$$", "", text)
    inline = re.findall(r"\$([^$\n]+)\$", rest)
    assert "$" not in re.sub(r"\$([^$\n]+)\$", "", rest), path
    for formula in display + inline:
        assert formula.count("{") == formula.count("}"), formula
    assert "\\(" not in text and "\\[" not in text
    print(f"{path.name}: {len(display)} display, {len(inline)} inline formulas checked")


def main():
    points = pd.read_csv(FOLDER / "endpoints.csv")
    keys = ["arm", "depth", "target_family", "seed"]
    unique = points[keys].drop_duplicates()
    assert len(unique) == 1800
    assert len(unique[unique.arm != "old_seed_replay"]) == 1200
    assert pd.read_csv(FOLDER / "replay_checks.csv").passed.all()
    final = points[(points.arm == "new_seed_baseline") & (points.depth == 3) & (points.step == 3000)]
    assert len(final) == 300
    assert (~final.hard_exact).sum() == 167
    assert (final.category == "neither_correct").sum() == 165
    assert (final.category == "soft_only_correct").sum() == 2
    expected = {("new_seed_baseline", "XOR"): 42, ("new_seed_baseline", "AND"): 49,
                ("new_seed_baseline", "OR"): 42, ("new_seed_small_init", "XOR"): 1,
                ("new_seed_small_init", "AND"): 25, ("new_seed_small_init", "OR"): 23}
    for (arm, family), count in expected.items():
        subset = points[(points.arm == arm) & (points.depth == 3) &
                        (points.target_family == family) & (points.step == 3000)]
        assert len(subset) == 100 and subset.hard_exact.sum() == count
    verification = pd.read_csv(FOLDER / "independent_verification.csv")
    assert len(verification) == 180 and verification.snapshot.nunique() == 30
    assert verification.passed_numeric_and_saved_record_checks.all()
    assert verification.exact_classification_disagreements.sum() == 0
    assert verification.threshold_label_disagreements.sum() == 393
    assert json.loads((FOLDER / "manifest.json").read_text())["status"] == "complete"
    for path in (ROOT / "output/DLGN_report2_2026-10-17.md", ROOT / "docs/UNIFORM_INITIALIZATION_NOTE.md"):
        check_math(path)
    print("All second-note count and consistency checks passed")


if __name__ == "__main__":
    main()
