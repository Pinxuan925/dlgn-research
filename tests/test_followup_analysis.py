import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analyze_circuit_followup.py"
spec = importlib.util.spec_from_file_location("followup_analysis", SCRIPT)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def test_paired_exact_probability():
    assert analysis.exact_paired_p(0, 0) == 1
    assert analysis.exact_paired_p(5, 0) == 0.0625
    assert analysis.exact_paired_p(5, 0) == analysis.exact_paired_p(0, 5)
    assert analysis.exact_paired_p(5, 5) == 1


def test_rank_auc_and_wilson():
    assert analysis.auc([False, True], [1, 2]) == 1
    assert analysis.auc([False, True], [2, 1]) == 0
    assert analysis.auc([False, True], [1, 1]) == .5
    low, high = analysis.wilson(200, 200)
    assert low == pytest.approx(.98115467, abs=1e-7)
    assert high == pytest.approx(1)
