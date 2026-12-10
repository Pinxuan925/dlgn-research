import pandas as pd
import torch
from fractions import Fraction
import importlib.util
from pathlib import Path

from dlgn_trainability.circuits import CircuitConfig
from dlgn_trainability.followup import run_followup_condition
from dlgn_trainability.projection_control import make_control_logits, run_control_condition
from dlgn_trainability.circuits import exhaustive_inputs, soft_tree_forward
from dlgn_trainability.gates import gate_table


def test_projection_and_random_logits_are_confidence_matched():
    config = CircuitConfig(num_seeds=4, steps=1, init_std=.1)
    projection = make_control_logits(config, 3, torch.float64, "projection")
    random = make_control_logits(config, 3, torch.float64, "random_gate_bias")
    for a, b in zip(projection, random):
        assert torch.equal(a.sort(-1).values, b.sort(-1).values)
        assert torch.isin(a.argmax(-1), torch.tensor([10, 12])).all()
        assert torch.softmax(a, -1).max(-1).values.min() > .7


def test_no_noise_projection_has_fixed_probability():
    config = CircuitConfig(num_seeds=2, steps=1, init_std=0)
    for layer in make_control_logits(config, 3, torch.float64, "projection"):
        torch.testing.assert_close(torch.softmax(layer, -1).max(-1).values,
                                   torch.full(layer.shape[:2], .8, dtype=torch.float64))


def test_projection_batching_preserves_per_seed_draws():
    config = CircuitConfig(seed_start=30000, num_seeds=2, steps=1, init_std=.1)
    for arm in ("projection", "random_gate_bias"):
        batch = make_control_logits(config, 3, torch.float64, arm)
        solo = make_control_logits(CircuitConfig(seed_start=30001, num_seeds=1, steps=1, init_std=.1),
                                   3, torch.float64, arm)
        assert all(torch.equal(a[1:2], b) for a, b in zip(batch, solo))


def test_standard_adapter_reproduces_frozen_trainer_and_restores_initializer(tmp_path):
    config = CircuitConfig(num_seeds=2, steps=10, checkpoints=(0, 10))
    a, _, _ = run_followup_condition(config, 2, 6, "standard", tmp_path / "original", ())
    b, _, _, profile = run_control_condition(config, 2, 6, "standard", tmp_path / "adapter",
                                            hybrid_checkpoints=())
    pd.testing.assert_frame_equal(a, b)
    assert len(profile) == 4
    # A projection run must not leave its initializer installed globally.
    small = CircuitConfig(num_seeds=2, steps=1, init_std=.1, checkpoints=(0, 1))
    run_control_condition(small, 2, 6, "projection", tmp_path / "projection", hybrid_checkpoints=())
    c, _, _ = run_followup_condition(config, 2, 6, "standard", tmp_path / "after", ())
    pd.testing.assert_frame_equal(a, c)


def test_no_noise_projection_has_zero_bilinear_interaction_exactly():
    tables = [[(code >> row) & 1 for row in range(4)] for code in range(16)]
    for code in (10, 12):
        probabilities = [Fraction(4, 5) if j == code else Fraction(1, 75) for j in range(16)]
        mixed = [sum(probabilities[j]*tables[j][row] for j in range(16)) for row in range(4)]
        assert sum(probabilities) == 1
        assert mixed[0]-mixed[1]-mixed[2]+mixed[3] == 0
        assert max(mixed)-min(mixed) == Fraction(59, 75)


def test_tree_full_interaction_identity_on_complete_truth_table():
    config = CircuitConfig(num_seeds=2, steps=1, init_std=.1)
    tables = gate_table(dtype=torch.float64)
    contrast = tables[:, 0]-tables[:, 1]-tables[:, 2]+tables[:, 3]
    for arm in ("standard", "projection", "random_gate_bias"):
        layers = make_control_logits(config, 3, torch.float64, arm)
        coefficient = torch.ones(2, dtype=torch.float64)
        for layer in layers:
            beta = torch.softmax(layer, -1) @ contrast
            coefficient *= beta.prod(-1)
        bits = exhaustive_inputs(8, torch.float64)
        output = soft_tree_forward(bits, layers, tables, 1.)
        character = (1-2*bits).prod(-1)
        torch.testing.assert_close((output*character).mean(-1), coefficient/256,
                                   rtol=0, atol=1e-14)


def test_holm_adjustment_is_monotone_in_sorted_p_values():
    script = Path(__file__).resolve().parents[1] / "scripts/analyze_projection_control.py"
    spec = importlib.util.spec_from_file_location("projection_analysis", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.holm([.01, .04, .03]).tolist() == [.03, .06, .06]
