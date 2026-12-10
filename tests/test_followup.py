import pandas as pd
import torch

from dlgn_trainability.circuits import (
    CircuitConfig, _make_logits, exhaustive_inputs, soft_tree_forward,
    hard_tree_forward, run_circuit_condition,
)
from dlgn_trainability.followup import (
    endpoint_category, mixed_tree_forward, prediction_metrics, run_followup_condition,
)
from dlgn_trainability.gates import gate_table
import torch.nn.functional as F


def test_masks_reproduce_soft_and_hard():
    config = CircuitConfig(num_seeds=2, steps=2)
    layers = _make_logits(config, 3, torch.float64)
    inputs = exhaustive_inputs(8, torch.float64)
    tables = gate_table(dtype=torch.float64)
    torch.testing.assert_close(mixed_tree_forward(inputs, layers, tables, 1, 0),
                               soft_tree_forward(inputs, layers, tables, 1))
    torch.testing.assert_close(mixed_tree_forward(inputs, layers, tables, 1, 7),
                               hard_tree_forward(inputs, layers, tables))


def test_exact_threshold_and_categories():
    target = torch.tensor([0., 1.], dtype=torch.float64)
    metrics = prediction_metrics(torch.tensor([[0.49, 0.5], [0.5, 0.99]]), target)
    assert metrics["exact"].tolist() == [True, False]
    assert {endpoint_category(a, b) for a in (False, True) for b in (False, True)} == {
        "both_correct", "soft_only_correct", "hard_only_correct", "neither_correct"}


def test_checkpointing_does_not_change_original_training(tmp_path):
    config = CircuitConfig(num_seeds=2, steps=30, depths=(2,), checkpoints=(0, 10, 30))
    reference, _ = run_circuit_condition(config, 2, 6)
    points, gates, hybrid = run_followup_condition(config, 2, 6, "test", tmp_path, (30,))
    final = points[points.step == 30].reset_index(drop=True)
    assert final.hard_exact.tolist() == reference.exact_functional_recovery.tolist()
    torch.testing.assert_close(torch.tensor(final.loss.to_numpy()),
                               torch.tensor(reference.final_loss.to_numpy()), rtol=1e-12, atol=1e-14)
    assert len(gates) == 2 * 3 * 3
    assert len(hybrid) == 2 * 4
    assert len(list(tmp_path.glob("*.pt"))) == 1


def test_batched_seeds_are_independent(tmp_path):
    config = CircuitConfig(num_seeds=2, steps=10, checkpoints=(0, 10))
    batch, _, _ = run_followup_condition(config, 2, 8, "test", tmp_path / "batch", ())
    for offset in range(2):
        one = CircuitConfig(seed_start=config.seed_start + offset, num_seeds=1,
                            steps=10, checkpoints=(0, 10))
        solo, _, _ = run_followup_condition(one, 2, 8, "test", tmp_path / str(offset), ())
        cols = ["loss", "soft_accuracy", "hard_accuracy", "layer_1_gradient_norm"]
        pd.testing.assert_frame_equal(batch[batch.seed == one.seed_start][cols].reset_index(drop=True),
                                      solo[cols], check_exact=False, rtol=1e-11, atol=1e-13)


def test_uniform_parity_is_stationary_only_after_composition():
    tables = gate_table(dtype=torch.float64)
    for depth in (1, 2, 3):
        layers = _make_logits(CircuitConfig(num_seeds=1, steps=1, init_std=0), depth, torch.float64)
        inputs = exhaustive_inputs(2**depth, torch.float64)
        target = inputs.sum(-1) % 2
        output = soft_tree_forward(inputs, layers, tables, 1.)
        assert torch.equal(output, torch.full_like(output, .5))
        F.binary_cross_entropy(output, target.unsqueeze(0)).backward()
        norm = sum(float(layer.grad.abs().sum()) for layer in layers)
        assert (norm > 0) if depth == 1 else (norm == 0)
