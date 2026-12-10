import torch

from dlgn_trainability.circuits import (
    CircuitConfig,
    exhaustive_inputs,
    run_circuit_condition,
    target_tree_output,
)
from dlgn_trainability.gates import gate_table


def test_target_tree_outputs_known_functions() -> None:
    tables = gate_table(dtype=torch.float64)
    inputs = exhaustive_inputs(4, torch.float64)
    xor_target = target_tree_output(inputs, depth=2, target_code=6, tables=tables)
    and_target = target_tree_output(inputs, depth=2, target_code=8, tables=tables)
    or_target = target_tree_output(inputs, depth=2, target_code=14, tables=tables)
    assert torch.equal(xor_target, (inputs.sum(dim=-1) % 2))
    assert torch.equal(and_target, inputs.prod(dim=-1))
    assert torch.equal(or_target, (inputs.sum(dim=-1) > 0).to(torch.float64))


def test_small_circuit_condition_schema() -> None:
    config = CircuitConfig(
        num_seeds=2,
        steps=120,
        depths=(2,),
        target_gate_codes=(6,),
        checkpoints=(0, 20, 120),
    )
    runs, trajectory = run_circuit_condition(config, depth=2, target_code=6)
    assert len(runs) == 2
    assert len(trajectory) == 3
    assert set(runs["num_gates"]) == {3}
    assert (runs["discrete_accuracy"] >= 0).all()
    assert (runs["discrete_accuracy"] <= 1).all()

