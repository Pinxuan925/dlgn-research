import torch

from dlgn_trainability.gates import GATE_NAMES, binary_inputs, gate_table, multilinear_gate_values


def test_all_truth_tables_are_unique() -> None:
    tables = gate_table(dtype=torch.float64)
    assert tables.shape == (16, 4)
    assert torch.unique(tables, dim=0).shape[0] == 16


def test_named_gate_codes() -> None:
    tables = gate_table(dtype=torch.float64)
    assert tables[0].tolist() == [0, 0, 0, 0]
    assert tables[6].tolist() == [0, 1, 1, 0]  # XOR
    assert tables[8].tolist() == [0, 0, 0, 1]  # AND
    assert tables[14].tolist() == [0, 1, 1, 1]  # OR
    assert tables[15].tolist() == [1, 1, 1, 1]
    assert GATE_NAMES[6] == "XOR"


def test_multilinear_extension_matches_binary_truth_tables() -> None:
    values = multilinear_gate_values(binary_inputs(dtype=torch.float64))
    assert values.shape == (4, 16)
    assert torch.equal(values, gate_table(dtype=torch.float64).T)


def test_multilinear_extension_stays_in_unit_interval() -> None:
    inputs = torch.tensor([[0.2, 0.8], [0.5, 0.5], [0.9, 0.1]], dtype=torch.float64)
    values = multilinear_gate_values(inputs)
    assert bool((values >= 0).all())
    assert bool((values <= 1).all())

