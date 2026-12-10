"""Canonical truth tables and continuous extensions for two-input gates."""

from __future__ import annotations

import torch


# Row order: (0,0), (0,1), (1,0), (1,1).
# Gate code c has truth-table output r in bit r.
GATE_NAMES: dict[int, str] = {
    0: "FALSE",
    1: "NOR",
    2: "NOT_A_AND_B",
    3: "NOT_A",
    4: "A_AND_NOT_B",
    5: "NOT_B",
    6: "XOR",
    7: "NAND",
    8: "AND",
    9: "XNOR",
    10: "B",
    11: "A_IMPLIES_B",
    12: "A",
    13: "B_IMPLIES_A",
    14: "OR",
    15: "TRUE",
}


def binary_inputs(*, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Return the four binary inputs in canonical row order."""

    return torch.tensor(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        dtype=dtype,
    )


def gate_table(*, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Return a tensor of shape ``(16, 4)`` containing every truth table."""

    codes = torch.arange(16, dtype=torch.int64).unsqueeze(1)
    rows = torch.arange(4, dtype=torch.int64).unsqueeze(0)
    return ((codes >> rows) & 1).to(dtype=dtype)


def multilinear_gate_values(inputs: torch.Tensor) -> torch.Tensor:
    """Evaluate all 16 multilinear Boolean extensions.

    Args:
        inputs: Tensor of shape ``(..., 2)`` with entries normally in [0, 1].

    Returns:
        Tensor of shape ``(..., 16)``. At binary inputs this exactly equals the
        corresponding truth-table outputs. At soft inputs it is the expected
        Boolean output when the two inputs are independent Bernoulli variables.
    """

    if inputs.shape[-1] != 2:
        raise ValueError(f"Expected final input dimension 2, got {inputs.shape}")
    a, b = inputs[..., 0], inputs[..., 1]
    corner_weights = torch.stack(
        ((1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b), dim=-1
    )
    tables = gate_table(dtype=inputs.dtype).to(device=inputs.device)
    return corner_weights @ tables.T


def gate_hamming_weight(code: int) -> int:
    """Number of ones in the four-row truth table."""

    if not 0 <= code < 16:
        raise ValueError(f"Gate code must be in [0, 15], got {code}")
    return int(code).bit_count()

