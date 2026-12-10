import torch
import torch.nn.functional as F

from dlgn_trainability.gates import gate_table


def loss_for_target(logits: torch.Tensor, target_code: int) -> torch.Tensor:
    tables = gate_table(dtype=logits.dtype)
    probs = torch.softmax(logits, dim=-1)
    predictions = probs @ tables
    return F.binary_cross_entropy(predictions, tables[target_code])


def test_xor_permutation_preserves_binary_gate_loss() -> None:
    generator = torch.Generator().manual_seed(19)
    base_logits = torch.randn(16, generator=generator, dtype=torch.float64)
    base_loss = loss_for_target(base_logits, 0)

    for target in range(16):
        # Put the mass formerly assigned to gate j on gate (j XOR target).
        permuted_logits = torch.empty_like(base_logits)
        for candidate in range(16):
            permuted_logits[candidate ^ target] = base_logits[candidate]
        transformed_loss = loss_for_target(permuted_logits, target)
        assert torch.allclose(base_loss, transformed_loss, atol=1e-12, rtol=1e-12)

