import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from analyze_adam_state import holm
from run_adam_state import gradient_at
from dlgn_trainability.circuits import exhaustive_inputs
from dlgn_trainability.gates import gate_table


def test_holm_matches_independent_known_family():
    np.testing.assert_allclose(holm([.04,.001,.02,.9]),[.08,.004,.06,.9])


def test_actual_tree_gradient_does_not_depend_on_other_batched_seeds():
    generator=torch.Generator().manual_seed(9971)
    x=torch.randn((2,7,16),generator=generator,dtype=torch.float64).requires_grad_(True)
    bits=exhaustive_inputs(8,torch.float64)
    truth=gate_table(dtype=torch.float64)
    labels=bits.sum(-1)%2
    losses,gradient=gradient_at(x,bits,truth,labels)
    for i in range(2):
        loss_one,gradient_one=gradient_at(x[i:i+1].detach().clone().requires_grad_(True),bits,truth,labels)
        torch.testing.assert_close(losses[i:i+1],loss_one,rtol=1e-14,atol=1e-15)
        torch.testing.assert_close(gradient[i:i+1],gradient_one,rtol=1e-12,atol=1e-16)
