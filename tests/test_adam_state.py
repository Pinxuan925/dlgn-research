import copy

import pytest
import torch

from dlgn_trainability.adam_state import ARMS, intervene_state, predicted_update


@pytest.mark.parametrize("arm", ARMS)
def test_state_intervention_matches_native_adam(arm):
    generator = torch.Generator().manual_seed(2371)
    initial = torch.randn((3, 7, 16), generator=generator, dtype=torch.float64)
    x = initial.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([x], lr=.05)
    for _ in range(100):
        x.grad = torch.randn(x.shape, generator=generator, dtype=x.dtype) * 1e-6
        optimizer.step()
    original = copy.deepcopy(optimizer.state_dict())
    modified = intervene_state(original, arm)
    g = torch.randn(x.shape, generator=generator, dtype=x.dtype) * 1e-9
    prediction = predicted_update(g, modified["state"][0])
    branch = x.detach().clone().requires_grad_(True)
    other = torch.optim.Adam([branch], lr=.05)
    other.load_state_dict(modified)
    branch.grad = g
    before = branch.detach().clone()
    other.step()
    torch.testing.assert_close(branch.detach()-before, prediction, rtol=1e-10, atol=2e-14)
    for key in ("exp_avg", "exp_avg_sq", "step"):
        torch.testing.assert_close(optimizer.state_dict()["state"][0][key], original["state"][0][key],
                                   rtol=0, atol=0)


def test_full_restart_has_normalized_gradient_first_step():
    g = torch.tensor([[[0., 1e-15, -1e-7, 2.]]], dtype=torch.float64)
    state = dict(step=torch.tensor(0.), exp_avg=torch.zeros_like(g), exp_avg_sq=torch.zeros_like(g))
    torch.testing.assert_close(predicted_update(g, state), -.05*g/(g.abs()+1e-8),
                               rtol=1e-14, atol=1e-16)


def test_native_adam_is_independent_across_batched_seeds():
    generator = torch.Generator().manual_seed(23)
    initial = torch.randn((2, 7, 16), generator=generator, dtype=torch.float64)
    batch = initial.clone().requires_grad_(True)
    singles = [row.clone().requires_grad_(True) for row in initial]
    optimizers = [torch.optim.Adam([p], lr=.05) for p in [batch]+singles]
    for _ in range(5):
        optimizers[0].zero_grad()
        batch.square().flatten(1).mean(-1).sum().backward()
        optimizers[0].step()
        for p, opt in zip(singles, optimizers[1:]):
            opt.zero_grad()
            p.square().mean().backward()
            opt.step()
    torch.testing.assert_close(batch, torch.stack(singles), rtol=0, atol=0)


def test_matched_gradient_histories_preserve_memory_difference_and_scale_order():
    generator=torch.Generator().manual_seed(1123)
    shape=(2,7,16)
    old_v=torch.rand(shape,generator=generator,dtype=torch.float64)*1e-4
    common_m=torch.randn(shape,generator=generator,dtype=torch.float64)*1e-4
    keep=dict(step=torch.tensor(100.),exp_avg=common_m.clone(),exp_avg_sq=old_v.clone())
    reset=dict(step=torch.tensor(100.),exp_avg=common_m.clone(),exp_avg_sq=torch.zeros_like(old_v))
    for k in range(1,31):
        g=torch.randn(shape,generator=generator,dtype=torch.float64)*1e-6
        dk,dr=predicted_update(g,keep),predicted_update(g,reset)
        assert bool((dr.abs()+1e-15>=dk.abs()).all())
        for state in (keep,reset):
            state["exp_avg"].mul_(.9).add_(g,alpha=.1)
            state["exp_avg_sq"].mul_(.999).addcmul_(g,g,value=.001)
            state["step"].add_(1)
        torch.testing.assert_close(keep["exp_avg_sq"]-reset["exp_avg_sq"],
                                   .999**k*old_v,rtol=1e-13,atol=1e-18)
        torch.testing.assert_close(keep["exp_avg"],reset["exp_avg"],rtol=0,atol=0)
