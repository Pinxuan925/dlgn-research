"""Independent Adam state interventions and exact next-update accounting."""
from __future__ import annotations

import copy
import torch


ARMS = tuple(f"r{m}{v}{t}" for m in (0, 1) for v in (0, 1) for t in (0, 1))


def intervene_state(state_dict, arm):
    """Clone a single-parameter Adam state; reset bits refer to m, v and t."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}")
    result = copy.deepcopy(state_dict)
    if len(result["state"]) != 1:
        raise ValueError("Expected one batched parameter with initialized Adam state")
    state = next(iter(result["state"].values()))
    for bit, key in zip(arm[1:], ("exp_avg", "exp_avg_sq", "step")):
        if bit == "1":
            state[key].zero_()
    return result


def predicted_update(gradient, state, lr=.05, betas=(.9, .999), eps=1e-8):
    """Closed-form ordinary Adam delta, using the pre-update state."""
    b1, b2 = betas
    step = int(state["step"].item()) + 1
    m = b1 * state["exp_avg"] + (1-b1) * gradient
    v = b2 * state["exp_avg_sq"] + (1-b2) * gradient.square()
    return -lr * (m / (1-b1**step)) / ((v / (1-b2**step)).sqrt() + eps)


def vector_cosine(a, b):
    """Per-seed cosine; zero vectors have cosine zero by convention."""
    a, b = a.flatten(1), b.flatten(1)
    denominator = a.norm(dim=-1) * b.norm(dim=-1)
    return (a*b).sum(-1) / denominator.clamp_min(torch.finfo(a.dtype).tiny)
