"""Target-blind initialization adapter; frozen follow-up trainer stays unchanged."""
from __future__ import annotations

import math
from unittest.mock import patch

import pandas as pd
import torch

from . import followup
from .circuits import _make_logits, _layer_values, exhaustive_inputs
from .gates import gate_table


def make_control_logits(config, depth, dtype, arm, prior=0.8,
                        projection_offset=1000007, random_offset=2000033):
    if arm == "standard":
        return _make_logits(config, depth, dtype)
    if arm not in {"projection", "random_gate_bias"}:
        raise ValueError(arm)
    if not 0 < prior < 1:
        raise ValueError("prior must lie in (0,1)")
    layers = _make_logits(config, depth, dtype)
    choice_generators = [torch.Generator().manual_seed(seed + projection_offset)
                         for seed in range(config.seed_start, config.seed_start + config.num_seeds)]
    random_generators = [torch.Generator().manual_seed(seed + random_offset)
                         for seed in range(config.seed_start, config.seed_start + config.num_seeds)]
    bias = math.log(15 * prior / (1 - prior)) * config.temperature
    result = []
    for layer in layers:
        values = layer.detach().clone()
        width = values.shape[1]
        for si, generator in enumerate(choice_generators):
            preferred = torch.where(torch.randint(2, (width,), generator=generator) == 0, 12, 10)
            nodes = torch.arange(width)
            values[si, nodes, preferred] += bias
            if arm == "random_gate_bias":
                destination = torch.randint(16, (width,), generator=random_generators[si])
                previous = values[si, nodes, preferred].clone()
                values[si, nodes, preferred] = values[si, nodes, destination]
                values[si, nodes, destination] = previous
        result.append(values.requires_grad_(True))
    return result


def initial_activation_profile(config, depth, layers):
    tables = gate_table(dtype=torch.float64)
    values = exhaustive_inputs(2**depth, torch.float64).unsqueeze(0).expand(config.num_seeds, -1, -1)
    rows = []
    with torch.no_grad():
        for li, logits in enumerate(layers, start=1):
            probabilities = torch.softmax(logits / config.temperature, -1)
            corner_values = _layer_values(values[..., ::2], values[..., 1::2], tables)
            values = torch.einsum("swg,sbwg->sbw", probabilities, corner_values)
            entropy = -(probabilities * probabilities.log()).sum(-1).mean(-1)
            variance = values.var(dim=1, unbiased=False).mean(-1)
            for si in range(config.num_seeds):
                rows.append({"seed": config.seed_start+si, "layer": li,
                             "activation_variance": float(variance[si]),
                             "mean_gate_entropy": float(entropy[si]),
                             "mean_top_probability": float(probabilities[si].max(-1).values.mean())})
    return pd.DataFrame(rows)


def run_control_condition(config, depth, target_code, arm, output_dir,
                          prior=0.8, projection_offset=1000007, random_offset=2000033,
                          hybrid_checkpoints=(600, 3000)):
    def initializer(requested_config, requested_depth, dtype):
        return make_control_logits(requested_config, requested_depth, dtype, arm, prior,
                                   projection_offset, random_offset)
    initial = initializer(config, depth, torch.float64)
    profile = initial_activation_profile(config, depth, initial)
    # Single-process scoped injection changes only initialization, not updates,
    # checkpointing, metrics or optimization state. patch restores even on error.
    with patch.object(followup, "_make_logits", initializer):
        frames = followup.run_followup_condition(config, depth, target_code, arm,
                                                output_dir, hybrid_checkpoints)
    return (*frames, profile)
