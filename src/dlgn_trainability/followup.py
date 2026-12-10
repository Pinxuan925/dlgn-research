"""Checkpointed follow-up; original circuit benchmark is deliberately unchanged."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from .circuits import (
    CircuitConfig, _layer_values, _make_logits, exhaustive_inputs,
    soft_tree_forward, target_tree_output,
)
from .gates import GATE_NAMES, gate_table


def mixed_tree_forward(inputs, layers, tables, temperature, hard_mask):
    """Mask bit l replaces layer l by its argmax gate, inputs first."""
    activations = inputs.unsqueeze(0).expand(layers[0].shape[0], -1, -1)
    for layer_index, logits in enumerate(layers):
        values = _layer_values(activations[..., 0::2], activations[..., 1::2], tables)
        if hard_mask & (1 << layer_index):
            selected = logits.argmax(-1)
            index = selected[:, None, :, None].expand(-1, values.shape[1], -1, 1)
            activations = values.gather(-1, index).squeeze(-1)
        else:
            probabilities = torch.softmax(logits / temperature, -1)
            activations = torch.einsum("swg,sbwg->sbw", probabilities, values)
    return activations[..., 0]


def prediction_metrics(output, target):
    labels = target.bool()
    correct = (output >= 0.5) == labels.unsqueeze(0)
    signed_margin = (output - 0.5) * (2 * target - 1).unsqueeze(0)
    positive = correct[:, labels].double().mean(-1)
    negative = correct[:, ~labels].double().mean(-1)
    return {
        "exact": correct.all(-1),
        "accuracy": correct.double().mean(-1),
        "balanced_accuracy": (positive + negative) / 2,
        "worst_margin": signed_margin.min(-1).values,
        "worst_absolute_error": (output - target).abs().max(-1).values,
    }


def endpoint_category(soft_exact: bool, hard_exact: bool) -> str:
    if soft_exact and hard_exact:
        return "both_correct"
    if soft_exact:
        return "soft_only_correct"
    if hard_exact:
        return "hard_only_correct"
    return "neither_correct"


def run_followup_condition(
    config: CircuitConfig,
    depth: int,
    target_code: int,
    arm: str,
    output_dir: Path,
    hybrid_checkpoints=(600, 3000),
):
    config.validate()
    if config.dtype != "float64":
        raise ValueError("Follow-up protocol uses float64")
    dtype = torch.float64
    tables = gate_table(dtype=dtype)
    inputs = exhaustive_inputs(2**depth, dtype)
    target = target_tree_output(inputs, depth, target_code, tables)
    layers = _make_logits(config, depth, dtype)
    optimizer = torch.optim.Adam(layers, lr=config.learning_rate)
    checkpoints = {0, config.steps} | {s for s in config.checkpoints if s <= config.steps}
    endpoints, gates, hybrids = [], [], []
    last_updates = [torch.zeros_like(layer[..., 0]) for layer in layers]
    previous_selected = [None] * depth
    seed_values = range(config.seed_start, config.seed_start + config.num_seeds)
    common = {"arm": arm, "depth": depth, "target_family": GATE_NAMES[target_code],
              "target_gate_code": target_code, "init_std": config.init_std}
    output_dir.mkdir(parents=True, exist_ok=True)

    def record(step):
        optimizer.zero_grad(set_to_none=True)
        soft = soft_tree_forward(inputs, layers, tables, config.temperature)
        # Clamp only possible floating-point excursions at the [0,1] endpoints.
        losses = F.binary_cross_entropy(
            soft.clamp(0, 1), target.unsqueeze(0).expand_as(soft), reduction="none"
        ).mean(-1)
        losses.sum().backward()
        with torch.no_grad():
            hard = mixed_tree_forward(inputs, layers, tables, config.temperature, (1 << depth) - 1)
            sm, hm = prediction_metrics(soft, target), prediction_metrics(hard, target)
            layer_entropy, layer_grad = [], []
            for li, logits in enumerate(layers):
                probs = torch.softmax(logits / config.temperature, -1)
                entropy = -(probs * probs.clamp_min(torch.finfo(dtype).tiny).log()).sum(-1)
                top = probs.topk(2, dim=-1).values
                selected = probs.argmax(-1)
                grad = logits.grad.norm(dim=-1)
                layer_entropy.append(entropy.mean(-1))
                layer_grad.append(grad.mean(-1))
                for si, seed in enumerate(seed_values):
                    for node in range(logits.shape[1]):
                        row = dict(common, seed=seed, step=step, layer=li + 1, node=node,
                                   selected_gate=int(selected[si, node]),
                                   entropy=float(entropy[si, node]),
                                   top_probability=float(top[si, node, 0]),
                                   top_two_margin=float(top[si, node, 0] - top[si, node, 1]),
                                   gradient_norm=float(grad[si, node]),
                                   last_update_norm=float(last_updates[li][si, node]),
                                   changed_since_checkpoint=(False if previous_selected[li] is None
                                       else bool(selected[si, node] != previous_selected[li][si, node])))
                        row.update({f"p_{j}": float(probs[si, node, j]) for j in range(16)})
                        gates.append(row)
                previous_selected[li] = selected.clone()
            for si, seed in enumerate(seed_values):
                row = dict(common, seed=seed, step=step,
                           soft_exact=bool(sm["exact"][si]), hard_exact=bool(hm["exact"][si]),
                           category=endpoint_category(bool(sm["exact"][si]), bool(hm["exact"][si])),
                           loss=float(losses[si]),
                           mean_layer_entropy=float(torch.stack(layer_entropy).mean(0)[si]))
                for prefix, metrics in (("soft", sm), ("hard", hm)):
                    row.update({f"{prefix}_{key}": float(value[si]) for key, value in metrics.items()
                                if key != "exact"})
                for li in range(depth):
                    row[f"layer_{li+1}_gradient_norm"] = float(layer_grad[li][si])
                    row[f"layer_{li+1}_entropy"] = float(layer_entropy[li][si])
                endpoints.append(row)
            if step in hybrid_checkpoints:
                for mask in range(1 << depth):
                    output = mixed_tree_forward(inputs, layers, tables, config.temperature, mask)
                    metrics = prediction_metrics(output, target)
                    for si, seed in enumerate(seed_values):
                        row = dict(common, seed=seed, step=step, hard_mask=mask,
                                   hard_layers=",".join(str(i + 1) for i in range(depth) if mask & (1 << i)))
                        row.update({key: bool(value[si]) if key == "exact" else float(value[si])
                                    for key, value in metrics.items()})
                        hybrids.append(row)
                torch.save({"arm": arm, "depth": depth, "target_code": target_code,
                            "step": step, "seed_start": config.seed_start,
                            "temperature": config.temperature,
                            "layers": [x.detach().clone() for x in layers]},
                           output_dir / f"{arm}_d{depth}_g{target_code}_step{step}.pt")
        optimizer.zero_grad(set_to_none=True)

    record(0)
    for step in range(1, config.steps + 1):
        soft = soft_tree_forward(inputs, layers, tables, config.temperature)
        loss = F.binary_cross_entropy(
            soft.clamp(0, 1), target.unsqueeze(0).expand_as(soft), reduction="none"
        ).mean(-1)
        loss.sum().backward()
        before = [x.detach().clone() for x in layers] if step in checkpoints else None
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step in checkpoints:
            last_updates = [(new.detach() - old).norm(dim=-1) for old, new in zip(before, layers)]
            record(step)
    return pd.DataFrame(endpoints), pd.DataFrame(gates), pd.DataFrame(hybrids)
