"""Matched fixed-wiring Boolean-tree experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

import pandas as pd
import torch
import torch.nn.functional as F

from .gates import GATE_NAMES, gate_table


@dataclass(frozen=True)
class CircuitConfig:
    seed_start: int = 20_000
    num_seeds: int = 100
    steps: int = 600
    learning_rate: float = 0.05
    temperature: float = 1.0
    init_std: float = 1.0
    depths: tuple[int, ...] = (1, 2, 3)
    target_gate_codes: tuple[int, ...] = (6, 8, 14)
    checkpoints: tuple[int, ...] = (0, 1, 2, 5, 10, 20, 50, 100, 200, 400, 600)
    dtype: str = "float64"

    def validate(self) -> None:
        if self.num_seeds <= 0 or self.steps <= 0:
            raise ValueError("num_seeds and steps must be positive")
        if any(depth < 1 or depth > 4 for depth in self.depths):
            raise ValueError("depths must be between 1 and 4 for exhaustive experiments")
        if any(code < 0 or code > 15 for code in self.target_gate_codes):
            raise ValueError("target gate codes must be in [0, 15]")
        if self.learning_rate <= 0 or self.temperature <= 0:
            raise ValueError("learning_rate and temperature must be positive")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("dtype must be float32 or float64")


def _dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float64": torch.float64}[name]


def exhaustive_inputs(num_bits: int, dtype: torch.dtype) -> torch.Tensor:
    codes = torch.arange(2**num_bits, dtype=torch.int64).unsqueeze(1)
    bit_positions = torch.arange(num_bits, dtype=torch.int64).unsqueeze(0)
    return ((codes >> bit_positions) & 1).to(dtype=dtype)


def _layer_values(left: torch.Tensor, right: torch.Tensor, tables: torch.Tensor) -> torch.Tensor:
    corners = torch.stack(
        ((1 - left) * (1 - right), (1 - left) * right, left * (1 - right), left * right),
        dim=-1,
    )
    return torch.einsum("sbwk,gk->sbwg", corners, tables)


def soft_tree_forward(
    inputs: torch.Tensor,
    layer_logits: list[torch.Tensor],
    tables: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    activations = inputs.unsqueeze(0).expand(layer_logits[0].shape[0], -1, -1)
    for logits in layer_logits:
        left = activations[..., 0::2]
        right = activations[..., 1::2]
        values = _layer_values(left, right, tables)
        probs = torch.softmax(logits / temperature, dim=-1)
        activations = torch.einsum("swg,sbwg->sbw", probs, values)
    return activations[..., 0]


def hard_tree_forward(
    inputs: torch.Tensor,
    layer_logits: list[torch.Tensor],
    tables: torch.Tensor,
) -> torch.Tensor:
    activations = inputs.unsqueeze(0).expand(layer_logits[0].shape[0], -1, -1)
    for logits in layer_logits:
        left = activations[..., 0::2]
        right = activations[..., 1::2]
        values = _layer_values(left, right, tables)
        selected = logits.argmax(dim=-1)
        gather_index = selected[:, None, :, None].expand(-1, values.shape[1], -1, 1)
        activations = values.gather(dim=-1, index=gather_index).squeeze(-1)
    return activations[..., 0]


def target_tree_output(
    inputs: torch.Tensor, depth: int, target_code: int, tables: torch.Tensor
) -> torch.Tensor:
    activations = inputs
    target_row = tables[target_code]
    for _ in range(depth):
        left = activations[..., 0::2]
        right = activations[..., 1::2]
        corners = torch.stack(
            ((1 - left) * (1 - right), (1 - left) * right, left * (1 - right), left * right),
            dim=-1,
        )
        activations = corners @ target_row
    return activations[..., 0]


def _make_logits(config: CircuitConfig, depth: int, dtype: torch.dtype) -> list[torch.Tensor]:
    per_seed_generators = [
        torch.Generator().manual_seed(seed)
        for seed in range(config.seed_start, config.seed_start + config.num_seeds)
    ]
    layers: list[torch.Tensor] = []
    width = 2 ** (depth - 1)
    node_offset = 0
    while width >= 1:
        per_seed = []
        for seed_index, generator in enumerate(per_seed_generators):
            # Consume a deterministic stream per seed across all nodes and layers.
            per_seed.append(torch.randn((width, 16), generator=generator, dtype=dtype))
        layer = (torch.stack(per_seed) * config.init_std).requires_grad_(True)
        layers.append(layer)
        node_offset += width
        width //= 2
    return layers


def run_circuit_condition(
    config: CircuitConfig, depth: int, target_code: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    config.validate()
    dtype = _dtype(config.dtype)
    tables = gate_table(dtype=dtype)
    num_bits = 2**depth
    inputs = exhaustive_inputs(num_bits, dtype)
    targets = target_tree_output(inputs, depth, target_code, tables)
    layer_logits = _make_logits(config, depth, dtype)
    optimizer = torch.optim.Adam(layer_logits, lr=config.learning_rate)

    first_functional_recovery = torch.full((config.num_seeds,), -1, dtype=torch.int64)
    first_structure_recovery = torch.full((config.num_seeds,), -1, dtype=torch.int64)
    checkpoint_set = {x for x in config.checkpoints if 0 <= x <= config.steps}
    checkpoint_set.update({0, config.steps})
    trajectory: list[dict[str, object]] = []

    def structure_recovery() -> torch.Tensor:
        checks = [(layer.argmax(dim=-1) == target_code).all(dim=-1) for layer in layer_logits]
        return torch.stack(checks, dim=-1).all(dim=-1)

    def diagnostics() -> dict[str, torch.Tensor]:
        with torch.no_grad():
            soft = soft_tree_forward(inputs, layer_logits, tables, config.temperature)
            hard = hard_tree_forward(inputs, layer_logits, tables)
            expanded_target = targets.unsqueeze(0).expand_as(soft)
            exact_function = (hard == expanded_target).all(dim=-1)
            exact_structure = structure_recovery()
            discrete_accuracy = (hard == expanded_target).to(dtype).mean(dim=-1)
            soft_predictions = soft >= 0.5
            target_bool = expanded_target.bool()
            soft_accuracy = (soft_predictions == target_bool).to(dtype).mean(dim=-1)
            positive_rows = targets.bool()
            negative_rows = ~positive_rows
            if bool(positive_rows.any()) and bool(negative_rows.any()):
                discrete_positive_recall = hard[:, positive_rows].to(dtype).mean(dim=-1)
                discrete_negative_recall = (1 - hard[:, negative_rows]).to(dtype).mean(dim=-1)
                discrete_balanced_accuracy = (
                    discrete_positive_recall + discrete_negative_recall
                ) / 2
                soft_positive_recall = soft_predictions[:, positive_rows].to(dtype).mean(dim=-1)
                soft_negative_recall = (~soft_predictions[:, negative_rows]).to(dtype).mean(dim=-1)
                soft_balanced_accuracy = (soft_positive_recall + soft_negative_recall) / 2
            else:
                # Balanced accuracy is undefined for a constant target. Falling
                # back to ordinary accuracy keeps the diagnostic well-defined.
                discrete_balanced_accuracy = discrete_accuracy
                soft_balanced_accuracy = soft_accuracy
            entropy_by_layer = []
            for logits in layer_logits:
                probs = torch.softmax(logits / config.temperature, dim=-1)
                entropy_by_layer.append(
                    -(probs * probs.clamp_min(torch.finfo(dtype).tiny).log()).sum(dim=-1).mean(dim=-1)
                )
            mean_entropy = torch.stack(entropy_by_layer, dim=-1).mean(dim=-1)
            return {
                "soft": soft,
                "hard": hard,
                "exact_function": exact_function,
                "exact_structure": exact_structure,
                "discrete_accuracy": discrete_accuracy,
                "soft_accuracy": soft_accuracy,
                "discrete_balanced_accuracy": discrete_balanced_accuracy,
                "soft_balanced_accuracy": soft_balanced_accuracy,
                "mean_entropy": mean_entropy,
            }

    def record(step: int) -> None:
        diag = diagnostics()
        trajectory.append(
            {
                "depth": depth,
                "num_inputs": num_bits,
                "num_gates": 2**depth - 1,
                "target_gate_code": target_code,
                "target_family": GATE_NAMES[target_code],
                "step": step,
                "functional_recovery_rate": float(diag["exact_function"].double().mean()),
                "structure_recovery_rate": float(diag["exact_structure"].double().mean()),
                "mean_soft_accuracy": float(diag["soft_accuracy"].double().mean()),
                "mean_discrete_accuracy": float(diag["discrete_accuracy"].double().mean()),
                "mean_soft_balanced_accuracy": float(
                    diag["soft_balanced_accuracy"].double().mean()
                ),
                "mean_discrete_balanced_accuracy": float(
                    diag["discrete_balanced_accuracy"].double().mean()
                ),
                "mean_gate_entropy": float(diag["mean_entropy"].double().mean()),
            }
        )

    initial_soft = soft_tree_forward(inputs, layer_logits, tables, config.temperature)
    initial_loss = F.binary_cross_entropy(
        initial_soft, targets.unsqueeze(0).expand_as(initial_soft), reduction="none"
    ).mean(dim=-1)
    initial_loss.sum().backward()
    initial_layer_grad_norms = [layer.grad.detach().norm(dim=-1).mean(dim=-1).clone() for layer in layer_logits]
    optimizer.zero_grad(set_to_none=True)
    initial_diag = diagnostics()
    first_functional_recovery[initial_diag["exact_function"]] = 0
    first_structure_recovery[initial_diag["exact_structure"]] = 0
    record(0)

    for step in range(1, config.steps + 1):
        soft = soft_tree_forward(inputs, layer_logits, tables, config.temperature)
        expanded_target = targets.unsqueeze(0).expand_as(soft)
        per_seed_loss = F.binary_cross_entropy(soft, expanded_target, reduction="none").mean(dim=-1)
        per_seed_loss.sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            hard = hard_tree_forward(inputs, layer_logits, tables)
            function_ok = (hard == expanded_target).all(dim=-1)
            structure_ok = structure_recovery()
            new_function = function_ok & (first_functional_recovery < 0)
            new_structure = structure_ok & (first_structure_recovery < 0)
            first_functional_recovery[new_function] = step
            first_structure_recovery[new_structure] = step
        if step in checkpoint_set:
            record(step)

    final_soft = soft_tree_forward(inputs, layer_logits, tables, config.temperature)
    final_loss = F.binary_cross_entropy(
        final_soft, targets.unsqueeze(0).expand_as(final_soft), reduction="none"
    ).mean(dim=-1)
    final_loss.sum().backward()
    final_layer_grad_norms = [layer.grad.detach().norm(dim=-1).mean(dim=-1).clone() for layer in layer_logits]
    optimizer.zero_grad(set_to_none=True)
    final_diag = diagnostics()

    rows: list[dict[str, object]] = []
    for seed_index, seed in enumerate(range(config.seed_start, config.seed_start + config.num_seeds)):
        row: dict[str, object] = {
            "seed": seed,
            "depth": depth,
            "num_inputs": num_bits,
            "num_gates": 2**depth - 1,
            "target_gate_code": target_code,
            "target_family": GATE_NAMES[target_code],
            "exact_functional_recovery": bool(final_diag["exact_function"][seed_index]),
            "exact_structure_recovery": bool(final_diag["exact_structure"][seed_index]),
            "soft_accuracy": float(final_diag["soft_accuracy"][seed_index]),
            "discrete_accuracy": float(final_diag["discrete_accuracy"][seed_index]),
            "soft_balanced_accuracy": float(
                final_diag["soft_balanced_accuracy"][seed_index]
            ),
            "discrete_balanced_accuracy": float(
                final_diag["discrete_balanced_accuracy"][seed_index]
            ),
            "discretization_gap": float(
                final_diag["soft_accuracy"][seed_index] - final_diag["discrete_accuracy"][seed_index]
            ),
            "final_loss": float(final_loss[seed_index]),
            "mean_gate_entropy": float(final_diag["mean_entropy"][seed_index]),
            "first_functional_recovery_step": int(first_functional_recovery[seed_index]),
            "first_structure_recovery_step": int(first_structure_recovery[seed_index]),
        }
        for layer_index, (initial_grad, final_grad) in enumerate(
            zip(initial_layer_grad_norms, final_layer_grad_norms), start=1
        ):
            row[f"layer_{layer_index}_initial_gradient_norm"] = float(initial_grad[seed_index])
            row[f"layer_{layer_index}_final_gradient_norm"] = float(final_grad[seed_index])
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(trajectory)


def load_circuit_config(path: Path) -> CircuitConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return CircuitConfig(
        seed_start=int(raw["seed_start"]),
        num_seeds=int(raw["num_seeds"]),
        steps=int(raw["steps"]),
        learning_rate=float(raw["learning_rate"]),
        temperature=float(raw["temperature"]),
        init_std=float(raw["init_std"]),
        depths=tuple(int(x) for x in raw["depths"]),
        target_gate_codes=tuple(int(x) for x in raw["target_gate_codes"]),
        checkpoints=tuple(int(x) for x in raw["checkpoints"]),
        dtype=str(raw["dtype"]),
    )


def save_circuit_results(
    config: CircuitConfig,
    runs: pd.DataFrame,
    trajectory: pd.DataFrame,
    output_dir: Path,
    elapsed_seconds: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(output_dir / "runs.csv", index=False)
    trajectory.to_csv(output_dir / "trajectory.csv", index=False)
    metadata = {
        "experiment": "matched_fixed_wiring_boolean_trees",
        "config": asdict(config),
        "num_runs": len(runs),
        "elapsed_seconds": elapsed_seconds,
        "functional_success": "discretized circuit matches target on the complete truth table",
        "structure_success": "every learned gate equals the generating gate code",
        "interpretation_boundary": "Functional and structural recovery differ because multiple circuits may implement the same function.",
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

