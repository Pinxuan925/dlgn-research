"""Soft-input single-gate experiments that break binary-corner symmetry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .gates import GATE_NAMES, gate_hamming_weight, multilinear_gate_values


@dataclass(frozen=True)
class SoftGateConfig:
    seed_start: int = 10_000
    num_seeds: int = 200
    steps: int = 300
    learning_rate: float = 0.05
    temperature: float = 1.0
    init_std: float = 1.0
    train_samples: int = 128
    beta_alphas: tuple[float, ...] = (0.2, 1.0, 5.0)
    checkpoints: tuple[int, ...] = (0, 1, 2, 5, 10, 20, 50, 100, 200, 300)
    dtype: str = "float64"

    def validate(self) -> None:
        if self.num_seeds <= 0 or self.steps <= 0 or self.train_samples <= 0:
            raise ValueError("num_seeds, steps, and train_samples must be positive")
        if self.learning_rate <= 0 or self.temperature <= 0:
            raise ValueError("learning_rate and temperature must be positive")
        if not self.beta_alphas or any(alpha <= 0 for alpha in self.beta_alphas):
            raise ValueError("beta_alphas must contain positive values")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("dtype must be float32 or float64")


def _dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float64": torch.float64}[name]


def _paired_inputs(config: SoftGateConfig, alpha: float, dtype: torch.dtype) -> torch.Tensor:
    arrays = []
    for seed in range(config.seed_start, config.seed_start + config.num_seeds):
        # A separate stream avoids correlation with the logit initialization.
        rng = np.random.default_rng(seed + 1_000_003)
        arrays.append(rng.beta(alpha, alpha, size=(config.train_samples, 2)))
    return torch.as_tensor(np.stack(arrays), dtype=dtype)


def _paired_logits(config: SoftGateConfig, dtype: torch.dtype) -> torch.Tensor:
    base = torch.stack(
        [
            torch.randn(
                16,
                generator=torch.Generator().manual_seed(seed),
                dtype=dtype,
            )
            for seed in range(config.seed_start, config.seed_start + config.num_seeds)
        ]
    ) * config.init_std
    return base[:, None, :].expand(config.num_seeds, 16, 16).clone().requires_grad_(True)


def _per_run_loss(logits: torch.Tensor, values: torch.Tensor, temperature: float) -> torch.Tensor:
    # values: seeds x samples x candidate gates. Each candidate also serves as a target.
    probs = torch.softmax(logits / temperature, dim=-1)
    predictions = torch.einsum("stg,sng->stn", probs, values).clamp(0.0, 1.0)
    # Multilinear weights sum to one analytically, but roundoff can create
    # values a few ulps outside [0,1], which BCE correctly rejects.
    targets = values.transpose(1, 2).clamp(0.0, 1.0)
    return F.binary_cross_entropy(predictions, targets, reduction="none").mean(dim=-1)


def _dense_grid(dtype: torch.dtype, points: int = 21) -> torch.Tensor:
    axis = torch.linspace(0, 1, points, dtype=dtype)
    a, b = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack([a.reshape(-1), b.reshape(-1)], dim=-1)


def run_soft_gate_condition(
    config: SoftGateConfig, alpha: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    config.validate()
    dtype = _dtype(config.dtype)
    inputs = _paired_inputs(config, alpha, dtype)
    values = multilinear_gate_values(inputs)
    logits = _paired_logits(config, dtype)
    optimizer = torch.optim.Adam([logits], lr=config.learning_rate)
    first_recovery = torch.full((config.num_seeds, 16), -1, dtype=torch.int64)
    initial_probs = torch.softmax(logits.detach() / config.temperature, dim=-1)
    initial_target_prob = initial_probs.diagonal(dim1=1, dim2=2).clone()

    initial_loss = _per_run_loss(logits, values, config.temperature)
    initial_loss.sum().backward()
    initial_grad = logits.grad.detach().norm(dim=-1).clone()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        initial_hit = logits.argmax(dim=-1) == torch.arange(16).unsqueeze(0)
        first_recovery[initial_hit] = 0

    checkpoint_set = {x for x in config.checkpoints if 0 <= x <= config.steps}
    checkpoint_set.update({0, config.steps})
    trajectory: list[dict[str, object]] = []

    def record(step: int) -> None:
        with torch.no_grad():
            probs = torch.softmax(logits / config.temperature, dim=-1)
            target_probs = probs.diagonal(dim1=1, dim2=2)
            hard = logits.argmax(dim=-1)
            entropy = -(probs * probs.clamp_min(torch.finfo(dtype).tiny).log()).sum(dim=-1)
            losses = _per_run_loss(logits, values, config.temperature)
            for target in range(16):
                trajectory.append(
                    {
                        "beta_alpha": alpha,
                        "step": step,
                        "target_code": target,
                        "target_name": GATE_NAMES[target],
                        "success_rate": float((hard[:, target] == target).double().mean()),
                        "mean_target_probability": float(target_probs[:, target].double().mean()),
                        "mean_entropy": float(entropy[:, target].double().mean()),
                        "mean_train_loss": float(losses[:, target].double().mean()),
                    }
                )

    record(0)
    for step in range(1, config.steps + 1):
        losses = _per_run_loss(logits, values, config.temperature)
        losses.sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            recovered = logits.argmax(dim=-1) == torch.arange(16).unsqueeze(0)
            newly = recovered & (first_recovery < 0)
            first_recovery[newly] = step
        if step in checkpoint_set:
            record(step)

    final_loss = _per_run_loss(logits, values, config.temperature)
    final_loss.sum().backward()
    final_grad = logits.grad.detach().norm(dim=-1).clone()
    optimizer.zero_grad(set_to_none=True)

    with torch.no_grad():
        probs = torch.softmax(logits / config.temperature, dim=-1)
        hard = logits.argmax(dim=-1)
        entropy = -(probs * probs.clamp_min(torch.finfo(dtype).tiny).log()).sum(dim=-1)
        top_two = probs.topk(2, dim=-1).values
        margin = top_two[..., 0] - top_two[..., 1]
        target_prob = probs.diagonal(dim1=1, dim2=2)

        grid_values = multilinear_gate_values(_dense_grid(dtype))
        grid_predictions = torch.einsum("stg,ng->stn", probs, grid_values)
        grid_targets = grid_values.T.unsqueeze(0).expand(config.num_seeds, -1, -1)
        grid_mse = ((grid_predictions - grid_targets) ** 2).mean(dim=-1)

    rows: list[dict[str, object]] = []
    for seed_index, seed in enumerate(range(config.seed_start, config.seed_start + config.num_seeds)):
        for target in range(16):
            rows.append(
                {
                    "beta_alpha": alpha,
                    "seed": seed,
                    "target_code": target,
                    "target_name": GATE_NAMES[target],
                    "target_hamming_weight": gate_hamming_weight(target),
                    "selected_code": int(hard[seed_index, target]),
                    "selected_name": GATE_NAMES[int(hard[seed_index, target])],
                    "exact_discrete_recovery": bool(hard[seed_index, target] == target),
                    "initial_target_probability": float(initial_target_prob[seed_index, target]),
                    "final_target_probability": float(target_prob[seed_index, target]),
                    "initial_gradient_norm": float(initial_grad[seed_index, target]),
                    "final_gradient_norm": float(final_grad[seed_index, target]),
                    "final_entropy": float(entropy[seed_index, target]),
                    "final_probability_margin": float(margin[seed_index, target]),
                    "final_train_loss": float(final_loss[seed_index, target]),
                    "dense_grid_mse": float(grid_mse[seed_index, target]),
                    "first_recovery_step": int(first_recovery[seed_index, target]),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(trajectory)


def load_soft_config(path: Path) -> SoftGateConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return SoftGateConfig(
        seed_start=int(raw["seed_start"]),
        num_seeds=int(raw["num_seeds"]),
        steps=int(raw["steps"]),
        learning_rate=float(raw["learning_rate"]),
        temperature=float(raw["temperature"]),
        init_std=float(raw["init_std"]),
        train_samples=int(raw["train_samples"]),
        beta_alphas=tuple(float(x) for x in raw["beta_alphas"]),
        checkpoints=tuple(int(x) for x in raw["checkpoints"]),
        dtype=str(raw["dtype"]),
    )


def save_soft_results(
    config: SoftGateConfig,
    runs: pd.DataFrame,
    trajectory: pd.DataFrame,
    output_dir: Path,
    elapsed_seconds: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(output_dir / "runs.csv", index=False)
    trajectory.to_csv(output_dir / "trajectory.csv", index=False)
    metadata = {
        "experiment": "single_gate_soft_inputs",
        "config": asdict(config),
        "num_runs": len(runs),
        "paired_initialization_and_inputs": True,
        "elapsed_seconds": elapsed_seconds,
        "interpretation_boundary": "Gate-dependent optimization is permitted here because soft inputs break the binary-corner XOR symmetry.",
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

