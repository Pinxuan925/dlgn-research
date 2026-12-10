"""Vectorized single-gate DLGN benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .gates import GATE_NAMES, binary_inputs, gate_hamming_weight, gate_table


@dataclass(frozen=True)
class BenchmarkConfig:
    seed_start: int = 0
    num_seeds: int = 200
    steps: int = 300
    learning_rate: float = 0.05
    temperature: float = 1.0
    init_std: float = 1.0
    checkpoints: tuple[int, ...] = (0, 1, 2, 5, 10, 20, 50, 100, 200, 300)
    dtype: str = "float64"

    def validate(self) -> None:
        if self.num_seeds <= 0:
            raise ValueError("num_seeds must be positive")
        if self.steps <= 0:
            raise ValueError("steps must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.init_std < 0:
            raise ValueError("init_std must be nonnegative")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("dtype must be float32 or float64")


def _torch_dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float64": torch.float64}[name]


def _set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _predictions(logits: torch.Tensor, tables: torch.Tensor, temperature: float) -> torch.Tensor:
    probs = torch.softmax(logits / temperature, dim=-1)
    # logits: seeds x targets x candidates; tables: candidates x rows
    return torch.einsum("stg,gr->str", probs, tables)


def _per_run_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    expanded_targets = targets.unsqueeze(0).expand(predictions.shape[0], -1, -1)
    return F.binary_cross_entropy(predictions, expanded_targets, reduction="none").mean(dim=-1)


def _diagnostics(
    logits: torch.Tensor,
    tables: torch.Tensor,
    targets: torch.Tensor,
    temperature: float,
) -> dict[str, torch.Tensor]:
    probs = torch.softmax(logits / temperature, dim=-1)
    predictions = _predictions(logits, tables, temperature)
    hard_codes = logits.argmax(dim=-1)
    hard_outputs = tables[hard_codes]
    expanded_targets = targets.unsqueeze(0).expand_as(predictions)
    soft_accuracy = ((predictions >= 0.5) == expanded_targets.bool()).to(logits.dtype).mean(dim=-1)
    discrete_accuracy = (hard_outputs == expanded_targets).to(logits.dtype).mean(dim=-1)
    exact_recovery = hard_codes == torch.arange(16, device=logits.device).unsqueeze(0)
    entropy = -(probs * probs.clamp_min(torch.finfo(logits.dtype).tiny).log()).sum(dim=-1)
    top_two = probs.topk(k=2, dim=-1).values
    probability_margin = top_two[..., 0] - top_two[..., 1]
    target_probability = probs.diagonal(dim1=1, dim2=2)
    return {
        "predictions": predictions,
        "hard_codes": hard_codes,
        "soft_accuracy": soft_accuracy,
        "discrete_accuracy": discrete_accuracy,
        "exact_recovery": exact_recovery,
        "entropy": entropy,
        "probability_margin": probability_margin,
        "target_probability": target_probability,
        "loss": _per_run_loss(predictions, targets),
    }


def run_binary_single_gate_benchmark(
    config: BenchmarkConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Train all target gates for all paired seeds in one vectorized run."""

    config.validate()
    dtype = _torch_dtype(config.dtype)
    _set_reproducible_seed(config.seed_start)

    tables = gate_table(dtype=dtype)
    _ = binary_inputs(dtype=dtype)  # Documents the dataset used by this benchmark.
    targets = tables.clone()

    # Each paired seed uses identical initial logits for all target functions.
    base_logits = torch.stack(
        [
            torch.randn(
                16,
                generator=torch.Generator(device="cpu").manual_seed(seed),
                dtype=dtype,
            )
            for seed in range(config.seed_start, config.seed_start + config.num_seeds)
        ]
    ) * config.init_std
    logits = (
        base_logits[:, None, :]
        .expand(config.num_seeds, 16, 16)
        .clone()
        .requires_grad_(True)
    )

    optimizer = torch.optim.Adam([logits], lr=config.learning_rate)
    first_recovery_step = torch.full(
        (config.num_seeds, 16), -1, dtype=torch.int64
    )
    checkpoint_set = {step for step in config.checkpoints if 0 <= step <= config.steps}
    checkpoint_set.add(0)
    checkpoint_set.add(config.steps)
    trajectory_rows: list[dict[str, float | int | str]] = []

    def record_checkpoint(step: int, grad_norm: torch.Tensor | None = None) -> None:
        with torch.no_grad():
            diag = _diagnostics(logits, tables, targets, config.temperature)
            for target in range(16):
                row: dict[str, float | int | str] = {
                    "step": step,
                    "target_code": target,
                    "target_name": GATE_NAMES[target],
                    "success_rate": float(diag["exact_recovery"][:, target].double().mean()),
                    "mean_loss": float(diag["loss"][:, target].double().mean()),
                    "mean_entropy": float(diag["entropy"][:, target].double().mean()),
                    "mean_target_probability": float(
                        diag["target_probability"][:, target].double().mean()
                    ),
                    "mean_probability_margin": float(
                        diag["probability_margin"][:, target].double().mean()
                    ),
                }
                if grad_norm is not None:
                    row["mean_gradient_norm"] = float(
                        grad_norm[:, target].double().mean()
                    )
                trajectory_rows.append(row)

    # Initial gradients are a useful mechanistic diagnostic.
    initial_predictions = _predictions(logits, tables, config.temperature)
    initial_per_run_loss = _per_run_loss(initial_predictions, targets)
    initial_per_run_loss.sum().backward()
    initial_gradient_norm = logits.grad.detach().norm(dim=-1).clone()
    initial_target_probability = torch.softmax(
        logits.detach() / config.temperature, dim=-1
    ).diagonal(dim1=1, dim2=2).clone()
    with torch.no_grad():
        initially_recovered = logits.argmax(dim=-1) == torch.arange(16).unsqueeze(0)
        first_recovery_step[initially_recovered] = 0
    optimizer.zero_grad(set_to_none=True)
    record_checkpoint(0, initial_gradient_norm)

    for step in range(1, config.steps + 1):
        predictions = _predictions(logits, tables, config.temperature)
        per_run_loss = _per_run_loss(predictions, targets)
        per_run_loss.sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            hard_codes = logits.argmax(dim=-1)
            recovered = hard_codes == torch.arange(16).unsqueeze(0)
            newly_recovered = recovered & (first_recovery_step < 0)
            first_recovery_step[newly_recovered] = step

        if step in checkpoint_set:
            # Compute but do not apply the gradient at reported checkpoints.
            predictions_cp = _predictions(logits, tables, config.temperature)
            loss_cp = _per_run_loss(predictions_cp, targets)
            loss_cp.sum().backward()
            grad_norm_cp = logits.grad.detach().norm(dim=-1).clone()
            optimizer.zero_grad(set_to_none=True)
            record_checkpoint(step, grad_norm_cp)

    final_predictions = _predictions(logits, tables, config.temperature)
    final_loss = _per_run_loss(final_predictions, targets)
    final_loss.sum().backward()
    final_gradient_norm = logits.grad.detach().norm(dim=-1).clone()
    optimizer.zero_grad(set_to_none=True)
    final = _diagnostics(logits.detach(), tables, targets, config.temperature)

    rows: list[dict[str, object]] = []
    for seed_offset in range(config.num_seeds):
        seed = config.seed_start + seed_offset
        for target in range(16):
            rows.append(
                {
                    "seed": seed,
                    "target_code": target,
                    "target_name": GATE_NAMES[target],
                    "target_hamming_weight": gate_hamming_weight(target),
                    "selected_code": int(final["hard_codes"][seed_offset, target]),
                    "selected_name": GATE_NAMES[int(final["hard_codes"][seed_offset, target])],
                    "exact_discrete_recovery": bool(
                        final["exact_recovery"][seed_offset, target]
                    ),
                    "soft_accuracy": float(final["soft_accuracy"][seed_offset, target]),
                    "discrete_accuracy": float(
                        final["discrete_accuracy"][seed_offset, target]
                    ),
                    "discretization_gap": float(
                        final["soft_accuracy"][seed_offset, target]
                        - final["discrete_accuracy"][seed_offset, target]
                    ),
                    "final_loss": float(final["loss"][seed_offset, target]),
                    "initial_target_probability": float(
                        initial_target_probability[seed_offset, target]
                    ),
                    "final_target_probability": float(
                        final["target_probability"][seed_offset, target]
                    ),
                    "final_entropy": float(final["entropy"][seed_offset, target]),
                    "final_probability_margin": float(
                        final["probability_margin"][seed_offset, target]
                    ),
                    "initial_gradient_norm": float(
                        initial_gradient_norm[seed_offset, target]
                    ),
                    "final_gradient_norm": float(final_gradient_norm[seed_offset, target]),
                    "first_recovery_step": int(
                        first_recovery_step[seed_offset, target]
                    ),
                }
            )

    metadata: dict[str, object] = {
        "experiment": "single_gate_binary_full_truth_table",
        "config": asdict(config),
        "num_runs": config.num_seeds * 16,
        "paired_initialization": True,
        "truth_table_row_order": ["00", "01", "10", "11"],
        "success_definition": "argmax gate exactly matches target truth table",
        "theoretical_null": "All 16 target success probabilities are equal under the symmetry assumptions.",
        "torch_version": torch.__version__,
    }
    return pd.DataFrame(rows), pd.DataFrame(trajectory_rows), metadata


def save_benchmark(
    runs: pd.DataFrame,
    trajectory: pd.DataFrame,
    metadata: dict[str, object],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(output_dir / "runs.csv", index=False)
    trajectory.to_csv(output_dir / "trajectory.csv", index=False)
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def load_config(path: Path) -> BenchmarkConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return BenchmarkConfig(
        seed_start=int(raw["seed_start"]),
        num_seeds=int(raw["num_seeds"]),
        steps=int(raw["steps"]),
        learning_rate=float(raw["learning_rate"]),
        temperature=float(raw["temperature"]),
        init_std=float(raw["init_std"]),
        checkpoints=tuple(int(x) for x in raw["checkpoints"]),
        dtype=str(raw["dtype"]),
    )

