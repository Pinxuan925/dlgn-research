from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dlgn_trainability.single_gate import (  # noqa: E402
    BenchmarkConfig,
    load_config,
    run_binary_single_gate_benchmark,
    save_benchmark,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the vectorized 16-gate benchmark.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "single_gate_primary.json",
    )
    parser.add_argument("--seeds", type=int, default=None, help="Override number of paired seeds.")
    parser.add_argument("--steps", type=int, default=None, help="Override optimization steps.")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results" / "single_gate"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.seeds is not None or args.steps is not None:
        config = BenchmarkConfig(
            seed_start=config.seed_start,
            num_seeds=args.seeds if args.seeds is not None else config.num_seeds,
            steps=args.steps if args.steps is not None else config.steps,
            learning_rate=config.learning_rate,
            temperature=config.temperature,
            init_std=config.init_std,
            checkpoints=tuple(
                step
                for step in config.checkpoints
                if step <= (args.steps if args.steps is not None else config.steps)
            ),
            dtype=config.dtype,
        )

    started = time.perf_counter()
    runs, trajectory, metadata = run_binary_single_gate_benchmark(config)
    metadata["elapsed_seconds"] = time.perf_counter() - started
    save_benchmark(runs, trajectory, metadata, args.output_dir)
    print(f"Saved {len(runs)} runs to {args.output_dir}")
    print(f"Exact recovery rate: {runs['exact_discrete_recovery'].mean():.6f}")
    print(f"Elapsed seconds: {metadata['elapsed_seconds']:.3f}")


if __name__ == "__main__":
    main()

