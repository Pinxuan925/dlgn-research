from dlgn_trainability.single_gate import BenchmarkConfig, run_binary_single_gate_benchmark


def test_small_benchmark_has_expected_schema_and_recovers() -> None:
    config = BenchmarkConfig(
        num_seeds=3,
        steps=120,
        learning_rate=0.08,
        checkpoints=(0, 10, 120),
    )
    runs, trajectory, metadata = run_binary_single_gate_benchmark(config)
    assert len(runs) == 3 * 16
    assert set(runs["target_code"]) == set(range(16))
    assert len(trajectory) == 3 * 16
    assert metadata["num_runs"] == 48
    assert runs["exact_discrete_recovery"].all()
    assert (runs["discrete_accuracy"] == 1.0).all()

