from dlgn_trainability.soft_gate import SoftGateConfig, run_soft_gate_condition


def test_small_soft_gate_condition() -> None:
    config = SoftGateConfig(
        num_seeds=2,
        steps=100,
        train_samples=32,
        beta_alphas=(1.0,),
        checkpoints=(0, 10, 100),
    )
    runs, trajectory = run_soft_gate_condition(config, 1.0)
    assert len(runs) == 32
    assert len(trajectory) == 3 * 16
    assert set(runs["target_code"]) == set(range(16))
    assert (runs["dense_grid_mse"] >= 0).all()

