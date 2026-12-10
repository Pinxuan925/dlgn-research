"""Reconstruct fixed-tree forwards and evaluate a locked early diagnostic."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/projection_control_2026-10-17"
KEYS = ["cohort", "arm", "target_family", "seed", "step"]
BASE = ["loss", "mean_top_probability", "log_input_gradient", "log_input_update"]
ADDED = "signed_log_parity_alignment"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def forward(bits, tables):
    """Batch of seven mixed truth tables: four input, two middle, one root."""
    values = np.broadcast_to(bits, (len(tables), *bits.shape))
    for start, end in ((0, 4), (4, 6), (6, 7)):
        a, b = values[..., ::2], values[..., 1::2]
        t00, t01, t10, t11 = np.moveaxis(tables[:, None, start:end, :], -1, 0)
        values = (1-a)*(1-b)*t00 + (1-a)*b*t01 + a*(1-b)*t10 + a*b*t11
    return values[..., 0]


def auc(y, scores):
    pos, neg = y.sum(), (~y).sum()
    if not pos or not neg:
        return np.nan
    return float((rankdata(scores)[y].sum()-pos*(pos+1)/2)/(pos*neg))


def fit(train, test, columns):
    x = train[columns].to_numpy()
    mu, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    x = np.column_stack([np.ones(len(x)), (x-mu)/scale])
    y = train.final_hard_exact.to_numpy(dtype=float)

    def objective(beta):
        z = x @ beta
        penalty = beta.copy()
        penalty[0] = 0
        return (np.logaddexp(0, z).sum()-y @ z + .5*(penalty @ penalty),
                x.T @ (expit(z)-y)+penalty)

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS",
                      options={"gtol": 1e-7})
    if not result.success and np.linalg.norm(result.jac) > 1e-5:
        raise RuntimeError(result.message)
    return np.column_stack([np.ones(len(test)), (test[columns].to_numpy()-mu)/scale]) @ result.x


def reconstruct(gates, endpoints):
    gates = gates.sort_values(KEYS + ["layer", "node"], ignore_index=True)
    if gates.duplicated(KEYS + ["layer", "node"]).any():
        raise ValueError("Duplicate node records")
    assert (gates.groupby(KEYS, sort=False).size() == 7).all()
    np.testing.assert_array_equal(gates.layer.to_numpy().reshape(-1, 7)[0], [1, 1, 1, 1, 2, 2, 3])
    assert (gates.layer.to_numpy().reshape(-1, 7) == [1, 1, 1, 1, 2, 2, 3]).all()
    assert (gates.node.to_numpy().reshape(-1, 7) == [0, 1, 2, 3, 0, 1, 0]).all()
    probs = gates[[f"p_{i}" for i in range(16)]].to_numpy().reshape(-1, 7, 16)
    np.testing.assert_allclose(probs.sum(-1), 1, atol=1e-12, rtol=0)
    assert (probs >= 0).all()
    assert (probs.argmax(-1).ravel() == gates.selected_gate.to_numpy()).all()
    labels = gates.iloc[::7][KEYS].reset_index(drop=True)
    points = labels.merge(endpoints, on=KEYS, how="left", validate="one_to_one")
    assert len(points) == len(endpoints) and points.loss.notna().all()
    truth = (np.arange(16)[:, None] >> np.arange(4)[None, :]) & 1
    bits = (np.arange(256)[:, None] >> np.arange(8)[None, :]) & 1
    parity = bits.sum(-1) % 2
    targets = {"XOR": parity, "AND": bits.prod(-1), "OR": bits.max(-1)}
    expected = np.stack([targets[k] for k in points.target_family])
    tables = probs @ truth
    soft = forward(bits, tables)
    hard = forward(bits, truth[probs.argmax(-1)])
    np.testing.assert_array_equal((hard == expected).all(-1), points.hard_exact)
    np.testing.assert_allclose((hard == expected).mean(-1), points.hard_accuracy, rtol=0, atol=1e-12)
    beta = tables @ np.array([1., -1., -1., 1.])
    parity_align = -beta.prod(-1)/128
    np.testing.assert_allclose((soft*(2*parity-1)).mean(-1)*2, parity_align, rtol=0, atol=1e-12)
    # Every row's signed margin equals 0.5 minus its absolute probability error.
    np.testing.assert_allclose(np.min((soft-.5)*(2*expected-1), axis=-1),
                               points.soft_worst_margin, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.max(np.abs(soft-expected), axis=-1),
                               points.soft_worst_absolute_error, rtol=0, atol=1e-12)
    exact_soft = ((soft >= .5) == expected).all(-1)
    mismatches = exact_soft != points.soft_exact.to_numpy()
    assert np.all(np.min(abs(soft[mismatches]-.5), axis=-1) <= 1e-12)
    points["parity_alignment"] = parity_align
    points[ADDED] = np.sign(parity_align)*np.log10(1+np.abs(parity_align)/1e-20)
    points["target_class_separation"] = ((soft*expected).sum(-1)/expected.sum(-1)
        - (soft*(1-expected)).sum(-1)/(1-expected).sum(-1))
    points["mean_top_probability"] = probs.max(-1).mean(-1)
    points["log_input_gradient"] = np.log10(points.layer_1_gradient_norm.clip(lower=1e-30))
    update = gates.last_update_norm.to_numpy().reshape(-1, 7)[:, :4].mean(-1)
    points["log_input_update"] = np.log10(np.maximum(update, 1e-30))
    return points, int(mismatches.sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/closeout_trajectories")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Use a fresh analysis output directory")
    source = [SOURCE / name for name in ("gates.csv", "endpoints.csv")]
    fingerprints = {p.name: sha(p) for p in source}
    points, mismatches = reconstruct(*(pd.read_csv(p) for p in source))
    ids = KEYS[:-1]
    labels = points.loc[points.step == 3000, ids + ["hard_exact"]].rename(
        columns={"hard_exact": "final_hard_exact"})
    points = points.merge(labels, on=ids, validate="many_to_one")
    core = points[(points.arm == "standard") & (points.target_family == "XOR") &
                  (points.step == 100) & ~points.hard_exact].copy()
    train = core[core.cohort == "paired_30000"]
    test = core[core.cohort == "confirmation_40000"].copy()
    test["baseline_score"] = fit(train, test, BASE)
    test["with_alignment_score"] = fit(train, test, BASE + [ADDED])
    y = test.final_hard_exact.to_numpy(dtype=bool)
    a, b = test.baseline_score.to_numpy(), test.with_alignment_score.to_numpy()
    rng = np.random.default_rng(8187)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    delta = []
    for _ in range(4000):
        idx = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
        delta.append(auc(y[idx], b[idx])-auc(y[idx], a[idx]))
    result = dict(discovery_n=len(train), discovery_successes=int(train.final_hard_exact.sum()),
                  evaluation_n=len(test), evaluation_successes=int(y.sum()),
                  baseline_auc=auc(y, a), with_alignment_auc=auc(y, b),
                  standalone_alignment_auc=auc(y, test[ADDED]),
                  paired_delta_auc=auc(y, b)-auc(y, a),
                  conditional_bootstrap_delta_95=np.quantile(delta, [.025, .975]).tolist(),
                  reconstructed_checkpoints=len(points), soft_exact_boundary_disagreements=mismatches,
                  source_sha256=fingerprints)
    args.output_dir.mkdir(parents=True)
    points.to_csv(args.output_dir / "reconstructed_trajectories.csv", index=False)
    test.to_csv(args.output_dir / "evaluation_predictions.csv", index=False)
    summary = points.groupby(["cohort", "arm", "target_family", "step", "final_hard_exact"],
                             as_index=False).agg(
        n=("seed", "size"), median_parity_alignment=("parity_alignment", "median"),
        median_target_separation=("target_class_separation", "median"),
        median_top_probability=("mean_top_probability", "median"), median_loss=("loss", "median"),
        median_log_input_gradient=("log_input_gradient", "median"),
        median_log_input_update=("log_input_update", "median"))
    summary.to_csv(args.output_dir / "trajectory_summary.csv", index=False)
    assert fingerprints == {p.name: sha(p) for p in source}
    (args.output_dir / "primary_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
