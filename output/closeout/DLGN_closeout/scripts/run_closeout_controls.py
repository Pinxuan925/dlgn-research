"""Paired branch, balanced target and topology controls with explicit tree wiring."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from analyze_closeout_trajectories import ROOT

sys.path.insert(0, str(ROOT / "src"))
from dlgn_trainability.circuits import CircuitConfig, _make_logits, exhaustive_inputs
from dlgn_trainability.confidence_control import boost_selected_pair
from dlgn_trainability.gates import gate_table
from dlgn_trainability.projection_control import make_control_logits

WIRES = {
    "balanced": [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13)],
    "unbalanced": [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (12, 10), (13, 11)],
}
STEPS = (0, 20, 100, 101, 120, 300, 600, 1200, 3000)


def evaluate(bits, tables, wiring):
    values = list(bits.unsqueeze(0).expand(len(tables), -1, -1).unbind(-1))
    for j, (left, right) in enumerate(wiring):
        a, b = values[left], values[right]
        t00, t01, t10, t11 = tables[:, j, :].unsqueeze(1).unbind(-1)
        values.append((1-a)*((1-b)*t00+b*t01) + a*((1-b)*t10+b*t11))
    return values[-1]


def target_labels(bits, target):
    if target == "parity":
        return bits.sum(-1) % 2
    if target == "mixed":
        return (bits[:, :4].sum(-1) % 2 + bits[:, 4:].prod(-1)) % 2
    raise ValueError(target)


def check_oracles(bits, truth):
    for topology, target, codes in (
        ("balanced", "parity", [6]*7), ("unbalanced", "parity", [6]*7),
        ("balanced", "mixed", [6, 6, 8, 8, 6, 8, 6]),
    ):
        expected = target_labels(bits, target)
        assert expected.sum() == 128
        torch.testing.assert_close(evaluate(bits, truth[codes].unsqueeze(0), WIRES[topology])[0],
                                   expected, rtol=0, atol=0)
        for i in range(8):
            assert bool((expected != expected[torch.arange(256) ^ (1 << i)]).any())


def observations(logits, bits, truth, target, wiring):
    p = logits.softmax(-1)
    tables = p @ truth
    soft = evaluate(bits, tables, wiring)
    hard = evaluate(bits, truth[logits.argmax(-1)], wiring)
    beta = tables @ torch.tensor([1., -1., -1., 1.], dtype=logits.dtype)
    alignment = ((2*target-1)*soft).mean(-1)*2
    return soft, hard, alignment, -beta.prod(-1)/128


def fit_segment(logits, optimizer, first, last, meta, bits, truth, labels, wiring, seed_start):
    rows = []
    target = labels.unsqueeze(0).expand(len(logits), -1)
    branch_ineligible = None

    def record(step, gradient=None, update=None, previous_alignment=None):
        with torch.no_grad():
            soft, hard, alignment, parity_component = observations(logits, bits, truth, labels, wiring)
            p = logits.softmax(-1)
            hard_exact = (hard == target).all(-1)
            for i in range(len(logits)):
                rows.append(dict(meta, seed=seed_start+i, step=step, hard_exact=bool(hard_exact[i]),
                    soft_exact=bool(((soft[i] >= .5) == target[i].bool()).all()),
                    loss=float(F.binary_cross_entropy(soft[i].clamp(0, 1), target[i])),
                    target_alignment=float(alignment[i]), parity_alignment=float(parity_component[i]),
                    mean_top_probability=float(p[i].max(-1).values.mean()),
                    mean_entropy=float(-torch.special.xlogy(p[i], p[i]).sum(-1).mean()),
                    gradient_norm=None if gradient is None else float(gradient[i]),
                    update_norm=None if update is None else float(update[i]),
                    alignment_change=None if previous_alignment is None else float(alignment[i]-previous_alignment[i])))
            return hard_exact

    if first in STEPS:
        branch_ineligible = record(first)
    for step in range(first+1, last+1):
        optimizer.zero_grad(set_to_none=True)
        soft = evaluate(bits, logits.softmax(-1) @ truth, wiring)
        F.binary_cross_entropy(soft.clamp(0, 1), target, reduction="none").mean(-1).sum().backward()
        if step in STEPS:
            with torch.no_grad():
                before = logits.detach().clone()
                prev = ((2*labels-1)*soft).mean(-1)*2
                gradient = logits.grad.flatten(1).norm(dim=-1)
        optimizer.step()
        if step in STEPS:
            update = (logits.detach()-before).flatten(1).norm(dim=-1)
            branch_ineligible = record(step, gradient, update, prev)
    return pd.DataFrame(rows), branch_ineligible


def save_chunk(folder, frame, name):
    path = folder / f"{name}.csv"
    frame.to_csv(path, index=False)
    print(f"{name}: final exact {frame.loc[frame.step == 3000, 'hard_exact'].mean():.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/closeout_controls")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Use a fresh result directory")
    torch.set_num_threads(args.threads)
    dtype = torch.float64
    bits = exhaustive_inputs(8, dtype)
    truth = gate_table(dtype=dtype)
    check_oracles(bits, truth)
    args.output_dir.mkdir(parents=True)
    prior = ROOT / "results/projection_control_2026-10-17/endpoints.csv"
    manifest = {"status": "running", "torch": torch.__version__, "threads": args.threads,
                "seed_starts": [50000, 60000], "num_seeds": 100, "steps": list(STEPS),
                "wires": WIRES, "adam_lr": .05, "prior_endpoints_sha256": hashlib.sha256(prior.read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    start = time.perf_counter()
    for seed_start in (50000, 60000):
        config = CircuitConfig(seed_start=seed_start, num_seeds=100, steps=3000)
        standard = torch.cat(_make_logits(config, 3, dtype), dim=1).detach()
        random = torch.cat(make_control_logits(CircuitConfig(seed_start=seed_start, num_seeds=100,
                            steps=3000, init_std=.1), 3, dtype, "random_gate_bias"), dim=1).detach()
        for topology, target, arm in (
            ("balanced", "parity", "standard"), ("unbalanced", "parity", "standard"),
            ("balanced", "parity", "random"), ("balanced", "mixed", "standard"),
            ("balanced", "mixed", "random"),
        ):
            meta = dict(cohort=seed_start, topology=topology, target=target, arm=arm)
            labels = target_labels(bits, target)
            wiring = WIRES[topology]
            logits = (standard if arm == "standard" else random).clone().requires_grad_(True)
            optimizer = torch.optim.Adam([logits], lr=.05)
            name = f"{seed_start}_{topology}_{target}_{arm}"
            print(f"START {name}", flush=True)
            if topology == "balanced" and target == "parity" and arm == "standard":
                head, ineligible = fit_segment(logits, optimizer, 0, 100, meta, bits, truth, labels, wiring, seed_start)
                checkpoint = logits.detach().clone()
                p = checkpoint.softmax(-1)
                modified = torch.from_numpy(boost_selected_pair(p.numpy()))
                boosted = modified.log()
                with torch.no_grad():
                    old_soft, old_hard, _, _ = observations(checkpoint, bits, truth, labels, wiring)
                    new_soft, new_hard, _, _ = observations(boosted, bits, truth, labels, wiring)
                    torch.testing.assert_close(old_soft, new_soft, atol=1e-12, rtol=0)
                    torch.testing.assert_close(old_hard, new_hard, atol=0, rtol=0)
                    torch.testing.assert_close(checkpoint.argmax(-1), boosted.argmax(-1), atol=0, rtol=0)
                state = copy.deepcopy(optimizer.state_dict())
                torch.save({"logits": checkpoint, "adam": state, "seed_start": seed_start},
                           args.output_dir / f"{seed_start}_branch_checkpoint.pt")
                pd.DataFrame({"seed": np.arange(seed_start, seed_start+100), "eligible": (~ineligible).numpy(),
                    "top_probability_increase": (modified.max(-1).values-p.max(-1).values).mean(-1).numpy(),
                    "maximum_forward_change": (old_soft-new_soft).abs().max(-1).values.numpy()}).to_csv(
                    args.output_dir / f"{seed_start}_eligibility.csv", index=False)
                tail, _ = fit_segment(logits, optimizer, 100, 3000, meta, bits, truth, labels, wiring, seed_start)
                save_chunk(args.output_dir, pd.concat([head, tail[tail.step > 100]]), name)
                for branch_name, init in (("reset", checkpoint), ("boosted", boosted)):
                    print(f"START {seed_start} {branch_name}", flush=True)
                    branch = init.clone().requires_grad_(True)
                    frame, _ = fit_segment(branch, torch.optim.Adam([branch], lr=.05), 100, 3000,
                                            dict(meta, arm=branch_name), bits, truth, labels, wiring, seed_start)
                    save_chunk(args.output_dir, frame, f"{seed_start}_balanced_parity_{branch_name}")
            else:
                frame, _ = fit_segment(logits, optimizer, 0, 3000, meta, bits, truth, labels, wiring, seed_start)
                save_chunk(args.output_dir, frame, name)
    assert manifest["prior_endpoints_sha256"] == hashlib.sha256(prior.read_bytes()).hexdigest()
    manifest.update(status="complete", elapsed_seconds=time.perf_counter()-start)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
