"""Frozen 2x2x2 Adam-state experiment; new results only, no old-file writes."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dlgn_trainability.adam_state import ARMS, intervene_state, predicted_update, vector_cosine
from dlgn_trainability.circuits import CircuitConfig, _make_logits, exhaustive_inputs
from dlgn_trainability.gates import gate_table
from run_closeout_controls import WIRES, evaluate, observations, target_labels

PROTOCOL = ROOT / "docs/ADAM_STATE_PROTOCOL_20261123.md"
CHECKPOINTS = (100, 101, 102, 105, 110, 120, 150, 200, 300, 600, 1200, 3000)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_files():
    paths = []
    for directory in (ROOT / "results/closeout_controls", ROOT / "output/closeout"):
        paths.extend(p for p in directory.rglob("*") if p.is_file())
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def gradient_at(logits, bits, truth, labels):
    soft = evaluate(bits, logits.softmax(-1) @ truth, WIRES["balanced"])
    target = labels.unsqueeze(0).expand_as(soft)
    loss = F.binary_cross_entropy(soft.clamp(0, 1), target, reduction="none").mean(-1)
    return loss, torch.autograd.grad(loss.sum(), logits)[0]


def diagnostics(logits, bits, truth, labels):
    with torch.no_grad():
        soft, hard, _, alignment = observations(logits, bits, truth, labels, WIRES["balanced"])
        target = labels.unsqueeze(0).expand_as(soft)
        return dict(hard_exact=(hard == target).all(-1),
                    soft_exact=((soft >= .5) == target.bool()).all(-1),
                    loss=F.binary_cross_entropy(soft.clamp(0, 1), target, reduction="none").mean(-1),
                    alignment=alignment,
                    worst_soft_margin=((soft-.5)*(2*target-1)).min(-1).values)


def fit_branch(initial, original_state, arm, cohort, bits, truth, labels, last=3000):
    logits = initial.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([logits], lr=.05)
    optimizer.load_state_dict(intervene_state(original_state, arm))
    rows, layer_rows, vectors = [], [], {}
    n = len(initial)

    def record(step, extra=None):
        values = diagnostics(logits, bits, truth, labels)
        for i in range(n):
            row = dict(cohort=cohort, seed=cohort+i, arm=arm, step=step)
            row.update({key: value[i].item() for key, value in values.items()})
            if extra:
                row.update({key: value[i].item() for key, value in extra.items()})
            rows.append(row)

    record(100)
    for step in range(101, last+1):
        loss_before, gradient = gradient_at(logits, bits, truth, labels)
        optimizer.zero_grad(set_to_none=True)
        logits.grad = gradient
        track = step in CHECKPOINTS
        if track:
            before = logits.detach().clone()
            with torch.no_grad():
                _, _, _, alignment_before = observations(logits, bits, truth, labels, WIRES["balanced"])
        if step == 101:
            state_before = copy.deepcopy(optimizer.state[logits])
            expected = predicted_update(gradient, state_before)
            vectors.update(gradient=gradient.detach().clone(), predicted_update=expected,
                           m_before=state_before["exp_avg"], v_before=state_before["exp_avg_sq"],
                           step_before=state_before["step"])
        optimizer.step()
        if track:
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError(f"Nonfinite logits: {cohort}/{arm}/{step}")
            delta = logits.detach()-before
            after = diagnostics(logits, bits, truth, labels)
            extra = dict(pre_gradient_norm=gradient.flatten(1).norm(dim=-1),
                         update_norm=delta.flatten(1).norm(dim=-1),
                         cosine_negative_gradient=vector_cosine(delta, -gradient),
                         actual_loss_change=after["loss"]-loss_before.detach(),
                         alignment_change=after["alignment"]-alignment_before,
                         linear_loss_change=(delta*gradient).flatten(1).sum(-1))
            record(step, extra)
            if step == 101:
                torch.testing.assert_close(delta, expected, rtol=1e-9, atol=3e-14)
                vectors["actual_update"] = delta
                vectors["maximum_formula_error"] = float((delta-expected).abs().max())
                for layer, (lo, hi) in enumerate(((0, 4), (4, 6), (6, 7)), start=1):
                    g = gradient[:, lo:hi]
                    d = delta[:, lo:hi]
                    old_m = original_state["state"][0]["exp_avg"][:, lo:hi]
                    old_v = original_state["state"][0]["exp_avg_sq"][:, lo:hi]
                    metrics = dict(gradient_norm=g.flatten(1).norm(dim=-1),
                        update_norm=d.flatten(1).norm(dim=-1),
                        cosine_negative_gradient=vector_cosine(d, -g),
                        old_m_gradient_cosine=vector_cosine(old_m, g),
                        old_v_gradient_sq_ratio=(old_v/(g.square()+1e-30)).flatten(1).median(-1).values,
                        linear_loss_change=(g*d).flatten(1).sum(-1))
                    for i in range(n):
                        layer_rows.append(dict(cohort=cohort, seed=cohort+i, arm=arm, layer=layer,
                                               **{k:v[i].item() for k,v in metrics.items()}))
    return pd.DataFrame(rows), pd.DataFrame(layer_rows), vectors, logits.detach().clone()


def old_replay(folder, bits, truth, labels):
    rows = []
    for cohort in (50000, 60000):
        checkpoint = torch.load(ROOT/f"results/closeout_controls/{cohort}_branch_checkpoint.pt", weights_only=False)
        for arm, old_arm in (("r000", "standard"), ("r111", "reset")):
            frame, _, _, _ = fit_branch(checkpoint["logits"], checkpoint["adam"], arm, cohort,
                                         bits, truth, labels)
            expected = pd.read_csv(ROOT/f"results/closeout_controls/{cohort}_balanced_parity_{old_arm}.csv")
            expected = expected[expected.step == 3000].sort_values("seed")
            actual = frame[frame.step == 3000].sort_values("seed")
            disagreements = int((expected.hard_exact.to_numpy() != actual.hard_exact.to_numpy()).sum())
            loss_error = float(np.max(np.abs(expected.loss.to_numpy()-actual.loss.to_numpy())))
            row = dict(cohort=cohort, arm=arm, n=len(actual), hard_disagreements=disagreements,
                       maximum_loss_error=loss_error)
            rows.append(row)
            print("REPLAY", row, flush=True)
            if disagreements or loss_error > 1e-9:
                raise AssertionError("Old replay disagrees; do not interpret new outcomes")
    pd.DataFrame(rows).to_csv(folder/"old_replay_checks.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT/"results/adam_state_20261123")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip-old-replay", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Use a fresh directory; resume/overwrite is not implicit")
    torch.set_num_threads(args.threads)
    bits = exhaustive_inputs(8, torch.float64)
    truth = gate_table(dtype=torch.float64)
    labels = target_labels(bits, "parity")
    args.output_dir.mkdir(parents=True)
    sources = [Path(__file__), PROTOCOL, ROOT/"scripts/run_closeout_controls.py",
               ROOT/"src/dlgn_trainability/adam_state.py", ROOT/"src/dlgn_trainability/circuits.py",
               ROOT/"src/dlgn_trainability/gates.py"]
    frozen = protected_files()
    manifest = dict(status="running", experiment="Adam state 2x2x2", cohorts=[70000,80000],
        seeds_per_cohort=100, arms=list(ARMS), branch_step=100, final_step=3000,
        checkpoints=list(CHECKPOINTS), python=sys.version, platform=platform.platform(),
        torch=torch.__version__, numpy=np.__version__, threads=args.threads,
        sources={str(p.relative_to(ROOT)):sha(p) for p in sources}, protected=frozen,
        old_replay=not args.skip_old_replay)
    manifest_path = args.output_dir/"manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    started = time.perf_counter()
    try:
        if not args.skip_old_replay:
            old_replay(args.output_dir, bits, truth, labels)
        for cohort in manifest["cohorts"]:
            config = CircuitConfig(seed_start=cohort, num_seeds=100, steps=3000)
            logits = torch.cat(_make_logits(config, 3, torch.float64), dim=1).detach().requires_grad_(True)
            optimizer = torch.optim.Adam([logits], lr=.05)
            for _ in range(100):
                _, gradient = gradient_at(logits, bits, truth, labels)
                optimizer.zero_grad(set_to_none=True)
                logits.grad = gradient
                optimizer.step()
            initial, state = logits.detach().clone(), copy.deepcopy(optimizer.state_dict())
            start_diag = diagnostics(initial, bits, truth, labels)
            pd.DataFrame(dict(seed=np.arange(cohort,cohort+100),
                              eligible=(~start_diag["hard_exact"]).numpy())).to_csv(
                                  args.output_dir/f"{cohort}_eligibility.csv", index=False)
            torch.save(dict(logits=initial, adam=state), args.output_dir/f"{cohort}_branch.pt")
            for arm in ARMS:
                print(f"START cohort={cohort} arm={arm}", flush=True)
                frame, layers, vectors, final_logits = fit_branch(initial, state, arm, cohort, bits, truth, labels)
                frame.to_csv(args.output_dir/f"{cohort}_{arm}.csv", index=False)
                layers.to_csv(args.output_dir/f"{cohort}_{arm}_layers.csv", index=False)
                torch.save(dict(**vectors, final_logits=final_logits), args.output_dir/f"{cohort}_{arm}_vectors.pt")
                print(f"DONE cohort={cohort} arm={arm} hard={frame[frame.step==3000].hard_exact.sum()}/100 "
                      f"elapsed={time.perf_counter()-started:.1f}s", flush=True)
        if protected_files() != frozen:
            raise AssertionError("Protected closeout files changed")
        manifest.update(status="complete", elapsed_seconds=time.perf_counter()-started)
    except BaseException as error:
        manifest.update(status="failed", error=repr(error), elapsed_seconds=time.perf_counter()-started)
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
