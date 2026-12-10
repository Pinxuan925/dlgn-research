# DLGN Trainability Pilot

The final report, slides and local replay archive are under
output/closeout/. See [the closeout replay instructions](docs/CLOSEOUT_REPRODUCTION.md)
for the fixed protocol and verification commands.

This repository contains reproducible milestones of the project
**Understanding the Trainability of Differentiable Logic Gate Networks**.

The original single-gate milestone covered:

1. enumerate all 16 two-input Boolean functions;
2. implement their multilinear continuous extensions;
3. train a differentiable single logic gate with a softmax distribution over
   the 16 candidates;
4. repeat the experiment over paired random seeds;
5. measure exact discrete recovery, soft and discrete accuracy, loss,
   gradients, entropy, probability margin, and convergence step; and
6. test the symmetry prediction for the isolated binary-input benchmark.

The single-gate benchmark is a controlled baseline, not yet evidence that
larger DLGNs are easy or hard to train. Under symmetric initialization, a
symmetric loss, and the complete binary truth table, the 16 targets are
equivalent up to a permutation/complement transformation. See
[`docs/SYMMETRY_NOTE.md`](docs/SYMMETRY_NOTE.md).

## Quick start

From this directory:

```powershell
python -m pytest -q
python scripts/run_single_gate_benchmark.py --seeds 200 --steps 300
python scripts/summarize_single_gate.py
python scripts/run_soft_gate_benchmark.py
python scripts/run_circuit_benchmark.py
python scripts/summarize_extended_benchmarks.py
```

The benchmarks write machine-readable results, reports, and figures under
`results/single_gate/`, `results/soft_gate/`, and `results/circuits/`.

## Main success criterion

For target function `t`, a run succeeds exactly when the hard gate selected by
`argmax(logits)` has the same complete truth table as `t`. For a single gate,
this is equivalent to selecting the target gate code. Soft accuracy and mean
classification accuracy are secondary diagnostics.

## Layout

```text
dlgn_trainability/
  configs/                 fixed experiment configuration
  docs/                    research scope and mathematical notes
  scripts/                 runnable experiments and report generation
  src/dlgn_trainability/   reusable implementation
  tests/                   correctness and symmetry tests
  results/                 generated outputs
```

## Reproducibility rules

- Truth-table row order is `(0,0), (0,1), (1,0), (1,1)`.
- Gate code `c` stores the output of row `r` in bit `r` of `c`.
- All 16 targets receive the same initial logits for a given paired seed.
- The primary configuration is fixed in `configs/single_gate_primary.json`.
- Pilot and confirmatory seed ranges must not overlap.

# Second progress note (17 October 2026)

The first results remain unchanged. New measurements and paired comparisons
are in `results/followup_2026-10-17/`; the readable progress note is
`output/DLGN_report2_2026-10-17.md`. The frozen design is
`docs/FOLLOWUP_DESIGN_2026-10-17.md`.

```powershell
python -m pytest -q
python scripts/run_circuit_followup.py
python scripts/analyze_circuit_followup.py
python scripts/verify_circuit_followup.py
python scripts/check_uniform_initialization.py
```

The runner refuses to overwrite an existing folder. For fresh training use
`--output-dir results/<new-name>` and analyze it with
`--result-dir results/<new-name>`. The last two check scripts use the dated
default folder. The original-seed replay must match the first results before
the new comparisons are interpreted. See `docs/UNIFORM_INITIALIZATION_NOTE.md`
for the conditional stationary-point calculation and its limits.

## Projection-biased initialization control

The second note now includes a fixed pass-through prior and an entropy-matched
random-gate comparator, with a separate confirmation seed cohort. The tested
pass-through prior did not improve recovery. See `docs/PROJECTION_CONTROL_DESIGN.md`
and `results/projection_control_2026-10-17/ANALYSIS.md`.

```powershell
python scripts/run_projection_control.py
python scripts/analyze_projection_control.py
python scripts/verify_projection_control.py
python scripts/analyze_projection_interactions.py
python scripts/check_projection_delivery.py
```

The new runner refuses to overwrite an existing output folder. Pass
`--output-dir` to use a fresh folder and `--result-dir` to analyze or check it.
The interaction calculation in `docs/PROJECTION_INTERACTION_NOTE.md` is a
post-result explanation of initial functions, not a convergence guarantee.

