# Reproducing the DLGN closeout

This bundle is a local snapshot of the fixed-tree study. The PDF report and
editable presentation are in output/closeout. Original and follow-up results
are preserved under results/. Commands below are run from the bundle root.

## Environment

Recorded closeout environment: Python 3.11.7, CPU PyTorch 2.4.1,
NumPy 1.26.4, pandas 2.1.4, SciPy 1.11.4. The training runner uses four
PyTorch threads by default; CPU is sufficient. Install the requirements in an
isolated environment if needed. The analyses do not use network services.

    python -m pip install -r requirements-closeout.txt

## Verify the saved evidence

    python -B -m pytest -q -p no:cacheprovider
    python -B scripts/replay_closeout.py

The replay checks the saved source and data hashes used by the closeout,
reconstructs all 12,600 checkpoints from the stored probabilities,
recalculates the fitted scores and paired analyses, and compares the results
with the packaged tables. It uses a fresh temporary folder. It does not
train any network or overwrite the saved measurements.

## Retrain the closeout controls

    python -B scripts/run_closeout_controls.py --output-dir results/fresh_controls
    python -B scripts/summarize_closeout_controls.py --result-dir results/fresh_controls

The runner refuses to overwrite an existing folder. See
docs/CLOSEOUT_PROTOCOL.md for the frozen checkpoint, two seed ranges,
experimental unit and primary comparisons. Retraining uses all 256 binary
inputs on each task. Versions, floating-point order and machine may change
individual classifications; original results in the archive are the record.
The earlier benchmark scripts and their configs are also included. Per-
condition CSV duplicates are omitted; the aggregated CSVs and saved tensor
checkpoints retain the inputs needed for the packaged analyses.

## Evidence files

- results/closeout_trajectories/primary_result.json: held-out-cohort AUC,
  bootstrap interval and checkpoint reconstruction checks.
- results/closeout_controls/paired_effects.csv: paired branch, topology and
  target comparisons; rates.csv: marginal counts.
- results/closeout_controls/branch_checks.csv: probability shifts and forward
  invariance at step 100.
- docs/SYMMETRY_NOTE.md, UNIFORM_INITIALIZATION_NOTE.md and
  PROJECTION_INTERACTION_NOTE.md: exact claims and assumptions.

The report source is output/closeout/main.tex. For a separate PDF build, a
normal TeX installation can run latexmk -pdf on that source.
