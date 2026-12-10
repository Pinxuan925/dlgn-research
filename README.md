# DLGN research project · Deliverables 1–4

[Research report (PDF)](DLGN_Research_Report.pdf) · [Source code](src/) · [Results](results/) · [Earlier reproduction snapshot](output/closeout/DLGN_closeout/)

## Find the four deliverables

| Deliverable | Files to start with |
| --- | --- |
| 1. Reproducible implementation | `src/dlgn_trainability/`, `scripts/`, `tests/`, `configs/`, `requirements-closeout.txt`. See the commands below. |
| 2. All 16 two-input Boolean functions | `results/single_gate/gate_summary.csv` has one row per function, with 200 seeds each and 3,200 binary-input runs in total. `runs.csv` and `trajectory.csv` give the individual results. `results/soft_gate/` contains the continuous-input benchmark. |
| 3. Deeper Boolean functions and multiple seeds | `results/circuits/condition_summary.csv` shows results across depths and target functions. `results/closeout_controls/rates.csv` and `paired_effects.csv` compare balanced and unbalanced trees, parity and mixed targets, and starting conditions. The Adam follow-ups are in `results/adam_state_20261123/` and `results/adam_geometry_20261123/`, with per-seed records, checkpoints and paired comparisons. |
| 4. Gradients, gate probabilities, entropy and discretisation | Start with `results/projection_control_2026-10-17/ANALYSIS.md` for gradients and gate statistics, `results/followup_2026-10-17/ANALYSIS.md` for soft-versus-discrete errors and training trajectories, and `results/closeout_trajectories/primary_result.json` for the prediction comparison. Adam findings, conditions and limitations are in `docs/ADAM_MECHANISM_RESULTS_20261123.md`. |

## Verify the saved results

Clone this repository and run the commands from its root directory. The recorded CPU environment uses Python 3.11.7 and PyTorch 2.4.1. The frozen Adam verification commands below are for Windows, where the paths recorded in the original manifests resolve directly.

```powershell
python -m pip install -r requirements-closeout.txt
python -B -m pytest -q -p no:cacheprovider
python -B scripts/replay_closeout.py
python -B scripts/verify_adam_mechanism.py
```

The closeout replay reconstructs 12,600 saved checkpoints and recomputes the prediction and paired analyses. The Adam verifier checks source hashes, evaluates saved final parameters independently and recomputes paired-test p-values. It writes an independent verification summary to `output/adam_mechanism_20261123/`. The earlier snapshot is browsable in `output/closeout/DLGN_closeout/`. If an original manifest check requires the exact reproduction ZIP, retrieve it from the [archived release bundle](https://github.com/Pinxuan925/dlgn-research/releases/tag/v1.0.0) and place it at `output/closeout/DLGN_Reproduction.zip` locally. Use this guide to locate the current evidence for items 1–4.

## Retrain in fresh folders

```powershell
python -B scripts/run_single_gate_benchmark.py --seeds 200 --steps 300 --output-dir results/fresh_single_gate
python -B scripts/run_soft_gate_benchmark.py --output-dir results/fresh_soft_gate
python -B scripts/run_circuit_benchmark.py --output-dir results/fresh_circuits
python -B scripts/run_closeout_controls.py --output-dir results/fresh_controls
python -B scripts/summarize_closeout_controls.py --result-dir results/fresh_controls
python -B scripts/run_adam_state.py --output-dir results/fresh_adam_state
python -B scripts/analyze_adam_state.py --result-dir results/fresh_adam_state
python -B scripts/run_adam_geometry.py --output-dir results/fresh_adam_geometry
python -B scripts/analyze_adam_geometry.py --result-dir results/fresh_adam_geometry
```

The original training results are the reference. Re-training with a different environment can vary at numerical boundaries. See `docs/CLOSEOUT_REPRODUCTION.md` and `docs/CLOSEOUT_PROTOCOL.md` for the original method, and `docs/ADAM_STATE_PROTOCOL_20261123.md` and `docs/ADAM_GEOMETRY_PROTOCOL_20261123.md` for the follow-up experiments.
