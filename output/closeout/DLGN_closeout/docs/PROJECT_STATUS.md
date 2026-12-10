# Project Status and Evidence Ledger

## Current milestone

**M4 — six-week pilot closeout (10 November 2026).** The earlier M3 results
below are retained. See [closeout protocol](CLOSEOUT_PROTOCOL.md) and
[replay instructions](CLOSEOUT_REPRODUCTION.md). The new runs used two
100-seed cohorts and checked a fixed-function probability intervention,
a balanced mixed target and matched-size topology. AUC for early parity
prediction increased from 0.634 to 0.811 when adding signed target alignment
on the second saved cohort. Boosting gate confidence at fixed function did
not reliably improve over Adam reset alone. The reset itself improved
recovery in both new cohorts, a secondary finding with mechanism still open.
The final 7-page report, six-slide presentation and replay package are in
`output/closeout/`. Width and general optimisation guarantees remain outside
the tested scope.

## Previous milestone

**M3 — new-seed confirmation, failure localization, and paired initialization
controls including projection-biased initialization (17 October 2026).**

M2's foundational experiments are preserved. M3 adds 1200 new-seed training
trajectories in two paired initialization settings, 600 original-seed replays,
and a conditional uniform-initialization calculation. The main network
failure persists on new seeds and after longer training. Most failures occur
already in the continuous classifier; initialization scale has a strong
task/depth-dependent effect. This is not a complete causal account of training
failure, and RQ2/RQ3 are not marked resolved. The previous approximately 40%
estimate described M2 only; no automatic percentage is assigned to M3.
An added 1500-trajectory projection/control experiment is complete, including
an independent seed cohort. The tested pass-through prior reduced recovery
despite larger initial output variation and gradients. A confidence-matched
random-gate prior helped AND/OR but harmed XOR. No universal mitigation is claimed.

## Evidence labels

| Item | Status | Evidence |
|---|---|---|
| Canonical implementation of all 16 gates | Implemented | `src/dlgn_trainability/gates.py` |
| Continuous multilinear extensions | Implemented and unit-tested | `tests/test_gates.py` |
| Minimal softmax differentiable gate | Implemented | `src/dlgn_trainability/single_gate.py` |
| Paired multi-seed benchmark | Implemented | `scripts/run_single_gate_benchmark.py` |
| Exact discrete recovery metric | Implemented | `runs.csv` after execution |
| Gradient, entropy, margin, and gap diagnostics | Implemented | `runs.csv`, `trajectory.csv` |
| Single-gate symmetry statement | Proved under stated assumptions | `docs/SYMMETRY_NOTE.md` |
| Primary binary benchmark | Complete: 3200/3200 exact recoveries | `results/single_gate/REPORT.md` |
| Soft-input benchmark | Complete: 9600 runs across three input distributions | `results/soft_gate/REPORT.md` |
| Multi-gate/depth experiments | Exploratory sweep complete: 900 runs | `results/circuits/REPORT.md` |
| Gradient propagation measurements | Implemented; depth-3 profile recorded | `results/circuits/depth3_gradient_summary.csv` |
| New-seed depth result | Confirmed on seeds 30000--30099 | `results/followup_2026-10-17/endpoint_summary.csv` |
| Longer training | Paired 600/1200/3000-step comparisons complete | `results/followup_2026-10-17/paired_comparisons.csv` |
| Soft/discrete failure localization | Complete for these recorded conditions | `results/followup_2026-10-17/endpoint_summary.csv` |
| Success/failure gate and gradient comparison | Descriptive analysis complete; initial gradient size not a common predictor | `results/followup_2026-10-17/initial_gradient_discrimination.csv` |
| Frozen-layer rounding intervention | All layer masks evaluated; two final standard-arm soft-only failures localized to input layer | `results/followup_2026-10-17/hybrid_summary.csv` |
| Initialization intervention | Paired scale 1 vs 0.1 complete; smaller scale harms depth 3 | `results/followup_2026-10-17/paired_comparisons.csv` |
| Uniform parity stationary point | Analytic derivation under explicit assumptions, implementation controls passed | `docs/UNIFORM_INITIALIZATION_NOTE.md` |
| Projection initialization control | Negative in both seed cohorts; confidence-matched comparator included | `results/projection_control_2026-10-17/endpoint_summary.csv` |
| Initial interaction calculation | Conditional tree identity; post-hoc diagnostic, not convergence theory | `docs/PROJECTION_INTERACTION_NOTE.md` |
| Mechanistic network-level explanation | Partial: exact uniform limit explained; general failures still open | `output/DLGN_report2_2026-10-17.md` |
| Reliable mitigation | Not established; neither smaller nor pass-through initialization is a general fix | later milestone |

## Interpretation boundary

Passing M2 establishes correctness, a symmetry-controlled baseline, and a
reproducible exploratory depth effect. It does not establish equal trainability
in general DLGNs, a universal gate ranking, or a causal mechanism.

## Historical M3 decision gate

1. Preserve M1/M2 and the frozen M3 protocol/results.
2. Examine which gate-function and interaction patterns distinguish the
   task-dependent random-bias effects; isolate gradient scaling in a separate arm.
3. Freeze and confirm any new selected improvement on another unused seed range.
4. Add Majority and Multiplexer once a focused mechanism/mitigation is selected.
5. Keep exact uniform stationary-point reasoning separate from unproved claims
   about neighbourhoods, convergence or all standard-initialization failures.

## Completed primary result — 2026-10-02

- Configuration: 200 paired seeds, 16 targets, 300 Adam steps, learning rate
  0.05, temperature 1.0, float64.
- Runs: 3200.
- Exact discrete recoveries: 3200 (100%).
- Per-gate recovery range: 100%–100%.
- Median first-recovery step across gate summaries: approximately 43–48.
- Interpretation: consistent with the proved binary-input symmetry baseline.
  This is a validated null/control result, not evidence about deeper-network
  trainability.

## Completed M2 results — 2026-10-02

### Soft-input single gates

- Configuration: symmetric Beta inputs with alpha 0.2, 1, and 5; 200 paired
  seeds; 16 targets; 300 steps.
- Runs: 9600.
- Exact final recovery: 100% in all conditions.
- Optimization speeds diverged after binary-corner symmetry was broken. At
  alpha 5, median first recovery ranged from 29 steps for XOR to 55.5 for TRUE.
- Evidence label: reproducible exploratory finite experiment; not an intrinsic
  universal ranking of Boolean gates.

### Matched fixed-wiring trees

- Configuration: XOR, AND, and OR balanced trees at depths 1, 2, and 3; 100
  paired seeds per condition; full truth tables; 600 steps.
- Runs: 900.
- Functional recovery at depth 1: 100% for all three families.
- Functional recovery at depth 2: XOR 100%, AND 93%, OR 93%.
- Functional recovery at depth 3: XOR 36%, AND 30%, OR 38%.
- The depth-3 output-side initial gradient norm was roughly 100 times the
  input-side norm in all three families.
- Ordinary accuracy was misleading for depth-3 AND/OR because their truth
  tables are extremely imbalanced; exact recovery and balanced accuracy are
  retained as primary diagnostics.
- Evidence label: reproducible exploratory finite experiment; no theorem and
  no causal attribution yet.

## Completed M3 results — 2026-10-17

- 600 original-seed replays matched original loss, accuracy, entropy and exact
  functional recovery. Original result file unchanged.
- 1200 new-seed trajectories: seeds 30000--30099, depths 2/3, three families,
  paired initial scales 1 and 0.1, trained continuously to 3000 steps.
- Standard-initialization depth-3 recovery at 600 -> 3000 steps: XOR 35 -> 42%,
  AND 39 -> 49%, OR 36 -> 42%. Longer training rescued 23 of 195 failures;
  none of the 105 successes at 600 steps was lost by 3000.
- At 3000 steps, 167 standard-arm depth-3 discrete failures: 165 already had
  soft classification errors; only 2 were soft-exact but hard-wrong. These
  two rounding-associated failures were sensitive to hardening layer 1.
- Small-initialization depth-3 recovery at 3000: XOR 1%, AND 25%, OR 23%.
  All depth-2 small-initialization conditions reached 100%. This is a paired
  initialization effect, not proof of a pure gradient-magnitude mechanism.
- Initial input-gradient rank-AUC for standard-arm depth-3 final success:
  XOR 0.336, AND 0.473, OR 0.568. No common larger-is-better ranking.
- Exact-uniform initialization makes every hidden gate output 1/2 and gives
  zero gradients throughout balanced parity trees of depth >=2. This is a
  conditional calculation, not a convergence claim for nearby random starts.
- 16 tests pass. Independent forward evaluation verified 30 snapshots and
  180 layer-mask combinations within 1e-12, with no exact-classification
  disagreements. 393 individual soft threshold labels were sensitive to
  summation order near 0.5; no exact-recovery outcome changed.
- Readable second note: `output/DLGN_report2_2026-10-17.md`.
- Technical tables and analysis: `results/followup_2026-10-17/ANALYSIS.md`.

## Added projection control — 2026-10-17

- Frozen design: `docs/PROJECTION_CONTROL_DESIGN.md`. Fixed prior 0.8 with
  standard-normal logit noise scaled by 0.1; no post-result tuning.
- New training: 1500 trajectories; 30000--30099 projection/random arms and
  40000--40099 standard/projection/random arms. Reused 300 previous standard
  trajectories rather than counting them again as newly executed runs.
- All trials depth 3, 3000 steps, 100 seeds per target/arm/cohort.
- First cohort, XOR/AND/OR standard: 42/49/42%; projection: 0/16/25%;
  confidence-matched random gate: 22/70/63%.
- Confirmation cohort, XOR/AND/OR standard: 40/49/39%; projection: 0/24/19%;
  confidence-matched random gate: 27/65/56%.
- Projection is worse than standard and random in each primary comparison;
  all task/comparator two-sided paired tests remain below 0.05 after Holm
  adjustment across six comparisons within each cohort.
- First-cohort median output variance: standard 6.12e-6, projection 5.96e-2,
  random bias 2.22e-2. Median initial input gradient for XOR: standard 1.09e-4,
  projection 1.74e-2, random bias 1.11e-2. Larger values did not ensure success.
- Analytic disjoint-tree identity: all-input monomial coefficient is the
  product of local bilinear coefficients. The post-hoc initial parity-related
  component was much smaller for projection. This is not a BCE convergence
  claim or a complete causal explanation of failed training.
- 23 tests pass. New independent snapshot checks: 30 snapshots, 240 masks,
  zero exact-classification disagreements; 1114 near-threshold row-label flips
  under reordered floating-point evaluation, all within 1e-12 of threshold.
- Four thousand two hundred target-specific initial node observations pass
  the projection/random entropy and confidence match. Earlier source/data
  fingerprints remain unchanged. The second progress note is updated in place.

