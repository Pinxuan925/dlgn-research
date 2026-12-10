# DLGN closeout protocol and resume point

Goal: finish the six-week controlled pilot, not establish a universal
optimisation mechanism. Preserve M1–M3 results. All new work is local.

## Acceptance ledger

- [x] Reconstruct the seven saved checkpoints and validate against logged
  outputs. Analyse early target alignment, loss, gradient and gate confidence
  versus late exact recovery, with a second-cohort check.
- [x] Verify a forward-preserving gate-probability perturbation. If feasible
  at meaningful magnitude, run paired reset-control and intervention with a
  continuation arm, then repeat on new seeds. Otherwise quantify feasibility.
- [x] Compare a balanced mixed target with parity on the same eight inputs
  and seven-gate balanced tree, and compare parity across two tree shapes
  with the same input and gate counts. Check each target is representable.
- [x] Finish and verify the 6–10 page report, short presentation, and portable
  replay bundle. Clearly label pilot findings, exact identities and open claims.

## Saved-trajectory analysis, fixed before deriving new features

Use the projection-control experiment, which already has two seed cohorts
and complete probabilities on the same depth-three tree. Primary analysis
uses only standard-initialisation parity: step 100, among seeds not exact
after discretisation at step 100, predicting exact hard recovery at 3000.
Train fixed regularised logistic classifiers on seeds 30000–30099 and
evaluate on seeds 40000–40099. Both cohorts' old endpoint summaries were
already known; the second is an independent-seed check of new features, not
a pristine holdout for the original experiment. Compare the same seeds with
and without the signed parity alignment feature; give a paired bootstrap
interval on the evaluation cohort, conditional on the fitted models.

The baseline uses BCE, mean largest gate probability, input-layer gradient
norm and input-layer Adam update norm. Transform norms by log10 with a fixed
1e-30 floor; scale features using the discovery cohort only. The signed parity
component uses the tree product to avoid loss of precision from cancellation.
Apply signed log10(1+abs(component)/1e-20) for the predictive comparison.
The stage-100 rule, features and fixed L2 strength are not tuned by outcome.
Trajectories at all saved checkpoints, arm-specific plots, class-balanced
soft separation for AND/OR, and analyses at other checkpoints are descriptive.
Never infer ordering within a gap between checkpoints or causation from AUC.

## Resume point

The trajectory analysis is complete. It reconstructed 12,600 checkpoints;
all recorded hard exact labels, accuracies and soft worst margins agreed,
with zero soft-exact threshold disagreements. On the locked evaluation
subset (92 seeds, 32 later successes), baseline AUC was 0.6344 and
alignment-augmented AUC was 0.8115, paired difference 0.1771 (conditional
bootstrap interval 0.0745 to 0.2870). Alignment alone scored 0.8391; this
was a secondary comparison and does not establish optimal model choice.
Results: `results/closeout_trajectories/primary_result.json`.

The feasibility gate and frozen new training below also ran locally. At
branching, median probability shifts exceeded 0.10 in both new cohorts;
the maximum forward difference was 1.33e-15 and every hard choice was
unchanged. Among 90 and 93 eligible seeds, boosted minus reset was 0.0
and -3.2 percentage points. Reset minus continuation was +17.8 and +24.7
points. The latter was secondary; it does not isolate the Adam counter or
either moment. The balanced mixed target reached 93% and 92% versus 45%
and 37% for balanced pure parity. Unbalanced parity reached 51% and 51%;
topology and maximum depth both change in that comparison.

Final deliverables are under output/closeout. No external jobs were
submitted, and no mail was sent. Further mechanism work is follow-up,
not part of this closeout.

## Forward-preserving intervention feasibility, fixed before inspection

Use all standard-parity runs at step 100, with the primary comparison
restricted to those not yet hard-exact. At each gate, find the current
argmax gate and its complement. From each other complement pair, transfer
one half of its smaller probability from BOTH members to the two members
of the argmax pair, adding equal mass to each. This preserves all four
soft corners and the hard argmax while increasing its probability. No
claim that entropy must decrease is assumed; measure it. Record gate-level
and run-level shifts and verify both full soft and full hard truth tables.
Proceed with a 3000-step paired branch experiment if the median run-level
mean top-probability increase is at least 0.05 in both saved seed groups.
The reset comparison tests this redistribution, not entropy in isolation.

Feasibility passed on 182 eligible saved runs: median increases 0.1016 and
0.1013, maximum forward difference 6.11e-16, and identical hard decisions.

## New training, fixed before execution

Use two new cohorts (50000–50099 and 60000–60099), float64, full truth
tables, Adam at 0.05, 3000 steps and temperature 1. Both cohorts run the
same design regardless of the first result. Compare the balanced tree
with a depth-four unbalanced tree with the same leaves and seven gates.
Balanced pure parity and mixed parity4 XOR AND4 each have standard and
confidence-biased random-gate arms. Use the M3 random-gate recipe unchanged.
The two targets and two tree shapes must pass explicit discrete oracle tests.

The standard balanced parity condition branches after update 100. Continue
with Adam state intact; separately reset Adam with the same logits; finally
reset Adam with the forward-preserving top-probability boost. Run every seed
but define the primary contrast on seeds not hard-exact at branching. Check
unchanged hard and soft outputs, valid probabilities and record the size of
the perturbation on new seeds. Primary endpoint: exact hard truth table at
step 3000, paired boosted versus reset. Secondary: reset versus continue,
target alignment and the change from the actual update at checkpoints.
Report paired risk differences, discordant counts, conditional bootstrap
intervals and exact paired tests without a universal causal interpretation.
Treat each cohort separately; no pooled counts presented as independent
when arms or tasks share the same seeds.
