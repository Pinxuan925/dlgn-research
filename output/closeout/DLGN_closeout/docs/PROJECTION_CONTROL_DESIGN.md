# Projection-biased initialization: fixed design

17 October 2026. Written before running this control. This extends the second
report without changing any previously frozen training code or result files.

## Question and primary endpoint

Does biasing each gate toward passing one of its two inputs improve depth-3
exact discrete recovery, relative to standard initialization? Use the same
three target families, complete truth tables, Adam, learning rate 0.05,
temperature 1, float64 and 3000 continuous updates. Primary endpoint: complete
truth-table agreement after discretization at step 3000. Step 600 is secondary.

## Three initialization arms

- Standard: original independent normal logits, standard deviation 1.
- Projection: start with the same per-seed logit draws scaled by 0.1. Choose
  A (code 12) or B (code 10) independently at each node using a separate,
  deterministic random stream unrelated to the target. Add log(60) to that
  coordinate. Without the small random perturbation, its probability is 0.8,
  and each other candidate has probability 0.2/15. All 16 gates stay trainable.
- Random-gate bias: permute the projection logits at each node so that the
  boosted coordinate moves to a uniformly selected one of all 16 gates.
  Swap those two coordinates, retaining exactly the same multiset of logits
  and therefore the same initial entropy and top probability at that node.
  This is a confidence-matched comparator, not a pure gradient-rescaling arm.

Projection can transmit a SELECTED input rather than collapsing every input
to 0.5. It does not preserve all original bits: the tree compresses its inputs,
and favouring one branch can make others harder to use. No claim of an identity
mapping for the entire eight-input tree is intended. The random-gate arm also
contains projection gates by chance; it is a function-blind prior.

## Paired and confirmation cohorts

- Seeds 30000--30099: run projection and random-gate arms (600 trajectories).
  Reuse the already saved standard and small-normal arms on exactly these
  seeds. Check source fingerprints and preserve their saved CSVs.
- Seeds 40000--40099: run standard, projection and random-gate arms
  (900 trajectories), regardless of the first cohort's results. Do not retune
  the prior strength between cohorts. This is confirmation of the frozen
  comparison, not a holdout used for choosing its strength.
- Total NEW training trajectories: 1500. Recorded checkpoints are not
  independent trials. Arm comparisons use matched seeds within each cohort.

## Implementation and checks

Use a scoped initializer injection into the frozen follow-up trainer; do not
edit its source. The injected initializer is target-blind. Test that its
probabilities prefer A/B, seed batching is independent, the random comparator
is a per-node permutation, and a standard injected run matches the original
trainer. Save actual gate probabilities, gradients, latest Adam updates,
soft/hard outcomes, snapshots and layerwise initial activation variance.
Variance is an input-sensitivity diagnostic, not a mutual-information estimate.

Independently reevaluate saved soft/hard snapshots by mixing truth tables
before interpolation. Validate exact discrete recovery and quantify any
near-0.5 floating-point sensitivity in soft classifications. Do not silently
relabel threshold-sensitive rows.

## Analysis

Report Wilson intervals and paired rescued/lost counts. Compute exact
two-sided discordant-pair p-values. For the primary depth-3, step-3000
projection-versus-standard and projection-versus-random comparisons, apply
Holm adjustment across the six task/comparator tests within each cohort.
Report all three families, including deterioration or no improvement.

If the projection arm beats standard but not the confidence-matched control,
do not attribute the benefit specifically to input transmission. Even if it
beats both, this intervention jointly changes gate functions, activation
statistics and gradients, so it is evidence for an initialization effect, not
proof that gradient magnitude alone causes failure. No novelty claim or
literature-wide comparison is made.
