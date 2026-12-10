# Second-report experiment design

Written before running the new experiments on 17 October 2026. The original
configurations, results and first report are left unchanged.

## Questions

1. Does a failed discrete circuit already misclassify truth-table rows in the
   continuous model, or does an otherwise correct classifier fail on rounding?
2. Does the recovery drop replicate on new seeds, and does a larger training
   budget rescue failures?
3. Do initial gradients, confidence and gate trajectories distinguish outcomes?
4. Does a smaller initial logit scale change recovery on paired random draws?

## Frozen comparisons

- Replay depths 2 and 3, XOR/AND/OR, original seeds 20000--20099, 600 steps.
  Check checkpoint-600 measurements against the saved original runs before
  interpreting the new measurements. This replay is not new independent evidence.
- New seeds 30000--30099, same tasks, train once to 3000 steps. Record the same
  trajectories at 600, 1200 and 3000, preserving Adam state throughout. Compare
  checkpoints within seed; never count checkpoints as independent runs.
- On the same new seeds, repeat with initial standard deviation 0.1 instead
  of 1.0. Learning rate 0.05, temperature 1, fixed wiring, full truth tables,
  mean BCE and float64 remain unchanged. Initial logits are scaled versions of
  the same per-seed draws. This tests the whole initialization change, not an
  isolated gradient-rescaling intervention.
- Six conditions per experiment, 100 seeds each: 1800 training trajectories
  including 600 original-seed replays. The two new-seed arms have 1200 trajectories.

## Measurements

Soft exact classification means thresholding predictions at >= 0.5 and
getting EVERY truth-table row right. It is not exact real-valued fit: save
BCE, worst signed probability margin and worst absolute output error too.
Hard exact recovery is full truth-table agreement after selecting every
gate by argmax. Classify each endpoint into four mutually exclusive groups:
both correct; soft-only correct (rounding-associated loss); hard-only correct
(rounding rescue); neither correct. The last group does NOT exclude an
additional adverse effect of rounding.

At checkpoints, save per-seed, per-layer, per-node gradient norms, all 16 gate
probabilities, entropy, top-two margin, selected gate and Adam's latest update
norm. Compare gradients at step 0 against final recovery; later entropy and
gradients are descriptive consequences as well as possible predictors.

At steps 600 and 3000, freeze trained parameters and evaluate all 2^depth
combinations of soft/hard layers. Bit zero of a mask hardens the input-side
layer. This is an inference intervention, NOT retraining. An effect can be
nonmonotone and layer effects are not additive. Save full checkpoint parameters
so additional forward calculations can be reproduced without retraining.

## Analysis and evidence boundaries

- Wilson 95% intervals for marginal recovery rates; paired discordant counts
  and exact two-sided sign/binomial p-values for matched checkpoint or
  initialization comparisons. Multiple task comparisons are exploratory.
- Within each target family, report initial input/output gradient ratios by
  final outcome. Rank-AUC uses failures and successes of the SAME task and
  initialization arm; it is in-sample descriptive discrimination, not a
  validated prediction model.
- Trace gate changes only between recorded checkpoints. Do not call this a
  full per-update transition history or infer that all recovered structures
  must match the generating XOR/AND/OR gates.
- The frozen-layer intervention localizes sensitivity to rounding; it does
  not prove that weak early gradients cause optimization failure. If a small
  initialization helps, other consequences of that change may explain it.
- Larger depth still changes input count, gate count, and target imbalance.
  This experiment does not separate all of those factors.

The run manifest records input code/config SHA-256 fingerprints locally and
software versions. No external datasets, services or remote compute are used.
