# Update length and direction after second moment reset

This follow-up was specified after the Adam-state factorial finished, before
running these additional seeds. The factorial found reproducible effects of
resetting v, while changing both length and direction of the next update.
This is a separate mechanistic experiment, not a relabelled primary analysis.

## Fixed design

Use seeds 90000--90099 and 100000--100099, the same parity tree, initialization,
float64, native Adam settings, step-100 fork and total 3000-step budget.
Primary eligibility is not hard-exact at step 100. The first experiment's
old data and all new factorial measurements remain frozen.

For each actual arm's own current parameters and gradient, maintain two
shadow native Adam states starting with the saved m and counter. One retains
the saved v; the other starts v at zero. At every update both see exactly the
same gradient. Their first moments and counters therefore agree, and their
second moments differ by beta2^k * v_branch after k post-branch updates.
Their candidate updates are dK (retained v) and dR (reset v).

Four actual algorithms choose a per-seed, full-parameter displacement:

| Arm | Direction | Euclidean length |
|---|---|---|
| keep | dK | norm(dK) |
| reset_v | dR | norm(dR) |
| length_only | dK | norm(dR) |
| direction_only | dR | norm(dK) |

The matched candidates are recomputed on the current path in each arm, not
borrowed from another arm's diverged trajectory. Both shadows receive the
chosen arm's gradient history; this is a controlled algorithm intervention,
not a natural indirect-effect estimate. Zero candidate norms produce zero
updates. Native arms take the native candidate parameter value directly,
without subtract/add roundoff. Check the two native arms against an independent
ordinary-Adam run and check moment/counter identities at saved checkpoints.

## Fixed analysis

Report every arm in each cohort. Five contrasts: reset_v-keep,
length_only-keep, direction_only-keep, reset_v-length_only and
reset_v-direction_only. Use exact paired discordant tests with Holm over
these five in each cohort, paired 10000-draw bootstrap intervals (RNG 231124),
and wins/losses. No equivalence claim from nonsignificance. Native validation
replays do not count as additional seeds. No optimization tuning based on
these outcomes.

Save per-seed endpoint and early trajectory loss, hard and soft recovery,
robust parity alignment, update norms and the native-candidate cosine. At
each saved update check equality of m and t and the analytical difference
between the two v histories. Frozen checkpoints are 100,101,102,105,110,120,
150,200,300,600,1200,3000. Record source hashes and real exit status. If either
cohort fails to replicate an explanation, retain that uncertainty explicitly.
