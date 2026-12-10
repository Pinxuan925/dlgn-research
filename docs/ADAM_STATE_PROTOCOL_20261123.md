# Adam-state mechanism experiment (23 November 2026)

This is a new follow-up to the completed six-week pilot. The old closeout
results and deliverables stay frozen. The question is which parts of the
Adam restart account for its recovery benefit on the original balanced
eight-input parity tree. A finding here is scoped to this task and protocol.

## Fixed design, written before inspecting new outcomes

- Use the original float64, full 256-row truth table, seven gates, standard
  N(0,1) logits, softmax temperature 1, mean BCE per seed, and Adam lr .05,
  betas (.9,.999), eps 1e-8, no weight decay. Sum per-seed mean losses so
  batching does not change each seed's gradient.
- Two new cohorts: seeds 70000--70099 and 80000--80099. Neither is used to
  choose arms, diagnostics, step counts or contrasts. Both repeat the same
  fixed experiment; there is no outcome-driven tuning between cohorts.
- Train to step 100 once per seed. Fork identical logits into the complete
  2x2x2 factorial: independently retain/reset exp_avg (m), exp_avg_sq (v),
  and step (t). Reset means zero. Names rMVT encode reset bits in that order.
  r000 is continuation; r111 is a normal fresh Adam restart. A counter-only
  reset with retained moments is an intentional intervention, not a claim
  that its state is a conventional freshly trained optimizer.
- Continue each arm to total step 3000, always 2900 post-branch updates.
  Run all seeds; the primary population is those not hard-exact at step 100,
  selected before any arm differs. Report all-seed outcomes secondarily.
- Endpoint: discretized circuit matches parity on every truth-table row.
  Soft exact classification, loss, parity alignment and early updates are
  diagnostics, not replacement success criteria.

## Fixed comparisons and uncertainty

For each cohort, seven endpoint contrasts: r111-r000, each single reset
(r100/r010/r001)-r000, and the contribution of each reset when the other two
are reset (r111-r011, r111-r101, r111-r110). Report paired wins/losses,
two-sided exact discordant-pair binomial p, Holm adjustment across these
seven within each cohort, and paired seed-bootstrap 95% intervals (10000
draws, RNG 231123). A component claim needs agreement of relevant contrasts
across both cohorts; absence of significance is not equivalence. Report the
full eight-arm table even if interactions prevent a single-component story.
Factorial average effects and interactions are descriptive, paired by seed.

## Mechanism checks

Before interpreting endpoints, verify the independent closed-form Adam
next update against actual PyTorch for all eight state interventions. Verify
identical parameters, predictions, gradients and eligibility at the fork.
The exact formula uses bias-corrected m and v including eps; do not treat
clock reset as a pure scalar rescaling when eps matters. After full reset,
the first update is exactly -lr*g/(abs(g)+eps).

At updates 101,102,105,110,120,150,200,300,600,1200,3000, save pre-update
gradient norm, update norm, cosine to negative gradient, actual loss change,
and robust signed parity-alignment change. At the first update, additionally
save all vectors and layer-level diagnostics: old-m/current-gradient cosine,
old-v/current-gradient-square ratio, and update scaling. These are mechanisms
of the implemented update, not independently identified statistical mediators
of final recovery. Later gradients are consequences of the interventions.

Replay the two old cohorts' continuation/reset arms from saved checkpoints
as a software check against frozen endpoints, without counting those as new
evidence. Record real exits, source/config/data hashes, package versions and
all per-seed outputs. Run meaningful native-Adam agreement and paired/batched
independence tests. No old data or manuscript is overwritten.

## Completion gate

Deliver a reproducible local result and a concise mechanism report stating
what is supported, refuted and unresolved. A factorial finding plus exact
update accounting can close the optimizer-state attribution for this task.
It does not by itself establish a general DLGN convergence theory or prove
that any early diagnostic mediates the endpoint effect. If a narrower
follow-up is necessary, write its protocol before running it and label it
separately rather than silently changing this design.
