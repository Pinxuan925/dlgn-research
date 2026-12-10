# Symmetry of the Isolated Binary-Input Gate Benchmark

## Claim

Consider a single differentiable gate whose candidates are all 16 Boolean
truth tables. Let the prediction on the four binary inputs be the softmax-weighted
mixture of those truth tables. If

- the initial gate logits are exchangeable across the 16 candidates;
- the complete four-row truth table is used;
- the loss is binary cross-entropy, averaged equally over the four rows; and
- the optimizer treats all coordinates identically,

then every target Boolean function has the same distribution of optimization
outcomes. In particular, their probabilities of exact discrete recovery are
equal.

## Proof by transformation

Represent a truth table by a four-bit vector and identify it with a code in
`{0,...,15}`. First take the all-zero target `0`. For any other target `t`, map
candidate gate `j` to candidate gate `j XOR t` and permute its logit in the same
way.

For a truth-table row where `t` is zero, this transformation leaves the soft
prediction unchanged. For a row where `t` is one, it complements every
candidate output, so the transformed soft prediction is `1-q` when the original
prediction was `q`.

Binary cross-entropy satisfies

```text
BCE(0, q) = BCE(1, 1-q).
```

Therefore the transformed loss for target `t` equals the original loss for
target `0`. The parameter transformation is only a coordinate permutation, so
gradient descent, Adam, and other coordinate-symmetric optimizers follow
corresponding trajectories. Exchangeable initialization makes these transformed
initial conditions equally distributed.

## Consequence

The isolated binary-input experiment is a necessary implementation check but
cannot, under these assumptions, establish that XOR is intrinsically harder
than AND. A robust gate-dependent effect must come from something that breaks
the symmetry, such as:

- non-binary/soft inputs inside a deeper differentiable network;
- a restricted candidate gate set;
- asymmetric data or row weighting;
- a different parameterization or estimator;
- fixed or learned connectivity; or
- composition and depth.

The next stage should deliberately introduce one symmetry-breaking factor at a
time.

