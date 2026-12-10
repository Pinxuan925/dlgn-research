# Passing an input is not the same as representing an interaction

This explanatory calculation was added after the first projection-cohort
results. The training protocol and confirmation cohort were not changed.
It concerns the initial functions of fixed disjoint binary trees, not their
future convergence. No literature novelty claim is made.

For a gate's current probabilities, let its mixed corner values be
$t_{00},t_{01},t_{10},t_{11}$. Its continuous output is

$$
q(a,b)=t_{00}+(t_{10}-t_{00})a+(t_{01}-t_{00})b+\beta ab,
\qquad \beta=t_{00}-t_{01}-t_{10}+t_{11}.
$$

The coefficient $\beta$ measures the gate's bilinear interaction, not its
total input sensitivity. Passing A or B has $\beta=0$, even though the output
varies strongly with the selected input. Exactly uniform probabilities also
give $\beta=0$, but additionally make the output constant.

Consider the noise-free projection prior with preferred probability $r$ and
probability $(1-r)/15$ on every other function. Since the sum of the 16 corner
tables is the constant table 8, its output is

$$
q(a,b)=\left(r-\frac{1-r}{15}\right)F_{\mathrm{projection}}(a,b)
+\frac{8(1-r)}{15}.
$$

At $r=0.8$, this is $(59/75)a+8/75$ or $(59/75)b+8/75$. It retains variation
in one selected input but contains no bilinear term. The small random logit
noise in the actual experiment makes the bilinear coefficient generally
nonzero; it is measured, not assumed zero.

## Composition in the fixed tree

Let a tree have distinct input variables at its leaves and every internal
node have the bilinear form above. Let $C_v$ be the coefficient of the product
of ALL leaf variables below node $v$. A leaf has $C_v=1$. At an internal node,
the constant and single-child terms omit at least one leaf on the other
branch. Only the term $\beta_v q_{\mathrm{left}}q_{\mathrm{right}}$ can contain
every leaf, so

$$
C_v=\beta_v C_{\mathrm{left}}C_{\mathrm{right}},
\qquad C_{\mathrm{root}}=\prod_{v\text{ internal}}\beta_v.
$$

This is an induction using disjoint subtrees. It would not hold without
modification if leaves reused variables or the wiring were changed.

On independent uniform binary inputs, define
$\chi(x)=\prod_{i=1}^{n}(1-2x_i)$. Every proper-subset monomial has zero
average against $\chi$, while the full monomial has average $(-1/2)^n$.
Consequently,

$$
\mathbb E[q(x)\chi(x)]
=\frac{(-1)^n}{2^n}\prod_v\beta_v.
$$

Parity is $(1-\chi)/2$. This identity therefore describes an exact
parity-related component of the initial continuous output. It can be much
smaller for a projection-biased tree than for another initialization, even
when the projection tree's output variance is larger.

## Interpretation boundary

The identity is not a BCE gradient formula or a bound on training success.
It does not prove that small initial interactions cannot grow during training,
nor that every other initialization with larger interactions will train
better. It explains why preservation of selected-input variation is not the
same claim as preservation of the target's multi-input relation. The fixed
projection experiment tests one prior strength and one construction, not all
information-preserving initialization methods.

The argument above is analytic. Rational checks verify the zero-interaction
projection prior, and floating-point full-truth-table checks verify the product
identity in selected finite examples. They are implementation checks rather
than a substitute for the induction.
