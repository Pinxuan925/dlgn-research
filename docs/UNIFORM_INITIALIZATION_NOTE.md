# A stationary configuration at uniform gate probabilities

## Scope

This is a short calculation for the current 16-way softmax gate model, not a
claim about every DLGN parameterisation. It was investigated after the frozen
small-initialisation experiment, so it is explanatory follow-up, not a
preregistered prediction. The derivation below is a mathematical argument;
the accompanying floating-point checks are implementation checks, not its proof.

Assume all 16 candidates are present, their continuous functions are the
multilinear truth-table extensions, temperature is positive, the network is a
balanced tree of depth at least two, and every gate has equal logits. Use mean
binary cross-entropy over a dataset with equally many zero and one labels.

## Gate identity

At each binary corner, exactly eight of the 16 Boolean functions output one.
Multilinear interpolation preserves this average, so for every $a,b\in[0,1]$,

$$
q(a,b)=\frac1{16}\sum_{j=0}^{15}F_j(a,b)=\frac12.
$$

Consequently,

$$
\frac{\partial q}{\partial a}
=\frac{\partial q}{\partial b}=0.
$$

Every hidden gate therefore outputs $1/2$ independently of the original input.
The output gate receives $(1/2,1/2)$ on every data row and also outputs $1/2$.

## Gradient at the output gate

For softmax logits at a uniform gate,

$$
\frac{\partial q}{\partial\theta_j}
=\frac1{16\tau}\left(F_j(a,b)-\frac12\right).
$$

At the output gate, $(a,b)=(1/2,1/2)$ for every example. Since
$\partial\operatorname{BCE}(y,q)/\partial q=4(1/2-y)$ at $q=1/2$,

$$
\frac{\partial L}{\partial\theta_{\mathrm{out},j}}
=\frac{4}{16\tau}
\left(F_j(1/2,1/2)-\frac12\right)
\left(\frac12-\overline y\right)=0
$$

when $\overline y=1/2$. Gradients to every earlier gate contain a derivative
through the uniform output gate with respect to one of its inputs. Those
derivatives are zero by the gate identity. Thus every logit gradient is zero.
The loss is $\log 2$. Full-batch gradient descent, or Adam with zero initial
moment states and no additional perturbation, cannot move from this point in
exact arithmetic.

## What this does and does not explain

- Parity on its complete truth table has balanced labels, so the calculation
  applies to the depth-2 and depth-3 XOR targets.
- A single gate has no hidden layer: its output-logit derivatives depend on
  each original input row. The cancellation above need not hold. This is a
  concrete difference between isolated gates and compositions.
- AND and OR over four or eight inputs are not balanced. Their output-gate
  gradient need not vanish at this configuration, although their initial
  hidden-gate gradients do vanish.
- A standard deviation of 0.1 is NOT zero initialization. The calculation
  does not prove that nearby random starts cannot escape, that this is a
  local minimum, or that it explains all failures in the standard arm.
- The paired small-initialisation results and gradient measurements motivate
  further study of this neighbourhood. They do not establish a universal
  difficulty ordering or a complete convergence theory.

`scripts/check_uniform_initialization.py` checks the identity and gradient
profile in the implemented model and saves measurements. No novelty claim is
made relative to the literature.
