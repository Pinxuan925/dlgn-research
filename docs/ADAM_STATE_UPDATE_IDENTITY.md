# Exact effect of resetting Adam state

Consider ordinary Adam without weight decay or AMSGrad. At a fixed parameter
vector, let g be the current gradient and m0, v0, s its stored first moment,
second moment and step. The next update is coordinatewise

\[
m_+=\beta_1m_0+(1-\beta_1)g,\qquad
v_+=\beta_2v_0+(1-\beta_2)g^2,\qquad t=s+1,
\]
\[
\Delta\theta=-\eta\frac{m_+/(1-\beta_1^t)}
 {\sqrt{v_+/(1-\beta_2^t)}+\epsilon}.
\]

The intervention changes the selected entries m0, v0 or s to zero before
this update. Parameters, predictions, the objective and g are unchanged at
the branching instant. The three entries interact through this formula;
their endpoint effects need not add.

## First moment

If m0 is reset, m+ = (1-beta1)g. Since the denominator is positive,
g dot delta is strictly negative whenever g is nonzero. This is a descent
*direction*, not a guarantee that a finite update decreases the nonlinear
loss or improves the eventual discrete solution. If m0 is retained, old
momentum can change the signs relative to the current negative gradient.

## Second moment

The denominator gives coordinatewise scaling. Resetting v removes old
squared-gradient history, while retaining m can preserve its direction
history. An endpoint benefit from resetting v would be a causal effect of
this state intervention in the fixed experiment; calling it purely a larger
learning-rate effect additionally requires a control for update direction.

## Counter and epsilon

An equivalent formula is

\[
\Delta\theta=-\eta
\frac{\sqrt{1-\beta_2^t}}{1-\beta_1^t}
\frac{m_+}{\sqrt{v_+}+\epsilon\sqrt{1-\beta_2^t}}.
\]

If epsilon were zero and v+ positive, changing only t would multiply the
entire update by a common positive scalar. With the actual epsilon 1e-8,
coordinates with tiny v+ can respond differently. A counter reset never
changes the coordinate signs, but can change their relative magnitudes.

## Full restart

When m0=v0=0 and s=0,

\[
\Delta\theta=-\eta\frac{g}{|g|+\epsilon}.
\]

This is a gradient-sign-like update only for coordinates with |g| much
larger than epsilon. For tiny gradients it is approximately -eta*g/epsilon.
Consequently neither 'all coordinates take a .05 step' nor 'restart only
changes momentum' is an accurate description of the actual experiment.

## Exact inherited-memory difference under matched gradients

For the geometry control's two shadows, m and t start equal and receive the
same gradient sequence. Thus their m and t remain equal. If one v starts at
v_branch and the other at zero, subtracting their recursions gives

\[
v_{K,k}-v_{R,k}=\beta_2^k v_{\mathrm{branch}}\geq0.
\]

Their next updates have the same numerator and bias corrections, while the
retained-history denominator is no smaller in each coordinate. Hence
abs(dR) >= abs(dK) coordinatewise, and norm(dR) >= norm(dK). The length-only
control therefore preserves the retained-history candidate direction and
multiplies its length by an adaptive factor at least one, except for the
defined zero-vector convention. This is an exact update-scale statement for
matched gradient histories, not a guarantee of improved final recovery.
Because actual paths differ, it must not be applied directly between two
independently diverged training trajectories. The shadow construction makes
the matched-history condition hold inside each actual intervention arm.

These identities are checked against native PyTorch Adam for every reset
combination, both in synthetic tests and at every actual branch checkpoint.
Their algebra identifies the immediate update. Long-run recovery requires
the paired intervention results; it is not implied by these identities.
