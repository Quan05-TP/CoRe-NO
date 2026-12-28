# Estimating what to retain

Let $O$ denote the exterior readings, their mask and sampling coordinates.
The only training labels are increments from simulated sources, with no
parameters or labels from a target archive. A network estimates a signed
16-vector $\hat y(O)$ by transforming the observed traces into eight local
coordinate frames. Each feature update adds signed terms gated by even
functions of the observations. Two opposite frames may disagree. The
global average uses learned, location-dependent weights. The method has
odd sign symmetry and removes an additive offset from the measurements.
We make no general equivariance claim for a layout with missing points.

## A measurable target for a recovery decision

For one frame of the reconstructed response, partition the 4 by 4 DCT into
the constant, the two lowest nonconstant modes and the other 13 modes.
Write $p_b=P_b\hat y$ and $y_b=P_b y$. Use the same exterior normalization
for both. Orthogonality gives
$\|y-\sum_b a_b p_b\|^2=\sum_b\|y_b-a_b p_b\|^2$.
Consider one conditional *surrogate* objective

$$
R_b(a)=E\left[\frac{\|y_b-a p_b\|^2}{d_b}\mid O\right]
 + \lambda(a-1)^2,\quad
d_b=\|p_b\|^2+\|y_b\|^2+10^{-5},\quad\lambda=0.02.
$$

Here $d_b$ includes the training label. It is never an input at deployment.
Let $s_b(a)=E[(\langle y_b,p_b\rangle-a\|p_b\|^2)/d_b\mid O]$.
The numerator is minus half the unregularized squared-error derivative.
This score is affine in $a$. Its magnitude is bounded by $1/2+|a|$.
If the scores are exact, their mean at 0.25, 0.75, and 1.25 is
$s_b(0.75)$ and the left score minus the right score equals
$B=E[\|p_b\|^2/d_b\mid O] \ge 0$. Differentiating the objective and
constraining $a$ to $[0,1.5]$ gives

$$
a^\star=\mathrm{clip}_{[0,1.5]}\left(
 0.75+\frac{s_b(0.75)+0.25\lambda}{B+\lambda}\right).
$$

Projection onto this interval cannot increase distance to a point in it.
In a feasible exact quadratic the objective improvement over gain 1 is
nonnegative, since 1 is feasible. If $A=E[\langle p_b,y_b\rangle/d_b\mid O]$
and an approximate quadratic uses $\hat A,\hat B$ with $\hat B\ge0$, its
minimizer $\hat a$ satisfies

$$
0 \le R_b(\hat a)-R_b(a^\star)
\le 2(3|\hat A-A|+2.25|\hat B-B|).
$$

This follows by bounding the uniform difference of the two quadratics
after removing the common constant. The bound requires the same conditional
population. It supplies no transfer guarantee. In particular a better
surrogate score need not improve the unweighted, mean per-window RMS used
in the primary test.

## Procedures

[Resolve](recoverable.py) estimates the three marginal scores for each
band and horizon with a regression head. The target is detached. The
features are current signed-template energy, disagreement across views,
opposite-view difference, pooled latent state and sampling times. Use the
nonnegative part of the estimated curvature in the denominator.
Templates evolve during source learning. Regression on this nonstationary
target and incomplete information in the pooled state can bias the
estimates. A separate head estimates error scale, success against no change,
and signed advantage. These are distributional summaries.

* **Keep** retains all components with unit gain. Train the same derivative head.
* **Pooled** uses the mean of the three estimated gains for all components.
* **FreeGain** learns unconstrained score logits through reconstruction loss
  with a bounded nonlinear readout. It removes derivative targets.
* **NoCues** masks disagreement and output energies from the auxiliary heads.
* **NoHistory**, **NoPosition**, **SimpleVote** test the last frame only,
  removal of explicit position features, and equal chart weights. An ordered
  array still conveys topology in NoPosition.

All runs reuse the training and validation tensors, paired draws, learning
rate grid, fixed update counts and elapsed time limits of the 34-method
study. Derivative supervision is counted in the measured training time.
The numerical tests check the minimizer for a known quadratic and sign
symmetry, including the no-history control.

A distinct stream of experiments measures the value of **new information**.
The retained components above cannot discriminate equal observed histories
with opposite hidden signs. See the [controlled pulse study](PULSES.md)
for conditions under which two further traces can remove this ambiguity.
