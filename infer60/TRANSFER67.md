# What can exterior validation identify?

[Design](RESERVE67.md) · [response](select67.py) · [measurement](probe67.py) · [tests](test_transfer67.py)

A single packet and a record of other measurements support different inferences. Even the **entire distribution** of packets does not identify an arbitrary hidden response. For example, draw an exterior field with a nonzero pattern $X$ and set the interior contrast to either $T X$ or $-T X$ in two worlds. The same exterior law supports both. Every prediction has average norm error at least $\mathbb E\|T X\|$ across those worlds by the triangle inequality. A construction on grid fields uses a source supported entirely in the missing square during the last frame. This example concerns an unrestricted class. Constrained simulators may rule out one or both worlds.

## A test without interior measurements

Let $Y$ be the centered time increment on sixteen sites. Let $A$ sample the purchased packet and $T$ take the target increment and remove its spatial mean. For a positive kernel $K$ on all locations, let $G=AKA^\top+\lambda I$ and $C=TKA^\top$. For linear prediction invariant to an unknown constant offset solve
$$
\min_{B\boldsymbol 1=0} \operatorname{tr}(TKT^\top -2BC^\top + BGB^\top).
$$
The unique solution is
$$
B=CG^{-1} - (CG^{-1}\boldsymbol 1)\frac{\boldsymbol 1^\top G^{-1}}{\boldsymbol 1^\top G^{-1}\boldsymbol 1}.
$$
This follows by completing the square in the $G$ inner product, or by differentiating each row with a scalar Lagrange multiplier. The same solution predicts a pair of temporal differences on one exterior face from all readings **outside** that face. Residuals of this second operator are observable. Predicting levels from a neighboring sensor at the same point, or randomly withholding a single time from an otherwise complete trace, can miss failure to propagate across an unmeasured distance. Withholding the entire face makes such a shortcut unavailable.

Each kernel acts on $(x,y,t)$ through the coordinates
$$
((x\cos\theta+y\sin\theta-vt)/\ell,\ (x\sin\theta-y\cos\theta)/(3\ell),\ 0.4t).
$$
A unit Gaussian kernel in these coordinates gives a positive semidefinite covariance for every angle, signed velocity and length. Use eight half-circle directions, three velocities and three lengths. Three isotropic alternatives account for dynamics with no preferred spatial direction. Use the same fixed diagonal noise of 0.0025. Interactions between velocity, spatial alignment and lag enter through a cross term in the squared distance. The temporal factor also allows changes that are not a rigid spatial translation.

The packet estimator learns how much to rely on each predicted **response vector**. It can assign mass to an H53 estimate, its initial prediction, a linear gradient or zero contrast. The errors across four sides, the reduction in predicted variance at the center and the disagreement among proposed responses inform separate decisions. Sign reversal preserves these diagnostics and reverses a nonzero signed prediction. Reliability training compares the realized error with that of the flat response on simulations. The second logistic loss is weighted by a clipped sum of error and signal amplitude. It estimates a clipped weighted ratio on the training distribution. Neither score is a coverage guarantee for a new physical system.

Even perfect prediction of every held-out face does not constrain an invisible interior source. Transfer to the center requires structure, for instance spatial homogeneity of an appropriate conditional law. Under the kernel model the trace above is the mean squared error of a restricted predictor. Under another law the four measured errors give **evidence of transfer failure**. Small errors alone cannot certify success.

## Resolving ambiguity between propagation laws

Condition throughout on a pilot. Let $J$ index a latent law, $Y$ denote the centered change, and $Z_a$ be a measurable linear sketch of a proposed purchase. Take finite second moments. Write $p_j$ for the conditional weights, $m_j,n_{ja}$ for the conditional means of $Y,Z_a$, and $C_{ja},V_{ja}$ for their conditional cross-covariance and the covariance of $Z_a$ given a law. For arbitrary weights and conditional distributions, total covariance gives
$$
C_a=\sum_j p_j C_{ja}+\operatorname{Cov}_p(m_j,n_{ja}),\quad
V_a=\sum_j p_j V_{ja}+\operatorname{Cov}_p(n_{ja}).
$$
Under squared RMS error the reduction from observing the sketch and using the best affine update is
$$
G_a=\operatorname{tr}(C_a V_a^\dagger C_a^\top)/16.
$$
Indeed the centered error of any competing update $L$ exceeds the minimum in expectation by
$\|(L-C_aV_a^\dagger)V_a^{1/2}\|_F^2/16$. If the covariance is singular then $C_a$ vanishes on its kernel, so the identity still holds. This quantity lower-bounds the gain for the best arbitrary estimator with the entire purchase and the same population moments. It is a lower bound relative to the **optimal pilot** under squared error. It need not lower-bound the gain of a restricted neural decoder scored under an unsquared norm.

**Reversal.** Let $J$ and $U$ be independent centered signs, $d$ a centered unit field, and $Y=(2J+U)d$. Reading $J$ gives no within-law variance reduction but has gain 4. Reading $U$ has within-law gain 1 and actual gain 1. Ignoring law uncertainty chooses the worse measurement. Conversely a measurement revealing a regime label independent of the desired response is worthless for this loss. Between-law and within-law terms can also cancel. For $Y=(J+U)d$ and $Z=J-U$, their cross-covariances are +1 and −1 along $d$. The conditional mean given $Z$ is zero, so neither component alone establishes positive realized value.

For each candidate use two normalized first spatial moments of the new final differences. They can be computed from the 48 optional values alone. Compute the moments **before** purchase using the kriging formula at the 27 pilot addresses, and form a mixture across the 75 kernels. The weights use a tempered contrast likelihood. The ratio of the plug-in affine gain to posterior energy enters the selector alongside six full-purchase reductions and the within-law calculation. The deployed selector estimates utility of the actual learned decoder with an unsquared loss using [source sublevel measures](THEORY65.md). All 48 values reach the reader. The moment approximation does not certify the selected action.
