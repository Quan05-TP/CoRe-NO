# Conditional risk of signed propagation

[Implementation](balance.py) · [Tests](tests_balance.py) ·
[Complementary quadrature](curvature.py) · [Numerical checks](tests_curvature.py).

## Learn the conditional loss surface on a physical plane

Condition on a 75-reading trace X. A common decoder gives a signed
central increment A and a positive scale s. Use spatial RMS geometry.
Split A into its constant component and its centered detail. Let the two
orthonormal directions be columns of U, with a deterministic signed
constant and a balanced half-grid contrast as fallbacks. They can be
different for every X. No evaluation label sets the axes. For a hidden
outcome Y define $b=U^*Y/s$ and $d=\|Y-UU^*Y\|/s$. For a candidate
$r\in\mathbb R^2$ the conditional difference of the two RMSE risks,
divided by s, is exactly

$$
F_X(r)=E[\sqrt{\|r-b\|^2+d^2}-\sqrt{\|b\|^2+d^2}\mid X].
$$

The square root covers **both** propagation components and the
unresolved remainder. This follows by orthogonality. Large residual
motion lowers the force exerted by that example far from the plane.
The same calculation works in any selected subspace. A unique
identification of the law of Y is unnecessary. A forecast in the plane
can improve on zero at some scale if and only if

$$
\left\|E[1_{\|Y\|>0}U^*Y/\|Y\|\mid X]\right\|>P(Y=0\mid X).
$$

Differentiate in every direction from the origin, using the bound
$\|r\|$ on the cost difference to exchange expectation and derivative.
Convexity makes the criterion necessary and sufficient. It says
nothing about the size of a useful change.

For any X approximate F by an eight-atom weighted sum of the same
functions with free plane locations, positive distances and softmax
weights. Train by regression of both the differences and the two
components of their gradients on an action grid. Squared error elicits
the corresponding conditional means at those probes. At coincidences
use the zero subgradient. Use a small distance floor in code. The
network fitting the risk sees the detached state and detached carrier,
so its gradients cannot redefine the directions or decrease risk by
changing the units. The carrier itself is evolving during training.
There is no assumption of iid errors conditional on its training states.

With a fixed estimated potential, iterate

$$
r'=\frac{\sum_j w_j b_j/\sqrt{\|r-b_j\|^2+d_j^2}}
          {\sum_j w_j/\sqrt{\|r-b_j\|^2+d_j^2}}.
$$

By concavity of the square root in squared length, its tangent gives
a touching quadratic majorant minimized by this update. Thus each
iteration weakly decreases estimated risk. Take six steps starting
from the raw coordinates. Evaluate zero, raw and adjusted risk,
and select the lowest estimate. Finite training or shift may make
this **worse on real observations**. With uniform estimation error e
on a set containing those three points, regret vs the better of raw
and zero is at most 2e in normalized units. Both potentials are
1-Lipschitz, so an e bound on a δ-net extends to e+2δ on the
covered region. No interpolation statement follows outside that region.

Training combines two actions of the observed scalar trace, eight
orientations and four sign-adjusted views. The exterior statistics
determine a distribution p over four latent coordinates. Before the
linear output we actually form $h\otimes\sqrt p$. The inner product
of these features between two examples is $\langle h,h'\rangle$
times $\sum_j\sqrt{p_jp'_j}$. This identity is for fixed embeddings
in the output layer before bias and view averaging. It does not say
the entire network has this training kernel. [Sector](sector.py)
uses feature modulation within a fixed width and does not have this
identity in general.

## Bounded moments for the benefit of an action

A separate simulation calibration estimates usefulness of each given
action, including the signed scale changes. Take X as given, let
the nonzero action be $ru$, $r>0$, $\|u\|=1$, and put
$t=\|Y\|$, $D=\sqrt{r^2+t^2}$, $h=\langle u,Y\rangle/D$,
$Z=2rh/D$ and $q=hZ$. The exact single-outcome improvement divided
by r is

$$
h-r/(D+t)+q\,\phi(Z),\qquad
\phi(z)=(1+\sqrt{1-z})^{-2}.
$$

This is the rationalization in [H21](../h21/RAYS.md).
Here $|Z|\le1$ and $0\le q\le 4/\sqrt{27}$ since
$q\le2rt^2/(r^2+t^2)^{3/2}$. Unlike norm-weighted statistics,
the targets have uniform bounds even for very small r.
Fit the conditional mean of the first two terms and the expectations
of $q,qZ,qZ^2$. When $E q>0$, the two ratios give mean and second
moment under an alternative measure tilted by q. For zero mass the
correction vanishes. The challenge is estimating these statistics from
the small trace. This is a decision-specific reduction.

All three derivatives of φ on the open interval are positive. This
follows by differentiating powers of $(1-z)^{-1/2}$ and
$(1+\sqrt{1-z})^{-1}$, which form only positive products under the
derivative. Thus the [two moment endpoints](DECISIONS.md) switch
roles for this function. Use the left endpoint for a lower bound
and the right endpoint for an upper bound by quadratic Hermite
interpolation with a double interior node. Approximate the square
root by $\sqrt{1+\epsilon-z}$ then pass to the limit at the
singular endpoint. Constants, then Jensen and secant, then the
two-node bounds give nested intervals. Equality for two-atom laws
in the relaxed problem need not imply a realizable physical
posterior after undoing the q tilt.

The calibration regressions on simulated trajectories are **estimates**.
Project their predictions to admissible scalar moments. The resulting
intervals on a shifted population are neither confidence intervals nor
prediction intervals for individual trajectories. Evaluate them using
decision loss, calibration error, frequency of improvements, and risk
including every withheld update. Never grant a win by removing
difficult cases.
