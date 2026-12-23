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


## Matched historical intervention

Use the same reduced 16-source training setup as [the sector study](SHARE.md).
Each row here is **one** selected Balance fit. Recompute the raw, restricted
and unrestricted actions from exactly the same weights and observations at
test time. Every number is a percentage reduction in mean central RMSE
from predicting zero. The separate training runs in
[long](scale22long.json) and [short](scale22short.json) also include a
NoForce rule whose simulation checkpoint choice can be different.

|Layout|Action|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---|---:|---:|---:|---:|---:|---:|
|Long|Carrier|15.77|23.80|.82|−1.35|17.83|11.65|
|Long|Ray|15.38|23.62|.72|−1.53|18.66|11.70|
|Long|Coordinate minima|15.59|24.01|.71|−1.56|18.70|11.72|
|Long|Plane|15.59|24.02|.71|−1.56|18.70|11.73|
|Short|Carrier|14.16|20.81|.34|−.53|15.15|13.37|
|Short|Ray|13.90|20.39|.31|−.69|14.69|13.03|
|Short|Coordinate minima|14.06|20.63|.31|−.66|14.84|13.10|
|Short|Plane|14.07|20.62|.31|−.66|14.84|13.09|

The plane loses to its own carrier on all six short tasks. It improves
three long tasks. Coupled and coordinate actions give nearly identical
average gains here. Replacing the learned parity mixture by the default
layout symmetry drops the long Ocean gain from 18.70 to 10.40. Tying
the sharing weights drops Layer and Gauss to 12.69 and 22.42. These
single-seed training interventions suggest that the underlying
representation matters. The monotone solver alone has weak evidence.

[Sign diagnostic](offset.py) on [historical data](offset.json) uses
the old strata and bumps simulators to learn a single positive
multiplier of the trace SD. No time order, orientation or spatial
variation is needed. With the corresponding simulator chosen by
the experimenter, long Gauss reaches 15.37 and Layer 4.70.
86.7% and 72.7% of their central means are positive respectively.
A hindsight oracle that can emit any nonnegative constant per field
achieves 26.70 and 14.13. This is an upper bound on this diagnostic
class. It has label access and does not compete. Include the signed
level, detail and joint error decomposition of each fitted field
when interpreting improvement.

~~~sh
python -Bm observatory.h22.offset SIM offset.json
python -Bm observatory.h22.broad SIM BLOCKS long.jsonl Twelve Balance,NoForce,NoParity,NoAffinity,BalanceRaw,DirectForce,NoBalance 2304 929419
python -Bm observatory.h22.broad SIM BLOCKS short.jsonl Thermal1Now Balance,NoForce,NoParity,NoAffinity,BalanceRaw,DirectForce,NoBalance 2304 929419
~~~

## Which action helped historically?

[Raw records for long](scale22long.json) and [short](scale22short.json).
Same [16-population screen](SHARE.md), seed 929419. Each row
below changes the decision **while holding the fitted representation
and its checkpoint fixed**. Compare the response fields inside the
Balance record. Retraining NoForce also affects checkpoint selection.
Columns give reductions of mean central vector RMSE vs zero in percent.

|Layout|Final decision|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---|---:|---:|---:|---:|---:|---:|
|Long|Carrier|15.77|23.80|.82|−1.35|17.83|11.65|
|Long|Common force|15.38|23.62|.72|−1.54|18.66|11.70|
|Long|Separate force|15.59|24.02|.71|−1.56|18.70|11.72|
|Long|Joint force|15.59|24.02|.71|−1.56|18.70|11.73|
|Short|Carrier|14.16|20.81|.34|−.53|15.15|13.37|
|Short|Common force|13.90|20.39|.31|−.69|14.69|13.03|
|Short|Separate force|14.06|20.63|.31|−.66|14.83|13.10|
|Short|Joint force|14.07|20.62|.31|−.66|14.84|13.09|

The gains on long Gauss and Ocean coexist with a loss on every short
task. In particular joint decisions hardly differ from two coordinate
updates. The theoretical guarantee on the **estimated** potential
does not establish any gain on these real data. On long histories
retraining without channel affinity drops Layer from 15.59 to 12.69.
Fixing the symmetry by layout drops Ocean from 18.70 to 10.40.
One seed is insufficient for a stable ranking.

### Shortcut check

On the older Gauss sample, 111 of 128 true center means are positive.
Taking 0.07231 times the standard deviation of the 75 readings at
**every** center pixel, with the multiplier fit solely on the bumps
simulator, gives 15.37% gain. A positive constant with no measurements
gives 11.27%. Using the actual positive part of each hidden mean gives
26.70%, a diagnostic requiring the answers. The latter is the best
possible nonnegative constant field per sample under this loss.
The first calculation depends on the layout but needs no phase or time
order. Even large RMSE reductions compared with zero do not settle
recovery of signed dynamics. [Code](offset.py) · [Raw results](offset.json).

~~~sh
python -Bm observatory.h22.offset SIM offset.json
python -Bm observatory.h22.broad SIM BLOCKS long.jsonl Twelve Balance,NoForce,NoParity,NoAffinity,BalanceRaw,DirectForce,NoBalance 2304 929419
python -Bm observatory.h22.broad SIM BLOCKS short.jsonl Thermal1Now Balance,NoForce,NoParity,NoAffinity,BalanceRaw,DirectForce,NoBalance 2304 929419
~~~
