# Which scalar moments suffice to decide whether to update a whole field?

Condition on exactly the deployed measurements. Write the d-cell response
in Euclidean coordinates as $Y=Y_{\rm physical}/\sqrt{d}$, so Euclidean
length equals spatial RMS. The action $ru$ has $r>0$, $\|u\|=1$.
The objective is improvement over the zero update in **mean vector
RMSE**, with the mean taken over compatible responses.

This section uses an assumed conditional distribution. It does not
require identification of individual physical parameters. All positive and
negative guarantees below require the correct expectations. An empirical
failure experiment follows in [RESULTS](EXPERIMENT.md).

## A common matrix for all directions

Let $D=\sqrt{\|Y\|^2+r^2}$, $W=E D$, $b=E\|Y\|$ and
$v=2rY/D^2$. Then $\|v\|\le1$. Reweight the conditional law by $D/W$.
Under this law write $h=E_*v$, $M=E_*vv^\top$. Then

$$
L_r(u)=b-W E_*\sqrt{1-u^\top v}.
$$

The scalar $Z=u^\top v$ has support $[-1,1]$ and moments
$m=u^\top h$, $s=u^\top M u$. Unlike treating scale bands
independently, the off-diagonal entries of M preserve joint
cancellations. For a subspace with orthonormal basis Q replace
$(h,M)$ by $(Q^\top h,Q^\top M Q)$ and leave $(b,W)$ unchanged.
All projections use the entire response inside the norm.

## Two exact extremizers for a scalar direction

For $f(z)=\sqrt{1-z}$ and given scalar moments the smallest
$E_* f(Z)$ is attained on $\{(m-s)/(1-m),1\}$. The largest is
attained on $\{-1,(s+m)/(1+m)\}$. Use the probability on each
interior node that gives mean m. Interpret constant distributions
by continuity. Both laws match s and put nonnegative masses on the
support for $m^2\le s\le1$.

Proof. Interpolate f with a quadratic at an endpoint e and doubly
at the other node a (match value and derivative at a). The remainder
has the sign of $f'''(\xi)(z-e)(z-a)^2$ with $f'''<0$. The formula
at e=1 follows by first replacing 1 under the root by $1+\epsilon$
and then passing to the limit. Integrate the inequality and observe
that the two-point law is exact on those nodes. Thus each bound is
sharp for the scalar moment problem. This is a two-node instance of
the [Radau construction](https://mathworld.wolfram.com/RadauQuadrature.html).
It need not be sharp for a simultaneous matrix constraint, an energy
constraint on modal coefficients, or the special reweighting above.

The resulting lower and upper bounds on gain are respectively

$$
b-W\left[\sqrt2-\frac{1+m}{\sqrt2+\sqrt{(1-s)/(1+m)}}\right]
\quad\text{and}\quad
b-W\sqrt{\frac{(1-m)^3}{1-2m+s}}.
$$

For the lower expression, the interior node is $(s+m)/(1+m)$.
The two scalar bounds dominate the quadratic bounds in
[H21](../h21/RAYS.md) at the same exact moments. Indeed the previous
pointwise inequalities hold for every feasible scalar distribution.
These are bounds on the change in risk, not on individual truth or on
the probability of winning.

## Can we certify absence of improvement at a scale?

Set $a=(b/W)^2$. When $m<1$, even the most favorable gain above is
nonpositive if $a(1-2m+s)-(1-m)^3\le0$. A strictly negative upper
bound on this expression **over all unit u** also excludes the
degeneracy $m=s=1$, and is sufficient to answer no at radius r.
Use the tangent of the concave function $-(1-m)^3$ at t. This
majorizes the expression by

$$
a\ u^\top M u + (3(1-t)^2-2a)\ h^\top u
   + a -(1-t)^3 -3t(1-t)^2 .
$$

The [solver](sphere.py) maximizes the quadratic on the sphere. In the
eigenbasis let the nonconstant part be $u^\top A u +2c^\top u$.
For any $\lambda>\lambda_{\max}(A)$ completing the square gives upper
bound $\lambda+c^\top(\lambda I-A)^{-1}c$. Bisection tries to make the
stationary point have unit norm, completing along a maximal eigenspace
if necessary. See the [classical trust region problem](https://people.maths.ox.ac.uk/nakatsukasa/preprints/TRSrev2.pdf).
The bound is valid for every tangent tried even without convergence.
A positive upper bound gives no conclusion. The numerical code uses
float64 with a conservative reporting tolerance, not certified
interval arithmetic. Finite radii do not exclude infinitesimal gains.

## An exact all-radii criterion with uncertain law frequencies

Let j index any finite collection of conditional distributions. Allow
unknown weights on that collection. Define

$$
g_j=E_j[1_{Y\ne0}Y/\|Y\|],\qquad p_j=P_j(Y=0).
$$

There is one nonzero action in a subspace with strictly positive
improvement in expectation **under every law** exactly when

$$
\max_{\|u\|\le1}\min_j(u^\top Q^\top g_j-p_j)
=\min_{\lambda\in\Delta}\left\|\sum_j\lambda_j Q^\top g_j\right\|
 -\sum_j\lambda_jp_j>0 .
$$

The rightmost minimization applies to the entire difference.
To see this, bounded convergence gives the right directional derivative
of gain at zero. A positive derivative works at a sufficiently small
common step for a finite family. Concavity along each ray proves the
converse. Maximization over a unit ball suffices since the atom
penalties are nonnegative. The equality follows by bilinear minimax
on two compact convex sets. There is no requirement that the optimal
step size match across instruments. A maximizing step at one trace
may fail on another. Testing individual coordinates is not sufficient.

[Primal and dual witnesses](minimax.py) are independent of optimization
convergence. At finite r a similar linear program with a second-order
norm uses $g_j=E_j[Y/D]$ and $p_j=E_j[r/(D+\|Y\|)]$ to choose a
direction. Score directions with the two-moment bounds in each law,
then maximize the minimum lower gain across the proposed radii and
directions including Hold. These choices can be conservative. All
certificates apply to the specified laws only. They are distinct
from the earlier [worst individual response in squared error](../h19/SEPARATION.md).

[Implementation](radau.py) · [Extremal tests](tests_radau.py) ·
[Negative certificates](tests_sphere.py) · [Joint tests](tests_minimax.py)
