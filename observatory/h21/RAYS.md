# Recoverability by radius, with an explicit gap

Use the RMS inner product and norm on the hidden increment $Y$. Let
$X$ be the acquired readings. Take expectations conditional on $X$.
A radius $r>0$ can depend on the readings. A forecast is $ru$, with
$\|u\|=1$. Define

$$
D_r=\sqrt{\|Y\|^2+r^2},\quad
h_r=Y/D_r,\quad c_r=r/(D_r+\|Y\|),\quad
H_r=E[h_r],\quad C_r=E[c_r].
$$

These are bounded random labels. Only $H_r$ is odd under a response
sign reversal. A relative phase or scale Gram matrix can be correct
under both signs, even when the signed forecast is entirely wrong.

## What can be guaranteed from these moments?

Put $v=2r\langle h_r,u\rangle/D_r$, which belongs to $[-1,1]$.
For the actual improvement in mean vector RMSE divided by the
forecast radius, rationalization gives the identity

$$
L_r(u)=E[(\|Y\|-\|Y-ru\|)/r]
=\langle H_r,u\rangle-C_r+
E\left[\frac{2r\langle h_r,u\rangle^2/D_r}
{(1+\sqrt{1-v})^2}\right].
$$

Define $M_r=E[(r/D_r) h_r h_r^*]$ with the same inner product. The
remainder lies between $(6-4\sqrt2)\langle u,M_ru\rangle$ and
$2\langle u,M_ru\rangle$. This follows by bounding the denominator
between 1 and $(1+\sqrt2)^2$. The remainder vanishes for orthogonal
responses. The lower and upper constants cannot be improved uniformly
since a deterministic parallel or antiparallel response of norm $r$
attains each endpoint.

For a linear subspace with orthogonal projector $P$, the best first
term is $\|PH_r\|-C_r$. Choose direction $PH_r/\|PH_r\|$ if nonzero.
This certifies positive improvement whenever the first term is
positive. Conversely no direction of this radius in that subspace can
improve if
$\|PH_r\|-C_r+2\|PM_rP\|_{\rm op}\le 0$.
An inconclusive interval does not imply recovery. Maximizing the
first bound across a finite set of radii and including zero requires
one norm per radius. Neither a holdout answer nor repeated optimization
of a hypothetical action is needed to do this.

As $r$ tends to zero, bounded convergence gives $H_r\to
E[1_{\|Y\|>0}Y/\|Y\|]$, $C_r\to P(Y=0)$, and $M_r\to0$.
Thus some positive radius passes the lower test if and only if a
forecast at some radius improves on zero, by convexity and the
[directional derivative criterion](../h18/THEORY.md). This part needs
arbitrarily small radii. A finite grid does not have that equivalence.
An error $\epsilon$ on $H_r$ in norm and $\delta$ on $C_r$ subtracts
at most $\epsilon+\delta$ from the **chosen direction's** first
bound, by Cauchy-Schwarz. For data-dependent radii the error bounds
must hold simultaneously. Fitting such moments on simulated data
does not certify them on an unrelated archive.

## A decision-specific value of information

For a *fixed* subspace and radius let $X'$ refine $X$ with a new
measurement. The tower property makes the gain in optimized first
bound (before clipping at zero)

$$
r(E[\|PE[h_r|X']\|\mid X]-\|PH_r\|).
$$

Consequently more information helps in expectation, with equality
precisely when the refined projected means point along the same
closed ray almost surely (including zero), or vanish when the prior
projected mean is zero. This follows from the equality case of the
Euclidean triangle inequality. Refining the forecast magnitude alone
need not help this criterion at a fixed radius. Including the zero
action and maximizing over a fixed menu of radii still gives a convex
function of the moments, hence a nonnegative value by Jensen. No claim
about achieved gain under approximate regressions follows. In
particular changes in second moments can raise the exact value without
an increase in the first bound.
