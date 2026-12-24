# Which uncertainty propagates through an unseen region?

**Scientific question.** Given the same 75 exterior measurements,
can one predict both a future change deep inside an unobserved region
and which parts of that prediction are likely to improve on zero?
H25 tried to transport a predicted state with input-dependent poles.
[An exact counterexample](../continuum25/IDENTITY.md) shows that those
poles need not be identified by any supervised output. H26 instead
fixes physical coordinates for a conditional distribution of *errors*.
Two separate tasks remain. We test propagation as a property of unseen
errors and also ask whether learning it helps recover the field itself.
Success on one cannot establish the other.

[Observed inputs](RESERVE.md) · [Network](observer.py) ·
[Innovation loss](oriented.py) · [Short-step operator](coincident.py) ·
[Independent tests](evidence.py) · [Decision rule](DECISION.md)

### 1. An anchored parameterization

For one observation $x$, let $m(x)$ predict 160 scalar changes. These
cover four intervals ending at indices $-1,0,1,2$, four transverse
positions and ten consecutive depths. Split the last coordinate into
two disjoint inward rays of length five. Work in a fixed orthonormal
basis $B$. Apply the four-point orthonormal DCT-II across transverse
positions. For each temporal block $u,v,s,w$ use

$$
\frac{u+v+s+w}{2},\quad \frac{u-v+s-w}{2},\quad
\frac{u-s}{\sqrt{2}},\quad \frac{v-w}{\sqrt{2}}.
$$

The final two coordinates are the real and imaginary parts of a
quadrature, with this particular sign convention. Define
$z=B(m-y)/g$ for a positive measured gain $g(x)$ and $h=(I-T)z$.
The first depth is a source. At depths 2 through 5 the available
parents are the previous two points on the same ray and the previous
depth in the reflected transverse band $3-b$. At depth 2 use depth 1
on the opposite ray for the missing second predecessor.

The input predicts two real gains for the first two temporal channels
and one complex gain for each quadrature link. Thus 384 coefficients
encode all 128 non-source equations. We use an unconstrained linear
output times .55 and link multipliers 1, .65 and .60. The quadrature
matrix is $[[a,-b],[b,a]]$. This construction has a complex phase
without a fitted phase origin. The DCT pairing couples the lowest
and highest bands, and the two middle bands. It is a specific
hypothesis about transfer across resolutions. It does not model every
cross-frequency interaction or test arbitrary grid refinement.

Let $D$ be positive diagonal with the two variances of each quadrature
tied. Use $D_i=s_i^2\exp(2.7\tanh(.46 l_i))$ with

$$s=.83(1.35,.84,.66,.66)^\top(1.18,1,.8,.58).$$

The row indexes time coordinates and the column indexes transverse
frequency. This profile and the bounded learned log variance prevent
a vanishing variance. The tie is needed for the quadrature covariance
to be invariant to a common rotation. The mean network has no such
constraint. In particular phase equivariance of the entire algorithm
does not follow.

### 2. Identifiability in the specified frame

For fixed $x$, $T$ is strictly lower by physical depth and $T^5=0$.
Consequently $L=I-T$ has determinant one and inverse
$I+T+T^2+T^3+T^4$. With independent centered Gaussian innovations the
proposed covariance of $z$ is $K=L^{-1}D L^{-\top}$. Computing a log
density needs no learned determinant or dense matrix factorization.

**Uniqueness given a law.** Fix $B$, $g$ and the ordering. In the
model class the lower triangular matrix $L^{-1}\sqrt{D}$ has positive
diagonal. It is the unique Cholesky factor of $K$. Its diagonal is
$\sqrt{D}$, so column normalization gives $L^{-1}$ and thereby $T$.
All distinct parent entries and complex coefficients follow. This
proof applies to the conditional distribution at an input with
positive-definite covariance. It does not identify parameters of a
neural network, cause or direction of physical transport. No generic
identification of this conditional law from a single realization is
possible without assumptions relating inputs.

**Misspecification.** Let $K_*$ denote the positive definite second
moment of $z$ for a frozen mean, possibly biased. Up to constants the
population Gaussian cost is
$\frac12\{\operatorname{tr}(K^{-1}K_*)+\log |K|\}$.
Subtract the value at $K_*$ and diagonalize
$K^{-1/2}K_*K^{-1/2}$. The result is
$\frac12\sum_j(\lambda_j-\log\lambda_j-1)\ge 0$, with equality exactly
when $K=K_*$. For an unrestricted mean the corresponding optimum is
the conditional expectation, assuming finite second moments. For a
fixed mean and fixed positive row weights each allowed row solves
weighted regression on the parent errors, with the complex row pair
solved jointly. Positive definite parent moments give a unique linear
projection within the tied class, and a positive coefficient penalty
also makes the quadratic problem strictly convex for deficient data.
This rowwise result does not license a joint uniqueness claim for
arbitrary neural parameterizations, simultaneous variance fitting,
or the composite loss below.

**Testable phase.** In a single complex conditional link put $q=$
parent, $r=$ child and use equal variance on both quadratures. When
$E|q|^2>0$, minimizing $E|r-cq|^2$ gives
$c=E[r\bar q]/E|q|^2$. Restriction to a real coefficient increases
the squared error by $(\Im E[r\bar q])^2/E|q|^2$. With multiple links,
residualize against other freely fitted complex columns first, in
the same weighted inner product. The formula then compares one
restricted link with a full one. Restricting all links at once or
using ridge changes the comparison. Exactly zero conditional imaginary
part leaves no benefit for an extra phase parameter. A similar
projection bound for a new transverse column has numerator
$|E[r\bar q]|^2$ in residual coordinates. These are statements about
error structure. A benefit for the accuracy of $m$ requires a separate
empirical result. In the population with an unrestricted correctly
fitted conditional mean, reweighting the likelihood alone cannot
reduce its squared error further.

### 3. Co-temporal learning when the sampling interval changes

The inverse map need not have the same units if a new system reports
at a different rate. A constant prediction of the source-scale change
can fail arbitrarily badly in **relative** error as the interval
shrinks. Inferring the true dimensional time from one unlabeled
trajectory would itself require extra physical information.

Use the 16 sites present at the four most recent complete time levels
$0,-1,-k,-h$, with $(k,h)=(2,3)$ or $(4,8)$. These are index units,
not known physical times. Let $q,p,r$ be the respective newer-minus-older
first differences divided by index gaps. Put $u=(q-p)/k$,
$w=(p-r)/(h-1)$, $A$ the mean of the three RMS norms of $q,p,r$
floored at $10^{-12}$, $V$ the within-snapshot standard deviation at
index zero plus .001. With the same RMS norm throughout, use

$$J=\left(\frac{\|u\|+\|w\|}{V}\right)^2
           \frac{6\|u-w\|}{h A},\quad
b=\min(1,J/c^6),\quad t=b^2(3-2b).$$

The cutoffs are .417 for the shorter and .42 for the longer layout.
A common trajectory sampled every $\delta$ physical units with three
bounded derivatives has $q,p,r=O(\delta)$,
$u,w=O(\delta^2)$ and $u-w=O(\delta^3)$. At nondegenerate sites
$A$ has order $\delta$ above its floor, giving $J=O(\delta^6)$.
This is a regime indicator. Equal $J$ does not imply equal physical
time or mechanism. Noise and irregular sampling can reduce the
effective order. Unequal intervals in the Square archive are retained.

From all co-located values at times $0,-1$ (16 or 20 instruments),
compute the spatial vector of differences $d$ and its RMS $v$.
Center the midpoint level by half a smooth polarity score and divide
by its spatial standard deviation plus .003. Concatenate $d/v$ with
this spatial pattern, accounting for reflection, and call the result
$a$. The denominator in $d/v$ is floored at $10^{-10}$. The local
features are

$$v \left[a,2.5\tanh(aU)\odot\tanh(aV_1)\right].$$

Use 512 pairs of fixed random directions from a standard Gaussian
scaled by inverse square root of the input dimension. Independent
projections onto level and velocity need not have the same sign.
The product can represent interactions that survive a global sign
flip. The ridge readout for an interval $[-1,0]$ is trained on the
**same interval** in both exterior and interior, using the source
strips. The deployment objective is $[1,2]$. Match the spatial
extension of a measured motion and take its first-order continuation.
The solver works on 2,048 uniformly indexed groups of eight
quartets per family, with four orientations. Ridge is .03 times
the mean diagonal of the Gram matrix. Two solutions for waves pooled
and for plumes are blended by the source level cue. One complete
registered fit, including this initialization, is inside the clock.

Given restored local output $s(x)$ repeated across time, the final
forecast is $p=t m+(1-t)\,0.55s$. All internal changes have the same
factor of 40 for numerical conditioning. Division removes it at export.
For bounded inputs the coefficients of a fixed fitted map are finite
and $s=O(v)$. Hence the forecast vanishes on a stationary trace and
has order $O(\delta)$ in the smooth short-interval regime above.
This does not give small relative error. If a continuously evolving
trajectory has exterior derivative $a$ and interior derivative $b$,
and the learned homogeneous limit predicts $\hat b$, then the
squared error is $\delta^2\|\hat b-b\|^2+o(\delta^2)$. To improve on
the zero change in leading order one still needs
$2\langle b,\hat b\rangle>\|\hat b\|^2$.
A hidden wave with zero boundary motion throughout the history can
violate this condition. A familiar solver or more fitting steps
cannot create missing information.

### 4. Decision probability and errors on held-out files

Let $P$ select the center, or one of its four quadrants, and
$a=P^\top Pp$. The strict action event is
$2 a^\top y>\|a\|^2$. Under a conditional Gaussian model with mean
$p$, define $\gamma=t g+(1-t)40\,\mathrm{RMS}(q)$.
The conditional probability for nonzero $a$ is

$$
 \Phi\!\left(\frac{\|a\|^2}
 {2\gamma\|\sqrt D L^{-\top}Ba\|}\right).
$$

Use zero probability if $a=0$ and a numerical floor on projected
variance. The adjoint uses four backward substitutions through the
ordered links. The Gaussian model is fitted for errors at $m$, not
the mixed $p$. The substitution of a new mean and gain is a transfer
hypothesis. A Gaussian centered at the deployed action cannot assign
success probability below one half to a nonzero action. Biased
forecasts can be systematically worse than that. We therefore also
score source-only logistic estimates with and without the five
Gaussian scores. Calibration in a novel system is not guaranteed.

For *unchanged* fitted means and scales, compare the conditional
log score after zeroing imaginary links, zeroing cross-band links,
removing all transfer, conjugating the complex gains, or exchanging
the parent faces. These interventions have no refit. The score is
one half the mean of $h_i^2/D_i+\log D_i$, dropping common Jacobian
and normalization terms. The deep score at depths 4 and 5 uses the
true errors at shallower depths only in the held-out **density
evaluation**. No such value enters an action or a success estimate.
The recorded $T,D,g,\gamma,t$ support an independent reconstruction
of all four Gaussian forecasts from the saved fields.

### 5. Training and prior work

The observation descriptor starts from the four masked orientations of
[Orbit](../continuum25/orbit.py). It has 84 slots, 84 linearly
whitened coordinates, 84 availability bits and four scalar descriptors.
Add two 84-dimensional projections from [the quartet bank](projected.py).
One whitens total power, the other emphasizes the share due to
within-start motion. Each bank uses a smooth transfer of its eigenvalues
rather than an indexed eigenvector or a discrete cutoff. Use the smooth
level cue to mix the two banks. A shared residual network takes 424
coordinates, restores each output orientation in the physical frame
and averages four predictions. The conditional covariance head uses
the original orientation only. An auxiliary confidence head observes
detached features and estimated uncertainty. Its target is strict
improvement for $p$, plus a log-error target and signed decisions.

The objective combines a smoothed central RMSE, .19 strip MSE,
.13 per-view smoothed RMSE, .033 common-mode loss and .36 normalized
signed loss (78% all three signs, 22% extra on the first). Each
normalized loss uses empirical per-family energies in each minibatch
with denominator floors, plus .18 full-strip relative energy. A
coefficient of .43 multiplies twice the variable part of the mean
Gaussian cost plus .045 mean squared pre-link coefficients. Event
terms are .14 binary cross entropy, .035 smooth log-error loss and
.044 signed success cross entropy. The combined objective is a
surrogate. In particular the [exchange derivation](DERIVATION.md)
explains a conflict between optimal fields and optimal effects.
The final model uses direct contrast pressure and has no guarantee
of attaining either optimum. The covariance task influences $m$
through shared parameters and a residual loss. Its fitted edges
do not form an autoregressive path for the mean.

The statistical building blocks have strong precedents.
[Pourahmadi (1999)](https://doi.org/10.1093/biomet/86.3.677)
gives the regression interpretation of modified Cholesky factors.
[Katzfuss and Guinness (2021)](https://doi.org/10.1214/19-STS755)
systematize sparse ordered conditionals for Gaussian processes.
[Dorta et al. (2018)](https://openaccess.thecvf.com/content_cvpr_2018/papers/Dorta_Structured_Uncertainty_Prediction_CVPR_2018_paper.pdf)
learn structured uncertainty in image reconstruction.
[Senseiver](https://www.nature.com/articles/s42256-023-00746-x)
and [SHRED](https://arxiv.org/abs/2301.12011) motivate specific
sparse sensing comparators. [Cascaded Sensing](https://arxiv.org/abs/2512.01572)
studies structured ambiguity at different spatial scales.
[Zhou et al.](https://arxiv.org/abs/2609.06135) compare phase accuracy
and variability of deterministic and probabilistic field reconstruction.
We have no direct score comparison to those papers' published results.

The specific hypothesis here is that in a *fixed observed frame*
complex links between depths and coupled transverse scales explain
uncertainty about recoverable changes at unobserved locations.
This leads to refutable predictions for the joint score, decisions
and field separately. It also separates recovery at the measured
interval from extrapolation to another interval when the cadence is
unavailable. Neither a new factorization theorem nor universal recovery
of an unknown physical law is claimed.
