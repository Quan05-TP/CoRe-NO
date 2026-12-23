# A recoverable field can have no recoverable pixels

[Algorithm](separation.py) · [Tests](tests_separation.py) · [Six experiments](separation.json)

The same nonzero histories and four compatible propagation laws as
[the scalar test](INTERVALS.md) yield a sharper result on the full
4 × 4 center. This section assumes exact linear operators and a
Euclidean norm bound on their coefficients. It makes no statistical
coverage assertion for the separate public benchmark.

For each law $j$ let $G_j=A_j^\dagger$, $N_j=I-G_j A_j$ and let
$H_j$ give the sixteen future increments in physical coordinates.
After the observations $x$ the possible responses are the union of
ellipsoids

$$
{\cal Y}=\bigcup_j\{c_j+r_j F_j v:\|v\|\le 1\},
\qquad c_j=H_jG_jx,\quad r_j=\sqrt{1-\|G_jx\|^2},\quad
F_j F_j^\top=H_jN_j H_j^\top.
$$

Here all four laws pass the range and energy conditions. Omit
infeasible laws in general. Each ellipsoid is exact by taking the
thin SVD of $H_jN_j$.

## The optimal simultaneous improvement

Let $p$ be the nearest point to zero in the convex hull of
$\mathcal Y$. For any deterministic action $a$ the worst reduction in
the sum of squared errors over zero is

$$
g(a)=\min_{y\in\mathcal Y}\{\|y\|^2-\|y-a\|^2\}
=2\min_j\{a^\top c_j-r_j\|F_j^\top a\|\}-\|a\|^2.
$$

The minimum of a linear functional does not change under convexification.
Evaluating it at $p$ gives $g(a)\le \|p\|^2-\|p-a\|^2$.
The derivative of $\|p+t(y-p)\|^2$ at $0^+$ is nonnegative by
minimality, so $p^\top y\ge\|p\|^2$ for all $y$. Consequently

$$
g(p)=\|p\|^2,\qquad \sup_a g(a)=\operatorname{dist}^2(0,\operatorname{conv}\mathcal Y).
$$

A strictly improving action exists exactly when zero is outside this
convex hull. Strict improvement on every compatible vector also implies
strict RMSE improvement on each vector. The gain formula itself is in
**squared error**. Divide by 16 for the mean. A deterministic point in
the convex hull need not belong to any one ellipsoid. This theorem
establishes when a decision is possible, without recovering the law
or making that decision a unique physical trajectory.

For example, take two unit disks centered at (3,0) and (0,3).
Each coordinate interval includes both signs. The unique optimal
joint action is $(1.5-1/\sqrt{2})(1,1)$, with strict gain on both
disks. For comparison a pointwise policy that requires uniform gain
at each individual cell must output zero on both coordinates.

## Computation and checks

Write $p=\sum_j(w_j c_j+r_jF_j u_j)$ with
$\sum_j w_j=1,\ \|u_j\|\le w_j$. These are exactly the convex
combinations of points in the ellipsoids. Solve the minimum-norm
problem using second-order cones. Restore feasible weights and
displacements in floating point. A feasible point $q$ provides the
upper bound $\|q\|^2$. Direct evaluation of $\max(0,g(q))$ gives
a lower bound. Tests also construct the worst modal amplitudes in
the original uncompressed space and verify the measured histories,
energy, target values and scalar bounds.

We compare with a per-pixel safe action and an action restricted to the
constant spatial mode. Use the optimal interval action for each.
Entries are counts out of 256 with certified MSE reduction above
$10^{-8} L$, where $L=\max_j\|H_j\|_2^2/16$ is the largest possible
pre-observation target MSE. The last column is the mean of the joint
lower bound divided by $L$, as a percent.

|Layout|Family|Step|Per pixel|Constant|Joint|Mean bound / L|
|---|---|---:|---:|---:|---:|---:|
|Twelve|Wave|1|0|0|0|0%|
|Twelve|Thermal|.0200|0|2|240|.01874%|
|Twelve|Thermal|.0125|0|0|236|.01557%|
|Thermal1Now|Wave|1|0|0|0|0%|
|Thermal1Now|Thermal|.0200|29|22|253|.02547%|
|Thermal1Now|Thermal|.0125|52|7|256|.07071%|

Every case is either above the threshold by its lower bound or at
or below it by its upper bound. Maximum gap relative to $L$ is
$7.16\times10^{-10}$. These are numerical checks, without interval
arithmetic. The counts at threshold can change with normalization,
history sampling and the law set. Many gains are tiny. In particular,
the median lower bound on the long thermal plan is below
$6\times 10^{-7}L$. This calculation cannot explain a large measured
benchmark improvement by itself.

## Testing learned decisions

Freeze raw fields and learned actions of the [specified subset](separation.py)
before joining any evaluation outcomes. The models have access to
the 75 exterior scalars as float32, while the oracle evaluates all
responses consistent with the generating double precision history.
No exact candidate law is given to the reader. For each action
test the lower support directly. Also allow an oracle nonnegative
rescaling of the *same* direction. Write $s=\min_{y\in\mathcal Y}a^\top y$.
The best possible along-ray sum gain is
$\max(s,0)^2/\|a\|^2$ for a nonzero action, zero otherwise.
Low along-ray gain means changing the final amplitude is insufficient
in this class, even with knowledge of the compatible laws.
This identifies two diagnostics to test separately from scalar calibration.

Use Clarabel 0.11.1 and SciPy for the reference optimization. The frozen
forecast and along-ray diagnostics require no conic solver.

~~~sh
python -Bm observatory.h19.separation bounds.json
python -Bm unittest observatory.h19.tests_separation
~~~


## Learned finite candidate fields

[Shelter](shelter.py) estimates four possible trajectories $q_j$
and masses $w_j$ by the [path distribution model](scenarios.py).
A predictor of $\alpha(x)\in[.10,.90]$ determines how much mass an
adversary can place on one trajectory. Let $\mu=\sum_j w_j q_j$ on the
16 central sites. Use the convex hull of the four vertices
$(1-\alpha)\mu+\alpha q_j$. All hidden positions share the same
trajectory weights and final scaling. This ties the choice of field
direction to one decision across the patch.

Use five Frank–Wolfe steps with exact line search on the 4 × 4 Gram
matrix. Stop gradients through the five optimizing weights, allowing
gradients through the four predicted fields, initial probabilities
and contamination. Rescale the approximate solution to maximize
worst improvement on its own ray. By the along-ray argument above
this last step alone gives nonnegative worst gain on this estimated
hull, including for a suboptimal optimizer. This computational
property makes no assertion about membership of the actual response.

Test that distinction on simulated and public data. Record the gain
lower bound on the estimated hull and the realized gain on each
signed response. A smaller realized value disproves membership of
the response in this hull up to numerical tolerance. A larger value
does not establish membership. The violation frequency is a lower
bound on how often the set fails, conditional on exact computation.
Use the same action and readings in this comparison. A separate
control uses the posterior mean direction followed by the identical
scale correction. Other controls keep the contamination fixed, use
the entire hull, or use the mean directly.


## How much sensor error admits a stationary center?

The previous result assumes exact readings. Here permit additive
errors on **all** 75 components with Euclidean norm at most
$\epsilon\|x\|_2$. A compatible zero response precludes any strict
uniform improvement over Hold. The smallest such noise level for a
single law is

$$
\delta_j=\min_{\|b\|\le1,\ H_j b=0}\|A_j b-x\|/\|x\|.
$$

Take the minimum over laws. This is an upper bound on the noise
required to destroy strict improvement, because a mixture of responses
can also have a convex hull containing zero. A nonzero minimum does
not prove recovery. Let $Z$ span the null space of $H_j$ orthonormally.
Use the thin SVD $A_j Z=U S V^\top$. The optimum has coordinates
$S(S^2+\lambda I)^{-1}U^\top x$ on the nonzero singular directions.
Choose $\lambda=0$ if the coordinates fit inside the ball. Otherwise
bisect to unit norm. This follows from the normal equations of the
convex constrained least squares problem. An independent lower bound
on the unnormalized distance is $n^\top x-\|Z^\top A_j^\top n\|$ for
any unit vector $n$. The residual direction gives equality at positive
distance. [Tests](tests_null_response.py) use the unreduced matrices.

[Counts](null_response.json) with a feasible zero increment across all
16 cells for at least one law. Same 256 histories per row, relative
tolerances in the column headers. This asks about *possible* error,
without assuming that any particular noise process generates it.

|History|Family|Step|Median distance|0.001%|0.1%|1%|5%|
|---|---|---:|---:|---:|---:|---:|---:|
|Twelve|Wave|1|< 1e-12|256|256|256|256|
|Twelve|Thermal|.0200|.5691%|4|44|168|250|
|Twelve|Thermal|.0125|.1725%|15|100|215|256|
|Thermal1Now|Wave|1|< 1e-12|256|256|256|256|
|Thermal1Now|Thermal|.0200|.2226%|0|46|254|256|
|Thermal1Now|Thermal|.0125|.4191%|0|9|230|256|

In both wave panels a **single admissible trajectory** already
explains each history with a stationary center to numerical precision.
Under one percent perturbations even the two best exact-history
thermal settings usually admit zero. This limits extrapolation of
the noiseless result to real instruments. It does not preclude
average predictive gain on a particular population.

~~~sh
python -Bm observatory.h19.null_response distances.json
~~~
