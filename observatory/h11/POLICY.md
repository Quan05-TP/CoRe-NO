# H11 active retrieval of five-frame station histories

## Measurement budget

Each deployment receives 50 scalar readings from the same ten exterior
stations at times −4 through 0. It requests five more complete station
histories, giving 25 additional readings. These are archived measurements.
The deployment assumes that all candidate stations buffer their histories
and that the scarce resource is access to those readings. Installing a new
physical sensor after time 0 would not provide that history.

Only the first 50 values enter selection. All 15 stations lie outside the
blind square with row and column in 5 through 14. The reconstructor receives
the 75 values in five rows, with each row ordered by station row and column.
Every arm has its own budget. Pooling selections across arms is forbidden.
Computing all six outcomes for source training or retrospective **source**
diagnostics does not license doing that for a query.

~~~python
from observatory.h11 import policy

p = policy.fit(x_train, y_train, domains)
idx = p.select(raw_first, "Active")
z, idx = p.acquire(archive, "Active")
~~~

The pilot coordinates are in p.first with shape [10,2]. The input
raw_first has shape [N,5,10]. The acquire call makes two indexed reads of
an archive with shape [N,5,20,20] and returns [N,5,15] plus [N] integer
indices into p.layouts with shape [6,15,2]. The test suite checks every
read with a counter and repeats the decision after poisoning all unread
cells. Each arm reads 75 unique cells per trajectory. Active choices are
trajectory-local and invariant to reordering and affine rescaling of an
ordinary finite history, subject to floating-point precision.

## Candidate extensions

The pilot contains the first ten greedy Farthest stations from H10. The
membership follows greedy order. Their input order follows row and column.

~~~text
(0,0) (0,11) (0,19) (4,4) (9,15) (11,0) (13,19) (16,9) (19,0) (19,19)
~~~

|ID|Name|Additional sites|
|---|---|---|
|0|Farthest|(0,6) (3,15) (6,19) (15,4) (15,14)|
|1|Oscillator|(5,18) (8,0) (10,4) (18,15) (19,4)|
|2|Packet|(4,12) (7,4) (7,15) (12,15) (15,7)|
|3|Column0|(8,4) (8,15) (10,4) (11,4) (11,15)|
|4|Column1|(4,8) (4,9) (4,11) (15,8) (15,10)|
|5|Balanced|(2,1) (3,19) (16,19) (19,3) (19,16)|

ID 0 completes the original Farthest design. The other five designs use
the 72 stationary covariance laws from [candidate.physics](../../candidate/physics.py).
This is a development-informed prior. IDs 1 through 4 use the corresponding
groups of 32, 16, 12 and 12 laws. Within a group, divide each kernel
and its observation noise by its one-step difference variance, then
average over laws. The balanced kernel averages the four group kernels.
The overall normalization has no effect on the greedy allocation. Starting
at the common pilot, each proposal adds five stations one at a time by
maximizing conditional variance reduction of the 16 signed center changes.
All five times of a proposed station form one indivisible block.

## Decision rules

- **Geometry** always requests extension 0.
- **Fixed** chooses one extension on the two source training families,
  without validation tuning. For each layout, the same unshrunk 72-law
  predictor uses all 75 readings. For each family divide pooled squared
  error of the 16 changes by pooled squared true changes. Minimize the
  equally weighted average of the two ratios. The vector p.risks stores
  these training risks. The predictor itself has no fitted weights.
- **Random** chooses uniformly over the same six proposals using a fixed
  NumPy generator seed 811249. It is independent of values. A new call
  restarts the stream, so use a single call per split in canonical order.
  Repeating identical single-item calls would always use the first draw.
- **Active** computes a tempered law mixture from the pilot, then selects
  the proposal with the largest predicted reduction in center error. An
  exactly flat history falls back to Fixed.

### Conditional covariance and mixture risk

Let $A$ denote a pilot of 50 scalar readings. Let $B$ be a candidate
25-value block and $D$ the 16 central signed changes from time 1 to
time 2. Each law has an unknown constant mean and an unknown variance
scale. The observation covariance $K$ includes its measurement nugget.
Write $u=K^{-1}\mathbf 1$, $s=\mathbf 1^\top u$ and
$R=K^{-1}-uu^\top/s$. Center the observed pilot $a$ and divide by its RMS.
For each law set $e=a^\top R a$ with a numerical lower bound of $10^{-15}$.
The tempered restricted likelihood uses

$$
w_\ell \propto \exp\left[-\tfrac14
   \left(\log|K|+\log s+49\log(e/49)\right)\right].
$$

Normalize over all 72 laws. Conditional moments within a law use
$\sigma^2=e/47$. The source-only fixed-layout predictor uses the same
construction with 74 residual degrees of freedom for 75 measurements.
The restricted intercept coefficient $h$ is one for observations and
zero for signed differences. For two blocks $U,V$ of interest, compute

$$
m_U=(R K_{AU}+u h_U^\top/s)^\top a,
\quad
C_{UV}=K_{UV}-K_{UA}K^{-1}K_{AV}
  +(h_U-K_{UA}u)(h_V-K_{VA}u)^\top/s.
$$

The total conditional covariance includes both within-law variance and
the predictive disagreement between laws.

$$
V_{UV}=\sum_\ell w_\ell\left[
 \sigma_\ell^2 C_{UV,\ell}
 +(m_{U,\ell}-\bar m_U)(m_{V,\ell}-\bar m_V)^\top\right].
$$

For any affine update $\bar m_D + L(B-\bar m_B)$, its conditional MSE
is minimized by $L=V_{DB}V_{BB}^{-1}$. The improvement per target over
using the pilot conditional mean alone is

$$
g(B)=\tfrac1{16}\operatorname{tr}
   (V_{DB} V_{BB}^{-1} V_{BD}).
$$

This follows by completing the square in the quadratic risk. It establishes
the optimal affine update under the assumed moments. A nonlinear Bayesian
update can also use information from the observed block to change law
weights. The score omits that extra information and cannot guarantee a
gain for any particular downstream neural or analytic reconstructor.
Misestimated covariances and a restricted candidate set can also cause
selection failures.

## Source validation diagnostics

Run from the repository with one BLAS and OpenMP thread per process.

~~~sh
python -B -m unittest observatory.h11.test_policy -v
python -B -m observatory.h11.test_policy --source ../work/h10_data/source
~~~

A single-thread run used 1.33 seconds to fit the first fold including
candidate construction and about 0.14 seconds for each subsequent fold
using the cached law bank. An Active call for 96 examples took about
0.03 seconds. The fixed training choices were 0 for the Acoustic-excluded
and RB-excluded folds and 1 for the CFD-excluded fold.

The table reports $100(1-\sum\|\hat D-D\|^2/\sum\|D\|^2)$ on **source
validation** for two independent reconstruction algorithms. Zero is the
skill of predicting no change. The 48 trajectories per family reappear
in two folds and are counted once here. Fixed and Random entries give the
two fold values in Acoustic, RB, CFD exclusion order, skipping the row's
own family. Random uses a single draw sequence in the source-cache order.
The two hindsight columns use validation truth after decisions were frozen.
Best chooses one layout across the family. Oracle chooses a different
layout per trajectory. They bound possibilities for the six evaluated
outputs of that particular reconstructor on this sample.

|Source|Reconstructor|Active|Geometry|Fixed|Random|Best|Oracle|
|---|---|---|---|---|---|---|---|
|CFD|SpectralProbe|80.48|79.49|79.49 / 79.49|79.72 / 79.72|79.94|87.42|
|CFD|Trace|78.03|74.37|74.37 / 74.37|76.01 / 76.01|76.97|84.60|
|Acoustic|SpectralProbe|−0.07|0.00|0.00 / −0.09|−0.09 / −0.09|0.00|0.33|
|Acoustic|Trace|−0.23|−0.39|−0.39 / −0.45|−0.17 / −0.17|0.26|0.92|
|RB|SpectralProbe|−0.25|0.05|0.05 / 0.21|0.11 / 0.05|0.36|0.73|
|RB|Trace|−0.35|−1.54|−1.54 / −0.96|−0.77 / −0.22|0.72|2.24|

A 5,000-draw paired trajectory bootstrap, conditional on the policy and
these particular samples, gives pointwise 95% intervals for the Active
skill minus Geometry in percentage points. CFD intervals span zero for
SpectralProbe [−2.28, 5.18] and Trace [−1.21, 10.38]. Acoustic intervals
span zero for both. On RB they give opposite directions, [−0.62, −0.03]
for SpectralProbe and [0.08, 2.44] for Trace. Both Active point estimates
on RB remain below zero skill. Intervals assume independent trajectories,
with no adjustment for multiple comparisons or shared simulation settings.

Active chose extension counts [17,27,1,0,2,1] on CFD, [0,0,48,0,0,0]
on Acoustic and [0,0,28,0,20,0] on RB. The CFD point estimates leave
open a possible benefit from adaptive placement. On Acoustic the policy
behaves as a fixed design. Even using the true labels to choose among
the six candidate predictions on each trajectory gives small improvements
over zero change for Acoustic and RB. These results say little about
other possible layouts, other reconstructors, or physical observability
in general. No held-out target results enter this diagnostic.
