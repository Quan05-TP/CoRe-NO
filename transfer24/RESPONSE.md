# Diagnosing propagation errors and useful observations

All of this file concerns simulations or historical development data.
The [archive cohort](ARCHIVES.md) does not contribute to model design.

## Excitation support errors

After the six-start [study](PROPAGATION.md), 24 long and 58 short
historical wave cases have relative squared exterior error greater
than .0003. Median absolute speed errors there are about .4 and 1.2
in the prior's units. Getting the speed right is insufficient.
Allow one new or missing source, replace one poor support location
at a time, then jointly refit the clock, widths and centers. Do this
first in the whitened metric, then in the raw metric, retaining
the smaller exterior error. Refit only the cases with exterior error
above .000001 at each step. The error criterion uses no center data.

|Old Damped|Initial|First repair|Second repair|Unresolved after second|
|---|---:|---:|---:|---:|
|Long|99.16|99.60|99.71|7 of 1200|
|Short|97.48|98.62|98.90|21 of 1200|

Entries are percentage reductions of mean center RMSE relative to
predicting no change. See [repair](repair.py). This is a strong
non-learned inverse baseline with considerable design effort.

The same family underlies our [simulator](resonant.py). On a fresh
development subsample of 384 simulations, [a bounded search](chart.py)
with up to three additional clocks achieves 99.89 and 98.76 after
repair, versus 95.96 and 87.05 for the original local search, and
38.67 and 34.48 for a mixture of linear regressions. Here the
simulator and the inversion use the *same* analytic Green function.
This checks numerical implementation and is an optimistic model
of deployment. Such a match must never be presented as a learned
discovery about arbitrary acoustics.

## A local bound with a validity condition

Let J and K be the Jacobians from scaled model parameters into
the measurement and action spaces. For the linearized model and
perturbations with squared parameter norm plus squared measurement
norm divided by $s^2$ at most one, the maximum absolute change in
the action in direction a is

$$
\sqrt{a^T K (I + J^T J /s^2)^{-1}K^T a}.
$$

Indeed substituting $v=(I+J^T J/s^2)^{1/2}u$ maps this ellipsoid to
the Euclidean unit ball. The inner product is maximized by taking
v parallel to the transformed dual vector, or zero if it vanishes.
This is an exact support function for a **local linear model**.
Different initial supports, a biased propagation law, a wrong
stationary point or finite nonlinear perturbations can invalidate
its use outside the neighborhood.

On the 1200 old episodes, set s to .0001 times the observation norm.
Score a decision as recovered when its error is smaller than the
no-change error. Rank using the negative of the square root of
the propagated trace divided by the predicted energy. The AUCs
are .518 and .517, close to chance. Adding the squared exterior
defect to $s^2$ raises them to 1.000 and .999. Yet the **defect alone**
already gives 1.000 and .999. There are just 4 and 11 failures.
At the stricter criterion of per-case relative error below .001
the analogous three AUCs are .603, 1.000, 1.000 for long and .576,
1.000, 1.000 for short. No evidence here favors local perturbation
theory over the simpler residual for identifying failures.
[Calculation](sensitivity.py) and [attainment test](test_local.py).

## Heterogeneous propagation

Use the [six inferred paths](paths.py) from shared 75-scalar readings.
At each candidate collect the entire strip of four increments across
four horizontal positions and ten depths alongside all fitted exterior
values. Fit a global set of coefficients on 2304 simulated examples,
half per family. Reuse these coefficients on a separate 384-case
development sample. The action is affine in the coefficients, with
covariates depending nonlinearly on the fitted trajectories. Each action
uses a weighted sum of directions including mean, oriented harmonics,
candidate spread and the transfers below. Six rounds of reweighted
least squares approximate a regularized trajectory-norm loss.

In the [propagation bases](arrival.py) $q_{jd}$ is the complex quarter
coefficient on the four time increments of proposal j at depth d and
$u_d$ its weighted mean. The product
$q_{jd}\bar u_d\bar q_{j1}u_1$ isolates rotations between the first
and d-th cell after removing the first-cell phase. We use a stabilized
phase with amplitude-dependent damping and real and imaginary output
directions. The ordinary temporal difference, curvature and spatial
Laplacian controls have the same form of decision rule. The relative
phase covariate alone does not do better than those controls.

|Action terms|Long|Short|
|---|---:|---:|
|Fixed 80 percent inverse, 20 percent conditional linear|29.50|20.48|
|Learned weights|34.56|24.88|
|Plus spatial smoothing|35.32|25.17|
|Plus time derivative and curvature only|35.48|25.32|
|Plus quarter coefficient only|35.44|25.28|
|Plus relative phase only|35.22|25.18|
|Combined directions|35.73|25.47|

Use ridge .0001, without duplicate phase features in the weight
model. These are development results. The choice was informed by
earlier trials at 128, 288, and 416 examples and multiple ridge
strengths. The combined-minus-smoothing contrast includes temporal
derivatives and other features. It is **not** a phase-only effect.
[Separate check fixed before opening](validation.py) on 256 new
simulation draws. The [numerical inversion control](INVERSE.md) is
also compared to learned readers in the full archive test.

## Convection transfer and cost

Use an energy score on the full profiles and central action, with
four particles predicted from the same input. If all particle-pair
terms are removed the decoder tends to collapse toward one profile.
The score permits distinct profiles, but extra outputs cost training
time. Compare on the coarse development starts, then the first
64 fine-grid draw groups' development subset (32 trajectories, 128
windows). Only the coarse development set chooses the timed snapshot.
One seed, 45 process seconds per reader. Values are center RMSE
percentage reduction on fine grids.

|Output|Long step 1024|Long timed|Short step 1024|Short timed|
|---|---:|---:|---:|---:|
|Joint profile|12.12|16.31|11.69|18.50|
|No spread term|11.45|16.15|11.86|17.57|
|Energy|13.11|16.81|13.15|17.23|
|Multiscale|12.02|15.61|13.23|18.03|
|Distribution|12.01|14.78|13.78|16.42|
|Focus|11.40|15.87|12.59|17.40|

A separate trial mixes the coarse simulations with fine-grid starts
from the first 96 groups. Fit on 60 fine-grid groups plus the coarse
starts. Compare on 12 development groups with four starts per group
and four windows per start. All splits group the shared backgrounds.
Use one seed and 40 process seconds per reader. The same simulated
fields are available for all methods. No physical variable except the
75 buoyancy values can be observed at inference.

|Output plus auxiliary|Long step 1024|Long timed|Short step 1024|Short timed|
|---|---:|---:|---:|---:|
|Center only|13.71|16.87|14.56|20.20|
|Joint profile|14.52|16.08|13.80|19.40|
|Velocity|14.09|17.86|15.27|19.38|
|Covariance|13.39|16.58|14.19|19.63|
|Both|13.88|17.04|15.16|18.74|
|Both averaged along x|13.54|17.40|13.87|19.62|
|Both reassigned|13.55|16.28|14.60|19.15|
|Both and recurrence|12.26|16.18|13.43|18.80|

The sign of the benefit varies with layout and budget. The extra
signals do not by themselves establish a transferable physical law.
These are uncorrected exploratory comparisons on small samples.

## What the pilot knows

A density profile on simulated shape and absolute-level features
[chooses](allocation.py) the short array in all 1440 development
buoyancy windows and none of 1536 layered and smooth-medium wave
cases. Remove the level features and those counts become 1003 and
163. This is evidence for a data-family shortcut. Neither the label
of the preferred array nor the optimal action for a specific
trajectory follows from the family label. Evaluate actual utilities
under each policy and the two fixed layouts on fresh data.

## Replay

Use the [base simulations](INVERSE.md) and [refined data](PROPAGATION.md).
Each command assumes one BLAS thread. Timing is a local observation.
An interrupted write outside the repository can be resumed only after
verifying the corresponding input digests.

~~~sh
python -Bm transfer24.repair WORK OUT
python -Bm transfer24.sensitivity WORK OUT
python -Bm transfer24.resonant OUT/training/radiant 0 128
for mode in Twelve Thermal1Now
do
    python -Bm transfer24.chart OUT "$mode" dev 384 0
    python -Bm transfer24.allocation OUT WORK "$mode"
    python -Bm transfer24.particles OUT/training "$mode" 45 158031 Joint Energy Multi Collapse Distribution Focus
    python -Bm transfer24.flux OUT/training "$mode" 96 40 192721
done
python -Bm transfer24.directions OUT 128 Weight Fixed Residual NoModes ModalOnly NoTransit NoPower All
python -Bm transfer24.defect OUT 288
python -Bm transfer24.arrival OUT 416
python -Bm transfer24.validation OUT print.csv
python -Bm unittest discover -s transfer24 -t .
~~~


## Selection uncertainty on the wave check split

[Point estimates](checked.csv) are from a fixed 256-start check
after the mechanism was written. [Paired intervals](intervals.csv)
use 10,000 trajectory resamples stratified by simulator, in
percentage points of Hold risk saved. Replay with `python -Bm
transfer24.intervals OUT intervals.csv`
using the inputs of validation above. Re-select the leading control
in each draw. Results are conditional on one fitted reader.

|Layout|vs Plain|vs best of five|
|---|---:|---:|
|Long|1.19 [0.62, 1.77]|0.20 [−0.07, 0.46]|
|Short|0.45 [0.13, 0.78]|0.04 [−0.17, 0.22]|

The transit features help with respect to the plain linear fit.
Neither layout supports a resolved advantage over the best matched
control. The check set is now development evidence. It cannot serve
as independent evidence on the external archives.
