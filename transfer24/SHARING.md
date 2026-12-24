# What can be shared across physical systems?

This is model **development**, independent of the five response
archives. The [contract](ARCHIVES.md) and [cost assumptions](FRONT.md)
apply. Earlier H22 and H23 evaluations are still blind. The word
"check" below refers to the internal simulation split. Repeated use of
this split for development makes it unsuitable for final inference.

## Two different transfer problems

Let $X$ be a history, $Y$ the next internal increment and $h(X)$ a
candidate reconstructed with that history alone. On a spatial
orthogonal projector $P$ with $Ph\ne0$, a reduction in squared error
relative to no change occurs exactly when

$$
2\langle PY,Ph\rangle>\|Ph\|^2.
$$

This follows by expansion. An algorithm can estimate the probability
of this event without reconstructing any component orthogonal to $Ph$.
Two conditional laws with the same projected distribution can have
opposite orthogonal means. Thus accurate event prediction does not
establish complete identification of the field. We forecast this
event separately for the entire center, the spatial mean, depth,
across-face variation and their interaction. A zero proposal fails
the strict event even at exact zero truth.

For a perturbation in direction $v(X)$, the conditional expected
squared improvement is
$2\lambda\langle E[Y-h\mid X],v\rangle-\lambda^2\|v\|^2$.
A large probability of a strict win over zero does not determine
its maximizing coefficient. A conditional law can give many small
wins and a few large losses. The empirical primary loss here is
mean Euclidean RMSE, which also differs from squared loss. We use
an iterated reweighted surrogate for readout and separate logistic
calibration on post-fit simulations. Lack of an exact distribution
shift assumption precludes claiming coverage on unfamiliar physics.

## What observations about propagation enter the estimator?

The [variable-media inversion](MESH.md) gives six coarse paths and
two pairs of refined paths on the same receivers. For convection
there are ten reconstructed strip profiles and six perturbations from
removing different observation groups. Time order stays attached
to each path. These are **hypotheses**, not observed inner histories.
Four samples per receiver provide DC, Nyquist and complex quadrature.
A quarter-turn phase is only a four-sample contrast. It is inadequate
as a unique estimate of physical propagation speed.

[Schur conditioning](path_state.py) operates on near, intermediate and
deep response matrices $A,B,C$ with path weights and receiver pooling.
Write $G_{UV}=U^*WV$ with ridge on diagonal blocks of the inputs.
After eliminating B, the incremental transfer is

$$
K=(G_{AA}-G_{AB}G_{BB}^{-1}G_{BA})^{-1}
(G_{AC}-G_{AB}G_{BB}^{-1}G_{BC}).
$$

The fitted response can be evaluated by regressing C on B and adding
$(A-BG_{BB}^{-1}G_{BA})K$. The [unit test](test_state.py) verifies
agreement with the direct block solve. Compare matched histories with
reversal of source rays, a center-only shortcut and a version without
the conditional increment. Apply the same operation before and after
separating broad and varying lateral modes.

[Action frames](frames.py) also propagate uncertainty in response
space. For a sector, let $Q$ be candidate covariance divided by
the sum of sector variance, signal power and a positive floor. The
bounded transform $(Q+\lambda I)^{-1}Q$ applied to the current forecast
and its departure from the proposal average tests directions of high
variation. This transform depends only on a single observation.
Combine sectors with shared coefficients. Couple two simulation
populations via the penalty proportional to

$$
\|\theta_1\|^2+\|\theta_2\|^2
+2(1-\rho)(1+\rho)^{-1}\langle\theta_1,\theta_2\rangle.
$$

The penalty on the difference is $\rho$ times the penalty on the
sum. Independent, partially pooled and nearly equal fits use
$\rho=1,6,10^5$. Transferring only the fitted probability of success
is another control. No feature indexed by the archive or test
cohort is used. Prior selection within the bank still exploits
information about familiar physical families.

## Simulation results

First apply a direct linear motion correction to the earlier Anchor
action. A fit on thermal paths applied to variable-medium waves
reduced the long-window percentage improvement over zero from 28.26
to 18.20. The reverse transfer decreased thermal skill from 18.25 to
17.20. In contrast, sharing dimensionless evidence about alignment
can preserve useful discrimination. For the same Anchor, the following
are whole-field AUROCs for transferred scores, fitted using the source
action and evaluated on the other simulator.

|Source to target|Size|Agreement|Projection|With motion|
|---|---:|---:|---:|---:|
|Heat to wave long|.533|.734|.758|.681|
|Wave to heat long|.630|.671|.677|.610|
|Heat to wave short|.499|.671|.618|.569|
|Wave to heat short|.608|.639|.626|.574|

Next give every [reader](readers.py) a stronger anchor, Resolved
for wave and Pool for heat. Use learned profile seed 0, the same
2304 variable-medium simulations to train the first reader and
1792 thermal windows from the first half by simulation block of
calibration. Use 384 and 1792 previously unused simulated forecasts
for a second fitting stage. The [routing controls](judgment.py)
use these same observations. Below are gains in percentage points
relative to persistence. Differences of a few tenths on the same
development cases are not robust evidence.

|Correction|Wave long|Heat long|Wave short|Heat short|
|---|---:|---:|---:|---:|
|Center|32.850|18.735|29.057|23.682|
|Independent|33.136|18.815|28.896|23.760|
|Near-common|33.390|18.735|28.461|23.761|
|End, partially pooled|33.220|18.802|28.879|23.739|
|Full transport|32.744|18.719|28.464|23.753|
|Reverse rays|32.810|18.736|28.490|23.636|
|Center rays|32.770|18.740|28.609|23.808|
|Opposite coefficients|32.595|18.649|28.796|23.013|
|Attenuate trusted corrections|33.081|18.761|29.040|23.699|
|Local radial basis|32.442|18.878|28.273|23.722|
|Second stack|32.481|18.813|28.448|23.774|

The physical readouts themselves already include timing and source
refit information for waves and profile regression for heat. These
results argue against adding an unconstrained spatial transport
correction after them. A new physics result must also improve on the
strongest version of the underlying estimator. We retain all controls.

## Precision check on spent H21

[Resolution timing](resolution_time.py) compared exact evaluation of the
perturbed time grid with the first-order projection and a feasible
weighted refit accounting for float32 cell and pixel rounding. The
median weighted residual sum for the long array with a fixed relative
noise term of $4\cdot10^{-8}$ was 494, far too large to ascribe all
remaining variance to independent rounding at that scale.

|Normalized mean error, ppm|Long|Short|
|---|---:|---:|
|Exterior selection|.333807|.355024|
|Explicit grid|.334246|.355206|
|Only rounding weights|.403588|.432685|
|With relative term 4e−8|.334878|.356458|
|With relative term 2e−7|.334170|.355198|

Keep the original [clock comparison](TIMES.md). This high-precision
diagnostic has no bearing on correctness of a learned propagation
mechanism in a different system.

~~~sh
python -Bm transfer24.path_state OUT
python -Bm transfer24.evidence OUT 1344
python -Bm transfer24.snapshots OUT
python -Bm transfer24.thermobank OUT 0 1 2 3 4 5 6 7
python -Bm transfer24.thermobank OUT seal
python -Bm transfer24.judgment OUT 0
python -Bm transfer24.resolution_time OUT WORK 1200
~~~
