# Inverting sparse excitations and heterogeneous media

Development only. See [known-law diagnostic](DIAGNOSIS.md) for the
parameter conventions, [the table](inverse_dev.csv) for absolute
performance relative to zero change and [diagnose.py](diagnose.py)
for the entry points. These hypotheses were explored and chosen
using these same historical data. The three families of inverse
procedures have different costs. The figures do not represent a
budget-matched test.

## Separable medium

Initialize the propagation speed from a profiled likelihood over
a uniform speed grid. At the estimated speed, form a dictionary of
unit-height disturbances at 19 by 19 positions and three scales.
Whiten the 75 observations and all candidate traces in the dictionary
second moment plus a relative ridge of .001. Greedily match the
residual to unit-height traces, then jointly optimize all centers,
widths, speed and damping under the **same** 75 measurements.
Use eleven damped Gauss-Newton steps, separate fits for two and
three pulses, choose by the measurement residual. All Gaussians
remain continuous in space. The analytic derivatives include a
special treatment for the stationary modes. [Code](excitation.py)
and [tests](test_excitation.py).

Of 1,200 historical Damped cases the number with per-example relative
error below .001 was 1,099 on Twelve and 904 on Thermal1Now. The number
with both fitted speed and damping individually within .01 of their
stored values was 753 and 694 respectively. Thresholds are in different
units. The discrepancy is evidence for analyzing separate targets of
estimation, **not** a proof of parameter nonuniqueness. The matched
model exploits strong boundary, origin, amplitude and excitation priors
informed by the old release. A standard numerical inverse method
must have the same priors when comparing a new learned method.

|Layout|Prior-conditioned linear maps|Joint inversion|Blend with .03 scale|Joint AUC|
|---|---:|---:|---:|---:|
|Twelve|36.19|95.46|95.60|.998|
|Thermal1Now|33.32|81.06|84.49|.968|

Each value other than AUC is the percentage reduction in mean spatial
RMSE of the center increment. The blend uses inverse weight
$1/(1+r/.03)$ on the joint fit and gives the remaining mass to the
profile mixture. Here $r$ is the exterior squared residual divided
by the sum of squared exterior readings with a small positive floor.
AUC evaluates negative residual as a score of whether the estimate
outperforms zero.

### Wrong model

Take the first trajectory of each of the 120 parameter groups and
add the 128 historical starts each for Wave-Layer and Wave-Gauss and
40 heating cases. The loose threshold $r<.003$ accepted 112 and 86
of the 120 matched cases, and zero cases in the three incompatible
settings, for long and short layouts. With symmetric reflection it
accepted zero of all 416 under both layouts. Under a closer model
with a second-order interior and a single strip it accepted 29 and
38 of the 120 damped cases. Thus outright misspecification is much
easier to detect than a related boundary with similar travel times.
For the matched solver misapplied to historical Wave-Gauss with Twelve
the error increased by 173.58% versus zero. A broad prior library needs
a mechanism for rejecting explanations.

## Variable media without an archive identifier

The [simulation](varying.py) varies layers along the first coordinate
motivated by the dominant axis of propagation-speed variation on
the historical cases. Include lens-like perturbations for smoothly
varying speed. These follow the settings of the
[Poseidon data description](https://arxiv.org/html/2405.19101v1)
and the [H19 development diagnostics](../observatory/h19/NUMERICS.md)
with new perturbations. No public velocity fields are consumed.

The [solver](pulse.py) uses a centered wave stencil with first-order
outgoing boundaries. We differentiate the **discrete** computation,
including the edges, corners and first step. The adjoint maps a single
scalar measurement to a linear functional of an initial excitation and
gives the sensitivity to speed at every pixel. [Checks](test_inverse.py)
also cover numerical derivatives through the continuous latent source
and medium parametrizations, and equivalence of direct and adjoint
forward responses at every selected coordinate.

Use 14,336 simulated starts per prior to estimate how strongly a
measurement supports each medium family by its shape, magnitude and
temporal change. Neither the actual family nor cutoff is provided to the
[estimator](hypotheses.py). For each family, ten constant-medium proposals
supply the exterior likelihood and a conditional linear prediction of
the center. Perturb the [six most plausible initializations](inverse.py)
using nonlinear least squares with variable speed and up to five
moving pulses, with 46 optimizer iterations at most per initialization.
Average the resulting fields with weights depending on exterior fit,
regularity and prior score. The combined estimate gives this field
and the conditional linear estimate equal weight. The first few
initializations are a nested ablation. All three ablations use the
same pool. We tried several choices of combination weights and
temperatures on these data.

|Layout|Archive|Conditional linear|Nonlinear six|Combined one|Combined six|
|---|---|---:|---:|---:|---:|
|Twelve|Layer|10.71|21.92|14.26|25.50|
|Twelve|Gauss|19.60|20.89|14.16|26.19|
|Thermal1Now|Layer|5.31|15.97|12.25|16.68|
|Thermal1Now|Gauss|7.75|19.11|13.17|19.41|

The AUC in the variable-medium rows always uses dispersion among the
selected nonlinear hypotheses and their combined forecast power. The
combined six has AUC .584, .640, .638 and .620 in table order. The
single-candidate dispersion always vanishes, yielding a constant
confidence. Multiple good fits need not agree on the target. Even a
small spread can be consistent with shared bias across a library.

## Replay

Use one linear algebra thread. Supply WORK with the already used historical
data. OUT has separate training subfolders. Use each mode in a separate
run. No new public test rows are accessed.

~~~sh
python -Bm transfer24.varying OUT/training 1 0 128 80 128 1
python -Bm transfer24.varying OUT/training 0 0 128 80 128 1
python -Bm transfer24.plates OUT/training/plate 0 256 4 64 40 16
python -Bm transfer24.plates OUT/training/plate 256 256 4 80 48 20
for mode in Twelve Thermal1Now
do
    python -Bm transfer24.diagnose joint WORK OUT "$mode"
    python -Bm transfer24.diagnose stress WORK OUT "$mode"
    python -Bm transfer24.diagnose inverse WORK OUT "$mode"
done
python -Bm transfer24.diagnose export WORK OUT results.csv
python -Bm unittest discover -s transfer24 -t .
~~~
