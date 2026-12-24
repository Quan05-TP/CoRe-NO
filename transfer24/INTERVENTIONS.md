# Controlled perturbations and path comparisons

## Intervention test

Before inspecting the responses or fitting a model to them, fix the
following supplementary assessment. The [surrogate](impulse.py)
generates 128 independent initial states, 64 per resolution, balanced
over four cutoffs, two wall sides in distribution, and two lags.
Two cases per block vary the sign of a local pulse in the **measured
exterior region**. This region may contain no sensor directly on
the perturbation. Repeat for two horizontal widths, 2.35 and .98
cell units. The perturbation has vertical width .91 and equal integrated
squared amplitude on the uniform physical nodes. Pulses are at lags
7 or 3 before the last measured frame. They occur once per history.
All four members share the initial state, fluid, timing and placement.
Forecast each sample separately. A fifth and sixth case form a control.

The [paired models](PAIRED.md) have no access to the sign, lag, location,
paired measurement vector, group identity, configuration, velocities
or intervention labels. Weight selection is unchanged. Use each fixed
array, both training budgets and all eight seeds. No fit, scaling or
selection on these samples. Report the relative squared skill for
predicting the **contrast of center increments** at each width and
in the hidden control, separately from the ordinary mean window RMSE.
Use a second statistic of alignment and also compare contrast magnitude.
Resample entire blocks stratified by grid, cutoff and lag. The primary
paired candidate is Symmetric. Compare every alternative, including
the zero contrast, on the same resample. Include symmetry failure and
power by scale. This intervention changes initial data during an
evolving trajectory. A numerical response within this simulation is
not evidence that public data are experimentally manipulated.

### What the hidden control rules out

Inject opposite compact interior perturbations at the issue time into
the same buoyancy field, after all earlier states. The states differ
within the hole only. Use exact physical-space averaging at injection
and cross-check its FFT representation to avoid encoding the sign in
floating-point leakage. Require bitwise identical exterior vectors
and different response targets. The response difference need not be
antisymmetric around the unperturbed solution. For any common action
a and two equiprobable compatible targets u and v,

$$
 (\|u-a\|^2+\|v-a\|^2)/2 =
 \|a-(u+v)/2\|^2+\|u-v\|^2/4.
$$

The same holds after projecting onto any spatial subspace. There is
no positive possible skill in predicting this **pair contrast** for a
deterministic model. Score any discrepancy as a failure of outcome
isolation or a numerical issue. The pair midpoint is available only
to the analyst. This is a lower bound on latent intervention risk in
the specified population. It does not lower-bound ordinary prediction
risk on the external archives. The construction does not tell us
whether an unseen intervention occurred in any particular trajectory.

## What the training simulations already show

On the used check splits, compare a common [action basis](pathlaw.py)
on both systems. The most important distinction is between propagation
of the conditional mean and joint dependence of **paired** shallow and
deep trajectories. For a particular transverse component define

$$
 T_{u\to v}={\sum_j w_j q_{vj}\overline{q_{uj}}\over
                   \sum_j w_j|q_{uj}|^2+\lambda}.
$$

This is the ridge least-squares predictor of the deep coefficient
from the shallow one across candidate paths. Compare the direct
prediction with a product of two such maps. This equality need not hold
for an arbitrary collection of paths. Even a physical Markov process
need not yield a Markov process of these partial observations.
Compute both the real and quadrature corrections, with separate
effects on four spatial scales. For the comparison reverse the index
at the shallow end only. The marginals can change if the weights
are unequal. This is a destructive control, not a randomization test.

[Fit](pairedpaths.py) on the first 1344 variable simulations at
penalty .004, or the heat calibration starts at .0005 with one weight
replicate. Six reweighting passes. Two penalties were explored.
After identifying a missing centering operation in the heat residual,
reran all heat cases. A regression test requires an exact fit to have
zero residual for arbitrary offsets. Only corrected rows appear below.
Values are percentage reduction in mean center RMSE vs persistence.

|Simulation|Pool|Kinetic|Steps|Directed|Permuted|
|---|---:|---:|---:|---:|---:|
|Variable long|28.803|30.903|30.902|30.834|30.931|
|Variable short|25.976|26.633|26.654|26.682|26.605|
|Heat long|18.502|18.463|18.477|18.495|18.495|
|Heat short|23.099|23.146|23.173|23.170|23.173|

Directed fails on long and gives little improvement over the local
step model. The phase moment alone is inadequate.

[Confidence](believe.py) is a separate task. Predict whether the signed
estimate is closer than zero to the true increment. Fit logistics for
the whole action and for each projection. Fit the variable reader on
1280 cases with Directed and calibrate on 384 separate simulations.
For heat, fit Pool on the even draw groups of the calibration arrays
and calibrate on the odd groups. Compare AUCs on the same check split.

|Simulation|Disagreement|Static evidence|Plus transfer|Static four parts|Transfer four parts|
|---|---:|---:|---:|---:|---:|
|Variable long|.720|.723|.712|.664|.684|
|Variable short|.696|.738|.741|.618|.626|
|Heat long|.663|.679|.679|.614|.604|
|Heat short|.622|.646|.665|.604|.604|

Forecasting whether a particular trained estimate beats persistence
is an empirical notion of recoverability. It gives no guarantee of
unique identification of the latent state.

~~~sh
python -Bm transfer24.impulse OUT 0 1
python -Bm transfer24.pairedpaths OUT varying 1344 0
python -Bm transfer24.pairedpaths OUT heat 1344 0
python -Bm transfer24.believe OUT
python -Bm unittest transfer24.test_pathlaw
~~~
