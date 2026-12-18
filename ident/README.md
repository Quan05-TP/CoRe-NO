# Identifiability from exterior observations

The [evaluation protocol](PROTOCOL.md) defines the masks, data sources,
budgets and stability checks. This suite studies unknown physics via exterior
observations. Ground truth is known on other training objects. At evaluation
time the whole middle half of each axis is unobserved. The whole-family test
also removes that family's training examples and calibration statistics.

## One command

Run from the repository root on Linux. Dependencies include Python 3.10+,
PyTorch with CUDA, NumPy, SciPy, h5py and requests. Include the sibling
packages nextop and unified in the checkout. For eight local A800s with
device ordinals 0 to 7, provide a new experiment directory.

~~~bash
bash ident/run.sh /path/to/new-run
~~~

For two four-GPU nodes sharing storage, prepare once, launch the two training
commands concurrently on their respective hosts, and wait for both to finish.

~~~bash
bash ident/run.sh "$BASE" prepare
# Host 1
bash ident/run.sh "$BASE" train 0 4
# Host 2
bash ident/run.sh "$BASE" train 4 4
# Once both hosts have completed
bash ident/run.sh "$BASE" freeze
# Save commitments.sha256 in an independent location before opening labels
bash ident/run.sh "$BASE" score
~~~

The experiment used the same module commands in stages with individual worker
logs. The first two training phases use one card per seed. The third uses exclusive
claims on a shared filesystem. Review a failed worker before restarting.
Forecasts are exclusive writes. A claim without a done file identifies
an interrupted job. Use a fresh destination for a full rerun. The helper
does not delete or overwrite trained results to recover from errors.
Data acquisition needs range requests to the specified repositories.
Set HF_HOST to hf-mirror.com only if needed and available. The original
experiments used range-checked mirrored Well files. Keep local checksums,
source receipts and raw data outside the repository.

Run CPU regression tests from the same directory.

~~~bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m unittest discover -s ident -t .
~~~

## One estimator for every system

Let x be the exterior vector and y the unobserved patch. The learning target
under squared loss is the conditional mean. A unique interior is not assumed.
For any observation-only predictor f, the conditional squared risk decomposes
as the squared distance to the conditional mean plus the conditional variance
trace. The reported loss averages object RMSE. Its exact Bayes action can
differ from the conditional mean.

[response.py](response.py) builds a fixed library of 136 candidate maps.
It uses a mean, discrete harmonic continuation, 22 joint moment constructions
with five regularizations each, and 24 Gaussian regressions on exterior
values and local contrasts. The moment constructions include sample
covariance, stationary and spatially localized shrinkage, Matérn and graph
resolvents, and corrections to harmonic continuation. With centered data a
linear candidate has the form

$$
g(x)=\mu_y+(x-\mu_x)(K+\lambda I)^{-1}J.
$$

K is an exterior covariance and J is a cross-covariance. No system identifier
chooses a formula. Four out-of-fold predictions per training split cover
each training object once per candidate. For a 10 by 10 orthonormal DCT,
index a coefficient by its maximum horizontal or vertical frequency.
Use the five sets 0, 1, 2–3, 4–6 and 7–9. Within each band, estimate a
Gram matrix C of candidate prediction errors on held-out objects. Divide
the squared error for each object by its target RMS with a floor of one
quarter of the mean training RMS and a numerical lower bound.

For every band, start at the candidate with the smallest diagonal of C.
Take 24 greedy segment steps on the simplex to decrease \(w^T C w\).
For each vertex, the segment step is the clipped exact quadratic minimizer
up to a small denominator floor. Each accepted update has nonincreasing
empirical risk in exact arithmetic. The starting vertex therefore provides
an empirical upper bound for the final weighted quadratic objective.
This says nothing about out-of-sample dominance, finite-sample calibration
or the ranking by mean RMSE. Refit all maps on the complete training set,
compile linear terms and nonzero kernel terms into a single estimate, then
apply the inverse DCT. The estimator can favor the mean when the measurements
carry little usable signal. It has no per-example access to hidden coefficients.

* Single chooses one global map by out-of-fold mean RMSE.
* Uniform estimates one weight vector shared by all frequencies.
* NoScreen chooses the lowest-risk vertex independently in each band.
* NoSpace removes the extra covariance constructions. It retains harmonic
  continuation and contrast kernels, so it still uses spatial information.
* Adaptive repacks measurements for the previous [kernel](../nextop/kernel.py).
  It keeps all twelve object kernels and five spatial kernels. Empty channels
  are zero, and only the first response channel is scored.

The direct comparison against Uniform is the clearest test of scale-specific
weighting. An improvement over a single kernel need not validate this mechanism.
The DCT defines scales on a fixed grid. This is not evidence of resolution
invariance or of solving an undisclosed PDE from boundary data alone.

## Which information is missing?

[ambiguity.py](ambiguity.py) finds pairs in development data. If two exteriors
are at RMS distance d, adversarial observation errors of radius d/2 can produce
their common midpoint. At that observation the larger reconstruction error for
the two centers must be at least half their RMS distance by the triangle
inequality. The midpoint of their centers attains the bound for this two-object
problem. The conclusion applies neither to the average clean test risk nor to
an assumed stochastic noise process. The finite search does not exclude
additional ambiguities outside the observed objects.

[confidence.py](confidence.py) estimates response spread from exterior neighbors,
compares it with a constant calibration radius, and tests whether rejecting
high-spread cases reduces held-out risk. This separate diagnostic never adjusts
the point forecasts. It is not a proof of conditional coverage.

## Outputs

Each of within, transfer and probe has sparse and dense output directories.
The original 10-way benchmark and the extended tests can both be recovered.

|Location|Contents|
|---|---|
|frozen.json, seal.json, fits.json|Commitment, panel and forecast hashes, trained state digests and deduplicated costs|
|report/abs and report/delta|Paired comparisons, simultaneous limits, per-seed results and costs|
|families|Five-family estimates for the two seven-task evaluations|
|stress/ratios.csv|Reselected minima, same-bank comparisons and stability for all six panels|
|calibration|Within-system predictions of error radii, realized coverage and risk after rejection|

Preserving a digest outside the run directory protects against subsequent
edits. The process provides logical separation of forecasts from scores.
Data packaging necessarily reads raw fields and holds the evaluation labels
in a separate directory. This is not a third-party blind evaluation.

The summary directory contains a small report generated by python -m ident.digest.
For the RB and RBv absolute scores, the parameters directory shows an additional
sensitivity check with one vote per Rayleigh and Prandtl combination. All 35 test
conditions are represented in the in-domain training data. This post-design
check resamples combinations without splitting the trajectories in a group.
The main test uses the original trajectory weighting.
