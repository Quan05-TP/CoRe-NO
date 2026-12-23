# Repeated initial states and what an additional scalar resolves

This is a separate forecasting experiment, outside the spatial
reconstruction leaderboard. It measures a property the spatial data
cannot establish on their own. For the same *delivered* coarse
initial information, how much do later realizations differ? How
much of that difference can a second measurement resolve?

We use the public [coarse-grained forecasting benchmark](https://arxiv.org/html/2611.00686v1)
and redistribute no raw simulation fields. Each of its five systems
has 80 source groups and 10 test groups. [Source code and fixed
revisions](ensembles.py). Read the first 48 realizations from each
training group and first 256 from each test group. The first 196
real coefficients form the scalar field. Omit the velocity channels
in [heterogeneous waves](https://huggingface.co/datasets/coarse-grained-forecasting-benchmark/het-waves)
and [Klein–Gordon](https://huggingface.co/datasets/coarse-grained-forecasting-benchmark/nonlinear-kg).
Other systems are [2D Euler](https://huggingface.co/datasets/coarse-grained-forecasting-benchmark/euler),
[SQG](https://huggingface.co/datasets/coarse-grained-forecasting-benchmark/sqg)
and [passive scalar](https://huggingface.co/datasets/coarse-grained-forecasting-benchmark/passive-scalar).
This modifies the information set of the original benchmark.

The [split](grouped.py) rounds the scalar field at index zero to
10⁻⁶ and asserts exact equality across the group and disjointness
across source and test. All 196 coordinates at zero are the common
starting information. Each of 75 further observations can measure
one scalar coefficient at one of indices 1 through 8. Target indices
are 10, 16, 24 and 40 for each of 196 coordinates.

## A lower bound with no assumption on the form of the predictor

For fixed delivered initial information s let Y and Y' be independent
draws conditioned on s. Any deterministic forecast f(s) satisfies

    E ‖Y−f(s)‖² = ½ E ‖Y−Y'‖² + ‖E[Y|s]−f(s)‖².

Adding independent forecast randomness cannot lower the squared risk.
For a Euclidean error without the square, the triangle inequality
gives a lower bound ½ E ‖Y−Y'‖. Only the squared identity is sharp
without further assumptions. A finite-sample bound requiring no iid
assumption follows by replacing expectations by empirical averages
and using all pairs **including** the diagonal. In particular, the
empirical within-group variance is a bound for a common prediction
on the archived sample. The sample variance with denominator n−1
instead estimates the population term under iid sampling.
Neither bound applies unchanged to a predictor that sees extra data.

## Conditional designs

Use training group centers to form x and y, the residual observations
and residual targets. At test time the action plan and regression
matrix are fixed before gathering any reading. Predicting the contrast
between realizations i and j with A(xᵢ−xⱼ) needs no mean at this stage.
One can equivalently predict A xᵢ independently and form differences
in the scorer. The contrast removes systematic errors shared within a
group. We report single-realization errors separately.

Let Σ be the joint covariance and let v, b be a prospective action's
current residual variance and cross covariance with the target. Its
linear risk decrease is bᵀb / v, from minimizing the squared residual
over its coefficient. Residualize all remaining actions by the same
Schur update. This greedy choice is exact at the next step in the
specified linear working model. It carries no guarantee of a globally
optimal set. In particular, the largest variation can be unrelated to
the future. The [fast rule](spectral_design.py) maintains a Cholesky
factor and the squared column norms. It is checked against the [direct
updates](budget.py).

A high-dimensional estimate may mistake sampling noise for cross-mode
transfer. Estimate the off-coordinate signal by the Frobenius inner
product of moments from odd and even source groups. The expectation
equals the squared population norm given independent, identically
distributed groups. Divide by the squared norm of the mean moment,
clip to [0,1] and average the factors for the observation covariance
and cross covariance. Apply that shared fraction to entries between
different coefficient indices. This convex combination of a joint
covariance and its coordinate blocks preserves positive semidefiniteness.
The ratio is an estimator, with no claim of finite-sample unbiasedness.
Add ridge 1.5% of mean input variance on the diagonal.

## Train-only development

Use the first 60 source groups after sorting identifiers and validate
on the remaining 20. Table entries give the mean percent reduction in
within-group squared risk at 75 measurements. [All 95 trials](contrast.json)
include horizons and ordered action indices. Historical tuning can
benefit all methods. Formal runs must refit on the entire source split.

|System|Estimated mixing|All off-coordinate entries|Same index only|Last frame only|Uniform|Random|
|---|---:|---:|---:|---:|---:|---:|
|Heterogeneous waves|74.21|74.64|35.72|74.14|39.84|35.38|
|Nonlinear KG|7.12|4.09|7.12|5.86|1.73|2.10|
|Passive scalar|71.18|71.94|18.80|71.12|48.94|42.01|
|Euler|3.56|−0.26|3.57|3.54|0.37|0.31|
|SQG|7.38|3.94|7.38|7.38|0.83|1.22|

Earlier frames add little in four systems over restricting the same
greedy design to frame 8. A high recovery fraction alone would be
insufficient evidence of a superior temporal policy. The data support
testing which cross-coordinate couplings are repeatable, alongside a
fixed-index restriction, full covariance and strong last-frame control.

## Held test commitment

Freeze the complete fixed linear maps and acquisition order on all 80
training groups before opening any of the 10 test groups' outcomes.
Each method receives the same scalar at index zero, at most 75 subsequent
coordinates, and one matrix fit for each of three prefixes. Compute is
limited by a common 1,568 by 1,568 covariance, the corresponding response
moment and 75 Schur steps, without a wall-time claim. The Auto methods
use two half-sample moments in addition to the full moment. Competitors
can use the same estimate. Simpler restrictions can be faster.

Use Conditional_Auto for both outcomes. The 75-reading endpoint averages
the ratio of within-group squared errors to within-group variation,
one vote per group. Score skill as 100 times one minus the ratio.
For single-realization scores replace both quantities by uncentered
squared error and the error of carrying the delivered initial field
forward. Conditional_Auto uses a source-only diagonal initial predictor.
For each target, the same coefficient is used independently on each
realization. No other realizations are available in deployment. Report
the prefixes at 16 and 40, and four horizons separately, as diagnostics.

Compare to every rule in [the roster](repeat_freeze.py), including
same-coordinate, full covariance, last-frame, joint magnitude, static,
uniform and random decisions. Three alternate center rules are scored
only in the second race since the contrast cancels the center. Reselect
the best competing rule after every bootstrap draw, using 10,000 paired
resamples of ten entire groups. Report the 2.5% and 97.5% endpoints
and how many groups beat every other rule. All five systems count.
Positive lower endpoints in both races are required to report a stable
gain on a system. This is a measurement decision experiment on scalar
spectra, separate from the eight-replica reconstruction experiments.

Run `python -m observatory.h19.repeat_freeze SOURCE FROZEN`, then commit
the digest of FROZEN/lock.json. Only after that step run
`python -m observatory.h19.repeat_score SOURCE LABELS FROZEN DIGEST OUT`.
Verification from published statistics takes just OUT and DIGEST.
