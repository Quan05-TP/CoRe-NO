# H12 station choice for resolving the direction of hidden motion

## Budget and controls

Each query provides five archived samples at ten common exterior stations.
The policy sees only these 50 values when it chooses a block of five more
station histories. The second read costs another 25 values. The 15 stations
lie outside the hidden square spanning rows and columns 5 through 14.
The budget assumes buffered histories. A sensor first installed at the
decision time could not supply the preceding four frames.

~~~python
from observatory.h12 import policy

p = policy.fit(x_train, y_train, source_domains)
scores = p.scores(raw_first)   # [N,5,10] -> [N,8]
z, layout_id = p.acquire(archive, "Active")
~~~

The last line implements both indexed reads on an archive of shape
[N,5,20,20]. For logging, reuse the pilot or gather it from the corresponding
columns of z. Each query returns [5,15] in row and column order specified by
p.layouts[layout_id]. Every fold uses the same eight proposals. IDs 0–5
retain the [H11 menu](../h11/POLICY.md). IDs 6 and 7 use Base and Joint
from the [synthetic wave design](../h11/RESCUE.md). Their **coordinates**
are frozen. All eight use the same 72 covariance laws for scoring.

|Arm|Decision|
|---|---|
|Active|Argmax of the eight pilot scores derived below|
|Geometry|Original Farthest layout, ID 0|
|Fixed|Minimum source training risk over all eight layouts|
|Random|Uniform over eight with seed 811249, called once per canonical split|
|H11|Previous center MSE policy over IDs 0–5 with its original flat pilot fallback|

For Fixed, use the same unshrunk H11 predictor on each 75-value source
layout. Divide pooled squared error by pooled true squared center changes
within each source family, then average the ratios with equal family weight.
This selects a fixed layout for the fold. Its optimality is limited to this
training criterion. Random restarts the generator on each call.
Each arm has its own 75-value budget. Pooling measurements across arms
would invalidate the comparison. Layouts can expose different values
and selection costs differ. The H11 comparison changes both menu and
objective, so it cannot isolate the contribution of the objective.

## Which directions can a new reading distinguish?

Condition on the normalized pilot A using the tempered 72-law mixture,
free common level, noise and estimated scales in [H11](../h11/POLICY.md).
Apply a separable orthonormal cosine transform to the central 4 by 4
change from time +1 to +2. Write $D_j$ for a coefficient and $S_j$ for
its sign. This separates mean change from finer spatial variation.
Let B be one prospective 25-value block. No values of B enter selection.

Use a conditional Gaussian approximation within each law with coefficient
mean $\mu_j$ and variance $v_j$. Gaussian regression of B on $D_j$ gives

$$
s_j=E[S_j]=\operatorname{erf}(\mu_j/\sqrt{2v_j}),\qquad
\operatorname{Cov}(B,S_j)=\operatorname{Cov}(B,D_j)
\sqrt{\frac{2}{\pi v_j}}\exp(-\mu_j^2/(2v_j)).
$$

The multiplier is the derivative of the sign mean. It suppresses
observations that primarily refine the magnitude of an already certain
sign. Across laws, with pilot weights w and law-specific block mean b,

$$
C_j=E_w[\operatorname{Cov}(B,S_j\mid\ell)]+\operatorname{Cov}_w(b,s_j),
\qquad V=E_w[\operatorname{Var}(B\mid\ell)]+\operatorname{Var}_w(b).
$$

The second term in $C_j$ rewards blocks whose readings distinguish
opposite directions predicted by competing laws. Even a high variance
block has zero score if all its sign cross covariances vanish.
Weight each direction by its fraction of predicted energy,
$q_j=E_w[v_j+\mu_j^2]/\sum_k E_w[v_k+\mu_k^2]$. The score before the
switching cost is

$$
G(B)=\sum_j q_j C_j^\top V^{-1} C_j.
$$

For an affine sign update with slope h, the reduction in squared risk
is $2h^\top C_j-h^\top Vh$. Completing the square gives the maximizing
slope $V^{-1}C_j$ and the expression above. This identity holds for the
assumed moments. The best affine sign update may miss nonlinear evidence.
It cannot establish a gain in classification accuracy or field error for
a downstream reconstructor. The finite covariance bank may assign low
gain to a genuinely informative measurement in an unfamiliar system.

Center and RMS-normalize the entire pilot per trajectory. When every
station has temporal range below $10^{-8}$ in these units, set all raw
gains to zero. Add $10^{-4}$ to the Fixed score to represent the cost of
switching. This development choice used source pilot diagnostics. It
discourages changing layouts for negligible expected advantage. Static
pilots therefore choose Fixed. All arms still read exactly 75 values.
Subtract the bonus from the recorded Fixed column to recover raw gains.

## Tests and source-only diagnostic

Run with one BLAS and OpenMP thread from the checkout.

~~~sh
python -B -m unittest observatory.h12.test_policy -v
python -B -m observatory.h12.test_policy --source ../work/h11_data/source
~~~

Seven synthetic tests cover read counts, poisoning unread data, changing
follow-up values with pilots held fixed, H11 compatibility, decision
invariances, fixed risk minimization, the conditional variance via an
augmented kriging solve, Gaussian sign moments and a pair of opposite
candidate responses with equal proposal variance.

The source training diagnostic used 192 trajectories per family per
eligible fold. Each family reappears in two folds. Counts below are
descriptive and convey no test performance.

|Excluded family|Fixed ID|Training family|Active switches away from Fixed|Median max raw gain|
|---|---:|---|---:|---:|
|Acoustic|0|RB|57|0.000152|
|Acoustic|0|CFD|124|0.076343|
|RB|0|Acoustic|0|0.000160|
|RB|0|CFD|124|0.076343|
|CFD|6|Acoustic|0|0.000160|
|CFD|6|RB|47|0.000152|

Active never switched on these Acoustic pilots. Joint was never selected
on these source samples. Any claim of acquired information on acoustics
requires evidence beyond these scores. On this CPU the initial fit took
2.40 seconds including table construction, subsequent fits 0.21–0.22
seconds, and each scoring pass over 384 pilots 0.26–0.28 seconds.
