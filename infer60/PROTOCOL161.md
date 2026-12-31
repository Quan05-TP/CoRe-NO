# H160–H161 · Preregistered test of transport from exterior changes

[Records and exclusions](RESERVE153.md) · [Control lock](probes154/sealed.json) · [Estimator](hull160.py) · [Development](dev160.py) · [Forecast](predict161.py)

## What can be recovered?

For a fixed observation $o$ and a set of admissible states, let $C(o)$ be the closed convex hull of possible centered target changes, expanded by a closed RMS ball of radius $\rho$. All vectors are in the centered 16-pixel subspace, with inner product $\langle x,y\rangle=x^\top y/16$. Write $a$ for a reference reconstruction. A useful identifiable object even without point recovery is a direction that improves on $a$ for every $y$ in $C(o)$.

For nonempty compact $C(o)$,
$$
\max_d \min_{y\in C(o)}
 \{\|y-a\|^2-\|y-a-d\|^2\}=\mathrm{dist}(a,C(o))^2.
$$
The point $p$ nearest to $a$ exists by compactness and is unique by convexity. No choice can exceed this bound at $y=p$. For $d=p-a$, the projection inequality $\langle y-p,p-a\rangle\ge0$ attains the bound uniformly. Thus a uniformly improving correction exists exactly when the reference is outside this response set. A nonzero diameter leaves a separate obstruction to point recovery, since any reconstruction has worst-case RMS error at least half the diameter by the triangle inequality. These are consequences of convex projection, not new general projection theorems.

We instantiate the set with a *hypothesis* about the response. Fit 24 laws from [H159](RECOVERY159.md) and retain those whose observable loss is within 0.52 of its minimum. The loss combines historical fit, held-out time, current fit, previous pilot fit, and risk and amplitude penalties. Estimate a radius from these exterior residuals. Obtain a direction $u$ of norm at most one from 32 Frank–Wolfe iterations on the unexpanded hull relative to $a$. A finite-step certificate is
$$
b=\max(0,\min_j\langle x_j-a,u\rangle-\rho).
$$
With $d=\alpha b u$, $0\le\alpha\le1$, the squared loss improvement is at least $(2\alpha-\alpha^2)b^2$ **conditional on membership**. This follows by expanding the two squared norms and bounding the support of the radius ball. It also gives the sign for unsquared RMS. It is not a coverage guarantee, a posterior probability or an optimal design of observations. The bound concerns Cert160. The mixed primary below has no such guarantee.

## Development evidence

[Eight randomized checks](probes160/test.csv) included 1,248 constructed targets, a degenerate case and an adverse radius perturbation. The largest residual in the worst-direction identity was below $1.2\times10^{-15}$. Removing other current requests left the first prediction unchanged within tolerance. [Scores](probes160/group.csv) are exploratory single-slot results on older and synthetic records.

| Far gap | Lens160 | Anchor160 | Proposed160 | Ungated160 |
|---|---:|---:|---:|---:|
| Eight earlier public panels | .837328 | .837329 | .837328 | 1.233143 |
| Eight narrow synthetic laws | .181467 | .752744 | .180990 | .267403 |
| Eight broad synthetic laws | .830203 | .934384 | .824559 | 1.173431 |

The gains on the public panels were negligible and Plain160 did better there (.835853). The narrow synthetic family shares the candidate representation. The new test asks whether the conditional effect transfers under external distribution shift. H160 archive SHA-256 `1db20238c6413b2fdb1efc79d42fed952ac8c1badb75f05b9e3def05939053bc`.

## Decision fixed before evaluation

* The primary is **Lens160**, a blend of 56% history-adapted anchor weights with 44% fixed spatial weights, then a gated update towards 60% weighted dynamical prediction and 40% conditional correction endpoint. The gate depends only on recorded exterior diagnostics. No switching by panel or clock. Gap 14, time clock, shape metric. Report gap 4, full change with the same level for all, and the fixed-update clock separately.
* All 341 H154 outputs are included, with source weights and history protocols unchanged. Add 52 H160/H159 columns including the primary, 11 H156 columns, and 20 new versions with the identical law fit, weight, radius, and 32-step projection applied relative to each comparator itself. This includes H53, the smooth, long and anisotropic kernels, AKR, Trace, Memory, the H145 transfer and six H118 families both before and after transfer. The selected method and controls receive identical exterior observations. Retain the H149 time and step comparisons for the learned part. The head-matched controls receive an equal extra solver schedule. Record common work once. This does not equalize total costs of dissimilar source models. Include every competitor, even ablations, in the hardest comparison.
* Compute the sum of patch RMS errors divided by the sum of patch RMS target magnitudes per panel. Center response and estimate per patch for shape. Average the eight slot ratios, then average all eight panels with equal weights. A zero denominator is undefined and must be disclosed. Do not pool times as independent records. Validate the calculation independently with Helmert contrasts.
* For 10,000 paired bootstrap draws using seed 16116273, resample 30 complete trajectory indices with replacement jointly for all panels and eight training slots with replacement jointly for all methods and panels. Recompute every ratio and competitor minimum in each draw. Report best single common competitor and mean of best separate competitors. Positive margins favor Lens160. Use two-sided percentile intervals with 95% marginal macro coverage and Bonferroni tails .025/8 for the eight panel comparisons. These are empirical uncertainty summaries, not exact finite-sample guarantees for tied minima.
* Require all eight adjusted panel lower limits and both macro lower limits above zero versus all 423 alternatives for a stable overall win. For the mechanism separately require positive common macro lower limits against the anchor and each of Proposed160 (no projection mixture), Sign160, NoState160, and Cert160. Use paired family tails .025/5. Sign reversal is an intervention on the predicted increment, not a reversed movie. Report old comparators, best fixed head-matched alternatives and the three Carbon proposals even on failure.
* Audit the assumed set on all requests and those with gate above 0.5. Project the truth only **after** forecasts are sealed. Its distance to the unexpanded hull has a lower bound from supporting directions and an upper bound from feasible projections. Count confirmed inclusions, exclusions and unresolved cases. Check the finite-step gain inequality on inclusions, and report unconditional violations. Forecasts are never changed by this diagnostic. All additional analyses and redesigns on these labels are exploratory.

Use the original trajectory index for all resampling blocks even where repeated initial conditions were not detected. Data preparation, fitting, forecast, scoring and statistics stay on the cluster. Publish prediction fingerprints before opening the answers.
