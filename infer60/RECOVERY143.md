# H141–143 · When should a strong estimator move?

[Measurement and reference interface](batch141.py) · [Proxy directions](lens142.py) · [Earlier systems](dev142.py) · [Directional results](probes142/averages.csv) · [Learned curves](rise143.py) · [Grouped evaluation](fit143.py)

The score used in [H132](RUN133.md) measures a sum of patch RMS errors. The denominator depends only on the true data. For one fixed system it suffices to minimize the **sum of norms** of the residuals. Normalizing every target to unit RMS and scoring each equally would change that target. When comparing several systems we average system scores, so each system contributes its own common normalization. The large gap between squared and unsquared improvements on Bump motivates modeling this loss directly.

## Conditional recoverability of a proposed change

Fix all permitted observations $o$ and a predictor $b=b(o)$. Let $R=Y-b$, where $Y$ is the true signed change after removing its spatial mean. Use $\|v\|=\sqrt{\sum_{i=1}^{16}v_i^2/16}$ throughout, with its induced inner product. Assume finite conditional first moment. Let $d=d(o)$ be a nonzero candidate change, and
$$
G(u)=\mathbb E[\|R\|-\|R-u d\|\mid o].
$$
On any compact interval it is concave, $\|d\|$-Lipschitz and zero at the origin. For positive steps on that ray there exists an improvement if and only if
$$
G'_+(0)=
\mathbb E[1_{\{R\ne0\}}\langle d,R/\|R\|\rangle\mid o]
-\|d\|\Pr(R=0\mid o)>0.
$$
The first term rewards signed agreement with the **unit residual**. The second term matters when a predictor already hits the field exactly. To prove this, differentiate from the right on each sample using the triangle inequality for domination. A positive right derivative implies an improvement sufficiently near zero. A nonpositive one bounds the entire ray from above by zero. A large squared-error gain on a rare large residual has no comparable implication here.

A stronger test concerns a closed convex cone $C$ of available directions. Define $a=\mathbb E[1_{\{R\ne0\}}R/\|R\|\mid o]$ and $p=\Pr(R=0\mid o)$. Maximizing the right derivative over directions of norm at most one in $C$ gives $(\|\Pi_C a\|-p)_+$. This follows from the orthogonal decomposition of $a$ into its cone and polar projections. Use the normalized cone projection when the difference is positive, otherwise choose zero. Testing one ray at a time need not find the best direction of the cone.

## A finite-grid guarantee

Let $0=u_0<\cdots<u_L=U$ and $d_j$ be candidate directions. For every nonzero $d_j$ the sample gain secants
$$
W_{jk}=\frac{\|R-u_{k-1}d_j\|-\|R-u_kd_j\|}
{(u_k-u_{k-1})\|d_j\|}
$$
are nonincreasing in $k$ and bounded by one in magnitude. This is immediate from convexity and the reverse triangle inequality. Set them to zero when the direction vanishes. If $\mu_{jk}=\mathbb E[W_{jk}\mid o]$, summing the scaled conditional secants gives the *exact* conditional gain at every knot including cases with zero residual. It is sufficient to learn these scalars, not an identifiable PDE parameter.

Suppose all $\mu_{jk}$ are within $\epsilon_{jk}$ of their estimated values simultaneously. Let $L_j(k)$ be the cumulative gain formed with lower slopes $\hat\mu_{jk}-\epsilon_{jk}$, including knot zero. Put nonnegative weights $w_j$ summing to at most one on nonnegative lower gains. The residual weight stays at the anchor. By convexity of the loss the predicted field $b+\sum_j w_j u_{k_j}d_j$ has true conditional gain at least $\sum_j w_j L_j(k_j)$. For the single best lower gain the regret to the best point on any one continuous ray is bounded by
$$
\frac12 \max_k(u_k-u_{k-1})\max_j\|d_j\|+
2\max_j\big[\|d_j\|\sum_k (u_k-u_{k-1})\epsilon_{jk}\big].
$$
Round the best point to the nearest knot and compare its estimate with the maximum lower estimate. The guarantee is restricted to the listed rays and interval. An interior convex combination may do better. There is no distribution-free claim that the slope error bounds hold after a change of physics.

## Implementation and limitations

Dense is fixed. H142 compares a frozen H53, five classical predictions and eight covariance predictions at the same sites. Compute each estimate at each of the 20 proxy windows and the query. The 16 measured center increments used for these proxy costs belong to exterior history. Draw no measurement at the requested center. Evaluate signed first variation and endpoint gain in each of four location blocks, along with the dispersion between locations. An additional diagnostic rotates or reflects measured residual directions by the same eight square transforms as their exterior increments, and uses sign agreement of measured sites to align them. A single asymmetric landmark is ignored in this comparison only. It is available in the input to other estimators. The observations are held fixed across methods.

H143 adds one learned readout and uses the same observations. The supervised response is a vector of six bounded slopes on knots 0, .10, .25, .45, .70, 1, 1.25. The decreasing prediction is represented as one minus twice a cumulative probability. Another head estimates typical clipped absolute error. Subtracting a fraction of that estimate is a heuristic. It is **not** a simultaneous confidence bound. The Direct and Squared settings change the loss weights on the same architecture and retain a small slope penalty. Each uses the same draw schedule, initialization scheme, width and number of steps for a given split. No masking control is described as an independent refit unless the layer was trained again without that branch's inputs. The first derivative and history summaries operate on normalized fields. All reported scores are in the original scale.

H142 reports all 19 rules and H143 holds out seven groups. Its six source-group checks retrain the correction without those labels. The three remaining challenge datasets are held out together. The sources, held-out groups and previous exploratory scores have already been examined. These figures cannot count as fresh public tests. The [H140 reservation](RESERVE140.md) remains separate.

## Results

All runs use A800 devices. There are 168 grouped fits (7 training sets × 8 source replicas × 3 training objectives). Each trajectory of weights supplies checkpoints at 128, 384 and 768 updates. Comparing steps does not triple the number of independent fits. The maximum error in the telescoping identity checked on the full set of 24 panels per replica was below $2\times 10^{-15}$. The maximum absolute error is in normalized double precision. Kernels use the 30-member H102 implementation, with a subset made available for the decision. One reader is H117 Current in this analysis. Entries below are means of ratios across the corresponding panels. Public development means Thermal, Scatter, Elastic. Challenge denotes Vortex, Arena, Drop. Lower values are better. The gap columns are far and near.

| Method | Sim 14 | Sim 4 | Public 14 | Public 4 | Challenge 14 | Challenge 4 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen H53 | .93836 | .34759 | .66270 | .44466 | 1.01255 | .62160 |
| H142 Anchor2 | .89713 | .25332 | .63963 | .41689 | .97448 | .61902 |
| H142 Support .15 | .90134 | .26264 | .63951 | .42459 | .99609 | .61615 |
| H143 Curve 128 | .89780 | .25374 | .64822 | .42502 | .99449 | .61208 |
| H143 Curve 384 | .89536 | .25325 | .65286 | .42186 | 1.00051 | .61698 |
| H143 Curve 768 | .89864 | .25343 | .65578 | .43959 | 1.00800 | .61906 |
| H143 Direct 384 | .91247 | .25566 | .66627 | .43804 | 1.00161 | .62101 |
| H143 Squared 384 | .90968 | .25855 | .69509 | .44128 | .99978 | .62116 |
| H143 Curve 384, no reader action | .89518 | .25279 | .64861 | .41916 | 1.00034 | .61754 |

The no-reader intervention keeps the trained model and the reader features while blocking the action. The comparator called Uniform uses power one on the positive gains. Its weights are proportional to predicted gain rather than equal. More optimization did not fix transfer. The score-matched estimator improves over H53 in many grouped averages and still loses to simpler external calibration on the far public and challenge panels. Neither numerical consistency nor a better average establishes calibration of the slope errors.

[H142](probes142/manifest.json) `0e29ea87c26e31221d7d67712bcd0825b202c8e3cdbf0d7c3144d70090c92c17`. [H143 results](probes143/mean.csv) · [All scores](probes143/full.csv) · [Manifest](probes143/manifest.json) `37e50e873eafbab4d7cb81791dd17f3b2d2053872037cacb8fa0109b701fa544`. In the grouped export the activity, alternate, forecast and gain diagnostics always refer to the primary Curve action at the corresponding loss family and step. Only error is specific to the reported method column.
