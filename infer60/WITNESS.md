# Inferring useful propagation without identifying a unique equation

The signed one-step increment on the hidden four-by-four patch has a constant mode and fifteen spatial degrees of freedom. A model can infer a level accurately while predicting all fifteen as zero. [H60](THEORY.md) derives a local improvement criterion for the spatial norm. [H61](BOUNDS.md) gives a bracket on the expected squared error in a specified mixture. This experiment tests a different assumption. We ask if a candidate that fails a prediction task at measured stations should control any mode inside the unmeasured region.

## 1. Exterior prediction as a measurement of transfer

Use the previous levels $u$ and last increments $d$ on 24 or 32 symmetric stations. Older values and the landmark remain available to H53. For each of 63 candidates, covariance conditioning on $u$ gives a direction $f$ on the stations, a direction $h$ in the interior and a residual block with station covariance $K$, cross covariance $C$ and interior covariance $V$. Work on the centered interior, so $h,C,V$ include the centering projection. Fit an unknown constant exterior offset $\alpha$ and a signed standardized coefficient $\beta$ with unit ridge penalty. Conditional on $u$, the working predictor is

$$
 d=\mathbf 1\alpha+f\beta+\epsilon,\quad Y=h\beta+\eta,\quad
 \operatorname{Cov}(\epsilon,\eta)_{\rm joint}=
 \begin{pmatrix}K&C^\top\\C&V\end{pmatrix}.
$$

The coefficient is independent with unit variance. Let $P=K^{-1}-K^{-1}\mathbf1(\mathbf1^\top K^{-1}\mathbf1)^{-1}\mathbf1^\top K^{-1}$. The penalized normal equations, or the Schur complement in $\alpha,\beta$, give

$$
s=(1+f^\top Pf)^{-1},\qquad \hat\beta=s f^\top Pd,\qquad
T= CPd+(h-CPf)\hat\beta.
$$

For weights that must cancel the offset, the covariance of the prediction error is $V-CPC^\top+s(h-CPf)(h-CPf)^\top$ in unit-scale coordinates. This is a prediction error covariance under the working model. No coverage claim for unknown materials follows.

**Leave-one-increment identity.** Put $H=P-s(Pf)(Pf)^\top$. The error on station $i$ when its increment is withheld but its previous level remains is $(Hd)_i/H_{ii}$. In fact $H$ is the generalized residual precision for the covariance $K+ff^\top$ with unpenalized intercept. It annihilates constants. Holding $d_{-i}$ fixed, minimizing the profiled quadratic $d^\top H d$ over $d_i$ gives $d_i-(Hd)_i/H_{ii}$. Completing the square in a block ordering with the missing value last shows this is precisely the fitted intercept plus the conditional linear update from the remaining observations. Equivalently, at the minimizing value the missing residual has zero precision score and the reduced normal equations are unchanged. Positive instrument noise and at least two stations make every $H_{ii}>0$. The statement holds for fixed level features. A common rescaling or shift of all increments commutes with the omitted-value predictor because it is linear and reproduces constants. Multiply the normalized omitted error by the packet scale to recover the physical error. The empirical summaries themselves use the entire packet. They are deployment features, not fresh test outcomes.

The GPU implementation [innovation.py](innovation.py) factors stationary blocks for every geometry once. The dynamic rank-one operation is per packet. The [independent check](test_innovation.py) explicitly deletes a row and solves the reduced system in float64 for 63 priors, 18 geometries, and each symmetric station. The maximum absolute discrepancy across these checks was 0.000003015 for a normalized omitted residual and 0.000001213 for a centered coefficient prediction. The calculation assumes a fixed basis and ridge, unit-scaled increments and a linear coefficient. Selection of a prior or an architecture uses additional information and enjoys no leave-one-out unbiasedness guarantee.

## 2. What the exterior cannot certify

Two latent models can induce exactly the same distribution for all exterior readings, including all actions, and assign response $T$ and $-T$ with equal probability. For every measurable decision and decoder, the mean of the two conditional norm errors is at least $\|T\|$ by the triangle inequality. Randomizing a purchase or optimizing fit to exterior measurements cannot resolve this pair. The best error equals that of a flat spatial prediction. Agreement at the exterior is therefore a falsification check for a proposed law, never proof of transport into the interior.

For a finite collection of competing cross-covariances, write $T_m=T_m(x)$ and suppose the estimator uses $a$ and the deployment conditional mean lies in their convex hull. Then $\sup_m\|T_m-a\|$ is exactly the maximum distance from $a$ to a possible mean. Convexity gives the upper bound and the vertices are feasible. This bounds uncertainty in the conditional mean only. For a decision under norm risk, a bound on mean alone is insufficient. A distributional condition that does suffice is the Wasserstein perturbation bound in [BOUNDS](BOUNDS.md). Neither hull membership nor the radius of a shift follows from the pilot.

[Witness](atlas62.py) estimates components from the constant-free DCT modes in three bands with squared frequencies $1$, $2$ through $5$, and above $5$. These bands are complete under quarter turns and reflections. H53 supplies the mean and the signed neural reconstruction. Its internal radial head can retain distinct signs by radius and uses a single majorization update. The published H53 plane path is also available. The controller sees the exterior errors, residual dispersion, alternative propagations, and directional agreement on each band. It learns three signed changes of loss, relative to the neural branch, under a source-only training distribution. The potential gain of changing from $a$ to $b$ on truth $y$ uses the rationalized difference of distances

$$
\frac{\langle a-b,a+b-2y\rangle}{(\|a-y\|+\|b-y\|)\|a-b\|}\in[-1,1].
$$

Set the fraction to zero when the denominator vanishes. This is the gain per unit displacement by expansion and the reverse triangle inequality. The model predicts these three scalar contrasts, then learns a mode-dependent combination. There is no theorem saying the chosen mixture of components attains the best gain. Only the external test can tell if this training scheme improves transport. The H53 path itself is independently assessed, together with variants that omit each source of evidence.


## 3. What information an acquisition policy needs

Let $X$ denote the observed pilot. In a paired simulated world, $L_a$ is the spatial norm error of the same frozen decoder if action $a$ is purchased. All quantities below are conditional on $X=x$. No optional observation is available to the policy at test time. Assume $\mathbb E\max_a L_a<\infty$. Define the per-world regret $g_a=L_a-\min_j L_j$, $D=\sum_a g_a$, $p=g/D$ when $D>0$. Use $p=0$ on ties of all six actions. If $\mathbb E D=0$ then all actions agree in loss almost surely. Otherwise let $Q$ have density $D/\mathbb E D$ relative to the conditional world law. The first two moments of $p$ under $Q$ are
$$
m=\frac{\mathbb E g}{\mathbb E D},\qquad B=\frac{\mathbb E[Dpp^\top]}{\mathbb E D},\qquad m=B\mathbf 1.
$$
For any actions $a,b$,
$$
\mathbb E[L_a-L_b]=(\mathbb E D)(m_a-m_b).
$$
Thus $m$ suffices for the Bayes action on the original expected **norm** risk. Every pilot-dependent positive rescaling of all losses and every world-specific common loss offset drops out. The source-defined change of measure gives ambiguous high-stakes worlds appropriate weight. Giving equal weight to every world's normalized regrets changes the target. The network fits the matrix $B$ by weighted cross-entropy with soft target $pp^\top$ and a weighted squared penalty on the first moment. At the population optimum the correct moments minimize both terms whenever representable. The parameterization uses six nonnegative simplex atoms with learned weights. This guarantees a valid covariance, but it need not express all possible completely positive moment matrices.

**Distribution shifts.** Allow a density ratio $r$ relative to the size-weighted law $Q$ with $\mathbb E_Q r=1$, $r\ge0$ and $\mathbb E_Q(r-1)^2\le \rho^2$. For $d=p_a-p_b$, write $\mu=\mathbb E_Q d$ and $\sigma^2=B_{aa}+B_{bb}-2B_{ab}-\mu^2$. Cauchy–Schwarz gives
$$
 \sup_r \mathbb E_Q[rd]\le\mu+\rho\sigma .
$$
The bound is attained if $\sigma=0$ or $1+\rho(d-\mu)/\sigma$ is nonnegative almost surely. If positivity binds the bound may be loose. The uncertainty class on $Q$ is a modeling decision. It does not imply the same chi-square radius on the population of raw, unweighted worlds.

Taking the largest bound over $b$ upper-bounds the regret of purchasing $a$ relative to the best single action under a shift. A policy can minimize that maximum. A maximum of zero (including comparison to itself) certifies optimality **only** for that ambiguity set with the true conditional moments. Estimated moments and a radius chosen on the source do not give a distribution-free certificate. Taking radius zero recovers expected loss minimization. For estimated pairwise upper bounds within $\delta$ of the true upper bounds uniformly, the selected upper bound is within $2\delta$ of the optimal upper bound, by applying the uniform error before and after minimization. If all the bounds are tight, this also controls robust regret. The proof does not imply dominance of our trained decision over every simulator. [test_policy62.py](test_policy62.py) independently checks the regret identity, finite-world equality cases and gradient paths.

The scientific question is whether the estimated cross-action moment is a transferable measure of remaining ambiguity. Compare the robust policy with its zero-radius variant, a diagonal proxy, an unweighted fit, a shorter pilot, a larger shift allowance, all prior learned policies retrained for the same decoder, fixed placements, and frequency-matched random acquisition. A full grid of decoder-policy combinations tests dependence on adapting to a particular decoder.
