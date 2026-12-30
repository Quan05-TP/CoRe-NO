# Conditional recovery and value of exterior observations

[Method](CONTRACT73.md) · [Numerical atoms](physical73.py) · [Cross-fitting](routing73.py) · [Structural tests](test_transfer73.py)

## What the model can identify

Fix a hole and a time window. Let \(Y\) be the unmeasured change, \(P=I-\mathbf{1}\mathbf{1}^\top/16\), \(U=PY\), \(H\) the old exterior record, \(X\) the pilot and \(Z_a\) the extra readings under design \(a\). An observation is one scalar at an address. The goal is to estimate a signed contrast field under \(L(d,U)=\|d-U\|_2/4\). The scoring denominator is fixed for every method on the same test recording. Therefore a conditional **geometric median** minimizes the conditional absolute loss. The conditional mean minimizes squared loss. The distinction matters for acquisition and for posterior regions of nonzero radius.

**Two-world obstruction.** Suppose two admissible evolutions induce the same distribution of all available observations but their central contrasts are constant \(u_0\) and \(u_1\) respectively. By the triangle inequality a single estimator has worst-case expected RMS at least \(\|u_0-u_1\|_2/8\). The argument also holds if a design is randomized using the shared pilot distribution. Conditional versions apply on any event where the conditional observational laws agree. A time series can break this symmetry only if its observable distribution differs between the worlds. A correlation estimated on earlier exterior locations is a further assumption about transfer.

**What an additional sensor can distinguish.** For two pilot-compatible hypotheses with prior weights \(p,1-p\) and conditional densities \(f_0,f_1\) for a possible purchase, consider the simple case of deterministic responses \(u_0,u_1\). After seeing \(z\), any conditional median chooses the more probable of the two responses, with the entire segment optimal at a tie. Integrating this loss gives


$$
R_a^*=\frac{\|u_0-u_1\|_2}{4}
  \int\min\{p f_0(z),(1-p) f_1(z)\}\,dz.
$$

For equal odds this is one half of the response distance in RMS units times \(1-\operatorname{TV}(f_0,f_1)\). A sensor that distinguishes identical responses has zero benefit on this subproblem. A sensor with high outcome variance can also have zero value if the two conditional densities agree. The formula is exact under the binary assumptions. In a broader class containing that pair it yields a Bayes lower bound on minimax risk for the specified pilot and experiment. It does not estimate the true error of an arbitrary trained network.

## What a finite Gaussian bank supplies

Consider a fixed candidate \(j\). Its covariance of the observed increments and \(U\) is formed on nominal coordinates and projected to contrasts separately at each tick. Instrument noise is included on the measured increments only. Write \(D\) for the observed contrasts, \(m\) their dimension and \(K_j\) the unit covariance of \(D\). The nuisance amplitude has the common scale prior \(d\sigma^2/\sigma^2\). For a nonzero observation and a nonsingular \(K_j\), integrating over amplitude gives evidence proportional to

$$
 |K_j|^{-1/2}(D^\top K_j^{-1} D)^{-m/2}.
$$

Under that model the posterior mean of amplitude squared is \(D^\top K_j^{-1}D/(m-2)\), when \(m>2\). Standard block elimination gives a linear conditional mean and a scaled Schur complement for the covariance. The implementation uses numerical floors and defaults to a flat evidence vector on vanishing contrasts. A conditional update on zero data with the improper prior is undefined, so this case is a numerical convention.

The pilot basis occupies the leading sixteen coordinates in every experiment. Slower layouts can introduce new temporal differences involving a pilot address. Both endpoints must be pilot addresses to be counted as an observed difference before purchase. The test suite checks this inclusion and recovers the same final Schur complement whether the pilot is eliminated first or at the same time as the extra contrasts.


## Two distinct reasons for uncertainty

Let \(m_j,B_j\) be the conditional mean and covariance of \((Z_a,U)\) before purchase under hypothesis \(j\), with a normalized weight \(w_j\). Given a mixture with those first two moments, put \(W=\sum w_jB_j\), \(B=\operatorname{Cov}_{w}(m_j)\), \(T=W+B\). Define the error of its best affine prediction by

$$
r(C)=\inf_L \operatorname{tr}
   \left([{-L},I]C[{-L},I]^\top\right)/16.
$$

For nonsingular \(C_{ZZ}\), differentiate this quadratic in \(L\) to obtain \(L=C_{UZ}C_{ZZ}^{-1}\). The value is the normalized trace of the Schur complement. Minimizing separately before averaging cannot cost more than minimizing after averaging. Adding a positive semidefinite matrix cannot help a fixed \(L\), and \(L=0\) is always feasible. Thus

$$
\sum_j w_j r(B_j)\ \le\ r(W)\ \le\ r(T)\ \le\ \operatorname{tr}(T_{UU})/16.
$$

The left endpoint requires knowing the law for prediction. The first gap prices the restriction to one common linear response if offsets are supplied by law. The second prices dispersion of law-dependent conditional means under a common affine function. A nonzero second gap can vanish after measurements even if the mechanism remains unknown. These statements concern a moment-based squared-loss problem. A nonlinear decision may have lower risk than the best affine decision under the same mixture. Exact affine risk is computed up to a relative diagonal jitter for the solve.

The selected WithinLaw rule minimizes \(r(W)\) over six candidate layouts. The full affine surrogate is the TotalRisk control. Both use an empirical average of historical log likelihoods and softened pilot weights. Such averaging deliberately tempers dependence among overlapping observations. It is not a calibrated posterior on real instruments. Different answers from these two criteria test the importance of between-law disagreement. Neither can claim exact minimum absolute error, particularly if the real process lies outside the bank.

## When to trust a step

Let \(a\) denote the centered H53 estimate and \(d\) a proposed centered step. The difference between the baseline's squared error and the corrected squared error is
$$
(2\lambda\langle U-a,d\rangle-\lambda^2\|d\|^2)/16.
$$
A positive step improves RMS exactly when \(2\langle U-a,d\rangle>\lambda\|d\|^2\). Projection of the residual onto the segment gives the retrospective optimal step length for this direction. Splitting the actual error in excess of that segment minimum by the sign of the inner product separates direction failures from step-size failures. The segment ends at the deployed step, so this accounting cannot attribute losses to a step that would need extrapolation beyond it. None of those true projections is available at prediction time.


CheckGain uses the spatial RMS gain on exterior proxies, the step angle, and auxiliary probabilities learned on source records. It cross-fits the historical prior on the opposite side of the mask. Two extra factors attenuate the step. The first is a monotone function of the nearest earlier pilot distance in observed kinematics and amplitude. For the second let \(h_j\) be the historical log tilt, \(p_j\) the balanced atom weights and \(L_j\) the integrated contrast likelihood. Put

$$
F(d)=\log\sum_j p_j e^{h_j}L_j(d)-\log\sum_j p_j L_j(d).
$$

For nondegenerate observations \(F(X,Z_a)-F(X)\) is exactly the log ratio of the two predictive densities of the newly purchased contrasts conditional on the pilot, for tilted and original weights. This follows by dividing their joint mixtures by their pilot marginals. The tilt normalization and shared unknown scale constant cancel. The use of untempered log likelihood for this diagnostic is intentional. The inference model uses tempered evidence elsewhere.

This score tests transfer to a new observable marginal only. It cannot certify transfer into the hole without assumptions linking the two. For example, construct two hypotheses with identical exterior covariances and opposite maps from exterior to interior. Their observable likelihood ratio is identically one regardless of sample size. The difference of possible conditional means still sets a worst-case lower bound of half their distance. Therefore the calibration, spatial split validation, paired interventions and failure analysis are essential. The elementary identities above alone do not establish novelty or benchmark superiority.
