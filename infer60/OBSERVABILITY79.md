# H79 · An observability diagnostic with privileged dynamics

[Scored experiment](RUN79.md) · [Fourier measurement rows](oracle79.py) · [Gaussian proxy](oracle79/uncertainty.csv) · [Realized error](privileged79/error.csv) · [Computation](privileged79.py)

**Both analyses are post-score diagnostics and use information excluded from the competition.** The first is an uncertainty calculation under a specified prior. The second measures errors on the actual trajectories. Neither is an alternative leaderboard entry, a universal lower bound on the score, nor evidence that the new estimator recovered the equation.

## Construction

Use only the registered distance 14, the same individual packet choices and the same 288 trajectories. Provide each diagnostic with the true evolution coefficient, timestep, spectral envelope and domain, including the orientation of the initial spectrum, which the competing methods never receive. Keep only one half of the nonzero disk in Fourier space. Use the real and imaginary parts as coordinates. For a spatial address, multiply the Fourier basis at that address by the mode-specific time propagator. Taking the real part turns this into a row of a real matrix. For Cattaneo, use both temperature and normalized initial rate columns. Check the rows against archived readings by reinserting the actual initial coefficients, including conjugate symmetry. The latter step is for verification alone. Its maximum discrepancy is 2.33e−7 or less after float32 sensor rounding.

Form the initial prior by scaling each real and imaginary coefficient by the registered annular envelope divided by its Euclidean norm over the half disk. Averaged prior point variance at time zero is one. In these coordinates assume $z\sim\mathcal N(0,I)$, $h=Hz+\epsilon_h$, $x=Xz+\epsilon_x$ and $y=Tz$. Here $H$ has 4,060 rows and $X$ uses either 27 pilot values or 75 values with a single packet. $T$ takes the signed difference of 16 internal values between the last two frames and removes its spatial mean. The independent noise standard deviation $\sigma$ equals either 0.0001 or 0.01 in normalized initial units. The simulator uses fixed realized initial RMS, with rounded observations. It does not draw this added noise. The two levels are sensitivity parameters for inversion.

## Conditional uncertainty and identification

Let $P=I+H^\top H/\sigma^2$. Completing the square gives the conditional mean $m=P^{-1}H^\top h/\sigma^2$ and covariance $P^{-1}$. Write $J=X P^{-1} X^\top+\sigma^2I$. After the packet the conditional mean and covariance of the spatial change are

$$
\mu=T m + T P^{-1}X^\top J^{-1}(x-Xm),\qquad
V=T P^{-1} T^\top - T P^{-1} X^\top J^{-1} X P^{-1} T^\top .
$$

These formulas follow by applying the same square completion to the stacked observations. Equivalently, the updated residual is Gaussian and uncorrelated with the available data, so it is independent of them. The subtracted term is positive semidefinite. For a fixed parameter and fixed geometry, posterior covariance does not depend on the observed values. A particular value of the pilot can still matter when it updates uncertainty over the parameters. When those parameters are uncertain, the exact conditional covariance has an extra term

$$
\mathrm{Cov}(y\mid h,x)=\mathbb E[V_\theta\mid h,x]+\mathrm{Cov}(\mu_\theta\mid h,x).
$$

The second term is large when plausible propagators disagree. A low conditional variance under one plug-in model does not resolve that ambiguity. For squared-error sensing the conditional expected value of a packet equals the trace of the conditional covariance of the updated conditional mean, by the tower property and total variance. It is zero precisely when that mean is unchanged almost surely. The competition uses RMS, so an exact policy for this related criterion is not automatically optimal for it. Conditional Gaussian symmetry also makes the mean a geometric median for a fixed known model. With model uncertainty neither the simple variance ranking nor that median conclusion holds in general.

For known linear dynamics with exact continuous observations $M=[H;X]$, the zero-noise limit of the posterior covariance is $T(I-M^\dagger M)T^\top$, by an SVD of $M$. A particular signed contrast $b^\top y$ is thus fixed on every compatible state iff $T^\top b$ is in the row space of $M$. This does not assert numerical stability under rounding or wrong parameters. Finite-noise calculations here avoid a discontinuous numerical rank decision.

## Interpretation

The first table averages $\sqrt{\operatorname{tr}(V)/\operatorname{tr}(TT^\top)}$ per trajectory and endpoint. This is an equal-query descriptive statistic. The second table recomputes the registered ratio of summed RMS losses using the actual noiseless, rounded observations. It uses the fixed-step assignments averaged over eight seeds with each query kept separate. The deliberately mismatched estimator multiplies the propagation time scale by 1.05 without changing the true data. This is a model perturbation applied uniformly, one-sided, after the main scores. The high-precision and low-precision cases use different assumed regularization only. The `best` column in the realized-error table is chosen with the answers, and is unavailable at deployment. The `best` column in the uncertainty table instead minimizes conditional variance with full simulator knowledge.

## Inferring one scale with the remaining dynamics supplied

[Finite list](select79.py) · [Continuous scale](continuous79.py) · [Refinement](adaptive79.py)

Reserve the last 812 of the 4,060 historical *measurements by time*, across all four exterior corners. For a proposed clock fit the initial state using the other 3,248 values with $\sigma=10^{-4}$, then minimize the relative RMS of the withheld measurements. Refit the state with all of history once the clock is fixed. The current pilot and packet are used to update this state. All time-scale searches with a continuous parameter choose it before reading any current measurements. Errors use the frozen fixed-step decisions. Only the finite list study also tests selection by pilot mismatch or by the product of pilot and history mismatch. The list includes scales at 90%, 95%, 99%, 100%, 101%, 105% and 110% of truth. Removal of the 100% candidate tests misspecification, while the other six still give away the scale range.

For the continuous experiment use the unit time generator with intervals [0.2, 4.5] and [0.12, 2.1] respectively. Both ranges were selected with knowledge of the two designs. A 23-point logarithmic grid is followed by bounded minimization in the neighboring cells. In a further **retrospective** experiment, a validation residual at least as large as zero prediction triggers another search with 177 points and, if required, 705. If all searches fail that comparison, the abstaining variant predicts zero signed contrast and is charged the complete target norm. This rule was selected *after* inspecting failures of the 23-point search. It has no independent validation.

There is a structural ambiguity beyond the scalar search. A ZK phase contains the product of propagation coefficient and timestep. Scaling the first by a positive factor and dividing the second by the same factor leaves the observations unchanged. In Cattaneo the discrete normalized state transition depends on $c\Delta t$ and $\gamma\Delta t$. Scaling the speed and damping by the same factor and the timestep inversely preserves that transition. Without more information, one may identify an effective discrete propagator or its action without uniquely determining the physical clock. Constraining all but one factor here eliminates this particular equivalence. A failure of numerical search also differs from a proof of nonidentifiability.

## Separate check on new time scales

The search rule was developed after the initial continuous search failed. A subsequent [fixed test](fresh79.py) uses independent initial states with continuous log-uniform clock draws for the same two families. Its code and seeds were committed at 90a9e59 before running it. It uses only Dense, so the two packet alternatives cannot contribute. The [summary](fresh79/summary.csv) reports first-pass failures (relative scale error at least 0.001), refinement flags, undetected failures, extra flags, final scale precision and full-denominator reconstruction error. None of these additional trajectories are used in the main ranking. The score under the given scale is a reference with correct propagation under a surrogate prior. It need not minimize realized RMS for every sample.
