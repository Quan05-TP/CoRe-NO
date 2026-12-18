# What H9 learns from the observations

The same 15 sites are sampled five times. Each network predicts the next two interior fields. The primary metric is the signed change from the first future frame to the second on the inner 16 sites. A level forecast can succeed while this diagnostic fails.

The three experiments share a development-informed [SpectralProbe](../subspace/physical.py) estimate of level and change. We train a correction. The first three observed frames supply the new propagation parameters. Each probe predicts both remaining exterior increments from the prefix. Subsequent consistency scores and the eventual forecast use all five frames. The original common input normalizer uses five frames. Re-centering and rescaling within the prefix cancel that affine transform in exact arithmetic away from numerical floors. Extreme scales, clamps and floating-point precision limit this invariance. The closed-form prior always sees the full allowed input.

## Spectral dynamics

For 84 reference spatial frequencies, a shared network maps power, temporal cross-products, activity and curvature to a complex multiplier $p=\exp(-0.7\sigma(d)+i\pi\tanh(\phi))$, two memory coefficients and a displacement in wavevector space. Each coordinate displacement is bounded by 0.15 radians per grid cell. Hence $|p|\leq1$. One and two applications to the same prefix predict the two subsequent measured changes. Agreement at each mode is the squared positive cosine of predicted and actual projected measurements with a small stabilizer. A learned readout gates the composed state using that score. The Fourier representation of the destination is the product of two half translations. This is a trigonometric identity. Spatial scale transfer requires separate empirical evidence.

Static removes prefix dependence of the learned poles. Single applies one temporal step to motion. Blind deletes the external coherence features and gate. Reverse conjugates the multiplier used for interior propagation and the associated readout input. FixedSpace disables the learned wavevector offsets. NoProbe drops the auxiliary objective. NoPriorMotion starts from zero change. The latter comparison also changes initialization.

## Grid dynamics

Six normalized 3×3 stencils and their mixtures at grid spacings one and two are predicted from each history. Zero padding prevents periodic wraparound. Three local transitions give one measurement interval. We compare one interval, two intervals, reverse stencils and a one-spacing restriction. The same dynamics drive exterior probes and interior forecasts. The gate uses predicted versus observed increments at the exterior sites. This is a specific test of repeated local propagation at two spatial scales. It does not by itself test grid-resolution generalization.

## Response capture

A separate model infers 16 damped modes with unconstrained orientation, giving 32 real quadratures. Let $H$ map amplitudes to the 60 observed differences and $D$ to the 100 internal differences. Use

$$\hat a=(H^\top H+0.6 I)^{-1}H^\top v,\qquad
\rho_j=\frac{D_j(H^\top H+0.6 I)^{-1}H^\top H D_j^\top}{D_jD_j^\top}.$$

The estimate is multiplied by the location-specific $\rho_j$ and a learned trajectory gain. For fixed $H,D$ with independent unit-variance coefficients and isotropic noise of variance 0.6, the exact $\rho_j$ is the fraction of linear signal variance explained. Singular values contribute factors $s^2/(s^2+0.6)$. A direction in the null space contributes zero. H9 uses eleven differentiable Newton–Schulz iterations initialized by the matrix infinity norm, with clipping. Here $H$ itself depends on the observations. This score has no general uncertainty-calibration guarantee for unknown physics. Blind removes $\rho_j$ while retaining exterior alignment and error in the trajectory gain. Diagonal drops cross-mode dependencies. Only this group uses real sources exclusively.

## Identifiability diagnostics

The positive controls contain five known spatial Fourier modes per realization with unknown phase velocities. They obey the undamped wave equation or constant-coefficient advection and diffusion. The 15×10 real spatial design has full column rank. When this basis is supplied, a left inverse separates the states, and consecutive complex ratios recover each multiplier in noiseless arithmetic. The privileged solver is a constructive observability test. Its frequencies are unavailable to the trained networks. The spatial design has condition number about 51, so the noiseless result is not a robustness claim.

The deployed sensor geometry also admits an exact counterexample. All 15 sites have $x+y=2\bmod 3$ on zero-based grid indices. Set $g=\pi(x+y-8)/3$ and $\omega=\pi/3$. Two solutions

$$u_\pm(x,y,t)=\cos(g)\cos(\omega t)\ \pm\ \sin(g)\sin(\omega t)$$

solve $u_{tt}=\tfrac12\Delta u$. At every sensor, $\sin(g)=0$. Their measurements agree at every time despite opposite propagation. Their internal changes differ at 11 of 16 central pixels for times 5 and 6. By the triangle inequality, any point predictor has worst-case central RMSE at least half the RMS distance of the two targets, or 0.62187 in this construction. The same unobserved quadrature gives a diffusion example with tangential drift. A third example uses opposite unknown drift velocities. These plane solutions need not satisfy the boundary conditions, medium maps or statistics of the real datasets. The counterexample precludes a uniform recovery guarantee for unrestricted systems.

Changing (4,4) to (4,5) at fixed sensor count restores rank for this particular two-phase basis. The [retrospective sensor test](geometry_audit.py) uses H8 validation only. It predicts an exterior change component at 284 common held-out points by grouped cross-validation. Its intervals condition on existing out-of-fold predictions. This check neither tunes H9 nor establishes success on unseen interiors.

## Reading the diagnostic files

- The 17 additional updated and frozen interventions in errors.csv are excluded from the deployable pool. Selected predictions may fall back to an untrained zero-correction model. Such fallback is an analytic baseline outcome. The auxiliary probe of a rejected model in probe.csv then belongs to the untrained initialization.
- trained.csv and paired.csv pair the best noninitial checkpoint with its own exterior and interior errors, even if that checkpoint was rejected. link.csv ranks trajectories by exterior skill and average support. These associations are descriptive. The three support values have different meanings.
- diagnostics.csv measures the exact change in pooled error from adding a correction, and uses test targets only for post-score analysis. If $r$ is the error left to correct and $v$ is the update, the normalized reduction is $(2\langle r,v\rangle-\|v\|^2)/\|d\|^2$. A nonpositive inner product rules out gains from any single positive global rescaling of this update.
- positive.csv reports the two synthetic controls with 96 examples each. Updated and source-selected versions use the same training seeds as the main task. Acoustic-excluded weights are used for waves, RB-excluded weights for advection and diffusion.
