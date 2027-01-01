# H363 · What an unpaired calibration experiment can identify

[Prior trials](RECORD358.md) · [Public generator](https://github.com/wavebench/wavebench/blob/2bea258d9f05ec7182741293be11be1e545576ae/wavebench/generate_data/time_varying/generate_data_is.py) · [Time compression](https://github.com/wavebench/wavebench/blob/2bea258d9f05ec7182741293be11be1e545576ae/wavebench/generate_data/time_varying/time_varying_datasets_to_ffcv.py) · [j-Wave](https://github.com/ucl-bug/jwave)

## Distinct observation contract

Can **independent exterior records** determine a propagation operator well enough to predict an experiment that was never used for calibration? This is an additional inverse problem. It uses multiple unrelated target-medium waveforms and details of the simulator family. It cannot be entered as a competitor to single-record, unknown-equation transfer. No target source labels, target medium map, paired calibration sources or test-time updates. The three problems use one wave equation. Develop on the training and validation archive only. Future decision rules require independent validation because all three media have already been studied.

For each held medium use the first 3,000 shuffled training sources from a **different** medium as possible source exemplars. Reserve indices 3000 to 8999 for the new medium's recordings only. The two blocks have disjoint content by H347. No labeled source in the second block from any medium, no learned operator derived from all 9,000, and no joining by row or image ID. Calibration sees only the span, covariance or unordered statistics of the 6,000 pressure recordings. No speeds or waveforms from H348–357 are imported. Reconstruct held-out validation images and predict validation waveforms only after calibration. No test or digit records enter this development experiment. Methods accessing a novel wave simulator receive its geometry, numerical scheme, time step, sensor placement, and the global range of admissible wavespeeds. Explicitly charge these priors to all such methods.

## Identifying a subspace without labeling its coordinates

Let $y=B_\theta x$ and let $Y$ contain independently generated records as columns. If the calibration source matrix spans the effective source space and there is no noise, $\operatorname{range}Y=\operatorname{range}B_\theta$. Orthogonal projection onto this span is a sufficient statistic for *range matching*. It cannot identify a general decoder. For any invertible $A$, $B_\theta A$ has the same span and $A^{-1}x$ gives exactly the same observations. A known source law may break this symmetry only up to transformations preserving that law. A near-zero singular value can also make a direction effectively unusable.

Propose a restricted family of wave solvers with **unknown spatial coefficients**. Let $P$ denote the empirical waveform projector. Test independent synthetic sources $z$ with full-rank second moment $C$. In the ideal linear case,
$$
\mathbb{E}\|(I-P)B_\eta z\|^2=\|(I-P)B_\eta C^{1/2}\|_F^2.
$$
A zero loss implies inclusion of ranges. With equal rank we get equality, still no universal speed identification. A local sufficient condition is a positive smallest singular value $a$ of the derivative of the vectorized projected response on the free coefficients. If the Jacobian is $L$-Lipschitz on a convex ball, Taylor's theorem implies
$$
\|F(\eta)-F(\theta)\|\ge (a-L\|\eta-\theta\|/2)\|\eta-\theta\|,\quad
F(\eta)=\mathrm{vec}[(I-P)B_\eta C^{1/2}].
$$
For two fits with residual at most $\epsilon$ in a ball of radius $a/L$ about the true point, their distances **from the true point** are at most $4\epsilon/a$ if the true residual also meets this tolerance. This diagnostic needs a verified derivative condition and model discrepancy bound. Any finite-dimensional numerical check on a few directions cannot certify the whole field. It gives no guarantee outside this ball.

For reconstruction under operator error, observation error $\delta$, and two candidate sources $x,x'$ of norm at most $M$ with residuals at most $\delta$ under operators within spectral error $\rho$ of a reference $B$, subtraction gives
$$
\|\Pi_{\sigma\ge t}(x-x')\| \le 2(\delta+\rho M)/t.
$$
Here $\Pi$ uses right singular vectors of $B$. Neither the weak subspace nor the resize nullspace is controlled. This separates agreement of waveforms from recovery of spatial coordinates. A forward prediction with labeled validation inputs is **only** a post-fit diagnostic of coordinate recovery, never a calibration signal.

Carbon High suggested unpaired subspace recovery and source symmetries. We do not assume nonnegative bicubic latent values, uniqueness from higher moments or universal smoothing in heterogeneous media. We test a constrained wave family directly. Calibration can fail through rank truncation, dispersion, missing paths, local minima or invariances of a one-sided aperture. A scalar-speed fit, an unadapted reference, shuffled sensors and synthetic forward checks help distinguish them.

## Implementation choices before the development labels

The dimensionless code in [sound363.py](sound363.py) uses split pressure and staggered momentum. It is an independent PyTorch implementation of the published k-space propagation scheme. The solver starts with a separable periodic Blackman spectral filter, time-centered velocity, two cells of absorbing layers and a Courant number of 0.3 at 4000 m/s. For output index $j$, record the input index $\lfloor334j/128\rfloor$ after the update. This follows the released data compressor. A second Carbon High review proposed an endpoint interpolation rule and learned curved rays. We use the published nearest-neighbor schedule and full numerical propagation instead. Timing and the exact match to the data generator must be checked empirically.

Compute the uncentered thin left singular space of the calibration waveforms above $2\times10^{-5}$ of the largest singular value. In [learn364.py](learn364.py), first test 17 scalar speeds from 1500 through 3900 m/s. Initialize with the smallest projected residual on a fixed set of 64 probes. Then minimize the mean squared residual divided by squared energy separately per probe. Use half random impulses with uniformly sampled location, and half either random fields with decreasing spatial smoothing or unpaired reference images. Probes are normalized independently. This gives each impulse equal weight regardless of depth. Use 16 sources at each update, five progressively finer coefficient grids, 480 updates in total, Adam and a penalty on adjacent parameter differences. Models use all 6,000 exterior calibration records of the held medium. The unordered recording space includes source-distribution effects due to finite rank truncation. There is no guarantee of deep coverage.

The primary unpaired procedure is **iid**, the impulse and random-field variant. The reference-image variant adds an image prior. A shuffled sensor negative control is run for the lens and second rough medium. Evaluate all calibrated operators as they stand on the 500 development inputs per medium, irrespective of calibration loss. Use the same inversion rule and regularization sweep across variants. No selection on the H359 tests is permitted. Report direct waveform prediction and spatial reconstruction separately, including deeper rows. Improved alignment with a waveform subspace alone is insufficient for the scientific claim.
