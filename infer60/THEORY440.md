# H440 · What can an exterior history identify?

[FD-DOT design](DESIGN410.md) · [FD-DOT preregistration](RECORD428.md) · [Vessel audit](probes433/sealed.json) · [Public input policy](RESERVE407.md)

## Scope and an obstruction

An unobserved interior image at deployment is different from an unknown class of equations with no training pairs. Here each system provides paired examples during training. In the acoustic case we infer a travel surface and a linear recording operator, then infer an image. In the optical case we predict latent sensitivities jointly with a decoder. Neither experiment can uniquely recover the generating PDE. In particular, if training columns are $X$ and observed traces $Y=AX$, then $A+u v^\top$ gives the same traces for any $v$ in the null space of $X^\top$. With 2,520 images in 16,384 dimensions, at least 13,864 directions are unseen in this linear identification problem without structure. Even unlimited exterior-only data leave a change-of-basis ambiguity if neither the source distribution nor the observation operator is anchored. On top of this, the Vessel development audit finds repeated images across the split, including dihedral transforms and shared nonconstant crops. The screened subset is useful for checking transfer, but cannot certify patient or phantom independence.

## Learn the travel coordinate before fitting the waveform

For receiver $r$ at spatial coordinate $p$ write the approximate transfer as

$$H_r(\omega,p)=e^{-i\omega \hat t_r(p)}\hat a_r(p)\sum_b c_{rb}(\omega)\phi_{rb}(p).$$

A supervised ridge fit estimates response peaks. Robust regression fits squared arrival time as an affine function of the two coordinates and radius squared. We profile out temporal response while refining delay and gain using a sequence of increasingly fine shared spatial grids. The H437 alternatives re-estimate the frequency coefficients after alignment, using a short smooth basis of angle and location. The phase basis and the smaller smooth basis are hypotheses and are compared on withheld validation images. Full 32 × 1,800 traces are acquired by every method. One branch compresses the histories to the first 160 nonnegative Fourier bins including DC, using the same real/imaginary convention for data and operator. Time-domain iterative inversion remains a control. Information discarded in that projection cannot be claimed recoverable from the projection. The regression does not assume that the first peak uniquely identifies physical speed or sensor position. The fitted delay and temporal pulse can absorb one another's common time shift.

## Why forward and inverse rankings may disagree

Consider the fitted, centered and whitened operator $A$ and data $y=Ax+e$. Here $e$ includes model error, which can depend on $x$. Write $G=A^\top A$, $Q_\rho=(G+\rho I)^{-1}$, $B_\rho=\rho Q_\rho$. For any prior candidate $z$ and positive $\rho$ the update

$$u=Q_\rho A^\top y+B_\rho z$$

is the unique minimizer of $\|Au-y\|^2+\rho\|u-z\|^2$ by strict convexity. For a right singular vector $v$ with unit left vector $w$ and singular value $\sigma>0$,

$$v^\top(u-x)=\frac{\rho}{\sigma^2+\rho}v^\top(z-x)+\frac{\sigma}{\sigma^2+\rho}w^\top e.$$

For $\sigma=0$ only the first term survives. Thus an error component orthogonal to the measurement range has no effect on this solution, while errors in weak but retained singular directions can dominate. A smaller total residual norm need not imply a smaller inverse error. If $\|e\|\leq\epsilon$, the noise contribution is bounded by $\epsilon/(2\sqrt\rho)$ since the scalar gain is maximal at $\sqrt\rho$. This is a deterministic inequality. Fitting the covariance on training residuals does not justify independent isotropic noise or unbiasedness. The spectral threshold applied to residuals is an empirical control. We do not assume that a random-matrix asymptotic law holds for correlated vessels.

## Which contrast is distinguishable?

For a unit contrast $v$, the observable fraction $r_\rho(v)=1-v^\top B_\rho v$ lies between zero and one. A column sensitivity alone cannot give this number. Consider two unit columns, inner product $c$, and the unit difference. The score is $(1-c)/(1-c+\rho)$, which goes to zero as $c$ approaches one while both column norms remain one. Even the individual pixel score can be misleading about their difference. For any two feasible images with separation $h$ satisfying $\|A h\|\le 2\epsilon$, the midpoint measurement is consistent with both under a bounded error model. By the triangle inequality at least one reconstruction has contrast error at least $|v^\top h|/2$. This is a lower bound on worst-case error and does not certify instance-level accuracy. For an unknown true operator with spectral deviation at most $\delta$, replacing $\|A h\|$ by $\|A h\|+\delta\|h\|$ is sufficient for the same indistinguishability condition. Estimating this deviation in all unseen directions from paired training residuals alone is impossible in the unconstrained model above.

## Measurement value and its limits

For whitened independent observations, a possible block $C$ has posterior covariance decrement

$$Q-Q' = QC^\top(I+CQC^\top)^{-1}CQ.$$

This follows by multiplying both sides by $Q^{-1}+C^\top C$. With prior precision $\rho I$ and known linear Gaussian observation law, the expected reduction in quadratic loss for a target map $L$ is the trace of $L(Q-Q')L^\top$. It is nonnegative, and zero precisely when $CQL^\top=0$. It is a one-step value under this model. It need not be optimal over several acquisitions, especially if their errors are correlated or the operator is misspecified. With correlated noise, first subtract the conditional linear prediction of a candidate block given the acquired rows, and whiten by its conditional covariance. No claim about optimal real decisions follows from risk ranking alone.

## Implementation and controls

The acoustic algorithm solves in full image coordinates using a double-precision normal matrix and Cholesky factorization. Fixed resolvents use float32 storage. We calibrate regularization, precision and iteration count on the screened validation split. The activation constraint and sparsity penalty can change the relative ordering of estimators, so report both linear-operator fit and constrained inverse performance. For the optical benchmark the same linear algebra is applied to learned local features, not a calibrated physical Jacobian. Its risk head estimates conditional squared error from training residuals. It must be tested directly against distance, active count, density, and local or joint sensitivity, and compared at fixed coverage within each scan. A good abstention score alone does not establish identification or superior reconstruction.
