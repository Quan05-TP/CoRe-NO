# Recoverability under a partially observed spectrum

[Protocol](CONTRACT72.md) · [Observation geometry](grid68.py) · [Spectrum and cross-moments](transport72.py) · [Band hypotheses](radial72.py) · [Finite-history limits](LAGS68.md)

**Scientific question.** A scalar evolves under dynamics never specified to the reader. Which signed contrasts inside a permanent spatial hole can an instrument recover, and can an extra group of exterior readings resolve the ambiguous part? The problem separates transfer of a conditional mean from identification of an equation, and prediction of the particular realization from estimation of that mean. The following analysis gives precise conditions for success under a model. It also gives failure cases in which no number of training epochs repairs the observation design.

## 1. A projected spectrum on a sparse lattice

Write the latest increment as $D_t(r)$ and its spatial Fourier expansion on a finite group as $\sum_k d_{kt}\exp(ik\cdot r)$. Assume zero mean or an unknown spatially constant drift and diagonal, stationary second moments
$$
 E[d_{kt}\bar d_{\ell,t-h}]=\mathbf{1}_{k=\ell} S_h(k).
$$
Diagonal means uncorrelated Fourier modes, and does not presume the modes are independent. For a real field $S_0(k)=S_0(-k)\ge 0$ and $S_1(-k)=\overline{S_1(k)}$. Conditional on a fixed sensor geometry define $W(a)$ as the average of $\exp(-ia\cdot r)$ over its sites. Subtract the measured spatial average at each frame, then take the masked transform with divisor equal to the number of sensors. Its coefficient is
$$
 Z_{kt}=\sum_\ell [W(k-\ell)-W(k)\overline{W(\ell)}]d_{\ell t}.
$$
Consequently
$$
 E[Z_{kt}\bar Z_{k,t-h}]=\sum_\ell K_{k\ell} S_h(\ell),
 \qquad K_{k\ell}=\left|W(k-\ell)-W(k)\overline{W(\ell)}\right|^2 .
$$
This is the window after projecting out the measured mean. Using only the usual squared mask transform misses two cross terms. $K$ is real, symmetric and entrywise nonnegative. For a real array $s$ the transform is exactly
$$
 Ks=|W|^2*s-2\Re[\overline W\odot(W*(W\odot s))]+
               |W|^2\langle |W|^2,s\rangle .
$$
Here $*$ denotes unnormalized circular convolution. This formula explains the FFT implementation without materializing a matrix of squared grid size. Both gaps are tested against explicit sums in the unit checks.

The estimator uses a fixed number of multiplicative corrections proportional to $s\odot K(P/Ks)/(K\mathbf1)$ for a measured power vector $P$, with floors, smoothing, normalization and a weak broadband prior. The imaginary part of a shrunk lag coherence encodes a directional asymmetry. We do not invert the lag spectrum exactly. The empirical normalization by power, plug-in coherence and ridge are estimators. The expectation identity concerns the **unnormalized** moments before shrinkage. On a finite nonperiodic aperture even an underlying homogeneous simulation may not be representable on this chosen frequency lattice. No interpolation consistency or dispersion-recovery theorem is claimed for the fitted spectra.

## 2. What spectral information matters?

On the same group take an observation map $X$, a centered target map $Y$, and the unknown vector $s$ of independent real coordinates of the two spectra. The Hermitian blocks
$$
 S(k)=\begin{pmatrix}S_0(k)&S_1(k)\\\overline{S_1(k)}&S_0(k)\end{pmatrix}
$$
are positive semidefinite when $|S_1|\le S_0$. The implementation multiplies bounded coherence by a nonnegative power. Thus for any real spatial layout its modeled two-frame covariance is positive semidefinite. This fact does not require the estimate to be accurate. At a zero signal the spectral prior still defines a covariance, and a zero-valued packet produces zero in this branch.

Consider a population experiment in which a separate earlier record supplies fixed linear second-moment constraints $Ms=m$, including the projected moments above. Write $A(s)=\mathrm{Cov}(X)$, $B(s)=\mathrm{Cov}(Y,X)$, $C(s)=\mathrm{Cov}(Y)$, linear in $s$. Treat the marginal $A$ as known by appending its constraints to $M$. Use coordinates without constant nuisance directions. Let $s_0$ be a feasible spectrum with strictly positive blocks in the retained subspace, and $A$ positive definite there. Use full real coordinates respecting Hermitian symmetry. For a basis $v_1,\ldots,v_J$ of the nullspace of $M$, set
$$
 D=[B(v_1)A^{-1}\ \cdots\ B(v_J)A^{-1}].
$$
A contrast $u^\top Y$ has an identified best linear predictor, over this covariance model and these measurements, **exactly when** $D^\top u=0$.

To prove the forward implication, if any block of $u^\top D$ is nonzero then $s_0\pm\epsilon v_j$ for sufficiently small $\epsilon$ are both valid covariance models and their best linear rules differ. The two rules differ in mean square because $A$ is positive on the retained subspace. For the reverse implication any two feasible spectra have difference in the span of the $v_j$ and share $A$, so the predicted contrast is invariant. At a boundary spectrum the same result holds with the span of feasible differences substituted for the full nullspace. With only a fixed ridge regularizer the algebra uses $A+\lambda I$ and characterizes the regularized rule. With correlated history and current readings, include those measurements and cross moments explicitly. Knowing only power constraints is a weaker information experiment than receiving the entire raw history.

For a fixed feasible spectrum the mean square risk left after optimal linear prediction is
$$
 R_s(u)=u^\top[C(s)-B(s)A^{-1}B(s)^\top]u .
$$
An identified predictor can be identically zero while this risk is positive. Conversely, two admissible Gaussian specifications with the same $X$ law and different conditional means $f_+, f_-$ imply a lower bound on worst-case expected RMS error of any reader of $X$, namely $\tfrac12 E\|f_+(X)-f_-(X)\|_{\rm rms}$. Apply conditional Jensen in each world and the triangle inequality, then bound the maximum by the average. This is a lower bound for the observation law held equal across the worlds. Matching a few windowed moments alone is insufficient to apply it to a reader of the full history.

## 3. Partial recovery and a reason to change a measurement

Given a pilot $P$ and priced subsequent measurement $Z_a$, let $\mu_a=E[Y\mid P,Z_a]$ and $\mu_0=E[Y\mid P]$. For the squared RMS of any contrast operator $Q$, conditional mean orthogonality gives the exact value
$$
 \Delta_a(P)=E[\|Q(\mu_a-\mu_0)\|^2_{\rm rms}\mid P].
$$
The new reading reduces risk only through a change in the **target conditional expectation**. In a single joint Gaussian model, after regressing out $P$, this equals the trace divided by the output dimension of $Q B_a A_a^\dagger B_a^\top Q^\top$ for residual cross-covariance $B_a$ and residual measurement covariance $A_a$. It depends on the design and is independent of the numerical pilot. A pilot-responsive advantage in this case would need model uncertainty, distribution shift, nonlinear loss, or changes in the efficiency of the employed reader. In a fixed linear Gaussian model even unconditional RMS has a pilot-independent optimal design for the Bayes reader, since the centered conditional error distribution is fixed.

The registered test uses unsquared RMS of a **fixed learned reader**, on source-calibrated targets. Let $L_a$ denote this loss. The quantity estimated by a centered cost head trained by population least squares is $E[L_a-\bar L\mid P,H]$, where $H$ is the historical context and $\bar L$ is the mean over the six counterfactuals. If the maximum absolute prediction error on these conditional contrasts is $\eta$, the excess conditional cost of the minimizing choice is at most $2\eta$ by two applications of the error bound. A stronger sufficient condition for exact recovery of the action is that its true runner-up gap exceed $2\eta$. If the training cost differs from the evaluation cost by centered conditional bias at most $\delta$ then replace $\eta$ by $\eta+\delta$. This distinction matters. The source policy uses normalized and capped costs mixed across the centered and raw metrics, plus other objectives. The comparison uses a ratio of summed unnormalized errors. The margin theory does not imply consistency of that surrogate or generalization to another law.

## 4. What can be checked with the actual architecture?

For any target component $P_jY$, predicted direction $d$ in that component and scalar length $t$, the squared error improvement over zero is
$$
 2t\langle P_jY,d\rangle-t^2\|d\|^2.
$$
For conditional squared error, replace $P_jY$ by its conditional mean. A positive length helps only under sufficiently favorable alignment. The orthogonal band decomposition makes this an additive accounting under squared error. The experiment optimizes and reports unsquared losses, so the per-band terms remain diagnostics. Softmax weights and bounded scales in [the implementation](radial72.py) are hypotheses inspired by this identity. The classifier targets a win event. It does not evaluate a nullspace, certify the sign of an unknown conditional expectation, or guarantee an improvement in a new medium. A method can confidently win many weak examples and fail the main amplitude-weighted metric.

The informative tests are the pre-registered interventions on temporal coherence, independent heads dropping the spectrum and the residual model, preservation of high-confidence skill, and gain over fixed and frequency-matched choices under an identical reader. A lower error for a method given more observations than a baseline cannot, by itself, isolate the mechanism.

## 5. Integer-address identification experiment

[Code](identification72.py) · [All 378 rows](geometry72/ambiguity.csv)

This supplemental, post-design calculation asks a distinct question about **raw scalar levels**, not the fitted two-increment spectrum in section 1. It uses only the registered addresses. Let the levels have a zero-mean stationary Gaussian law on a spatial torus of side 128, 160 or 256, and assume covariance is zero beyond a temporal lag of 0, 1 or 4. Covariance at a space-time offset and its full negative must agree. Assign a single unknown to each such orbit, without imposing isotropy or time reversibility. Suppose the following population moments are known exactly.

* The covariance of every pair of the currently purchased levels, or the pilot alone.
* The covariance of every pair in the selected earlier archive, including cross-window pairs. In increasing order the archive is empty, the uniform triplets at the locations used in the spectral encoder, or all distinct exterior addresses.
* No earlier level covaries with a present one or target since the first query at time 28 begins at 24 and the historical data end at time 19. This last statement depends on the assumed temporal cutoff.

The resulting observation map selects coordinates of the covariance. More information is available here than in a periodogram, even with the same positions. Use a 16 by m matrix $F_d$ with entries $+1$ if the final level of the target cell and the measured level have offset orbit $d$, and $-1$ for a match instead at the previous level. Add the contributions when both are present. Put $P=I-\mathbf1\mathbf1^\top/16$. For each still-unknown orbit, the change to the target cross-covariance is $P F_d$. In the relative interior of the model, the number of centered contrasts whose linear prediction is invariant equals
$$
 15-\operatorname{rank}\left[\sum_{d\;\mathrm{unknown}}(16P F_d)(16P F_d)^\top\right].
$$
This follows from section 2 because right multiplication by an invertible marginal inverse leaves each column span unchanged. The independent symmetric offset coefficients span all local directions around white noise. The rank uses integer elimination with exact divisions, checked independently by a floating-point rank computation. If the true spectrum is singular, some directions may be infeasible. A temporal cutoff stronger than justified also understates the ambiguity.

For a concrete witness start from unit-variance white levels, then add or subtract 0.45 in one unknown offset orbit. Zero lag and displacement are always measured. A non-self-inverse pair changes the space-time spectrum by a cosine of amplitude 0.90, leaving it strictly positive. The observed levels have the same independent standard normal law in both models. Their conditional means for the centered increment are $\pm 0.45 P F_d X$, so any estimator has worst-world **excess** mean squared error of at least $0.45^2\|P F_d\|_F^2/16$ per target cell over that world's Bayes risk. This follows from the parallelogram identity. We report the strongest single-orbit witness we found. It is a lower bound for this model class, separate from the test error of the simulations.

At side 160 and cutoff 4, every one of the six schedules and the pilot alone have zero identifiable centered dimensions without records at both distances. For the gap of 14 they still have zero with the uniform triplet archive. The six single-orbit lower bounds with this archive range from 0.07119 to 0.16611. The full exterior record gives rank zero of the ambiguity matrix, hence all 15 contrasts have an identified predictor in the population experiment. At gap 4 the uniform archive suffices for all schedules except Back. The full archive again gives 15 throughout. This does **not** identify the realization or the governing dynamics. It also says nothing about the accuracy of estimating thousands of moments from one realization.

The spectral branch compresses the historical record to triplets. Other branches already have access to additional raw levels and proxy outcomes. The calculation motivates testing full-record moments before compression. It does not imply the same conditional information is lost by the whole H72 method. In particular, the two prospective simulation laws need not have a covariance cutoff at four ticks. Their population and finite-sample errors must be judged separately.
