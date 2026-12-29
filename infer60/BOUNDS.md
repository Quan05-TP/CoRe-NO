# A pilot can rule out a measurement without revealing a dynamics label

This note accompanies the second, prospective test in [TRANSFER](TRANSFER.md). It separates an exact conditional risk calculation from a deployable rule under possible model mismatch. The first test instead learns risk derivatives from source simulations. Neither test assumes that 75 exterior values identify a unique PDE.

## 1. A target-specific criterion

Given the 27 pilot values $X=x$, write $Z_a$ for the 48 additional contrasts purchased by action $a$. Let $Y$ be the centered target increment. Inner products and traces below use the RMS geometry on the target, so each target trace has a factor $1/16$ and projects out constants. Let $M$ index possible dynamics, including motion, decay and dispersion at different spatial scales. Suppose the conditional distribution has finite second moments. Write

$$
C_a=\operatorname{Cov}[(Z_a,Y)\mid x]
=\underbrace{\mathbb E[C_{a,M}\mid x]}_{W_a}
+\underbrace{\operatorname{Cov}[\mu_{a,M}\mid x]}_{B_a}.
$$

A pilot has to compare actions without observing any $Z_a$. Some actions determine $M$ nearly exactly but change nothing about $Y$. Others cannot identify the law yet recover the response perfectly. Defining measurement value as label entropy reduction misses both cases. For example, with independent fair signs $M$ and $Y$, a measurement of $M$ has zero squared-error value and a measurement of $Y$ has unit value. A second example takes $Z=M S$, $Y=M S$ for another independent fair sign $S$. Within each model a measurement resolves all target uncertainty even though neither $Z$ nor $Y$ alone identifies the model.

**Proposition.** Define $R_a$ as the optimal conditional expected squared error after purchase. If the model-conditional regression is affine, then

$$
L_a=\mathbb E[\operatorname{tr}(C_{YY,M}-C_{YZ,M}C_{ZZ,M}^{\dagger}C_{ZY,M})\mid x]
\le R_a \le
U_a=\operatorname{tr}(C_{YY}-C_{YZ} C_{ZZ}^{\dagger} C_{ZY}).
$$

The upper bound is attained by the best single affine decoder conditional on the pilot. It does not require agreeing on a physical law. The lower bound permits the decoder to observe the true model as well. The gap is exactly the expected squared distance between the two affine responses, including different offsets. Moreover the cost of leaving the model unresolved is

$$
R_a-L_a=\mathbb E[\operatorname{tr}\operatorname{Cov}(\mathbb E[Y\mid x,Z_a,M]\mid x,Z_a)\mid x].
$$

**Proof.** Condition all three regression problems on the same pilot. The subspace of affine functions of $Z_a$ is contained in the space of functions of $Z_a$, which in turn is contained in the space of functions of $(Z_a,M)$. Apply the Pythagorean theorem to the nested projections. Conditional affinity gives the first matrix formula. In a singular direction the centered observation has variance zero, so its cross covariance vanishes. The Moore–Penrose formula is valid. Only the joint covariance $W_a+B_a$ is legitimate for the single affine predictor. In particular $B_{YZ}$ can change sign and cancel $W_{YZ}$. A model mismatch can invalidate both bounds.

A single action $\hat a$ minimizing $U$ has conditional regret at most $U_{\hat a}-\min_b L_b$. If $U_{\hat a}<\min_{b\ne \hat a}L_b$, it is Bayes optimal among these actions even with arbitrary nonlinear decoding. If this fails, keep the measurement decision and explicitly mark it uncertified. With positive ridge $\lambda$ in the inverse, the computed upper score remains an upper bound. The ridge solution minimizes the affine risk plus a nonnegative coefficient penalty, and evaluating that objective at the minimizer gives the displayed formula with $\lambda I$ added. The exact gap decomposition applies to the unregularized version.

These bounds concern squared error. The primary experiment scores expected **unsquared** RMS. Jensen implies $\sqrt{U_a}$ is an upper bound for the norm risk of the affine predictor. The square root of the lower bound need not be a lower bound. This distinction is necessary when class-conditional recovery errors have very different scales.

## 2. A sharper bound for unsquared error

After the purchase, let $F$ denote a point prediction from a frozen base model. Use $p_m$, $\mu_m$, $v_m$ for the posterior model weights, centered response means, and conditional traces. For any prediction $b$ determined by this packet,

$$
l(b)=\sum_m p_m\|b-\mu_m\| \le
\mathbb E[\|b-Y\|\mid X,Z] \le
u(b)=\sum_m p_m\sqrt{\|b-\mu_m\|^2+v_m}.
$$

The two inequalities are Jensen's, using the norm and the square root respectively. Both are valid under arbitrary distributions with the stipulated moments. A new prediction $b$ with $u(b)<l(F)$ strictly improves on the base **in that conditional model**. Minimizing the upper surrogate gives a smoothed and heteroscedastic geometric median. Majorizing each root by its tangent as a function of squared distance gives updates with weights $p_m/\sqrt{\|b-\mu_m\|^2+v_m}$. Each weighted least-squares update does not increase the upper surrogate. A positive variance floor makes these weights finite. The numerical implementation uses nine iterations with a floor. No exact convergence claim follows.

This test can be made robust. Suppose the true posterior differs from the candidate mixture by at most $\epsilon$ in Wasserstein-1 distance with the target norm. For fixed proposals (conditional on this packet), the difference in norm losses is 2-Lipschitz. Thus $u(b)+2\epsilon<l(F)$ still suffices. The quantity $(l(F)-u(b))_+/2$ is a sensitivity radius, **not** a bound on the unknown shift. The interval can also be empty for an excellent estimate because the lower bound does not use the irreducible variance.

## 3. Scale and nuisance parameters

The 75 observations are projected onto 74 orthonormal contrasts. The first 26 use only the pilot. This removes a constant offset, and the last 48 are a full-rank, pilot-dependent recoding of the additional values. For a Gaussian covariance $s^2 K_m$ and a common scale measure $d s^2/s^2$, define the quadratic form $q_m=x^\top K_m^{-1}x$ for $d$ observed contrasts. For $q_m>0$ the weight is proportional to $\pi_m |K_m|^{-1/2}q_m^{-d/2}$. The conditional mean is linear in the contrasts. The conditional residual covariance is the Schur complement times $q_m/(d-2)$. These follow by completing the square and integrating the inverse-gamma density. A perfectly constant pilot makes the common scale prior improper even after conditioning. Report degeneracies and use a numerical floor in deployment. No risk certificate on the constant-pilot branch.

The statistic about uncertainty remaining **before** purchase must agree across all six plans, even when the sampling times differ. Simulation tests also check sign, common-offset and amplitude equivariance, composition of Schur updates, and ordering of the genie and regularized linear risks. The drift velocities and decay rates depend on the nominal coordinates only. They have no interpretation as measured material coefficients without more information.
