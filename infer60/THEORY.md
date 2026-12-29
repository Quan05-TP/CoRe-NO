# Which hidden changes can an exterior packet distinguish?

The estimand is the last increment on a hidden 4 by 4 patch after removing its mean. Equip this subspace with the mean coordinate inner product and the corresponding RMS norm. All statements below are conditional on the available packet unless stated otherwise. Risk is the expected **norm**, without squaring. Dividing aggregate errors by the same sum of target magnitudes does not change an ordering. A panel with zero denominator has no relative-risk estimand.

## 1. Conditional recovery beyond one ray

Let $Y$ be the hidden centered change, $S$ a closed linear subspace of attainable outputs and $P_S$ its orthogonal projection. Assume finite first moment. Let $R(v)=E\|Y-v\|$, $p=P(Y=0)$ and $m=E[1_{Y\ne0}Y/\|Y\|]$.

**Proposition 1.** There is an estimate in $S$ that strictly improves on the flat patch if and only if $\|P_S m\|>p$. On a closed convex cone replace the projected norm with the support function of its intersection with the unit ball. This includes a one-sided, data-dependent proposed ray, once its direction is fixed by the paid data. Over the whole subspace the steepest improvement per unit displacement at the origin is $(\|P_S m\|-p)_+$.

*Proof.* The right derivative in any direction $u$ is $p\|u\|-\langle m,u\rangle$ by dominated convergence, since the absolute difference quotients are bounded by $\|u\|$. A negative derivative gives strict improvement for some small step. Convexity implies the converse by comparison with the secant to any strictly better estimate. Maximize over the unit ball. The argument is unchanged after fixing the packet. Thus predicting a large conditional second moment or even a large signed mean need not make the direction usable. A rare large positive change and many smaller negative changes can point in opposite directions for squared error and norm error.

**A comparison with approximation error.** A selected unit direction $d$ can use margin $\langle m,d\rangle-p$. Losing a margin that exists on the full span is a direction error. Having no such margin even in the full span is a conditional ambiguity under the stated distribution. Neither a small projected empirical score nor poor test accuracy proves the latter. For $Y$ and $-Y$ equiprobable given the same readings the margin is zero. A single new bit revealing the sign makes it one. This holds even when the pilot determines the magnitude exactly.

Suppose an upper bound $B$ on the norm of the predictor is fixed using paid data alone. Write $g(s)$ for the conditional right derivative along the unit direction. If the monotone approximation is $\hat g$ on $[0,B]$, a minimizer of its integral suffers excess risk at most $\int_0^B|\hat g-g|$ against the best step on that interval. Indeed the risk gap is an integral over the interval joining the two minimizers. The integral of the fitted derivative has the favorable sign. This bound includes atoms and a cap, and does not cover directional error or shift in the conditional law. Resolve learns the monotone derivative with a normalized step grid. In a numerically zero proposal the reconstruction is zero. Estimated slopes and the auxiliary probabilities are predictions, not confidence certificates.

## 2. What the exterior fit can identify

Use any orthonormal contrasts of the last measured levels $u$ and the last spatial changes $d$ across the symmetric stations. Fit a local generator $G$ to standardized levels, retaining the measured amplitude of the increments for the final output. Each candidate supplies a prior field $U$ with squared-exponential spatial covariance and a response $V$ built from a differential operator applied to $U$ plus an independent smooth term. Derivatives are dimensionless. For length $\ell$ let $q=\|\ell k\|^2$ in Fourier coordinates. The scalar multipliers are $1,-q,q-q^2/8,-q^2$. There are also four directional derivatives and an uncoupled prior. Normalize the response covariance at zero distance. No attempt is made to infer a dimensionful rate, material property or PDE name.

At fixed levels, model the increments in exterior and hidden coordinates as

$$
\begin{pmatrix}d\\Y\end{pmatrix}=
\beta\begin{pmatrix}f\\h\end{pmatrix}+
\begin{pmatrix}\epsilon\\\eta\end{pmatrix},
\qquad
\operatorname{Cov}(\epsilon,\eta)_{\rm joint}=
\begin{pmatrix}V&C^\top\\C&H\end{pmatrix}.
$$

Here $f,h$ are the candidate's conditional mean maps of $u$. The joint residual covariance comes from conditioning the response on $u$ and adding noise only to the exterior response. This defines a **working** linear model after normalization. It does not assert that the actual conditional field has Gaussian errors or that the residual rescales with $\beta$. With an independent standard normal coefficient and Gaussian residuals this gives

$$
s=(1+f^\top V^{-1}f)^{-1},\quad
\hat\beta=s f^\top V^{-1}d,\quad
b=h-CV^{-1}f,
$$
$$
\hat Y=CV^{-1}d+b\hat\beta,\quad
\operatorname{Cov}(Y\mid d,u)=H-CV^{-1}C^\top+sbb^\top .
$$

To verify, condition the hidden residual on the exterior residual, then complete the square in $\beta$ and use total covariance. The $sbb^\top$ term is the uncertainty left by estimating the continuation coefficient from the exterior. A large $s$ alone is harmless for a small $b$. In the code these formulas are applied through Cholesky whitening, followed by empirical residual scaling. The conditional determinant lemma supplies the log-determinant penalty. Temperature, profile scale and learned reweighting turn these into features, not exact Bayesian model probabilities.

**Proposition 2.** In the corresponding noiseless multi-column experiment $d=F\theta$, $Y=H_0\theta$, exact recovery of the response for every $\theta$ is possible if and only if $\ker F\subseteq\ker H_0$. Identifying all coefficients is unnecessary. For a revealed $d$, compatible coefficients of norm at most $M$ induce a response set of minimax radius

$$
\sqrt{M^2-\|F^\dagger d\|^2}\;\|H_0(I-F^\dagger F)\|_{\rm op}.
$$

Assume feasibility, use Euclidean norm for the coefficients and RMS norm for the output operator. Proof follows by orthogonally splitting the minimum-norm solution and the free null vector. The image is centrally symmetric, so the center achieves the radius, and the triangle inequality on its extreme opposite points proves the lower bound. With exterior noise bounded by $\delta$, any two feasible worlds separated by at most $2\delta$ in their clean measurements can still produce an identical observed packet at their midpoint. No estimator has uniform error below half the target separation. This gives an experiment for adding observations. Remove null directions weighted by the *target* map, not simply directions of high coefficient variance. The conclusion concerns a stated linear span. It is not a completeness claim about the 54 candidates.

## 3. From additional measurements to attainable utility

After a pilot $X$, actions reveal different additional inputs $Z_a$. A frozen reader would give the centered output $f_a$ for each. On a paired simulated training world choose the common center $c$ to be the average of the six outputs. This is **never** available to the pilot policy. Write $d_a=f_a-c$, $r=Y-c$, $M_a=\|d_a\|$, $A_a=\langle d_a,r/\|r\|\rangle$ (use zero when $r=0$), $G_a=\|r\|-\|r-d_a\|$. The bend cost $B_a=A_a-G_a$ is nonnegative by the supporting hyperplane inequality. Opposite displacement and excessive displacement both waste information. For $r\ne0$ and positive denominator,

$$
B_a=\frac{\|d_a\|^2-A_a^2}{\|r-d_a\|+\|r\|-A_a}.
$$

Rationalizing the norm proves this formula, which must not be used at an exact collinear overshoot. In all cases the three amounts $(M_a-A_a,B_a,M_a+G_a)/2$ are nonnegative, sum to $M_a$, and their signed sum with coefficients $(-1,-1,1)$ is $G_a$. Our simulation code uses this nonsingular form, including the cusp.

**Proposition 3.** Fit a single probability vector on the $3K$ amounts by cross entropy with **unnormalized** target mass. Given $X$, with finite positive $D=E[\sum_a M_a\mid X]$, the population solution is the conditional mean of each amount divided by $D$. Thus the largest signed sum gives an optimal action for the frozen reader under the stated conditional distribution. A zero $D$ makes all actions equivalent. The reference error cancels even though the center is unavailable at deployment. Normalizing each simulation separately would in general change the optimum. Maximizing expected alignment alone ignores the nonnegative bend.

Proof follows from the strict propriety of the logarithmic score on the simplex and the common positive denominator. A squared loss on the signed sums weighted by total mass has the same population target. Auxiliary heads and shared finite-width features may introduce approximation bias. For the conditional oracle vector $p$ and fitted $q$, conditional action regret is bounded by $D\|p-q\|_1$. Only the two compared actions enter the difference, each coefficient has magnitude at most one. Pinsker's inequality gives $\sqrt{2D\,\mathcal E}$ with excess unnormalized log score $\mathcal E=D\,{\rm KL}(p\|q)$. Under a shift from source to target, add the term $D_{\rm target}\|p_{\rm source}-p_{\rm target}\|_1$ to the corresponding approximation term measured with the target scale. No universality follows without controlling that term. The center, alternative predictions, error vectors, response labels, and regime labels are excluded from the deployment signature.

### A separate sensor limit, independent of the trained reader

For a finite set of conditional worlds with target vectors $y_i$, prior masses $\pi_i$ and likelihoods $f_i(z)$ of an extra measurement under a fixed pilot, let $\mu_i(z)=\pi_i f_i(z)$. The least possible norm risk after that measurement is the integral of the weighted geometric median cost. For every $z$ choose nonnegative symmetric flows $\gamma_{ij}$ on unordered pairs with total incident flow at each world at most $\mu_i(z)$. The triangle inequality gives

$$
\sum_{i<j}\gamma_{ij}\|y_i-y_j\|
\le\min_v\sum_i\mu_i\|y_i-v\|
\le\min_j\sum_i\mu_i\|y_i-y_j\|.
$$

Maximize the left side by linear programming to get a directional ambiguity lower bound. For two worlds the bounds agree using $\gamma_{12}=\min(\mu_1,\mu_2)$. Under equal priors and common Gaussian noise $\sigma^2I$ the resulting risk is the target separation times $\Phi(-\|z_1-z_2\|/(2\sigma))$ for clean measurement means $z_i$. With identical measurements the factor is one half. With one measured separating coordinate and vanishing noise it tends to zero. A candidate set with almost no overlap but missing the true world can still give a false sense of recovery.

With integrated bounds $L_a,U_a$ the design minimizing $U_a$ has oracle regret at most $\min_a U_a-\min_a L_a$. A strict certificate for $a$ follows from $U_a<\min_{b\ne a} L_b$. These are conditional statements about the supplied worlds. We evaluate the bounds in a controlled experiment with known observations, separately from the deployable pilot policy. Neither a simulator's hindsight nor the weighted-median bound supplies oracle observations to the held-out reader.
