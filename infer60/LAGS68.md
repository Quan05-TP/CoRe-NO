# Identifying a response without identifying the dynamics

[Observation design](RESERVE68.md) · [Earlier worst-case bound](HISTORY67.md)

## What can earlier exterior readings identify?

Consider a random scalar field $F(z)$, on a discrete space-time grid, with constant mean and stationary second moments. Let $p_j$ denote the positions and times in a purchased packet. Suppose earlier exterior arrays are obtained at a set of allowed sites $D$. Repeated exterior arrays could in principle estimate the lags in $D-D$. With finitely many translated windows actual estimates can be noisy and dependent. Work first at the population level.

Use differences so that the unknown mean disappears. Denote the usable linear statistics by $X=L_xF$, the desired signed response by $Y=L_yF$ and the observed covariance of $X$ by $A$. Write $B=E[YX^\top]$, $C=E[YY^\top]$. The unique best linear prediction in random-variable space is $BA^\dagger X$, with error covariance $C-BA^\dagger B^\top$. This follows by completing a square. A zero-variance combination of $X$ has zero covariance with $Y$, so the statement covers singular $A$.

Which *rows* of this mapping are determined by the exterior law? For lag $h$, let $M_h$ denote the symmetric indicator of site pairs separated by $h$ or $-h$, counted once. The coefficient of the unknown covariance at $h$ in $B$ is $B_h=L_y M_h L_x^\top$. Suppose every lag entering $A$ is measured, and the exterior moments have a strictly positive spectral density extension bounded away from zero. For a spatial contrast $u$, the optimal linear predictor of $u^\top Y$ is identified **if and only if**
$$
u^\top B_h=0 \quad\text{for every unmeasured lag }h .
$$
Sufficiency follows by linearity. For necessity, add and subtract a sufficiently small multiple of $2\cos(h^\top\omega)$ from that density. Both remain nonnegative and give exactly the same joint distribution on $D$ for Gaussian fields, since their only covariance differences are at $\pm h$. The positive lower bound supplies nonzero variation in each nonredundant row of $X$. Thus if $u^\top B_h$ is nonzero the best predictor changes, even though the exterior training law does not. This argument concerns the earlier exterior law and the marginal distribution of a new purchased packet. If cross-correlations with that specific earlier realization are also supplied, include those sites and lags in the conditioning set.

The identifiable response space is the left nullspace of the horizontal concatenation of the missing $B_h$. Recovering this space can require fewer known lags than reconstructing a complete covariance function. Conversely the space can be all of the output even though the error covariance remains large. Identifying a conditional mean and recovering the particular realization are different.

In the present translated layout each historical site set contains **all** lag pairs needed for each of the six designs. A missing-lag theorem by itself cannot rank these six purchases. Information loss here can still come from finite sample error, nonstationarity and the unexplained conditional variance. We report missing-lag counts with and without the translated *responses* to make that distinction explicit. The current and earlier data are from the same simulated trajectory. No independence or population stationarity is assumed for the empirical results.

## Information for a purchase

For a joint Gaussian world condition on a specific pilot $P$. For each layout $a$ let $Z_a$ be the new measurements, after removing their best affine prediction from $P$. Let $R$ be the residual signed response after the same operation, $G=E[RR^\top]$, $J_a=E[R Z_a^\top]$ and $V_a=E[Z_aZ_a^\top]$. The residual covariance after purchase is
$$
G_a=G-J_aV_a^\dagger J_a^\top .
$$
Consequently a **single** conditional Gaussian with fixed covariance cannot justify changing the best layout with the numerical pilot. This holds even for an unsquared RMS norm. The conditional Gaussian is centrally symmetric, so its mean minimizes expected norm loss. The risk is $E\|N(0,G_a)\|/4$ and does not vary with the observations. If one common covariance is estimated from a previous record, the layout can still vary by record, but a within-record advantage would need further explanation.

Now let the world have unobserved type $j$ with posterior weight $w_j(P)$ and joint conditional Gaussian laws for $(Y,Z_a)$ given $P$. Keep the actual means, rather than discarding destructive interference in $J_a$. For any linear operator $D$ applied to the centered new readings and affine intercept $b$, its conditional mean squared RMS error is the probability-weighted sum of the errors under these laws. The following **conditional ambiguity** game uses type weights $q$ in a closed convex subset of the simplex containing $w$. The predictor pays a common ridge penalty $\eta\|D\|_F^2/16$, $\eta>0$.
$$
\min_{D,b}\max_q \frac1{16}\sum_j q_j E_j\|Y-DZ_a-b\|^2+
              \frac{\eta}{16}\|D\|_F^2
=\max_q \frac1{16}\mathrm{tr}\left(C_q-B_q(A_q+\eta I)^{-1}B_q^\top\right).
$$
The right side uses the **total**, within plus between, mixture covariance at the given pilot. The minimax interchange follows from convexity, continuity and compactness in $q$. For fixed $q$, eliminate the intercept and complete the square. At a maximizing $q$, the unique minimizing affine rule for that mixture is minimax by the directional derivative optimality condition. The gradient of the minimized risk with respect to type weights along the simplex is each type's residual loss at that rule. A linear maximization of this gradient gives a computable upper bound on the error of a proposed least-favorable mixture. Minimizing the six approximate minimax upper bounds thus has regret at most the maximum optimization gap against this finite conditional game. This is a conditional design rule. Nature observes the chosen action. It is not an optimal policy theorem under unknown arbitrary PDEs.

A separate risk bound works for the actual unsquared evaluator. For any frozen decoder, let $d_j(a)$ be its conditional expected norm loss for type $j$ and action $a$. Fix the centering convention, using zero for absolute losses or a designated reference for regrets. If the resulting estimates have uniform deviation $\epsilon$, minimizing the worst mixed estimate has worst-case excess risk at most $2\epsilon$ over the best deterministic robust action under the same centering. To see this, each support function has perturbation at most $\epsilon$ in the sup norm. Apply this first at the chosen and then at the optimal action. Fix the reference **before** taking a worst mixture. Different constants per type can change which mixture is worst. An action-independent constant common to every type is harmless. The relative risks after subtracting a type's reference define a different, regret-based objective.
