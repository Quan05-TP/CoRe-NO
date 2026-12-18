# What the exterior measurements can resolve under a candidate covariance

Let $x$ collect the readings and let $y$ be either the internal midpoint or the internal increment. Assume finite second moments, a covariance hypothesis with $K=\operatorname{cov}(x)$ positive definite and $C=\operatorname{cov}(x,y)$. Write $D$ for the matrix of differences to the last coordinate. The contrast vector $z=W^\top x$, with $W=D\operatorname{chol}(D^\top K D)^{-\top}$, satisfies $W^\top K W=I$ and $W^\top {\bf1}=0$. This removes a common unknown additive offset. An additive offset in the midpoint is estimated separately by generalized least squares, and has no counterpart in the increment.

For centered $y$ with the nuisance term removed, consider predicting $y$ from $z$ by $A^\top z$. Direct expansion gives

$$
\mathbb E\Vert y-A^\top z\Vert^2 =
\operatorname{tr}\operatorname{cov}(y)-\Vert W^\top C\Vert_F^2
+\Vert A-W^\top C\Vert_F^2 .
$$

Hence a rank-$r$ linear predictor of the contrast-dependent signal has minimum squared risk equal to the original variance minus the sum of the first $r$ squared singular values of $W^\top C$. This follows by the truncated SVD theorem. Requiring offset equivariance adds a fixed GLS term. Its covariance with the whitened contrasts is zero, so the same truncation solves the variable contrast part. If the law is wrong these risk statements need not hold. Even under a correct law, this calculation addresses an expected quadratic loss, while the benchmark averages trajectory RMSEs. No optimality of a learned nonlinear mixture follows.

## Trainable hypothesis

For each of 72 laws we reconstruct the response by summing rank bands 1–2, 3–6, 7–14 and 15 onward, with the offset component assigned to the first band. A new fit uses two masking tasks on the same 75 scalars. We predict two held-out frames from three earlier frames, and separately hold out three groups of five sites through time. For band prediction $v_b$, target $t$ and total masked prediction $p$ the squared error increase on deleting that band is

$$
\Vert t-p+v_b\Vert^2-\Vert t-p\Vert^2 =
2\langle t-p,v_b\rangle+\Vert v_b\Vert^2.
$$

This is an exact marginal contribution on the masked task. The corresponding sign on the hidden future is unknown. A shared MLP consumes the normalized reduction, alignment, energy, risk and residual correlations of each mask alongside variance and likelihood features. It modifies both the mass assigned to each law and the gain of each band, separately on midpoint and change. Zero weights in its last layer recover the fixed initial prediction. A zero input to the masking features does not erase information in the prior itself.

## Identifiability limits

The exterior and interior singular vectors live in different output spaces. Rank order does not guarantee correspondence. The temporal mask permits 15 directions per endpoint, and the spatial masks permit only five per solve. Higher spatial bands have zero direct predictions. Internal normalization uses the allowed history. Law weights use the same full history, so these are consistency signals and cannot be treated as held-out statistical samples. The post-seal diagnostic in [transfer.py](transfer.py) measures whether the signs and sizes of marginal change contributions at the initial Physics prior transfer across trajectories. It aggregates law outputs before measuring contributions, while the neural input retains separate law features. Correlations are descriptive, with no causal interpretation. Blank entries denote a nearly constant feature.

The numerical pipeline does not prove that an arbitrary unknown PDE can be identified. A simple obstruction and a separate minimax calculation are in the [earlier analysis](../resolve/THEORY.md).
