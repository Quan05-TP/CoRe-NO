# What can be recovered from the order of readings?

[Reader](brackets66.py) · [source fitting](select66.py) · [decision](layer66.py) · [input restrictions](FIELD66.md)

Let a possible traveling profile have values $u(r,t)=f(d\cdot r-vt)$ for a unit spatial direction $d$, velocity $v$ and an unknown scalar nondecreasing $f$. A reflected sign is allowed. There is no differentiability condition. Write $z_i$ for the measured scalar projections in increasing order and $w_i$ for the signed observations in that order. Assume distinct $z_i$. Each query below is strictly between two measured projections. Fix the sign and path for the next two statements.

## How much disagreement invalidates a path?

With uniform additive measurement tolerance $\epsilon$, the smallest feasible value is
$$
\epsilon_*=\tfrac12\max_{j\le i}(w_j-w_i).
$$
Indeed a feasible fit must obey $w_j-\epsilon\le f(z_j)\le f(z_i)\le w_i+\epsilon$. Conversely the running maximum of the lower limits fits every upper limit when this inequality holds. Its nondecreasing interpolation is feasible. Computing the statistic in the two possible signs and using the smaller value tests the union of these two cones. A vanishing residual is compatible with an entire family of unobserved functions.

## Which hidden differences must agree?

Define $L(s)=\max_{z_i\le s}w_i-\epsilon$ and $U(s)=\min_{z_i\ge s}w_i+\epsilon$. For feasible tolerance every consistent profile lies between them. Both are nondecreasing and either can be attained jointly on the queried range, including observed knots, by monotone extension. The pointwise midpoint is also feasible. For query projections $s_j^-,s_j^+$ at the last two times, let $\hat y$ be the midpoint difference field with its spatial mean removed. With $h=(U-L)/2$ and the RMS norm, every such response satisfies
$$
\|y-\hat y\|\le \left(16^{-1}\sum_j[h(s_j^-)+h(s_j^+)]^2\right)^{1/2}.
$$
The bound follows by the triangle inequality per coordinate followed by orthogonal projection. It can be loose when several queries lie in one gap. At the minimum tolerance a **more** accurate path estimate does not imply a tighter valid bound for the actual truth. A noisy world could require a larger tolerance. For a union of paths one must further account for disagreement between path predictions. The network computes features at the best tolerance per path and learns their relevance from simulation. Its output is not certified by this bound.

At zero tolerance, a sharper directional result is available. Between two successive observed knots $l,r$ the profile must rise by $\Delta=w_r-w_l\ge0$. Put a unit jump at a position $\tau$ in the gap. Its response vector $b(\tau)$ is the spatially centered vector of changes of the step indicators at all target pairs. It is piecewise constant between query projections. Include the values at jumps by adopting the same right-continuous convention at every query. Up to the deterministic contribution from other gaps, the exact attainable response set is
$$
\Delta\,\operatorname{conv}\{ b(\tau):z_l<\tau\le z_r\}.
$$
For the forward inclusion, express the nondecreasing values on sorted query points and endpoints by nonnegative successive increments. These increments sum to $\Delta$. Conversely every convex combination gives an interpolating monotone staircase. Across gaps the sets add by Minkowski sum. This proves that for a contrast $a$ the uncertainty width is exactly
$$
\sum_{\rm gaps}\Delta\,\left[\max_\tau \langle a,b(\tau)\rangle
                    -\min_\tau \langle a,b(\tau)\rangle\right].
$$
There is an indistinguishable pair attaining that width. Under absolute contrast error the minimax estimator is the midpoint of the two extremes and the radius is half the width. Full centered recovery is possible if and only if every gap with positive rise has constant $b$. This is an order-based condition on the response. Neither the path label nor the exact profile needs to be unique.

## What should a new measurement tell us?

Consider one unresolved jump of known size $\Delta$, uniform location in its pilot gap and a fixed path. A set of noiseless measurements identifies the subinterval $C$ containing it. Let $p_C$ be its relative length and $\mu_C$ its conditional mean vector. Squared RMS Bayes loss after a placement is
$$
\Delta^2\left(\mathbb E\|b\|^2-\sum_C p_C\|\mu_C\|^2\right).
$$
Partitioning at the measured and queried projections integrates the moments exactly. With independent jumps of known sizes in disjoint pilot gaps these risks add by conditional independence. Thus choosing the largest sum of resolved second moments minimizes this model's squared risk among the six placements. For example, halving an interval where the jump produces identical centered responses has no benefit, regardless of the change in precision of the jump location.

The experiment uses these moments as decision features, together with the estimated path weights. On an inconsistent pilot, positive ordered increments are proxies. They are not the true jump sizes. On real panels the metric is the unsquared norm and the paths and within-gap distributions are unknown. The discrete layer loss targets conditional unsquared gain on the **source** via the sublevel identity in [THEORY65](THEORY65.md). Its additional pairwise term is nonnegative excess risk around the same normalized conditional utility vector. This does not prove target optimality. Selection against six fixed alternatives, matched-frequency draws, learned controls and the no-address ablation is critical.
