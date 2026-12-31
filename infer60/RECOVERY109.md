# H109 · Which change to a spatial forecast can be justified?

[Earlier identifiability results](RECOVERY95.md) · [Finite hull solver](guard109.py) · [Numerical checks](check109.py) · [Falsification on opened panels](dev109.py) · [All 576 evaluations](probes109/guard.csv)

This is a development experiment. All H106 forecasts, control paths, score rules and primary comparisons stay as committed. The objective here is to identify **an improvement direction**, a weaker question than identifying all 15 components of a response or the underlying equation.

## A sharp conditional criterion

Consider a single observed record $x$. Use the centered 16-cell contrast space with inner product $u^\top v/16$ and its RMS norm. Let $b=b(x)$ be any fixed fallback. Write $S(x)$ for the nonempty bounded set of response vectors compatible with the exterior record under a stated model and noise budget. Define $C$ as the closed convex hull of $S-b$. The convex hull is used for a decision. Its members need not be solutions of a physical evolution equation.

An update $d$ has guaranteed squared gain
$$
 L(d)=\inf_{y\in S} \big\{ \|y-b\|^2-\|y-b-d\|^2 \big\}
 = 2\inf_{u\in C}\langle d,u\rangle - \|d\|^2 .
$$
A linear objective has identical infimum over the generating set and its closed convex hull. Let $p$ be the unique closest point of $C$ to the origin. For every $u\in C$, minimality along the segment from $p$ to $u$ implies $\langle p,u-p\rangle\ge 0$. Thus $L(p)=\|p\|^2$. Conversely
$$
 L(d)\le 2\langle d,p\rangle-\|d\|^2
       =\|p\|^2-\|d-p\|^2.
$$
Consequently $p$ is the unique maximin update. A uniform strictly positive margin is possible **if and only if** $b$ is outside the closed convex hull of the response set. When $p=0$ any nonzero update has negative worst-case gain. When $p\ne0$, every damped step $tp$ for $0<t<2$ earns $(2t-t^2)\|p\|^2$. Distinct indistinguishable dynamics can share an improvement direction, even with no unique vector solution.

This criterion also characterizes whether a positive uniform reduction of RMS error is possible. If squared gain exceeds $\gamma>0$ and the maximum residual norm is bounded by $R$, factor the difference of squares. The RMS reduction is at least $\gamma/(2R+\|d\|)$. Conversely a uniform RMS gain $\delta>0$ implies squared gain at least $\delta^2$. The step optimizing the *magnitude* of worst-case RMS reduction need not be $p$. The narrower existence claim aligns with the evaluation. Contributions can be summed before division by the common nonzero denominator.

## Model discrepancy and new measurements

Suppose a discrepancy ball of radius $\rho$ in response space is added to $S$. Taking the hull commutes with adding this ball. The closest point becomes $(1-\rho/\|p\|)_+p$, defined to be zero at $\|p\|=0$. The triangle inequality proves the lower bound $(\|p\|-\rho)_+$ on distance, attained by moving $p$ directly toward zero. In particular the original distance is the **largest discrepancy radius in the limit** permitting a strictly improving decision. An unbounded arbitrary hidden forcing destroys the guarantee.

For any unit vector $v$, define $a(v)=\inf_{u\in C}\langle v,u\rangle$. A computable conservative step is $v(a(v)-\rho)_+$, with gain at least $(a(v)-\rho)_+^2$. The support along a unit direction is a lower bound on the distance and the norm of any point of $C$ is an upper bound. This supplies a numerical check without trusting the optimizer. For a union of state ellipsoids one can evaluate $a(v)$ via the lower endpoints of the [scalar intervals](RECOVERY95.md), subtracting $\langle b,v\rangle$ and using the RMS normalization. A collection of fitted state means alone omits those within-law ellipsoids.

For a fixed fallback and fixed uncertainty assumptions, buying a measurement $j$ with outcome $z$ intersects the current admissible set of worlds with its preimage. Denote the corresponding conditional residual hull by $C_{j,z}$. Then
$$
 V(j)=\inf_{z\ \mathrm{feasible}}\mathrm{dist}(0,C_{j,z})^2
             -\mathrm{dist}(0,C)^2\ge0 .
$$
For the one-step worst-case improvement objective, selecting the largest $V(j)$ among equally costly feasible measurements is exact. The proof conditions the update on the outcome, applies the projection result to each nonempty fiber and takes the infimum. For example residuals $q,-2q,3q$ with $\|q\|=1$ offer no guaranteed initial move. Resolving the sign gives worst-case gain 1. Separating $3q$ alone leaves a mixed-sign cell, with value zero. Reducing state uncertainty and enabling a better target forecast can select different sensors. This calculation assumes exact conditional sets and a fixed fallback. Refitting an unrelated model after each observation need not preserve nesting. H106 buys the common Dense layout and provides no empirical test of that policy.

## Falsification on previously opened panels

The solver uses six signed forecasts of the fitted H103 propagation bank and the H106 spatial fallback, repeated for eight time-clock training slots. For each retained subset the routine enumerates all nonempty faces, projects onto their affine spans, rejects infeasible coefficients and measures the resulting support gap. Every polytope projection belongs to a face on which the affine projection is feasible, with an affinely independent representation available even for singular inputs. The actual conservative step uses the lower bound from the direction. A separate run of 384 constrained optimization comparisons, including duplicate and collinear states, gave maximum absolute squared-distance discrepancy below $5.0\times10^{-14}$ and largest radius gap below $1.1\times10^{-14}$.

For each record the comparison sets keep all six states, or the smallest descending-weight prefix reaching 90% or 99% of the **fitted weight**. These percentages have no statistical coverage interpretation. Discrepancy radii are 0, .05, .25 or .75 times the observed change unit. All uses the resulting full conservative update. Gate multiplies the same update by the H106 exterior weight. Only after computing them does the evaluation use truth for distances, support and scores. The following is the all-candidate example at radius .25 and gap 14. Fractions weight queries by true centered RMS and average across slots. Inclusion uses distance to the convex hull, a weaker requirement than proximity to one state. A directional failure means that the measured squared gain falls below the claimed bound. Worsening measures actual increase in error.

| Panel | Included | Step offered | Bound violated | Worse | Base error | Updated error |
|---|---:|---:|---:|---:|---:|---:|
| Scatter | 56.93% | 6.71% | 4.57% | 4.46% | .85834 | .87715 |
| Thermal | 8.32% | 10.48% | 8.17% | 6.94% | 1.01149 | 1.01651 |
| Drop | 8.09% | 42.05% | 19.07% | 15.74% | 1.03799 | 1.37470 |
| Elastic | 78.53% | 21.53% | 21.47% | 20.81% | .05754 | .55072 |
| ZK | 88.51% | 14.55% | .97% | .74% | .84970 | .83150 |

The worst target-normalized discrepancy in lower and upper radii averaged across queries and slots was below $2.83\times10^{-10}$. Every inclusion and squared-gain implication passed with the stated numerical tolerances. Coverage most often fails where a move would be taken. For example Elastic has 78.53% aggregate inclusion but almost the entire active mass violates the certificate. Calibration has to examine those active decisions. Larger radii and weaker moves can hide the error by abstaining everywhere. The experiment provides no unconditional guarantee of improved physical recovery. See the [replay limitations](DEVELOP107.md). Only summary statistics left the cluster.

Summary archive SHA-256 `0d19401b90439cfe7578e29518b9914f645db161064c33c7d8b4cc495a50e632`.
