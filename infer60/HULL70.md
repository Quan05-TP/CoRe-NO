# What a conditional continuation can certify

[Protocol](CONTRACT70.md) · [Risk head](hull70.py) · [Measurement policy](decision70.py) · [Executable checks](test_hull70.py)

## The object of inference

A hole has an older exterior record, a pilot and one purchased layout. The readout never sees the current core or simulator metadata. It forms five feasible proposals $v_j$ in sixteen dimensions from that record, including H53 MeanShell and zero change. The other proposals are adaptive kernel regression, a local increment fit and a joint position/increment fit. Regressions at earlier proxy patches fit on the opposite side only. The current fit uses both sides. The task is the signed change, in a local observed unit, rather than the absolute field.

Let $Z$ denote the features *seen by the weight network* and $V$ the matrix of proposals with columns $v_j$. They may be dependent. Conditional on $Z$, a fixed weight vector $w$ on the simplex can multiply a random matrix $V$. The network is only expected to learn the risk of this restricted rule. It does not recover an arbitrary hidden PDE or provide a universal minimax solution.

Let $C$ remove the sixteen-pixel spatial mean and write $\langle a,b\rangle=a^\top b/16$. Define

$$
 n(x)=\sqrt{\langle x,x\rangle+10^{-14}},\quad
 f(x)=0.8n(Cx)+0.2n(x),\quad
 s=\max(10^{-4},\max_j f(v_j)).
$$

The source labels concern the relative risk

$$
 R(w\mid Z)=\mathbb E[(f(Y-Vw)-f(Y))/s\mid Z].
$$

Only measurements enter $s$. This target puts less weight on large-amplitude examples than the pooled centered RMS used in the evaluation. The secondary full error is a separate check. Empirical agreement between these objectives must be tested.

## Supporting planes and a local stopping condition

For a probe $p$ define $r=Y-Vp$, $g_p=0.8 Cr/n(Cr)+0.2r/n(r)$. Let $q_p=R(p\mid Z)$ and

$$
 T_{pj}=q_p-\mathbb E[\langle g_p,v_j-Vp\rangle/s\mid Z].
$$

Convexity and the first-order inequality give, pointwise and hence after conditioning,

$$
 \sum_j w_j T_{pj}\le R(w\mid Z),\qquad \sum_j p_j T_{pj}=q_p.
$$

Since each normalized directional derivative between vertices has absolute value at most two, the derivative and conditional expectation interchange by dominated convergence. The following condition is necessary and sufficient for a probe $p$ to minimize this risk over the *entire* simplex.

$$
 T_{pj}\ge q_p\quad\text{for every }j.
$$

Indeed, the supporting inequality proves sufficiency. A strictly smaller coordinate gives a descent direction toward that vertex and proves necessity. In particular, a nonzero response is justified over the zero vertex if some direction has strictly negative derivative there. Conversely, an apparent observation signal can exist without any useful continuation in this class.

The implementation stores an unpinned label for the plane. Its coordinates are all smaller by the same amount

$$
 \mathbb E[10^{-14}(0.8/n(Cr)+0.2/n(r))/s\mid Z].
$$

This follows by expanding $\langle r,r\rangle/n(r)=n(r)-10^{-14}/n(r)$. The shift is at most $10^{-7}/s$ before averaging, and at most $0.001$ with the scale floor. The head projects each predicted plane to pass through its predicted probe value. The loss still uses the unpinned labels. The training approximation is included in the error below. In the tests the uniform probe is renormalized in double precision after casting from binary32. Exact identities require simplex weights.

## Bounds and the cost of acting

The scaled risk lies in $[-1,1]$ by the reverse triangle inequality in the augmented norm. It is 1-Lipschitz in the simplex $\ell_1$ metric. Both facts follow from $0.8\|Cv_j\|_{\rm RMS}+0.2\|v_j\|_{\rm RMS}\le s$. For the 16 probes (five vertices, ten edge midpoints, the barycenter),

$$
 L(w)=\max_p T_p w\le R(w\mid Z)\le
 U(w)=\min\left\{\sum_j w_j q_{e_j},\min_p q_p+2\right\}.
$$

The two upper bounds follow from Jensen's inequality and simplex diameter. At a probe use its known risk on both sides. For exact values the second bound is redundant but can limit erroneous forecasts. A narrower upper bound could also use the individual distances to probes. It is not substituted in the registered experiment.

Let $A$ be the 91 tested weights and $d(w)$ the distance to the nearest probe. Suppose the maximum absolute error of predicted probe risks and pinned plane coordinates relative to the **deployment** conditional values is $\epsilon$. Taking convex combinations, maxima or minima does not increase this uniform error. Clipping to $[-2,2]$ cannot increase the error relative to the true risk. The implemented midpoint, with distance penalty $\lambda=0.025$, therefore satisfies

$$
 |\widehat S(w)-R(w\mid Z)|\le B(w)
 =\epsilon+(U(w)-L(w))/2+\lambda d(w).
$$

For probes this error is at most $\epsilon$. The network uses the mixture $\bar w=\sum_{w\in A}\pi(w)w$ with $\pi$ proportional to $\exp(-\widehat S/\tau)$ and $\tau=0.025$. For any $w_*\in A$, convexity, the finite Gibbs variational inequality and $H(\pi)\le\log |A|$ imply

$$
 R(\bar w\mid Z)-R(w_*\mid Z)
 \le \mathbb E_\pi B(w)+ B(w_*)+\tau\log 91.
$$

Comparison with a continuous simplex optimum additionally pays at most its distance to $A$. These are *conditional bounds*. The entropy term alone can be about 0.113 normalized units. A learned envelope need not even have correctly ordered endpoints. Without deployment calibration, the bound cannot certify an individual test case or assert a gain. The training loss jointly fits actions, labels and auxiliary confidence targets. No claim of statistical consistency of the fitted networks is assumed.

## Choice before a purchase

Let $X$ contain the permitted features before purchasing a layout. On a separate set of source simulations, compute all six losses $l_a$ of the same fixed reader and $l_0$ of zero change. The common positive scale $D$ is the maximum of pilot scale, $0.2\max_{0\le a\le6}l_a$ and $10^{-16}$. It is used to construct labels only. Define $c_a(X)=\mathbb E[(l_a-\bar l)/D\mid X]$ where the average is over the six layouts. Subtracting this common conditional mean preserves the best action under the scaled objective. If $\max_a|\hat c_a-c_a|\le\eta$ and $\hat a$ minimizes the estimate, then

$$
 c_{\hat a}-\min_a c_a\le 2\eta.
$$

Insert both estimated costs and cancel the nonpositive estimated difference to obtain this result. If the unknown-system conditional costs differ from the source costs by at most $\rho$ per action, replace $\eta$ by source error plus $\rho$. The use of all outcomes in $D$ preserves per-case order but can alter expected order. Neither $\rho$ nor the gap to the raw physical metric is guaranteed small. RegretField learns this restricted choice among six alternatives. It does not optimize over all measurement locations, observables or causal interventions.

## Why additional information may be necessary

Take two equally probable continuations $Y=u$ and $Y=-u$ with identical exterior observations for every available purchase and $Cu\ne0$. For any output $z$ independent of the hidden sign, the triangle inequality gives

$$
 (\|C(u-z)\|_{\rm RMS}+\|C(-u-z)\|_{\rm RMS})/2
 \ge \|Cu\|_{\rm RMS}.
$$

The zero rule attains equality. Neither increasing training steps nor optimizing purchases can improve this conditional mean loss. A sensor whose readings differ on the pair can break that symmetry. [The finite propagation example](TWINS69.md) supplies an explicit construction under its stated assumptions. It is not evidence for the prevalence of such pairs in the current benchmarks.

The practical test is whether measurable proxy errors predict useful directions at depth and whether the pilot predicts which reading changes the decision. Compare NoPast, NoField and NoSlope, signed directional agreement, lost gain versus a fixed design, confidence-conditioned risk and the independent task scores. Only withheld target outcomes can resolve those empirical questions.
