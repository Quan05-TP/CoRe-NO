# Which ambiguity can an extra measurement resolve?

[Exact geometry](grid68.py) · [calculation](twins69.py) · [all pairs](twins69/cases.csv) · [designs](twins69/design.csv) · [bounds](twins69/summary.csv)

Here is an existence result for a **fixed linear wave equation within each pair**, using the actual pilot and exterior history. It addresses finite records and the unsquared spatial RMS score directly. The example is deliberately adverse. The numbers below are conditional on a finite family of narrow travelling pulses, with speeds chosen to exhibit aliasing. They do not estimate a frequency of invisible waves in a natural archive.

## 1. Exact indistinguishability

Fix a nonzero direction $r$ from $(1,0),(0,1),(1,1),(1,-1)$ and a nonzero integer $c$ with absolute value between 9 and 19. On the plane take a smooth bump $b$ compactly supported in $(-1/2,1/2)$ with $b(0)=1$. For example choose $\exp(1-1/(1-4u^2))$ inside and zero outside. For a phase $d$ and sign $s=\pm1$, define

$$
 u_s(x,t)=s\, b(r^\top x-ct-d).
$$

Direct differentiation gives $\partial_{tt}u_s=(c^2/\|r\|^2)\Delta u_s$. Both signs obey the same unforced equation. One can restrict these solutions to a bounded region with their corresponding traces. Prescribing additional identical boundary conditions or a known complete initial state would change this experiment. The fields are smooth, but the example allows sub-grid structure. A band limit or a restrictive relation between physical speed and sampling interval can exclude these examples.

Put the query endpoint at zero and the first point of history at $-32$. All arguments used here are integers. A reading is exactly $s$ when $r^\top x-ct=d$ and zero otherwise. Enumerate the phases hitting a member of the 4 by 4 target at either of its two times. Remove zero centered responses and cases detected in the pilot. Verify the vanishing of every one of the 5,840 or 4,464 historical readings for every retained pair. Even knowing $r,c,d$ leaves the sign unresolved before the purchase. Adding a common solution within a pair preserves indistinguishability of that pair.

Write $f$ for the centered increment for the positive sign. If the additional set misses the phase too, every predictor $w$, randomized or deterministic, obeys

$$
\frac{\|w-f\|_{\rm RMS}+\|w+f\|_{\rm RMS}}2\ge \|f\|_{\rm RMS}.
$$

Zero attains equality. A policy choosing after the pilot cannot break this symmetry if all candidate layouts miss. The same bound holds in expectation after any sequence of queries from their union, since the complete transcripts have the same distribution. For equal priors and an arbitrary conditional observation experiment with two distributions $P_+,P_-$, the minimum expected risk divided by $\|f\|_{\rm RMS}$ is exactly $1-\mathrm{TV}(P_+,P_-)$. Indeed the posterior geometric median of the two points is the more probable one. It incurs cost twice the normalized sign classification error. Data processing also gives this quantity as a lower bound for a reader which does not know which pair is present.

## 2. The value of changing the layout

Suppose independent $N(0,\sigma^2)$ noise corrupts each scalar, and the reader is told which pair was used **after** purchase. For $m$ hits on the chosen coordinates, summing noisy hits gives Gaussian mean $\pm m$ and variance $m\sigma^2$. The optimal normalized gain over zero under the paired law is

$$
 G_\sigma(m)=1-2\Phi(-\sqrt{m}/\sigma).
$$

The formula includes the zero-hit case. This grants the reader extra information and thus bounds the gain of any estimator without pair labels. More generally if the vector of sign-sensitive readings is $h$ and the common nonsingular covariance is $V$, replace $m/\sigma^2$ by $h^\top V^{-1}h$. If the common pilot has equal means under both signs but correlated noise, conditioning leaves the difference of means unchanged and replaces $V$ by its Schur complement with respect to the pilot. Fitting or using such a covariance on real data would be a separate procedure.

Let $M_{ia}$ count hits on pair $i$ under action $a$. A randomized policy using only the common pilot distribution induces a single probability vector $\pi$. For any fixed test mixture its average gain is bounded by the best constant action under that mixture. For a worst-case pair the sharp oracle value is

$$
\max_{\pi\in\Delta_6}\min_i\sum_a\pi_a G_\sigma(M_{ia})
=\min_{\lambda\in\Delta_N}\max_a\sum_i\lambda_i G_\sigma(M_{ia}).
$$

The equality is finite linear programming duality. The code solves both sides and checks feasibility and their numerical gap. Applying this to *all* retained pairs gives zero. Separately consider the pairs with at least one hit somewhere in the candidate union. Even in this restricted set every one of the six pure actions has zero worst-case gain.

For a second experiment allow any 48 distinct space-time addresses from the union of the six optional blocks. The 27 pilot readings are unchanged. This relaxes placement constraints and does not add a seventh policy to the official ranking. Equalize the *per-pair normalized* gain. With binary decisions $x_j$, incidence $H_{ij}$ and auxiliary variables $z_{ik}\in[0,1]$, maximize

$$
\sum_i\sum_{k=1}^{48}(G_\sigma(k)-G_\sigma(k-1))z_{ik},
\qquad
\sum_j x_j=48,\quad \sum_k z_{ik}\le\sum_j H_{ij}x_j.
$$

Increasing concave $G_\sigma$ gives decreasing positive coefficients. A prefix of ones followed by zeros is optimal for each integral hit count. The optimizer may omit trailing zero opportunities. Each solution is re-evaluated directly and both its cost and integer-program gap are checked.

## 3. Numerical example

| Gap | Retained pairs | Invisible even to the union | Visible subset | Best fixed mean gain | Maximin randomized gain | Free 48 mean gain | Mode-aware layout mean gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| 14 | 692 | 259 | 433 | 0.4646 | 0.2809 | 0.7541 | 0.8579 |
| 4 | 693 | 50 | 643 | 0.6317 | 0.2809 | 0.7836 | 0.8624 |

All gain columns condition on the visible subset with noise standard deviation one. Columns five, seven and eight are **averages**, column six is a **minimum**. Mode-aware selection supplies the true pair before choosing one of the original six actions. Free placement gets no such disclosure before purchase. The selected mean-optimal free placements both leave some visible pairs uncovered. A high average does not certify resolution of every ambiguity. Full noise sweeps at 0.5, 1 and 2 and solver gaps are linked above. Reproduce with `python -Bu -m infer60.twins69 /path/to/empty_run`.

## 4. What follows for H69

When all histories and pilots agree, optimizing a classifier on those inputs cannot distinguish the pairs. Mixing layouts can help a worst-case objective. Revising the admissible addresses can increase mean information. Neither can rescue pairs invisible to the entire union. For real systems an informative pilot can break the premise. A test of that hypothesis must compare actual purchases to fixed and frequency-matched choices on held-out responses. The synthetic ratio here weights pairs equally after normalizing each one. The public benchmark normalizes after summing errors, so these values cannot be pooled with it. The exact wave calculation places no restriction on Rayleigh–Bénard buoyancy.
