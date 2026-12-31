# H117 · What can be learned from the orientation of a short exterior history?

[Estimator](current117.py) · [Inputs](reader117.py) · [H53 cache](proxy116.py) · [Tests](check117.py) · [Interventions](review117.py) · [Six matched alternatives](control118.py)

Given four exterior neighborhoods, each measured in five windows, estimate the final **signed spatial contrast** of an unmeasured central increment. At inference the model receives one historical record and one packet. There is no oracle clock, internal point, equation token or additional request. The learned part of the estimator has a branch invariant to reversing the five *window indices* at every corner and a branch with the opposite sign under exactly that reversal. Previous frames **inside** each window retain their orientation. This distinction is essential for interpretation.

## 1. An identifiable response and a partial-identification set

Take one orientation of the spatial grid and one learned complex channel. At exterior corner $j$, window $t$, write $u_{jt}$ for a packet encoding, $z_{jt}$ for an encoding of the more extensive exterior observation, and $y_{jt}$ for the latent response constructed from the measured central part of that exterior neighborhood. These features can depend on permutation-invariant summaries of the record. Define $\bar z^{(d)}_{jt}=(z_{jt}+z_{j,t+d})/2$, and likewise for $u$. Here a bar is a midpoint. Write $*$ for conjugation. For $d=1,2,3$ let
$$
 R_{dj}=\frac{1}{5-d}\sum_{t=0}^{4-d}(\bar z^{(d)}_{jt})^*\bar u^{(d)}_{jt},\qquad
 S_{dj}=\frac{1}{5-d}\sum_{t=0}^{4-d}(\bar z^{(d)}_{jt})^*\frac{y_{j,t+d}-y_{jt}}{d}.
$$
Let $A,B$ be the means of $R,S$ over corners. Use the complex inner product $\langle a,b\rangle=\sum_d a_d^*b_d/3$. Put $J=\|A\|^2$, $h=\langle A,B\rangle$. For a regularizer $\lambda>0$, the fitted coefficient is $h/(J+\lambda)$. The regularizer combines a learned nonnegative scale with variability across corners. This estimate multiplies the query representation with an additional scalar shrinkage. All three lags are in units of five frame indices. Pairs sharing a window are dependent.

**Proposition.** Assume the admissible coefficients satisfy $\|B-A\theta\|\leq\epsilon$. At $J>0$ the smallest feasible tolerance is
$$
 e_*^2=\|B\|^2-|h|^2/J.
$$
For $\epsilon\ge e_*$ the entire feasible set is the disk of center $h/J$ and radius $\rho=\sqrt{(\epsilon^2-e_*^2)/J}$. Below it the set is empty. At $J=0$ all coefficients are feasible if $\|B\|\leq\epsilon$, and none otherwise. A complex query component $x\theta$ therefore has minimax absolute error $|x|\rho$ on the nonempty disk. Even an unidentified coefficient causes no error in that component if $x=0$.

*Proof.* Expand the weighted squared norm as $e_*^2+J|\theta-h/J|^2$. Multiplication by $x$ scales distances by $|x|$. An estimate at the center attains the stated maximum distance and two opposite points give the same lower bound by the triangle inequality. For the degenerate case the norm is constant. This is a deterministic set conditional on a specified tolerance. It is not a statistical confidence interval.

Suppose $B=A\theta_0+\eta$ and $\|\eta\|\leq\epsilon$. By Cauchy–Schwarz a deployed scalar estimate $q h/(J+\lambda)$ with shrinkage $0\le q\le1$ obeys
$$
 \left|x\left(q\frac{h}{J+\lambda}-\theta_0\right)\right|
 \leq |x|\left[\frac{q\sqrt{J}\epsilon}{J+\lambda}
       +\left(1-\frac{qJ}{J+\lambda}\right)|\theta_0|\right].
$$
The second term is real bias. A large signal or a consistent fit cannot remove an unobserved forcing term aligned with $A$. Under constant nonzero $u=z$ and $y_{jt}=a_j+t\,u\theta_0$, all lags agree, $J>0$ and the unshrunk unpenalized fit recovers the exact response. The numerical test includes arbitrary complex gains and intercepts. The learned production fit uses both shrinkage and regularization.

## 2. Exact order intervention

Let $\mathcal T$ reverse the five preprocessed windows separately in each corner, including the frozen predictions and all aligned historical features, leaving the query packet fixed. The vertex descriptors are shared and the risk, spread, nearest-context estimate and global summaries are permutation invariant within a corner. Thus the per-window features are permuted. Each unordered pair at a fixed lag meets its partner. The midpoint products stay fixed and every signed secant reverses. It follows that $A$ is unchanged, $B$ and $h$ negate, and the strength, variability penalty, squared coherence and squared influence diagnostics are unchanged. The scalar regularizer, shrinkage, channel gain and final gate are invariant as well. The signed decoder has no bias. The spatial projection and the mean over eight grid orientations are linear. Consequently in real arithmetic
$$
 f(o)=s(o)+a(o),\qquad f(\mathcal To)=s(o)-a(o).
$$
One can isolate the order-odd effect by half the prediction difference. This property holds at any weight values of Current117. It need not hold for a new raw PDE movie run backward, or for the permuted-order control. The order-even branch can still infer direction from differences within packets or the H53 prior.

For targets $v_+,v_-$ on two equally weighted orientations with the same fixed packet, let $m=(v_++v_-)/2$ and $b=(v_+-v_-)/2$. The average squared error equals
$$
 \|s-m\|^2+\|a-b\|^2.
$$
It improves over suppressing the odd term exactly when $2\langle a,b\rangle>\|a\|^2$. The best reversal-invariant estimate has squared error $\|b\|^2$. If two entire observations coincide, *every* deterministic estimator has that lower bound, independently of order. For the unsquared norm the average error on identical observations is at least $\|v_+-v_-\|/2$. These statements follow by expanding squares or applying the triangle inequality. Many actual trajectory pairs are not reversal twins. The algebra does not establish a nonzero $b$ or a gain on the ratio-of-summed-RMS public metric.

## 3. What is tested

* Eight independent source replicates, three rates, 24,576 updates, the 162-second optimizer clock and five source-validation checkpoints. At each update the same 64 pairs or pseudopairs are used across arms within a replicate. The training loss includes a difference term on paired samples except in NoPair117. Validation and testing do not reveal the identity of a twin to the reader.
* Current117, Even117, Permuted117, Attention117, State117 and NoPair117 have equal parameter counts. Frozen-weight tests also reverse, permute or symmetrize transitions, turn off extra shrinkage, remove the odd correction, or retain only the selected blend. A useful time-order claim requires both held-out improvement and dependence on the correct order. A large response to a permutation alone does not suffice.
* Each H118 alternative receives the same normalized history, six common proposals and one frozen fixed-update H53 prediction in each of 21 windows. Full H53 training cost is common to both groups. The baselines include Fourier, graph, branch/trunk, Perceiver, recurrent and learned ridge implementations. They are adapted controls, without a claim to reproduce an upstream benchmark score. Count the actual costs of preprocessing, model selection and inference separately from the optimizer clock.
* The representation discards some information, for example absolute levels in centered features. The model learns directions in latent response space. A unique physical equation, exclusion of measurement confounding, bounded discrepancy in a new system, and calibration of a learned confidence gate do not follow. The conditional disk is sharp only for its stated moment restriction. A mismatch can make such a restriction inapplicable. The readout also uses spatial estimates outside that restriction.
