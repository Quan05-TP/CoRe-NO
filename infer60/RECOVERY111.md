# H111 · Identification by delayed exterior observations

[Estimator](moment111.py) · [Pair construction](basis91.py) · [Analytic and packet checks](check111.py) · [Training](train111.py) · [Selection](choose111.py) · [Interventions](review111.py)

## What is identified?

For a given new system we have four exterior neighborhoods. Each has five windows with the same *relative* sensing geometry. Let $X_t$ be a complex coordinate computed from an exterior packet, $Y_t$ a complex coordinate of its measured response and spatial prediction, and $Z_t$ a complex function of its more extensive measured history at the same corner. The current packet supplies one $x$. No exterior outcomes in the future are available. An encoder learned on source trajectories supplies these coordinates. The response restriction under study is
$$
    Y_t = \theta X_t + \epsilon_t,\qquad
    E[\overline{Z_{t-d}}\epsilon_t] = 0 .
$$
Spacing $d$ is one, two or three recorded windows (5, 10, 15 stored frame indices). The restriction is an assumption about a population of such records, including any preprocessing and fitted features. It needs temporal relevance, a stable transfer coefficient, and exclusion of the omitted innovation from each moment. The assumption need not hold for a PDE or a learned representation. In particular a common hidden driver can defeat it.

Write $r_d=E[\overline{Z_{t-d}} X_t]$ and $s_d=E[\overline{Z_{t-d}}Y_t]$, and let $w_d>0$ be the inverse of the mean instrument power plus .025. Denote the corresponding complex weighted inner product by $\langle a,b\rangle_w=\sum_d w_d\overline{a_d}b_d/3$. A unit weight here is per lag, not per measurement pair. Define
$$
 J=\|r\|_w^2,\quad h=\langle r,s\rangle_w,\quad
 \hat\theta_\lambda=h/(J+\lambda).
$$
The estimator minimizes $\|s-rz\|_w^2+\lambda|z|^2$ over complex $z$. Its unregularized value is identified when $J>0$ and the restrictions hold. A nonzero $x$ otherwise carries no identified contribution from this coordinate when $r=s=0$. The fit in the code substitutes averages over the available pairs at each lag, with no wraparound. Its ridge factor is positive, learned from context, and scaled by average packet power plus .18. Real and imaginary channels use the same shrinkage. The model also contains spatial and query-conditioned paths with their own uses of history.

## A sharp sensitivity result

Permit bounded moment violations $\|s-r\theta\|_w\le\delta$. For $J>0$ write $a=h/J$, $b^2=\|s-ra\|_w^2$. Orthogonality gives the exact decomposition
$$
    \|s-rz\|_w^2 = b^2+J|z-a|^2 .
$$
If $b>\delta$ the class is empty. Otherwise all compatible responses to $x$ form the closed disk with center $ax$ and radius $|x|\sqrt{(\delta^2-b^2)/J}$. Opposite endpoints prove that the center attains the smallest possible worst-case absolute error. This is a statement about the moment model. It makes no assertion that every point on this disk is realized by a particular fluid. At $J=0$ all coefficients are compatible when $\|s\|_w\le\delta$. For a fixed nonzero query, their responses are unbounded unless one also assumes a bound on the law. When $x=0$ the homogeneous part vanishes, without settling the unpredictable innovation.

A bounded class also gives an exact decision relative to **any** baseline $c$ in the coordinate. Write $d=ax-c$ and let $\rho$ denote the radius above. By the [projection result](RECOVERY109.md), the maximizing safe correction is $(1-\rho/|d|)_+d$, set to zero for $d=0$. The condition for strictly positive guaranteed gain is $|d|>\rho$. In particular, relative to zero and for $x\ne0$, this requires $\|s\|_w^2>\delta^2$ when the class is nonempty. The information to recover a direction of improvement can survive substantial uncertainty in the magnitude. An added bound on output innovation increases $\rho$ by that bound. For a linear real decoder of multiple channels one may transform the disks to a product of ellipses and take the support in the chosen output direction. The guarantee does not automatically survive a nonlinear learned decoder.

With no population extrapolation, taking $r,s$ as empirical moments gives the same deterministic compatibility algebra. To turn these empirical disks into confidence sets one needs a bound on the empirical moment error for the actual coefficient, including finite-history fluctuation and shifts. The repeated views, lags and training pairs do not furnish independent samples of that error. In particular $s=r(\theta+\eta)$ gives $b=0$ for any bias $\eta$. Even zero fitting residual can correspond to reversed phase. Where the true law is in the class and $|\theta|\le B$, ridge gives the simple bound
$$
 |(\hat\theta_\lambda-\theta)x|
 \le |x|(\sqrt J\,\delta+\lambda B)/(J+\lambda).
$$
It follows by expanding $h=J\theta+\langle r,s-r\theta\rangle_w$ and applying Cauchy–Schwarz. For $B>0$ and slack beyond $\delta=B\sqrt J$ this upper bound alone cannot justify a nonzero update over the zero prediction.

## Verification and decision rules

[Moment and packet tests](check111.py) cover noiseless recovery, zero instruments, exact ridge shrinkage, an omitted-variable sign reversal, odd symmetry, centering, batch isolation and agreement between re-indexing moments and the three alternative control graphs at identical weights. On the cluster the largest absolute discrepancy from noiseless transfer was $2.67\times10^{-15}$ or less. The same error tolerance held for a reversed response with perfectly aligned confounding. [Disk tests](disk111.py) compare complex solutions against a stacked real least-squares solve, bounds and endpoints, an independent dual support solve, and angular minimization of gain. Across 480 examples at five scales, including the zero first stage, the largest normalized discrepancy was below $3.12\times 10^{-14}$.

The six [readers](moment111.py) have 179,342 parameters each. The paired loss and source preparation are as in [H91](DEVELOP91.md). Use a common random stream per training replicate, three rates, eight replicates and the common training clocks of 162 seconds and 24,576 updates. This defines 144 paths. Also inspect source-selected earlier weights. Use the 12 old systems only for development. Six test-time interventions use the same learned weights. A phase benefit requires an improvement over the coincident, reversed and permuted restrictions, in addition to a comparison with attention. The three controls change which lag pairs enter the calibration. Even when delays are removed, differences within a packet remain available. The coincident comparison uses the same number of pairs with potentially repeated observations. NoPair keeps the paired training examples and drops the contrast term. Matched parameter count does not imply equal effective capacity.

The exogeneity assumption is especially strong here. The latent encodings can share measurements, risk estimates and scales, and a learned encoder may hide a sign flip. A positive result on this comparison could support transfer of a feature of the time series. It would not establish an instrumental-variable estimate of a causal PDE coefficient. The scalar disk is a diagnostic for the latent law, without a guarantee on the output of the network. The full controlled experiment needs its own preregistration before any use of new observations.
