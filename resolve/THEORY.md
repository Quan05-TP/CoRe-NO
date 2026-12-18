# What can be inferred or optimized?

For each target, observe five frames of 15 scalar readings outside a blind 10×10 square. Denote the two future fields by $u_1,u_2$, their midpoint by $m$ and their signed difference by $d$. Write $\|e\|^2$ for the mean square of the entries. The joint two-frame MSE decomposes exactly as $\|e_m\|^2+\|e_d\|^2/4$. Our separate empirical endpoints are mean trajectory RMSE for field and change. A theorem about MSE under a model never certifies these empirical averages.

## 1. A physical witness

[The exact construction](twins.py) adds and subtracts traveling pulses from one solution of the two-dimensional wave equation. Propagation speed is 3/16 grid units per sample. At observation times 0 through 4, the perturbation lies within a strip of half-width at most 15/16 about x=9. Every ring sensor has distance at least one from the strip center. The two histories coincide. At times 5 and 6 the perturbations differ inside the region. The velocity strip extends outside the blind square. The obstruction concerns the actual 15 samples.

For identical histories with target alternatives $m\pm h$, any common answer $p$ has pair-average squared loss $\|p-m\|^2+\|h\|^2$. The midpoint attains both the pair-average and worst-case minimum. Randomization cannot reduce it. Triangle inequality gives the corresponding RMSE bound. The [numbers](results/twins.json) hold only for these two possibilities. An exterior site at (9,4) resolves the sign relative to (7,4) within this family.

For a finite noise-free family, group responses by identical readings and take the maximum of class-wise smallest enclosing squared radii. Each class admits a single prediction. The radii therefore give a lower bound, attained by returning each class center. [Enumeration](design.py) considers the original mask and all 4,275 one-site changes. The source example has three disjoint target-relevant strips with squared amplitudes 0.2025, 1, 0.36 and one high-variance exterior nuisance. A single site resolves at most one sign. The best remaining fraction is $(0.2025+0.36)/(0.2025+1+0.36)=0.36$. The 64% reduction is exact for this constructed source. It depends on the amplitudes and geometry.

## 2. Finite candidates and baseline regret

For possible conditional responses $y_j$ and costs $b_j$, solve

$$V=\min_a\max_j \{\|a-y_j\|^2-b_j\}.$$

For every simplex weight $w$, let $a_w=\sum_j w_j y_j$. The weighted average risk at $a_w$ is a lower bound on $V$ by optimality of a weighted mean. The maximum risk there is an upper bound. The dual optimum equals the primal by convex minimax, equivalently by the stationarity condition that an optimal center is a convex combination of its active points. [The solver](game.py) checks the gap directly.

* $b_j=0$ computes the smallest enclosing ball.
* $b_j$ equal to the smallest loss of the reference actions on $y_j$ tests if one action can match all of them. A positive dual lower bound rules this out on the selected support.
* [Prediction](operator.py) keeps the union of the three highest scoring laws under likelihood, exterior midpoint prediction and exterior change prediction. The two probes forecast the last two **observed** frames from the first three. The multi-control game falls back to a single-reference game when it would harm Trace on any candidate, then to Trace if numerical error threatens that check. Only the individual games have an optimality statement.

The loss difference against a fixed action is affine in the unknown response, so candidate-wise improvement extends to the convex hull. If the nearest hull point is within RMS distance $\epsilon$, the maximal additional excess MSE versus reference $b$ is $2\epsilon\|a-b\|$. The responses here are predicted means. Their hull need not contain the true conditional mean. An observed realization outside the ball is a predictive failure diagnostic, not proof that the conditional mean lies outside the hull.

[Directional calibration](calibrate.py) checks whether a proposed unit-RMS direction has a positive lower bound on its signed projection against the true residual. For step $s$ and projection $p$ the gain is $2sp-s^2$. If $p\ge l$, the optimal step in $[0,L]$ is $\min(L,\max(0,l))$. We take the smaller source-family lower order statistic at 10% in each fold. This has no distribution-free guarantee on a shifted target family. Every lower bound was negative.

## 3. A common linear predictor

[Linear minimax](linear.py) prescribes a common pair of linear maps over the 75 observations. Column sums are one for midpoint, zero for change. For each law and endpoint let $R_j$ be expected MSE divided by that law's optimal unbiased linear MSE. Minimize the maximum of 88 such ratios. This requires a common geometry, the postulated covariances, an unknown constant intercept and a positive nugget.

For observation covariance $K$, cross-covariance $C$, marginal target variance $v$ and prediction matrix $A$, the risk is $v+\mathrm{tr}(A^\top K A-2A^\top C)/100$. A simplex mixture of the normalized objectives separates into two constrained quadratics. The weights of the midpoint are field weights divided by oracle field risk. The weights of the change are one quarter of those plus change weights divided by oracle change risk. For each part solve the weighted normal equations with the column-sum constraint. The weighted minimum lower-bounds the worst-case optimum. Evaluating any feasible pair gives an upper bound. If only change constraints are active, choose a feasible midpoint by a second field minimization. [The certificate](results/linear.json) brackets the optimum between 2.4924804245 and 2.4924805824. This is a numerical check in double precision. It says nothing about optimality among nonlinear estimators.

## 4. How much is information about the law worth?

Let $L_{ja}$ be the mean of field and change kriging variance ratios for law $j$ and action $a$ in the two-stage menu. With uniform law prior, for any policy using the observed prefix $X$,

$$\mathbb E_j\min_a L_{ja}\ \le\ \mathbb E_{j,X}L_{j,\pi(X)}.$$

The optimal prefix-dependent policy can also ignore $X$, so its risk is at most $\min_a\mathbb E_j L_{ja}$. For this [menu and prior](results/value.json) the perfect-information lower bound is 0.985609, the best static loss is 0.991797 and the unchanged layout is 1. Thus even perfect law knowledge can improve on the best fixed schedule by at most **0.624%** in this proxy. These are law-aware conditional variance costs, not the actual errors of the nonlinear mixture. The empirical adaptive rule uses tempered likelihood and receives no guarantee of improving the fixed schedule.

The finite games, maximin reasoning, and goal-directed sensing have established precedents. The research hypothesis concerns whether the **same external ambiguity that controls future interior change** can guide both estimation and measurement. Evidence is currently insufficient.
