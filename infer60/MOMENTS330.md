# H330 · Trusting a transfer of error at a distance

An improved exterior fit can move the center in the wrong direction. This is possible even if each available numerical forward model couples the two regions. We condition on one early history and a proposed time. We treat the uncertainty model below as a hypothesis to assess. A guarantee based on the actual error covariance cannot be inferred from an estimate or from the number of late observations alone.

## From a propagation bank to a target-specific transfer

For one query, use both its observed increments and its predicted change at the hidden patch. Each perturbation is a column $[P_j; B_j]$ containing its late sensor changes and its effect at the 16 center points. The computed $B$ has no access to their true values. The columns can be either deviations of physical predictions from a history-only reference, or derivatives in a common system model. We take the covariance of a linear combination with unit second moment matrix as a working model. Columns are scaled before this step. In the implementation, center changes are signed and in the original 16-dimensional basis. Columns are in units normalized by one history RMS.

Let $D$ be the diagonal matrix of positive measurement scales. The observations need not have constant noise variance, in particular near the boundary. Set

$$X=D^{-1}P,\quad LL^\top=XX^\top+\nu^2 I,\quad W=L^{-1}X,\quad z=L^{-1}D^{-1}r,$$

where $r$ is the vector of late measured changes minus their reference forecasts. Use the thin SVD

$$BW^\top=U\operatorname{diag}(s_j)V^\top,\qquad b_j=\|B^\top u_j\|_2.$$

Even with perfect information about a combination in $\ker B$ there is no benefit to predicting it at the patch. Nevertheless it contributes to $XX^\top$. With $\Pi$ the orthogonal projection onto the row space of $B$, $X=X\Pi+X(I-\Pi)$. These two terms have zero cross-product in the nominal model. The nominal transfer $BW^\top$ uses only the former for the numerator, but **both** in whitening. This gives a computable diagnostic $\|W(I-\Pi)\|_F^2/\|W\|_F^2$. The code uses a relative singular-value cutoff of $10^{-8}$ only for that diagnostic. Because $\|W\|_2\le1$, $0\le s_j\le b_j$. With exact second moments the resulting linear regression rule is ordinary linear minimum mean squared error estimation, which we include as a baseline.

## A mismatch test and a conditional risk inequality

Write $e$ for the actual target minus the history reference, $h_j=u_j^\top e$, $w_j=v_j^\top z$. All expectations below are **conditional on the information used to construct the rule**, including the selected query time. Suppose the following two second-moment inequalities hold for fixed $\epsilon\ge0$, $\rho>0$, in each component

$$\mathbb E[h_jw_j]\ge s_j-\epsilon b_j,\qquad \mathbb E[w_j^2]\le\rho.$$

This states a *lower* bound on signed cross-moments. A bound on measurement noise alone would not suffice. Neither a Gaussian distribution nor independence of the components is required. The diagonal rule in this basis is

$$g_j=(s_j-\epsilon b_j)_+/\rho,\qquad
\hat e=U\operatorname{diag}(g_j)V^\top z.$$

For any fixed nonnegative diagonal correction $a$, the expected reduction in squared target error is at least

$$\sum_j\big(2a_j(s_j-\epsilon b_j)-\rho a_j^2\big).$$

Indeed, expand $\|e\|^2-\|e-U\operatorname{diag}(a)V^\top z\|^2$ and use orthogonality of the output directions. Maximizing this concave lower bound on the nonnegative orthant gives $a=g$ and lower bound $\sum_j (s_j-\epsilon b_j)_+^2/\rho$. It is sharp for these relaxed moment constraints alone. One can choose independent centered $w_j$ of variance $\rho$ and take $h_j=(s_j-\epsilon b_j)w_j/\rho$ along the used directions. This construction need not be a realizable PDE. With $\epsilon=0$ and $\rho=1$ the gain reduces to the nominal linear rule. Shrinkage suppresses small nominal correlations rather than necessarily suppressing small absolute singular values.

This claim only compares to the reference in **expected squared raw vector error** under the two conditional moment inequalities. The study's primary ratio uses a sum of norms of centered errors. Clock selection involves the late observations. Conditioning on the selected clock can invalidate a working model with unselected noise. An aggregate failure in held-out data challenges the transfer assumptions. It does not contradict the algebra. Conversely success on average cannot establish the assumptions in every case. A scalar variance estimated from the part of $z$ orthogonal to an assumed response does not bound variance in the response directions without a separate two-sided comparability assumption. We therefore avoid certifying recoverability from that quantity.

## Implementation and tests

The [algorithm](subspace330.py) computes a single history-based reference, Profile. Temporal roughness determines whether to trust a close rounded-scale reference or a continuous mixture of solver and smooth-spectral corrections, with early hindcast rejection. The estimate of the scale in $D$ uses the RMS of differenced nominal residuals on the inner 32% of historical sites. The outer-to-inner RMS ratio controls an additional taper proportional to the fourth power of normalized proximity to the boundary. No physical system label is read. The robust profile here names an upstream method of choosing the underlying propagation rule. It is distinct from the Profile response.

The full bank includes 61 history predictions minus that reference and 63 physical columns. The linear predictors in column order 11–15, starting from 0, are Nuisance (nominal), Full (.04, 1.15), Unit (.12, 1.5), Inflated (.3, 2) and Stable (.6, 2). The comparison of **Unit** with **Profile**, in physical units, is the test of the displayed lower bound in the prediction column. The bound is not a guarantee for any other column. In particular, Credible uses a separate switch to an exterior ensemble when the reference is inconsistent or a much stronger history fit is available. That switch is an experimental decision. H330's held-out exterior fields concern only the external reference for a targeted update. Testing its actual error requires the target-based calculations. No pooled fit over any public records.

The original suggestion from Carbon High involved a projected covariance and an exterior-only guarantee. We used a finite response bank and derived an alternative statement above. The inequality explicitly includes a mismatch in the exterior–target cross-moment. Without a constraint of this kind, one can keep an identical measurement distribution while flipping all target errors. Any nonzero data-dependent correction must then worsen squared error on average for at least one of the two possible laws.
