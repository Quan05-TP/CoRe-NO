# H78 · What can an exterior response experiment identify?

[Estimator](impulse78.py) · [Deletion check](block78.py) · [Conditional limitations](RECOVERY76.md) · [Observability with an incomplete spectrum](MOMENTS72.md)

At each exterior corner the historical 4×4 outcome is directly observed. A transfer assumption relates these local experiments to the hidden region. It is needed even if a fitted model interpolates every exterior record. Let $X$ stack the normalized input rows for the 20 exterior experiments and $Y$ their spatial contrasts, or their residuals relative to a fixed prediction. Analyze one of the two metrics and fix all its scales. The ridge map for a column query $x$ gives

$$
\widehat y(x)=Y^\top X(X^\top X+\lambda I)^{-1}x
=Y^\top(XX^\top+\lambda I)^{-1}Xx.
$$

The model can learn a direction that is not a scaled copy of an original prediction, but that added direction is in the span of exterior responses. The formula describes each linear candidate before clipping and gating. It need not be the final selected vector. The operator here is a fitted predictive map. Its coefficients do not estimate a causal impulse experiment without additional excitation and structural assumptions.

## What remains unidentified

Under a noiseless common linear response $Y=XB$, the value $B^\top x$ is fixed by this record iff $x\in\mathrm{range}(X^\top)$. Sufficiency follows by writing $x=X^\top a$. For necessity choose a nonzero null component $r=(I-X^\dagger X)x$ and perturb $B$ by $r v^\top$ for an arbitrary output vector $v$. This preserves $XB$ but shifts the response by $\|r\|^2v$. Impose $\|B\|_F\le M$. For any feasible $Y$ the possible responses form the exact Euclidean ball with center $(X^\dagger Y)^\top x$ and radius

$$
R=\sqrt{M^2-\|X^\dagger Y\|_F^2}\,\|(I-X^\dagger X)x\|.
$$

Indeed all feasible coefficients are the minimum-norm solution plus a null-space matrix orthogonal to that solution in Frobenius inner product. Cauchy–Schwarz gives the bound. A rank-one perturbation along $r$ attains each point when $r\ne0$. If outcomes must be spatially centered, take the same ball within that subspace. The center is minimax under Euclidean norm, with worst RMS $R/4$ on 16 entries. This statement is conditional on $X$, compatibility, and a common coefficient budget. With noise, a change of law or nonlinear hidden dependence it does not supply a distribution-free confidence region.

For the code's leverage $\ell_\lambda(x)=(Xx)^\top(XX^\top+\lambda I)^{-1}Xx$, an SVD yields

$$
\|x\|^2-\ell_\lambda(x)
=\|r\|^2+\sum_{\sigma_i>0}\frac{\lambda}{\lambda+\sigma_i^2}|v_i^\top x|^2 .
$$

The score bounds the squared uncovered component from above. Ill conditioning makes the bound loose. Uniformly small residuals on previous corners do not force small $R$ in unmeasured directions. The three groups in the joint code have squared weights summing to one. Each normalized component has norm at most one. Thus $0\le \ell_\lambda\le1$. With only 20 histories and up to 75 input coordinates, no choice of a larger downstream network alone makes the null space disappear. The input code or the permitted response class must give more structure.

## Why leave out a whole corner?

Let $A=(XX^\top+\lambda I)^{-1}$, $C=AY$, and let $S$ be a block of five rows at one site. Then the predictions at $S$ by a model trained on its complement satisfy
$$
\widehat Y_{S|-S}=Y_S-(A_{SS})^{-1}C_S.
$$

Partition the equation $(XX^\top+\lambda I)C=Y$ by $S$ and eliminate $C_{-S}$. The resulting Schur complement is $(A_{SS})^{-1}$ and the remaining right hand side is the residual displayed above. A separate solve on each complement tests this identity. Row scales are held fixed, including the common floor derived only from input amplitudes. Consecutive measurements may be correlated, so the four scores are diagnostics, not four independent trials.

## A layout value must be conditional on available information

Let $q_j(x)$ be the conditional risk of the fitted reader given exterior history and pilot before acquiring packet $j$. A randomized policy $\pi$ has conditional regret $\sum_j\pi_j(q_j-\min_k q_k)$. If the learned risk has uniform error at most $\delta$ and a deterministic policy minimizes it, regret is bounded by $2\delta$ by adding and subtracting estimated risks. There is no way to compute a current query's leverage from an unbought packet. In the new policy, realized errors train the risk head on a separate stream. Only prior corner errors and pilot information are available at decision time. Training divides each vector of action losses by a common positive, label-dependent scale. It preserves its sample-wise ranking but may alter which action minimizes conditional expectation. The smooth ranking and soft decision objectives are surrogates. Neither the bound nor the deletion identity proves optimality on unseen dynamics. Direct comparison to fixed designs and frequency-matched policies is essential.
