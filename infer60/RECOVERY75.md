# H75 · What does a new observation identify?

The reconstruction target is the signed last change on the 16 hidden sites. Denote its spatial contrast by $Y$ and a proposed contrast by $a$. The constant spatial component is always inherited from H53 in the new family. This chapter explains what is, and is not, inferred by [the implementation](operator75.py). The statements below refer to squared loss. A sum of RMS errors or a hit rate is a separate experimental question.

## Identifiability of a response

For observed evidence $E$ and squared Euclidean loss, conditioning gives

$$
\mathbb E[\|Y-a\|^2\mid E]
=\operatorname{tr}\operatorname{Var}(Y\mid E)+\|a-\mathbb E[Y\mid E]\|^2 .
$$

The cross term vanishes by the defining property of the conditional expectation. Even if two complete trajectories are compatible with the exterior, some linear projections of their hidden fields can be identical. In a finite family, collect their differences from one reference in the columns of $D$. A scalar projection $b^\top Y$ is unique within that family exactly when $D^\top b=0$. With within-law noise replace $DD^\top$ by the conditional covariance and use its null space for exact mean-square recovery. For nonzero variances the low-variance eigenspaces only represent conditional precision under a chosen distribution. Neither calculation is a uniqueness result for all PDEs. For two indistinguishable possibilities $y_0,y_1$ with equal prior mass, the minimum mean square loss per component is $\|y_0-y_1\|^2/(4\cdot16)$. No network can remove that term by training longer on a fixed information set.

## A finite observational model

Use nested orthonormal contrasts of the final two-time change at 9 pilot sites, then all 33. The first eight coordinates $x$ are the same for each allowed purchase, with 24 new coordinates $Z_j$ after purchase $j$. The remaining coordinates $Y$ are the 16 centered changes. Each candidate specifies a covariance up to a common unknown variance. In polar coordinates the angular average of $\cos(\omega u^\top r)$ over unit direction $u$ gives $J_0(\omega\|r\|)$. Positive mixtures give valid spatial covariances because each pair of sine and cosine features contributes a positive semidefinite Gram matrix. Each observation covariance has a positive nugget.

Given a component $k$ and a nonzero observed contrast $x$ of dimension $m$, use the scale measure $d\tau/\tau$ for variance $\tau$. Integrating a normal likelihood gives relative evidence $|K_k|^{-1/2}(x^\top K_k^{-1}x)^{-m/2}$ and posterior mean variance $s_k=x^\top K_k^{-1}x/(m-2)$ by the inverse gamma integral. The model-conditional expected response is a linear conditional mean $m_k$. Its conditional covariance is $s_k C_k$ with $C_k$ the Schur complement. A linear functional has a Student distribution with $m$ degrees of freedom and squared scale $s_k(m-2)/m$ times its conditional variance factor. This is a scale-invariant working model for nonzero inputs. The implementation floors tiny energies for numerical stability. With exactly zero exteriors there is no proper scale posterior under this measure.

History at the four exterior sites, the present level, the earlier increment and the latest increment all help weight plausible spectra. The composite evidence is tempered and clipped because the derived examples overlap. Its weights are empirical scores. A conditional mixture given a fixed set of weights is mathematically defined, but the whole data-dependent procedure is not claimed to be an exact generative posterior. A changing direction of transport, an anisotropic spectrum or a hidden source can defeat it.

## Value of a paid packet

Fix the pilot $x$, empirical weights $w_k$ and an action $j$. Let $V$ be the sum of $s_k C_k$ weighted by $w_k$, plus the weighted covariance of the means of $(Z_j,Y)$. For a positive semidefinite matrix $M$ on this pair write

$$
S(M)=\operatorname{tr}(M_{YY}-M_{YZ}M_{ZZ}^{-1}M_{ZY})/16 .
$$

Completing the square gives the optimal shared affine prediction error $U_j=S(V)$. Ignoring the packet gives $B=\operatorname{tr}(V_{YY})/16$. If the law label were supplied after the choice, the optimum is $L_j=\sum_k w_k s_k S(C_k)$. For the working mixture, the minimum risk $R_j$ over measurable functions of $Z_j$ obeys

$$
L_j\le R_j\le U_j\le B .
$$

The first inequality is conditioning on additional information. Conditional means are affine within each law, so equality holds on the left precisely when the component means agree almost surely after buying. The second follows by restricting the set of decision functions, the third by ignoring the observed packet. The gap $R_j-L_j$ is exactly the expected conditional variance of the updated component means per cell. The counterfactual purchase control estimates this gap by drawing Student innovations and updating mixture weights using the conditional density ratio. This control branches from fixed pilot weights, unlike the deployed full-data fit. The difference $U_j-R_j$ measures the extra benefit a nonlinear reader could gain within that same model. A tiny diagonal regularizer is used for the affine solve.

The interval provides a sufficient condition for a unique best purchase, $U_i<\min_{j\ne i}L_j$. Overlap is inconclusive. Choosing the smallest $U_i$ guarantees regret at most $U_i-\min_j L_j$ within the working mixture and exact affine evaluation. The registered empirical interpolation between $L$ and $U$ is motivated by the development results. It does not inherit a theorem of optimality, and the deployed reader need not realize $U$. Squared loss under this mixture and observed RMS loss on unseen systems can rank actions differently.

## Confidence without hidden labels

For a fixed pair of predictions $a,b$, the first wins precisely if

$$
(a-b)^\top(Y-(a+b)/2)>0 .
$$

Project each conditional law along this direction and sum its scalar Student probabilities using the full-data adaptive weights. Identical predictions have zero probability of strict improvement. [confidence75.py](confidence75.py) evaluates the expression against four alternatives before the answers are unsealed. All probabilities are model-relative even when the predictor is a blend. Use the reliability table, Brier score, AUC and selective risk to check whether these numbers transfer. A high probability of beating a zero contrast is not a probability of solving the PDE.
