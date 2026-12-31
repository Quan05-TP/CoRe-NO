# Which internal responses survive uncertainty in the propagation law?

[History-only fit](movie94.py) · [Three domains](state94.py) · [Checks](verify95.py) · [Identical packet argument](RECOVERY90.md)

## Recovering a response without recovering the entire state

Let $s$ be the initial state, $\theta$ the effective discrete law and $\tau$ a possible elapsed time. The history and the paid observations form a vector $b$. For a given $j=(\theta,\tau)$, their predicted values are $A_js$. The internal response is $T_js$. Here the 16 rows of $T_j$ map to centered signed differences. A law can include further nuisance variables such as the domain length. No uniqueness of the full initial state or parameters is assumed.

First consider exact observations. Discard $j$ with $A_j A_j^\dagger b\ne b$. A requested contrast $v^\top T_js$ is uniquely identifiable over the remaining nonempty candidate set **if and only if** both conditions hold.

1. For each surviving $j$, $v^\top T_j(I-A_j^\dagger A_j)=0$.
2. The scalars $v^\top T_j A_j^\dagger b$ agree across all survivors.

Indeed each state is a particular solution plus an arbitrary vector in the kernel. Varying the vector proves necessity of the first condition. After it holds, one scalar is left for each law, proving necessity and sufficiency of the second. Stack the matrices $T_j(I-A_j^\dagger A_j)$ and the differences of particular responses from a single survivor **columnwise**. The left null space of this stack is the entire identifiable linear subspace. One law may be distinguishable but useless for a particular contrast. Several laws can be observationally indistinguishable while predicting the same contrast.

This gives an operational rule for a new sensor with known response rows $G_j$. Extend each $A_j$ by these rows and extend $b$ by the actual new value. For a fixed law satisfying the measurements, the added constraint removes the invisible directions in $\ker A_j$ transverse to $\ker G_j$. Across laws it can eliminate a candidate with no consistent completion, or change the particular responses and thereby the agreement requirement. A zero row on the previously invisible directions can still eliminate a rival law. A high response to a visible state alone need not remove any of the ambiguity.

## When a change of law can be hidden by a different initial state

Now allow a differentiable, continuously parametrized law in a neighborhood, holding any discrete choices fixed. At a given state define $J=\partial_\theta(A_\theta s)$ and $Y=\partial_\theta(T_\theta s)$. To first order the observations remain unchanged if
$$
A\,\delta s + J\,\delta\theta=0.
$$
Put $P=I-AA^\dagger$ and let $N$ and $Z$ span $\ker A$ and $\ker(PJ)$, respectively, with orthonormal columns. Then the entire space of changes invisible to first order has the form
$$
\delta\theta=Zc,\qquad \delta s=-A^\dagger JZc+Nd .
$$
Multiplying by $P$ proves necessity. Substitution verifies the converse. Thus the hidden target changes span the columns of
$$
[\,TN,\;(Y-TA^\dagger J)Z\,].
$$
A first-order observable contrast must annihilate both terms. Conditioning only on one fitted law omits the second term. This argument is local. For a singular nonlinear map, a null derivative need not generate any exact alternative. Under a locally constant rank of the observation map, the constant-rank theorem makes the null vectors tangent to the level set. Vanishing of the projected target derivative all along a connected smooth level set makes that contrast constant there by integration. Distinct connected components still have to agree. An optimizer failing to reach the correct branch must be distinguished from a genuinely unobservable response.

For a finite slope measure, add a state regularizer $\lambda>0$ and substitute the optimal initial state in the linearized least-squares problem. The curvature for the rate update becomes
$$
J^\top[I-A(A^\top A+\lambda I)^{-1}A^\top]J.
$$
It converges to $J^\top PJ$ as $\lambda\downarrow0$. This is the positive semidefinite Schur matrix employed by the damped variable projection step. The small regularizer may conceal nonidentifiability, so strong curvature at finite $\lambda$ alone is insufficient for physical identification.

## Noise, disagreement and a sharp scalar interval

For a fixed finite candidate family consider a joint residual and state cost with $P_j=A_j^\top A_j+\lambda_j I$ and $\lambda_j>0$,
$$
L_j(s)=\|A_js-b\|_2^2+\lambda_j\|s\|_2^2,\qquad
m_j=P_j^{-1}A_j^\top b.
$$
The data may already include a whitening transform. Set $d_j=C_j-L_j(m_j)$ for a specified cost ceiling $C_j$ and exclude $d_j<0$. Completing the square maps the feasible set to an ellipsoid. Its interval for the requested contrast has endpoints
$$
l_j,u_j=v^\top T_jm_j\ \mp\sqrt{d_j\,v^\top T_jP_j^{-1}T_j^\top v}.
$$
The two extremes are attained by moving in the normalized direction $P_j^{-1}T_j^\top v$ under the $P_j$ norm, or both equal the center if this direction vanishes. If any candidates survive, the midpoint of $[\min l_j,\max u_j]$ minimizes worst-case absolute error, with value half the width. A reported sign is certified when both ends are strictly of that sign. Intervals of different contrasts may attain extrema at different states. Coordinatewise midpoints need not solve the joint Euclidean minimax problem.

If an admissible truth is excluded from the set, none of those guarantees follows. With bounds $\|b-A_js_*\|\le\epsilon_j$ and $\|s_*\|\le R_j$, choosing $C_j=\epsilon_j^2+\lambda_j R_j^2$ suffices for inclusion of that state. This handles observation error, including forward-model mismatch with a known bound. Add a bound on the contrast error in $T_j$ to each endpoint for target mismatch. The interval is sharp for the stated combined cost sublevel. It may be conservative relative to two separate error bounds. A stochastic noise distribution and a confidence calibration procedure would be needed to reinterpret these as coverage statements.

## Link to the implemented estimator

H93 uses the one-step ratio of Fourier change to midpoint and a lag-five consistency measurement. For a mode $\exp(i k^\top x-i\omega t)$ the exact ratio is $-2i\tan(\omega/2)$ away from zero midpoint. Multiple overlapping modes, attenuation, temporal aliasing and sparse-aperture inversion complicate this interpretation. H94 treats it as an initialization for the drift, cubic, wave-branch and damped drift candidates. The wave branch follows a half-plane convention and permits both signs. General mixtures, variable media, boundaries and hidden forcing can lie outside the model.

There are 4,060 measured history values. The last 812 values are withheld at initialization and while estimating rates. After a held-out forecast comparison, the selected model is refitted to all 4,060, including a centered history offset. The unknown request time is estimated separately for each 75-value packet over the same grid of 85 possibilities. No query index or other packet is needed. The conditional reading cost involves $D=I+XP^{-1}X^\top$ for current design $X$, fitted $P$ and residual $r$, with both $r^\top D^{-1}r$ and $\log\det D$ entering a tempered, scale-profiled score. This score and its normalized weights are diagnostics. The recovered coefficient vector at fixed time is
$$
m+P^{-1}X^\top D^{-1}(q-Xm).
$$
It equals the minimizer of $L(s)+\|Xs-q\|_2^2$ by substitution into the normal equations. Under an auxiliary Gaussian model with prior covariance $I$ and independent noise variance $\lambda$, the conditional response covariance is $\lambda T(P+X^\top X)^{-1}T^\top$. This treats the estimated offset as fixed. It also conditions on the fitted law and time. The estimator reports its square root of mean diagonal in current change units, a residual-scaled version and between-candidate diagnostics. These quantities omit structural misspecification and model-search error. The analysis of the whole candidate set above is distinct from a fitted single-model spread.

[Verification](verify95.py) checks the support endpoints and the joint tangent-space formula on 512 random systems, including rank deficiencies. Independent SVD calculations yielded maximum normalized discrepancy below $1.2\times10^{-13}$ for the endpoints and $1.3\times10^{-14}$ for the projector. A scalar minimization agreed with the analytic minimax center within $1.2\times10^{-12}$. On both measurement geometries, small 72-mode fits gave differences below $7.1\times10^{-14}$ between direct joint inversion and the conditional mean after the same amplitude cap, and below $1.4\times10^{-13}$ for the spread calculation. A standalone request versus a mixed batch differed by less than $1.4\times10^{-16}$. Modifying all 812 withheld readings left the initial fits, basis weights and fitted rates unchanged. These are implementation checks only.
