# Finite evidence for an invisible sign

[Population criterion and paired Gaussian worlds](PLACEMENT68.md) · [Finite calculation](finite68.py) · [Independent public-system protocol](CONTRACT68.md)

A spatial direction might have an identifiable regression at the population level but too little evidence to estimate that regression on a single exterior history. This calculation uses the actual overlap of the four historical blocks. It does not assume independent pairs, distinct windows for each comparison, or stationary dynamics in the public archives. Background on sampling cost for covariances is available in [Sample Efficient Toeplitz Covariance Estimation](https://arxiv.org/abs/1905.05643). The objective below concerns errors at the **unobserved** positions after one finite exterior record.

## A controlled experiment

Use the previous sign pair with a known missing lag $h$ and known magnitude $\rho$ in $\{.15,.30,.45\}$. The only unknown is $S\in\{-1,+1\}$ with a balanced prior. For each of six layouts use the lag with the largest squared exposure among the lags missing from the historical input bank. When the bank already identifies the response, use the lag with the largest squared exposure missing from that layout alone. Resolve ties by larger canonical lag code. Each layout defines its own experiment, including its own world pair. A shared historical design is chosen before the experiment is disclosed, and the layout and pair are specified to the learner before prediction. Do not treat these as six objectives on one underlying field. The construction is an exact stress test within six specified alternatives. It does not assume that a trained learner knows which lag or strength to use in a new environment.

Take a **single** exterior realization $H$ at the historical sites plus the selected bundles, and a fresh, conditionally independent realization for the query. Only the sign is shared. The input $X$ in that query is the mean-removed packet. Its law is independent of $S$. The centered response $Y$ has conditional mean $S\rho B_h X$ and common conditional covariance $V=2P-\rho^2 B_h B_h^\top$ as in the paired construction. The sign-informed rule is optimal for either squared or unsquared RMS. Conditional on the pilot and all paid readings, the unknown sign can be inferred only from $H$ in this model. This is a separate response experiment for a fixed purchase. No claim of conditional independence is made for real trajectories.

### Exact posterior uncertainty without a giant matrix

Connect each *distinct* historical address to its neighbors at $\pm h$. With $h\ne 0$ these form disjoint paths. The distribution of $H$ in world $s$ is normal with covariance $I+s\rho A$ for the path adjacency matrix $A$. A path of $k$ vertices has eigenvalues $2\cos(\pi j/(k+1))$ for $1\le j\le k$, by the discrete sine eigenvectors. Opposite eigenvalues occur in pairs. Zero eigenvalues carry no evidence. Let $a_i$ denote $\rho$ times each **positive** eigenvalue with multiplicity. Each $a_i<1$.

Let $p_+$ and $p_-$ be the densities, $L=\frac12\log(p_+/p_-)$ and $F=\int\sqrt{p_+ p_-}$. Diagonalize both covariance matrices in the same basis. A pair of coordinates then has variances $1+a_i,1-a_i$ in one order or the other. Multiplying the two Gaussian densities and taking their square root gives
$$
 F=\prod_i(1-a_i^2)^{1/2}.
$$
Under the probability law $Q=\sqrt{p_+p_-}/F$ both coordinates have variance $1-a_i^2$. Consequently $L$ under $Q$ has the law of $\sum_i a_i(U_i^2-V_i^2)/2$ for independent standard normals $U_i,V_i$. Its characteristic function is $\phi(t)=\prod_i(1+a_i^2 t^2)^{-1/2}$.

The mixture density is $F\cosh(L)Q$, the posterior mean of $S$ is $\tanh L$, and the two risks of interest are
$$
 p_e=\frac F2 E_Q e^{-|L|}
     =\frac F\pi\int_0^{\pi/2} \phi(\tan t)\,dt,\qquad
 v=E\operatorname{Var}(S\mid H)
     = F\int_0^\infty\frac{\phi(t)}{\cosh(\pi t/2)}\,dt .
$$
For the first integral use the Fourier transform $2/(1+t^2)$ of $e^{-|x|}$ and substitute the tangent. For the second use $\int \operatorname{sech}(x)e^{itx}dx=\pi/\cosh(\pi t/2)$ over the real line. The latter follows by substituting $z=e^{2x}$ into the integral and using the beta integral. The second tail after 32 is bounded by $4F e^{-16\pi}/\pi$. Quadrature reports numerical estimates, not interval arithmetic. With no edges $p_e=1/2$ and $v=1$. With $k$ disjoint edges the optimal sign test compares two independent scaled chi-square variables, giving $p_e=I_{(1-\rho)/2}(k/2,k/2)$ for the regularized incomplete beta. The code checks that formula, path spectra and $2p_e\le v\le\min(F,4p_e(1-p_e))$.

## Implication for predicting the signed interior response

For squared RMS the optimal finite-history prediction is $\tanh(L)\rho B_h X$. Completing the square and using the independent packet covariance gives its excess over the sign-informed rule, divided by expected squared truth RMS,
$$
 r_2 = v\,\rho^2\lVert B_h\rVert_F^2/30 .
$$
This is also the minimax excess for the two signs. Reversing alternating historical coordinates on every path swaps the two historical laws. Negating $Y$ swaps the conditional query laws at the same $X$. The rule transforms equivariantly and so has equal expected loss in the two worlds. The balanced Bayes risk is a matching lower bound on the maximum risk. A scalar uncertainty value is useful here only after multiplication by the corresponding spatial exposure.

For the **unsquared** norm, write $T(C)=E\lVert N(0,C)\rVert_2/E\lVert N(0,2P)\rVert_2$, $D=\rho^2B_hB_h^\top$ and $d=1-T(V)$. Then the optimal normalized excess satisfies

$$
 2p_e d\ \le\ r_1\ \le\
 \min\left\{d,\ T(V+vD)-T(V),\
 p_e [T(V+4D)-T(V)]\right\}.
$$

At fixed historical posterior $q$, average over the fresh packet. The optimal risk as a function of $q$ is the infimum of affine functions of $q$, hence concave. Subtract the known-sign risk. Its endpoint values are zero and the midpoint is $d$ by symmetry. The two lower chords integrate to the stated lower bound. The upper bounds use the zero rule, posterior-mean sign, and hard MAP sign in turn. For a sign estimate $t(H)$ the error conditional on the actual sign and history is centered Gaussian with covariance $V+(S-t)^2D$ after integrating out the fresh packet. The functional $T$ is concave in its covariance argument by the representation $E\sqrt{Z^\top C Z}$ for a standard normal $Z$. Jensen's inequality yields the middle bound. All three trial rules have symmetric risk. No assumption that an unsquared-risk optimum is the posterior mean is needed.

## Enumerating a shared purchase

At each difference $h$ let $c_j$ count all consecutive runs of $j$ observed vertices, with overlapping subruns retained. A component of order $m$ contributes $(m-j+1)_+$ such runs, so the number of components of order $j$ is $c_j-2c_{j+1}+c_{j+2}$. Each address is purchased if any of its selecting bundles is purchased. A run is present if all its addresses are purchased. Bit operations across 65,536 subsets give the full list of path spectra. The program verifies representative cases by traversing their actual components, including the chosen single-layout designs.

For each budget the shared design minimizes either mean or maximum **normalized squared excess** across the six specified tasks at a common strength. Compare to all masks at the same actual cost. Distinct masks can yield the same coordinates or risk. At fixed instance the objective depends on which additional readings eliminate ambiguity, their statistical dependence, and the response magnitude. It is independent of the full-rank criterion. This experiment can expose a difference between optimal sets for two objectives. Distinct tie-breaking representatives alone do not prove that the optimum sets are disjoint.

## Direct comparison at equal cost

The [supplementary calculation](tradeoff68.py) enumerates all masks affordable at the lowest price for 15 identifiable directions shared by all layouts. It checks each exact sign Bayes error as well as the corresponding spatial squared excess, under both worst and average objectives and three signal strengths. Ties use relative tolerance of one part per billion and no absolute tolerance. The preliminary *solutions* field in shared.csv is a broad numerical near-tie count with an absolute tolerance of 1e-14. It is not suitable for comparing tiny risks. Use the [direct comparison](tradeoff68/joint_design.csv) for the intersection of solution sets.

At gap 14 this means a baseline of 5,200 readings plus a budget of 256. Of the 2,909 masks in budget, 1,120 have exactly that cost and 192 provide all 15 common directions. No such mask is also optimal for any of the twelve finite-history objectives above. At weak signal (0.15), minimizing worst sign error gives 0.9782% instead of the 2.2489% achieved by the best of the full-identification solutions. Seven masks attain the former, covering between 7 and 11 common directions. For the worst squared excess at the same strength, the optima have 11 directions. The normalized squared excess is 0.00023824 compared to 0.00038105 under the additional full-identification constraint. At stronger signals some of the differences are very small in absolute terms.

This is a finite counterexample to the practice of using the dimension of an identifiable response space as the sole selection objective in a restricted deployment family. The broad stationary class and the six specified stress tests have different scopes. If arbitrary omitted lags are allowed to govern future tasks, the present ranking of designs need not hold. The experiments on physical archives use **all** 5,840 historical readings at gap 14. These hypothetical lower-budget designs did not select their training or test inputs.
