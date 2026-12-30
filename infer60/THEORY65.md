# Recovery, loss and the value of a new measurement

[Experimental interface](CONTRACT65.md) · [reader](select65.py) · [decision](layer65.py) · [earlier directional result](THEORY.md)

Let $X$ be the pilot and $W_a=(X,Z_a)$ the packet after selecting layout $a$. Let $Y$ denote the centered signed change, with norm $\|y\|=\sqrt{\sum_i y_i^2/16}$. The coordinate sum of $Y$ is zero. Use finite first moments throughout. An estimator may see one packet, never its panel ID. Each panel's risk is divided by its own positive mean target norm. Conditional comparisons below concern the numerator on a specified population. A source-optimal conditional decision need not minimize the average of separately normalized target risks.

## 1. What an observation can establish

Fix a collection $\mathcal F$ of admissible worlds, their measurements $W_a(f)$ and centered changes $Y(f)$. For a reading $w$ and tolerance $\eta$, form the nonempty set
$$
B_a(w)=\{Y(f):f\in\mathcal F,\ d(W_a(f),w)\le\eta\}.
$$
Let $D$ be its diameter and $r$ the smallest radius of a ball covering it. The optimal worst-case error given this packet is $r$, and $D/2\le r\le D$. The triangle inequality proves the lower bound and a center at any member proves the upper bound. At zero tolerance and with arbitrary decoders, exact recovery is equivalent to $Y$ being constant on each measurement fiber. For a linear measurement $A$ and response $T$ on a specified linear space this is equivalent to $\ker A\subseteq\ker T$. The forward implication uses the zero-measurement fiber. For the reverse implication define the decoder $Ax\mapsto Tx$ on the range of $A$. No unique law identification is required.

A direct counterexample is a change supported on the 16 interior sites in only the final frame. Add it with either sign to the same background. All six packets agree, but the centered interior changes differ by $2u$. The worst-case error is at least $\|u\|$, even if the estimator gets all six packets. A statement about unrestricted hidden sources cannot be repaired by learning longer. Extra assumptions about propagation, initial conditions or admissible interior sources are necessary. This construction is *not* a claim that these particular pairs occur in any one of the test simulators.

**Design with a misspecified candidate class.** Suppose a pilot retains worlds $C$ and each observed world has a proxy in $C$ within $\epsilon_y$ in response and $\epsilon_a$ in each layout. For an observation error at most $\eta$, define the candidate ambiguity modulus
$$
\omega_a(s)=\sup_{f,h\in C:\ d(W_a(f),W_a(h))\le s}\|Y(f)-Y(h)\|.
$$
Condition on a common pilot throughout. The actual set of consistent responses lies inside the $\epsilon_y$-enlargement of the candidate fiber at tolerance $\eta+\epsilon_a$. Hence it has diameter at most
$$
2\epsilon_y+\omega_a(2\eta+2\epsilon_a).
$$
This follows by transferring both endpoints to proxies. For deterministic bounded measurement errors in a normed observation space, any candidate pair within $2\eta$ admits a common midpoint reading. When those candidates are both admissible actual worlds the minimax error, maximized over readings, is at least $\omega_a(2\eta)/2$. Choosing a layout by small candidate spread is only defensible with a coverage argument. If an interior source is missing from $C$, all candidates can agree exactly and still be wrong. A held-out exterior prediction test can detect some wrong models but cannot test the invisible source in the example.

## 2. From distributions of responses to spatial decisions

For the true conditional distribution $P$ and a fitted atomic surrogate $Q=\sum_j w_j\delta_{u_j}$ given a paid packet, let $R_P(v)=E_P\|Y-v\|$. The minimizer is a geometric median, since the criterion is a norm. With an atom at zero there is a simple exact boundary. Define $p=P(Y=0)$ and $m=E_P[1_{Y\ne0}Y/\|Y\|]$. A strict improvement on flat exists iff $\|m\|>p$. The right derivative in direction $d$ is $p\|d\|-\langle m,d\rangle$. Convexity gives both implications. Equal probability on opposite signs has no improving direction, including when its possible magnitude is known perfectly.

For any $v$, $|R_P(v)-R_Q(v)|\le W_1(P,Q)$ by the reverse triangle inequality applied to any coupling. Thus for a proposed point $\hat v$,
$$
\begin{aligned}
R_P(\hat v)-\min_v R_P(v)&\le 2 W_1(P,Q)+R_Q(\hat v)-\min_v R_Q(v),\\
R_P(0)-R_P(\hat v)&\ge R_Q(0)-R_Q(\hat v)-2W_1(P,Q).
\end{aligned}
$$
These separate a missing or misweighted response from the numerical or deliberate decision to stop short of the surrogate optimum. A computable surrogate gain becomes a certificate only given a valid bound on conditional distribution error. The training loss and eight deleted measurements do not by themselves provide this bound.

For a finite surrogate and fixed $\tau>0$ replace each norm by $\rho_\tau(v)=\sqrt{\|v\|^2+\tau^2}$. Write $F_\tau=\sum_j w_j\rho_\tau(v-u_j)$ and $A(v)=\sum_j w_j/\rho_\tau(v-u_j)$. One update is
$$
v^+=\frac{\sum_j w_j u_j/\rho_\tau(v-u_j)}{A(v)}.
$$
The supporting line to the square root of squared distance gives a tight quadratic majorizer at $v$. Minimizing it gives the update and
$$
F_\tau(v)-F_\tau(v^+)\ \ge\ \tfrac12 A(v)\|v^+-v\|^2.
$$
The gradient under the chosen inner product is $A(v)(v-v^+)$. All iterates from the mean are in the convex hull of the atoms. A minimizer also lies there by projection. With $D_Q$ the atom diameter, convexity therefore gives the finite-step bound
$$
R_Q(v)-\min R_Q\le \tau+D_Q A(v)\|v-v^+\|.
$$
The implemented five-step rule uses $\tau=10^{-6}$ in normalized units. The additional sigmoid gate $g$ incurs at most $(1-g)\|v\|$ in this bound. This term can be material under distribution mismatch. The stopping residual by itself is not a bound without the factor $A$.

The population energy score $E_Q\|U-y\|-\tfrac12E_{Q,Q}\|U-U'\|$ has expected excess equal to half the energy distance expression $2E_{P,Q}\|Y-U\|-E_{P,P}\|Y-Y'\|-E_{Q,Q}\|U-U'\|$. The identity follows by expansion. Nonnegativity in finite-dimensional Euclidean space follows by projecting onto a uniformly random unit direction. Mean absolute projection is a positive constant times the norm by rotation invariance. On the line the expression is twice the integral of the squared difference of the two cumulative distribution functions, by integrating threshold indicators and independence. Equality makes the projected laws identical almost everywhere in direction, hence everywhere by continuity of characteristic functions. H65 uses clipping, numerical floors, finite support, multiple objectives and a finite source sample. This identity does not imply exact minimization, calibration, or a bound on the previously unknown target law.

## 3. The value of sets of adequate measurements

First fix a reader $f$. Offline source simulations provide all counterfactual costs $e_a=\|Y-f(W_a)\|$ for $a=1,\ldots,6$ and a common reference $e_0=\|Y\|$. The reference is a computational action. In deployment one of the six actual packets must be acquired. For errors between $e_{\min}$ and $e_{\max}$ consider the sublevel set $S(t)=\{a:e_a\le t\}$. Let $m_S$ be the length of the interval on which this set equals the nonempty proper subset $S$. There are 126 possible sets and at most six positive intervals for a single realization. Ties have zero interval length and do not require a label tie-break. The identities
$$
\sum_S m_S=M=e_{\max}-e_{\min},\qquad
\sum_{S\ni a}m_S=e_{\max}-e_a,\qquad
\sum_{S:a\in S,\ b\notin S}m_S=(e_b-e_a)_+
$$
follow by integrating threshold indicators. In particular one can distinguish modest improvements that happen often from rare but severe mistakes of the opposite sign. Margin mass is measured in units of loss.

Condition on a pilot $x$. For $\bar M=E[M\mid x]>0$ the population minimizer of expected negative log likelihood weighted by $m_S$ is
$$
q_S=\frac{E[m_S\mid x]}{\bar M}.
$$
Indeed the excess is $\bar M\operatorname{KL}(q\Vert \hat q)$. This is a law of **loss interval mass**, not the probability that a given action wins. The expected signed gain over flat divided by $\bar M$ equals $q(a\in S)-q(0\in S)$. The additional squared loss of the code fits this same quantity by mass-weighted regression when the interval identities are used. These statements are population results for the full objective with unmodified interval widths, exact arithmetic, adequate capacity and positive mass. For zero-mass pilots all actions tie. Learning a common representation on invariant features conditions on those features, which may discard information.

A second consequence is that $q(0\notin S)$ is the expected positive part of the difference between flat loss and the minimum paid loss, divided by $\bar M$. Likewise $q(S=\{0\})$ measures the expected loss by which **every** paid prediction is worse than flat. The first quantity corresponds to an infeasible per-world selection and does not imply a pilot can identify the correct measurement. H65 records both. The signed score of the actually selected layout is the relevant deployable quantity.

**Conditional regret.** Let $\hat a$ maximize membership under $\hat q$ over the six paid actions, and $a^*$ maximize it under the target $q_T$. Write $\operatorname{TV}$ for half the $\ell_1$ difference. The expected excess loss conditional on this pilot is at most
$$
2\bar M_T\operatorname{TV}(q_T,\hat q)
\le 2\bar M_T\left(\operatorname{TV}(q_T,q_S)+
                \sqrt{\operatorname{KL}(q_S\Vert\hat q)/2}\right),
$$
where $q_S$ now denotes the source conditional law for the same features. The first result adds and subtracts two predicted event probabilities and uses optimality under $\hat q$. The second is the triangle inequality and Pinsker's inequality. The transfer term can dominate even for perfectly fitted sources. Conditional action ranking is unchanged by normalization with one positive factor shared by all actions, but a change of sampling distribution across worlds can alter these masses.

**Separating the two tasks.** Let $R_a^*$ be the Bayes risk after measuring $a$, and $R_a^f$ be the actual fixed-reader risk, both given the pilot. If $b$ minimizes $R_a^*$ and $c$ minimizes $R_a^f$, then
$$
R_{\hat a}^f - R_b^*
=\big(R_{\hat a}^f-R_c^f\big)+\big(R_c^f-R_b^*\big)
\le 2\bar M_T\operatorname{TV}(q_T,\hat q)
  + E[2W_1(P_b,Q_b)+\epsilon_b\mid x],
$$
provided $f$ uses an approximation with surrogate optimization gap at most $\epsilon_b$ on packet $W_b$. The last step uses $R_c^f\le R_b^f$ and the bound in Section 2. The distribution error and the numerical bound must be in the same physical units as the decision losses. If no purchase is informative, even the optimal $R_b^*$ may approach the risk of flat.

The subset representation is redundant if only the Bayes action is needed. Direct conditional expected loss regression is also consistent. A possible empirical gain comes from the shared positive/negative evidence and rare joint failure patterns under finite samples and shift. This is the reason for the direct, win-rate, regret, exchange and tangent controls. The identities cannot establish a strict advantage over a consistent competitor with equivalent information.

## 4. An exactly solvable transport example

[Exhaustive calculation](identities65.py) · [summary](advection/ceiling.csv) · [all velocity strata](advection/velocity.csv)

Consider the transport equation $u_t+v\cdot\nabla u=0$ on the plane. Let $v$ be a nonzero integer velocity with each component from $-10$ to $10$, let $c$ be one of the 16 interior lattice sites, and let $s$ be a uniform random sign. Use
$$
u(x,t)=\big((x_1-v_1 t)+23(x_2-v_2 t)\big)/512+s\phi(x-vt-c)
$$
for a smooth compactly supported bump with $\phi(0)=1$ and radius below one half cell. The first term is deliberately informative. It admits an exact velocity decoder under the assumed discrete prior, since the pilot reveals $v_1+23v_2$ by differencing two readings at the same station. Under this prior a single exterior time difference determines that bounded integer pair. General velocity estimation is harder. The plane contributes only a constant to the last increment and therefore disappears under centering.

Choose $(v,c)$ uniformly among the 7,040 pairs before filtering. Analyze all pairs where no pilot station intercepts the bump. Both signs have exactly the same pilot. Conditional on this pilot, $v$ is known and $c$ is uniform over its retained sites. At an intercept the residual gives the sign and the known trajectory gives $c$. Without an intercept either sign is equally likely conditional on each remaining center, so the flat response is optimal by symmetry and the triangle inequality. Its risk at that center is the norm of the centered increment of the moving lattice bump. Consequently summing these missed norms for each action and minimizing **within each velocity** is the exact Bayes design for this experiment. The code verifies both signs by decoding the actual readings. The resulting normalized risks are:

| Gap | Retained pairs | No possible detecting layout | Best fixed | Conditional design | Matched mix | Knows the center too |
|---|---:|---:|---:|---:|---:|---:|
| 14 | 7,004 | 6,844 | 0.99100 | 0.98426 | 0.99150 | 0.97751 |
| 4 | 6,876 | 6,204 | 0.94504 | 0.92733 | 0.95309 | 0.90329 |

At gap 14, even the exact six-layout policy can improve on the best fixed design by only 0.681%. This example distinguishes **information about transport** from **sufficient coverage of the trajectories that enter the target**. Its finite prior, specially constructed plane, spatially compact events and perfect samples make it an explanatory test. These numbers neither predict nor upper bound task performance on the registered transfer panels.

## 5. Address freedom under exactly the same scalar count

[Layout optimization](coverage65.py) · [Solver and coverage records](placement/placement.csv)

Keep the pilot and charge 48 additional distinct measurements. Now admit any integer point where both coordinates are between $-18$ and $17$ and $\max_i|x_i+0.5|\ge g+1.5$. An admissible time is an integer lag from zero through $L$. The $L=4$ experiment only changes spatial and time addresses within the original time window. The longer histories expand the time window. A time-zero reading in this region cannot intercept a bump that is currently in the core. The target remains unchanged. This exercise assumes queryable historical fields, like the public archive replay. It does not establish that a field instrument can retrospectively choose its locations.

For a known velocity $v$, a candidate $c$ can be intercepted precisely at $(c-kv,-k)$ for a permitted lag $k$. This gives a complete optimal policy for the finite prior. Purchase one feasible intercept per reachable center. At a fixed velocity distinct centers never require the same address to intercept them. At most 16 such purchases are required. Fill the other places to exactly 48 with distinct allowed addresses. The code checks both signs using all the readings. Equally likely opposite signs at any unreachable center prove the matching lower bound. The decision has no access to the true center or sign.

The strongest **fixed** alternative on the very same address space is a weighted maximum coverage problem. Let $A_{ij}$ mark if address $j$ intercepts pair $i$, and $b_i$ be its true contrast norm. Solve
$$
\max_{z,d}\sum_i b_i d_i,\qquad d\le Az,\quad
0\le d_i\le1,\quad z_j\in\{0,1\},\quad\sum_j z_j\le48.
$$
Zero-coverage locations can be dropped and later used for padding. The binary selector implies an optimal integral $d$ exists. The aggregate loss is one minus the covered fraction of norm mass. This comparison uses a solver with exact access to the specified prior and a common optimal post-measurement decoder. The reported primal and dual risk bounds agreed within $10^{-7}$ on every case.

| Gap | History $L$ | Pairs reachable by at least one allowed address | Optimal fixed risk | Conditional risk | Relative reduction |
|---|---:|---:|---:|---:|---:|
| 14 | 4 | 2,648 of 7,004 | 0.97301 | 0.62781 | 35.48% |
| 14 | 8 | 3,236 of 7,004 | 0.97301 | 0.53791 | 44.72% |
| 14 | 20 | 3,416 of 7,004 | 0.97301 | 0.50432 | 48.17% |
| 4 | 4 | 6,792 of 6,876 | 0.89007 | 0.01756 | 98.03% |
| 4 | 8 | 6,876 of 6,876 | 0.89007 | 0 | 100% |
| 4 | 20 | 6,876 of 6,876 | 0.89007 | 0 | 100% |

The 35.48% result is a **known-prior comparison** in a purpose-built family with no observation noise. Both the physical velocity code and the finite compact support are unusually favorable. In particular the method uses a known prior to reconstruct each sign once intercepted. A learner would need to discover useful velocity directions and spatial support from incomplete observations in the presence of nuisance variation. This construction tests the significance of the action space. It is not a score for ProfileMedian or LayerValue, and it is not included in the independent transfer table.
