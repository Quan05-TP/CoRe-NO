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
