# H76 · What an exterior rehearsal identifies

[H75 conditional model](RECOVERY75.md) · [Bandwise estimator](band76.py) · [Action rule](compare76.py)

Let $H$ be the entire past **exterior** record, $P$ the current pilot, $X_j$ the packet under action $j$, and $Y$ the hidden change. Different questions have different answers. A good empirical extension need not identify the governing equation. Recovering the expected change need not identify the realization. A sensor choice that reduces variance under a working model can increase observed RMS loss under a different system.

## Observable responses

For a linearized trajectory let $M_j$ map a hidden state $u$ to the available measurements and $T$ map it to the hidden change. A scalar functional $b^\top T u$ has a unique value for all states producing the same observation precisely when

$$
 T^\top b \in \operatorname{range}(M_j^\top).
$$

Indeed, $u$ can be perturbed by any vector in $\ker M_j$. Vanishing of the change along every such vector gives the row-space condition. Under a minimum-norm inverse, the unresolved target subspace is $\operatorname{range}(T(I-M_j^\dagger M_j))$. If the state varies within a Euclidean ball of radius $r$ about a feasible center along the null space, the half-width of the feasible interval is $r\|(I-M_j^\dagger M_j)T^\top b\|$. The Cauchy–Schwarz bound is attained in the direction of the projected functional. For any estimator, two opposite endpoints force absolute error at least this large on one of them. Ill conditioning can also make algebraically unique coordinates impractical. With bounded measurement perturbation $\epsilon$ and a linear readout $w^\top M_j=b^\top T$, the worst possible perturbation of that readout is $\epsilon\|w\|$. The smallest such norm is given by the pseudoinverse.

This is a conditional result for a specified map. If two possible dynamics yield identical $H,P,X_j$ and different values of $b^\top Y$, identification for the union fails even when both individual linearized systems are observable. For example, a source supported entirely in the hidden square can act on the last step before its response reaches any sensor of a finite-speed system. The exterior data then have the same law as under a zero source up to that time. No amount of training at the same addresses can recover its independently chosen sign. A successful rank or calibration test therefore requires more assumptions than an algebraic projection.

## Transport of the regression

For a band of the orthonormal 4×4 discrete cosine transform, assemble three predicted vectors into the columns of $A_i$. The target is $z_i$. A proxy task $i$ lies entirely outside the square. Its spectrum is estimated on the other three corners plus its own purchased values. Let

$$
 w_i = 1/(\|z_i\|+0.25\,\overline{\|z\|}),\quad
 G=\sum_i w_i A_i^\top A_i,\quad
 c=\sum_i w_i A_i^\top z_i,\quad
 e=\sum_i w_i\|z_i\|^2.
$$

Tiny denominators and $e$ are floored. With $D=\lambda(e I+\operatorname{diag}G)$, $\lambda>0$, and reference $\beta_0$, solve

$$
 \widehat\beta=(G+D)^{-1}(c+D\beta_0).
$$

Differentiation shows this is the unique minimizer of the weighted squared proxy loss plus $\|\beta-\beta_0\|_D^2$. The implemented coefficient clipping and subsequent blend need not minimize that objective. The four bands are orthogonal, so the sum of their squared errors equals the whole squared error. The centered metric drops exactly the DC band. An average of square roots does not inherit an optimality guarantee from this identity.

Why can correction hurt? Let $\beta_*$ minimize the hidden band's expected weighted squared loss, so $G_*\beta_*=c_*$ for its Gram matrix and cross moment, using the same weight convention and number of examples. Then

$$
 \widehat\beta-\beta_*=(G+D)^{-1}\{(c-c_*)-(G-G_*)\beta_*+D(\beta_0-\beta_*)\}.
$$

Consequently its excess expected weighted loss is exactly $\|\widehat\beta-\beta_*\|_{G_*}^2$. It is bounded above by $\|G_*\|$ times the squared norm of the bracket divided by $\lambda_{\min}(G+D)^2$. Here the hidden distribution is a fixed reference or a conditional test distribution given the fitted record. Shrinkage limits amplification of errors but biases the answer toward the reference. More historical data can reduce sampling variability while leaving a large difference in the population moments. Dependence between proxy tasks precludes treating every exterior time or coordinate as a fresh trial. Even an exact proxy optimum cannot remove spatial shift by itself.

## Decision and change of environment

Let $r_j$ be conditional expected loss for a fixed deployed reader under purchase $j$. If all proxy risks satisfy $|\hat r_j-r_j|\le\delta_j$, the minimizing action $a$ obeys

$$
 0\le r_a-\min_j r_j \le \delta_a+\delta_{j_*},\qquad j_*\in\arg\min_j r_j .
$$

This follows by adding and subtracting $\hat r_a$ and $\hat r_{j_*}$ and using their order. A sufficient certificate is $\hat r_a+\delta_a<\min_{j\ne a}(\hat r_j-\delta_j)$. Without a verified transport bound this is a diagnostic, not a deployable certificate. The proxy dispersions in Resolve are neither upper bounds on spatial shift nor confidence intervals. The H75 bounds concern a different squared loss and a particular working posterior. Mixing them with observed replay errors does not solve the general optimal experimental design problem. The comparison with repeated fixed and matched-frequency actions tests whether the time-specific choice is of practical value.
