# H291 · Recoverability of a response from a set of explanations

A bank may explain the same external observations under several laws, clocks, boundary conditions and unobserved initial states. The desired quantity is a vector, the centered last change at uninstrumented sites. The explanation that best fits exterior samples need not be the one that predicts this vector best. Below all results are deterministic for a **fixed set of candidate responses**. No assertion about the true response follows without a condition linking it to that set.

## Minimax baseline and a dual diagnostic

Let the nonempty finite bank be $C=\{z_i\}$, first assume $z_i\ne 0$. Define $q(v)=\max_i \|v-z_i\|/\|z_i\|$. All norms are Euclidean. Taking $v=0$ gives one. A nonzero prediction has relative error below one for all candidates exactly when $2\langle v,z_i\rangle>\|v\|^2$ for all $i$. Thus $\min_v q(v)<1$ iff the origin is outside the convex hull. Indeed, strict separation supplies a direction and a small enough positive step. Conversely, if the hull contains zero, some candidate has nonpositive inner product with any proposed direction. Zero then uniquely minimizes the worst relative error. A zero member rules out strict improvement on all members and forces zero if one imposes $\|v-z_i\|\le q\|z_i\|$.

For weights $w$ on the probability simplex set $m=\sum_i w_i z_i$, $A=\sum_i w_i\|z_i\|^2$. Then

$$1-\frac{\|m\|^2}{A}\le \min_v q(v)^2\le q(m)^2.$$

The left side is the minimum of the convex quadratic $\sum_i w_i\|v-z_i\|^2/A$. Equality after maximizing the left side follows from Lagrangian duality for the squared epigraph formulation with strictly feasible $v=0$ and squared radius greater than one. The multipliers are proportional to $w_i\|z_i\|^2$. This dual is well suited to an exact line search in the direction of any simplex edge. With an exchange of weight $t$, $m$ becomes $m+td$ and $A$ becomes $A+te$. The derivative of the quadratic-over-linear objective has numerator

$$\|d\|^2 e t^2 + 2\|d\|^2 A t + 2 A\langle m,d\rangle-e\|m\|^2.$$

The implementation clips its stable nonnegative root to the donor weight. It keeps the best primal and dual bounds separately. It uses at most 192 steps, and always measures the achieved radius. It treats a candidate smaller than $10^{-12}$ times the largest norm as zero for conservative numerical abstention, without pretending that this is an exact lower bound. The score depends only on candidates and masks. Multiplying responses by a nonzero common scalar leaves the computed radius unchanged in exact arithmetic. The physical solvers themselves need not be homogeneous.

## From candidate adequacy to error relative to truth

Suppose a nonzero truth $y$ has some candidate $z$ satisfying $\|z-y\|\le\delta\|y\|$ with $0\le\delta<1$. For **any** prediction $v$ one has

$$\sup_{\|z-y\|\le\delta\|y\|}\frac{\|v-y\|}{\|y\|}
=\frac{\|v-z\|+\delta\|v\|}{\|z\|}.$$

To see this when $v\ne0$, invert nonzero vectors by $I(x)=x/\|x\|^2$. The distance identity $\|I(x)-I(y)\|=\|x-y\|/(\|x\|\|y\|)$ sends the set of possible inverted truths to the closed ball around $I(z)$ of radius $\delta/\|z\|$. This ball excludes zero. The farthest distance from $I(v)$ to that ball is its radius plus the center distance. Multiplying by $\|v\|$ proves the formula. For $v=0$ both sides equal one. The bound for the union over the entire retained set is the maximum of these expressions. The equality gives an immediate, computable check on every claimed robustness bound.

Now let $v$ have achieved radius $q\le 1$, and suppose $q^2+\delta^2<1$. Write $s=\sqrt{1-q^2}$ and $t=\sqrt{1-\delta^2}$. Use

$$a=1-\frac{q\delta}{st},\qquad U=q t+\delta s.$$

Then $0<a\le1$ and $\|av-y\|/\|y\|\le U<1$ under the stated adequacy assumption. For each retained $z$ put $r=\|v\|/\|z\|$. By the convex-combination squared distance identity,

$$\|av-z\|^2/\|z\|^2\le 1-a s^2-a(1-a) r^2.$$

Add $\delta a r$ to the square root of the right side. Cauchy–Schwarz gives an upper bound $\sqrt{(1-a s^2)(1+\delta^2 a/(1-a))}$ for $a\in(0,1)$. Substitution gives $U$. The endpoints follow by continuity or direct calculation. If $q^2+\delta^2\ge1$, output zero with bound one. The threshold is sharp among rules using only $q$ and $\delta$. Two unit candidates $(s,\pm q)$ have center $(s,0)$ and radius $q$. By symmetry and convexity in the prediction, it suffices to minimize $\sqrt{(x-s)^2+q^2}+\delta|x|$ over the horizontal axis. Its optimum is $x=\max(0,s-q\delta/t)$ with precisely the bound above. A particular, less adversarial set can still admit a better action.

## What this does and does not test

Antigravity Carbon High suggested a relative minimax problem, out-of-law calibration and two adversarial controls. H291 implements a dual solver and the sharper inversion identity above. Its provisional mismatch allowance is $\min(1,.005+2.5\sqrt{e})$ using the best external discrepancy $e$. This is a fixed heuristic pending calibration. No likelihood model for a target distribution is assumed. Failure of adequacy, reuse of the packet during fitting, an incorrect generator or common bias across all explanations can defeat the rule, even when the numerical duality gap is zero. For example, if every response in the bank is $-y$, its minimax radius is zero and the unshrunk center has relative error two. In a symmetric two-sign bank the radius is one and zero is optimal. Scoring checks the adequacy event, achieved risk, and the bound on cases satisfying its premise separately. A post-hoc subset with small error cannot be advertised as guaranteed recovery.
