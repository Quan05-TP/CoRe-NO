# H297 · Improvement relative to an existing reconstruction

[Relative radius result](RECOVERY291.md) · [Code](score297.py) · [Bound check](probes297/projection.csv)

Let $b$ be any reference prediction in a Euclidean target space. For each retained candidate $z_i$ suppose an admissible response is described by $\|y-z_i\|\le\delta_i\|y\|$ with $0\le\delta_i<1$. Assume at least one such condition holds. One may include a measured noise ball by expanding radii in the additive error metric. By completing the square the relative sets are closed balls of centers $c_i=z_i/(1-\delta_i^2)$ and radii $r_i=\delta_i\|z_i\|/(1-\delta_i^2)$. Let $K$ be their closed convex hull. The convexification is for the gain in squared loss, not for the physical dynamics.

## Proposition

The maximum uniform reduction in squared error relative to $b$ is $\operatorname{dist}(b,K)^2$, attained at $p=\Pi_K(b)$. In particular there is no strictly uniform reduction if $b\in K$. For an approximate displacement $d$ the guaranteed gain conditional on membership in the union is exactly

$$g(d)=2\min_i(\langle d,c_i-b\rangle-r_i\|d\|)-\|d\|^2.$$

**Proof.** Expanding the difference of squared errors for $b$ and $b+d$ gives $2\langle d,y-b\rangle-\|d\|^2$. Its infimum is unchanged by taking the convex hull, and minimizing a linear form over each ball gives the formula for $g$. For any $d$, evaluating over the convex hull at $p$ yields $g(d)\le\|p-b\|^2-\|p-b-d\|^2$. The projection inequality $\langle p-b,y-p\rangle\ge0$ for every $y\in K$ attains equality for $d=p-b$. This also gives uniqueness of the maximizing displacement. Positive gain implies strict improvement in the norm on every covered request. An advantage in expectation over a distribution on the admissible set is a separate question.

## Numerical checks

Use 192 conditional-gradient steps with linear minimization over the union. Compute the support bound for the actual returned direction and keep the reference if its gain is negligible or the premise is unavailable. This avoids reliance on solver convergence for positive decisions. Compute the dual gap separately. The output table's guaranteed_fraction is the sum of positive conditional gains divided by the observed sum of squared target norms, for diagnosis only. It is not the norm ratio used in the main comparison.

With zero as the reference, 2,362 ordinary and 240 shifted requests changed. There were two bound exceedances among the ordinary changes. Both failed membership. One prediction failed to beat zero. The other five learned-bank alternatives and the H291 primary each had **zero** modifications. For a reference inside the retained candidate hull there is a direct obstruction by the proposition. A zero action by the conservative finite solver alone is insufficient to establish exact hull membership on every record. The published table distinguishes an unchanged output from evidence of a strict improvement.

## Why projected energy is insufficient

Consider an observation matrix $A=[1,0]$ and target row $F=[1,\epsilon]$, $\epsilon>0$. Keeping the sole nonzero singular direction gives a visible target-energy fraction $1/(1+\epsilon^2)$ arbitrarily close to one. For true coefficients $(1,-(1-\eta)/\epsilon)$ with $0<\eta<1$, the target is $\eta$, and the truncated prediction is one. The relative error $(1-\eta)/\eta$ diverges as $\eta\downarrow0$. Multiplying both coefficients by a common positive number gives the same relative error under any positive norm budget. Therefore a projected-energy score cannot certify a per-sample relative-error bound without a signal floor or an additional assumption.

For comparison, given a known linear response $F$, observation $h=Ax+e$, $\|x\|\le B$, $\|e\|\le\sigma$ and any reconstruction matrix $R$, a valid absolute bound is $\|FRh-Fx\|\le B\|F(RA-I)\|_{\mathrm{op}}+\sigma\|FR\|_{\mathrm{op}}$. When the actual generator is missing, an explicit term for its mismatch is necessary. The next study estimates both the observable dynamics and a source subspace on an independent mesh pair.
