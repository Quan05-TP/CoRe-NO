# Value of an observation through changes of possible dynamics

Suppose a pilot admits several posterior models of how the exterior
and the unseen interior evolve together. Write $Y$ for the unseen
vector increment, $X$ for one proposed exterior scalar and $H$ for
what has already been observed. For squared Euclidean error and a
conditional-mean reader, the one-step reduction in Bayes risk is

$$
G(X)=E[\|E[Y\mid X,H]-E[Y\mid H]\|^2\mid H].
$$

The identity follows by subtracting the two orthogonal-projection
risks. In particular a candidate can have zero covariance with $Y$
and still be worth measuring. A second error is to pretend the true
propagation law will be revealed and average the within-law
linear reductions. They omit the effect of changing one's mind
about the law. They can also overstate usefulness when two laws
predict opposite slopes.

## Computing a certified lower bound under the fitted model

Let $z=X-E[X\mid H]$, $m_j=E[z^j\mid H]$ and
$b_j=E[z^j(Y-E[Y\mid H])\mid H]$. Define three polynomials by
Gram-Schmidt conditional on the pilot and all past choices.

$$
p_1=z,\quad p_2=z^2-m_2-\alpha z,\quad
p_3=z^3-m_3-\beta z-\gamma p_2 ,
$$

where $\alpha=m_3/m_2$, $\beta=m_4/m_2$ and
$\gamma=(m_5-m_3m_2-\alpha m_4)/E[p_2^2\mid H]$.
For nondegenerate continuous readings the norms are positive.
The squared norm of the projection onto the first $d$ polynomials is

$$
G_d=\sum_{j=1}^d
\frac{\|E[p_jY\mid H]\|^2}{E[p_j^2\mid H]},
\qquad G_1\le G_2\le G_3\le G.
$$

This is Bessel's inequality applied to each coordinate of the
conditional mean. The bound is exact for a single elliptical law
with affine regression. Even if the best predictor of *each*
candidate law is linear, the global posterior mean can be nonlinear.
The second term captures differences in spread associated with a
change of mean response. The third can detect a change of slope
associated with spread. There is no claim of exact recovery beyond
that span or of optimality over all policies with multiple steps.

For an explicit case, take two equiprobable states with mean hidden
responses +1 and −1. A reading is independent of the target within
each state and has centered Student distribution with 15 degrees of
freedom and respective variances 1 and 9. Within-state and pooled
linear scores vanish. The quadratic term is
$16/(123\cdot13/11-25)>0$. This is covered by a
[regression test](tests_filter.py).

## Fit and update

All covariance estimates come from a common bank of simulated
training windows. Subtract the first scalar from every exterior
value to quotient out an unknown offset. Divide by the train-window
exterior standard deviation in the training bank only, and bound
the influence of unusually large hidden increments. [Laws](laws.py)
estimates moments by source, by unsupervised clustering of normalized
exterior variograms, or by pooling. No test tag is used. A covariance
ridge before taking differences accounts for shared uncertainty in
the anchor. The hidden increment stays in the same physical units
as a reading.

Given component $k$ and unknown squared scale $s$, assume the
training contrast covariance $s K_k$. With common scale measure
$ds/s$, observing $t$ nonzero-rank contrasts $u$ yields weights
proportional to
$\pi_k |K_{k,oo}|^{-1/2} q_k^{-t/2}$ with
$q_k=u^T K_{k,oo}^{-1} u$.
Use a small common positive floor for the all-zero case.
The conditional distribution is Student with $t$ degrees of freedom,
usual regression mean and covariance equal to $q_k/(t-2)$ times
the Schur complement. Score powers up to six exist from the pilot
onwards. [The implementation](belief.py) updates one column of
each conditional law using the realized reading after selection.

The improper scale measure can be understood by truncating to
the same finite log-scale interval for every law and taking limits
for a nonzero contrast vector. A temperature other than one
tempers the marginal likelihood. The projection inequality still
holds **at a given state** under its predictive distribution.
Tempered future updates generally violate Bayes consistency.
The result then need not bound the realized improvement even in
expectation for the implemented reader. The objective in the
public benchmark is mean vector RMSE. This differs from quadratic
Bayes risk. Disagreement between estimated and actual usefulness
is a central empirical question.
