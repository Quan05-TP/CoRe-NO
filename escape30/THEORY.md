# What can be predicted under hidden dynamics?

At a fixed exterior history x, let Y denote the unknown vector of 16
changes, P a conditional distribution over Y, and b a reference forecast.
Use Euclidean loss. For the study metric divide all costs by four.
The following test uses the score actually reported, mean spatial
RMSE, so a rare, large response has bounded directional influence.
Neither the response distribution nor a hidden evolution operator
is identified by a single boundary trace in general.

### Local recoverability with model error

Let Q = (1−a)P + aH, where 0 ≤ a < 1 and H is any distribution of
responses. Put U = (Y−b)/‖Y−b‖ away from Y=b and U=0 on equality.
Write g = E_P U and p = P(Y=b).

**Claim.** There is a single forecast that strictly improves expected
loss over b for *every* H precisely when

    ‖g‖ − p > a/(1−a).

The supremum tolerable fraction, defined to be zero if no improvement
is possible, is s/(1+s) with s = max(0, ‖g‖−p). This includes singular,
multimodal and atomic distributions. It is not a confidence level.

**Proof.** For a proposed c the difference ‖Y−c‖−‖Y−b‖ is bounded
by ‖c−b‖ by the triangle inequality, with equality at Y=b. Thus the
supremum of expected excess loss is attained by H concentrated at b
and equals

    F(c) = (1−a) E_P [‖Y−c‖−‖Y−b‖] + a‖c−b‖.

The subtraction is inside the expectation. No moment assumption is
needed for this bounded difference. F is convex and F(b)=0. Its
one-sided derivative at b in unit direction d is
(1−a)(p−⟨g,d⟩)+a. Exchange expectation and limit by domination by 1.
A negative derivative suffices by definition, and is necessary by
convexity along the segment to any strict improvement. Minimize over
the unit sphere. Equality is a possible tie and precludes strict gain.

### A finite step and the full field

Let G(c)=E_P [‖Y−b‖−‖Y−c‖] and D=‖c−b‖. For the specific forecast
c, the corresponding fraction is G₊/(G₊+D), with 0/0 assigned zero.
A large local slope may justify only a very small move. The exact
minimax solution for a predictive cloud is its weighted geometric
median with extra mass a at b. [Implementation](decision.py) uses an
atom-aware descent, checks the exact unsmoothed objective at each
iterate and includes the original b. At an iterate u take the minimum
norm subgradient v of F. A minimizer exists in the convex hull of
the particles and b by orthogonal projection. Therefore the maximum
of ⟨v,u−z⟩ over these points bounds the suboptimality. The bound
can be nonzero after a finite iteration budget.

For a linear subspace replace Y,b,c by their orthogonal projections
to test improvement in that subspace's own loss. For action restricted
to that subspace with the **full** loss, instead project g, keeping
the full residual norms and the original atom. Independent optimal
actions for separate bands need not minimize joint RMSE. Every
reported whole-field certificate must be recomputed jointly.

### Interpretation and limits

An alternative explanation can have the same external observations,
nonzero motion, and exactly opposite phase in the interior. Equal mass
on ±v gives g=0 at zero even though both answers are large. A known
signed direction with uncertain magnitude can have ‖g‖=1. A stationary
atom changes the answer once its probability reaches one half for
otherwise aligned changes. Squared loss, which depends on a conditional
mean, can behave differently in each example.

A fitted law is a hypothesis. If the learned g is within δ of the
real conditional unit residual mean, and the true atom is no more than
the fitted atom plus ε, subtract δ+ε from the estimated slope to get
a lower bound. No such target errors are known here. For a discrete
prediction and a continuous true distribution the Huber inclusion may
be especially implausible. Another check uses the difference of losses,
which is 2-Lipschitz in Y, giving an expected gain lower bound
G(c)−2ρ under a Wasserstein-1 shift of radius ρ. The radius is likewise
unknown. The two types of shift are different. Use these predictions
for falsifiable diagnostics of direction, scale and selective risk.
Do not infer identification of physical causes from a good forecast.

### How to compare two response spaces without knowing the interior

Fix history x and an orthonormal frame F with k columns in R^d,
chosen using x and training data only. Write R=Y−b, q=FᵀR and
r=‖R−Fq‖. For any decision c=b+Fh, Pythagoras gives the identity

    ‖Y−c‖ = ‖(q,r)−(h,0)‖.

**Consequence.** The joint conditional law of the k signed projections
and the one nonnegative radius suffices for every full-field decision
in this affine space. No assumption of Gaussianity, independence,
or zero mean of missing components is needed. Atoms at b are exactly
(q,r)=(0,0). Among deterministic encodings preserving all these
distances, the representation loses no recoverable distance information.
Distance at h=0 gives ‖R‖. Differences of squared distances at h=0
and each unit axis give every qᵢ. These in turn fix r. Varying the
orientation of the unresolved vector changes none of the distances.
If an axis is unavailable at deployment, fold its squared coefficient
into r². The result remains exact on the reduced space for a fixed law.

The slope for attainable actions is ‖Fᵀg‖−p. Even when the slope is
positive, the oracle lower bound on RMSE is E[r]/√d. This separates
two distinct failures. An adequate space with uncertain signs can have
almost zero radius and zero slope. Conversely, nearly fixed signs of a
small component can coexist with a large unresolved remainder. Mean
squared projection energy alone cannot distinguish these cases.

For a larger frame containing this one, the best achievable population
excess risk, with any fixed protective mass at b, cannot increase.
The corresponding statement for a fitted predictor need not hold.
A further observation has nonnegative *expected* decision value for
the original population, since the old decision can ignore it. To
rank observations one needs the joint law of Y and the observation,
with the expected posterior optimum evaluated before buying the
observation. Ranking by the largest reduction in r, variance, or
predicted entropy alone is not in general equivalent. For example, if
Y is equally likely to be ±1 and ±10 in one dimension, measuring |Y|
can leave zero optimal expected gain while measuring sign strictly
reduces risk. A perfect observation of |Y| would still leave both
conditional signs equally likely.

[Tests](test_coordinates.py) check the distance, robustness thresholds,
missing axes, weighted unresolved-risk bound and descent against
direct ambient optimization. [Code](coordinates.py) uses row frames
and zero padding. The representation identity is exact for the true
conditional distribution. Neighbor transport, magnitude caps, the
pulse bank and pooled unresolved energies in our forecasts are
estimators. They need not preserve that distribution across systems.
Neither a proof of transfer nor a guarantee on a held-out field follows.
