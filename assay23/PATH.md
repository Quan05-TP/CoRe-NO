# A conditional action along a dynamically transported field

[Extension maps](extension.py) · [Decision](decide.py) · [Checks of the
extension](test_links.py) · [Checks of the decision](test_decide.py)
· [Precommitted evaluation](LOCK.md)

## Scientific target

Given 75 scalar exterior samples up to time zero, predict a signed
increment at the center between two unmeasured future times. The
reconstruction has no interior measurements, wave speed, forcing,
velocity, system label or physical time step. We ask which parts of a
predicted response improve when one propagates information further
inward. The [acoustic twins](../observatory/h22/TWINS.md) and
[opposite velocity construction](../observatory/h22/THERMAL.md)
preclude a universal exact inverse. These statements hold under their
respective uncertainty models. Neither example alone demonstrates
ambiguity on a particular public benchmark.

## Spatial recursion with shared time coordinates

Split the square hole at each of five intervals into a 36-site rim,
then 28 sites, 20 sites and the 16-site core. Consecutive receiver
blocks have 180, 140, 100 and 80 coordinates including time. Each
physical pixel belongs to one block. For each dense training source j
and step i, let A and B contain its adjacent outer and inner blocks
of increments. Use up to 4,096 complete rows. Normalize the entire
time-space field by one positive scale per row. Fit a map

$$
 L_{ij}=(A^\top A+\lambda I)^{-1}A^\top B
$$

with ridge .075 times the mean diagonal of the Gram matrix and a
positive floor. Clip each singular value to at most 1.25. These maps
encode statistical dependence of signed responses along an interface.
They use all time coordinates of the **predicted** field. This does
not estimate a retarded Green function or enforce forward time evolution
inside a step.

The [exterior evidence](DUAL.md) yields soft assignment to the 16
simulation populations. A neural correction operates on this evidence and
the measured temporal contrasts. The first six populations provide only
endpoint labels, so combine their probability into a single zero-map
choice. Let the ten nonzero probabilities be $p_j$ with sum at most one.
For an **inward** ordering and a locally decoded full
field f, use row vectors

$$
 h_0=f_0,\qquad h_{i+1}= f_{i+1}+\beta h_i \sum_j p_j L_{ij},
 \qquad \beta=.72.
$$

The four blocks have distinct spatial support. A single vector p is
estimated from the exterior input and used throughout a trajectory.
The effective map is mixed at each step, so a product can mix
contributions from distinct simulation laws. No latent system label is
identified. The comparison LostPath replaces each propagated parent by
the corresponding local block. This keeps one-step terms and discards
longer paths.

Conditional on the input define the strictly upper block matrix T
with successive blocks $\beta\sum_j p_j L_{ij}$. Then $T^4=0$ and
$h=f(I-T)^{-1}=f(I+T+T^2+T^3)$. The inverse recovers $f=h(I-T)$.
In particular, no source direction has been excluded by construction,
and the skip terms allow a correction at every depth. Since
$\|T\|_2\le .72\cdot1.25=.9$, the gain of this linear transport in
Euclidean norm is at most 3.439. For an action $a\in[0,1]$ and
$g=(1-a)f+ah$, the same upper bound holds. This is a conditional
stability statement for perturbations of f with p and a held fixed.
Dependence of p, a and f on exterior data matters to full robustness.
A free trunk could also absorb the inverse. Empirical improvements over
the free trunk and the contact controls are necessary to support
a propagation claim.

### What the interventions remove

The last four increments have equally spaced interval centers. The
two signed contrasts, first minus third and fourth minus second among
these four, give a real orthogonal pair after dividing each by the
square root of two. Let H and K denote the corresponding projectors
on neighboring blocks, replicated at every physical location. SwitchPath
uses $L-HLK$, setting exactly the harmonic-to-harmonic block to zero.
Cross terms and local harmonics survive. A harmonic decision can fail
because the time sampling misses other frequencies. Phase is interpreted
jointly with energy and signed skill. A common sign change leaves the
measured depth cross-product unchanged.

For the thermal analogue let G and J project onto spatial averages
within each of the five intervals. SamePath uses $L-GLJ$, removing
the direct transfer between mean modes, while preserving conversion
between mean and detail. Neither intervention promises a physical
flux measurement. Each is applied after singular value clipping.
Subtracting one rectangular subblock need not preserve the original
operator norm, so the .9 bound is for the unmodified main map. BlindPath
permutes spatial sites on the donor side without changing time or the
singular spectrum. RandomPath shifts maps relative to law evidence.
Retraining permits compensation in all cases.

## Why the choice is an estimable target

Let x be the exterior trace, y the 16 true changes, u the local
prediction and d the fully propagated change relative to u. Work
in the spatial RMS inner product. With $s=\|d\|$, a positive
input-dependent scale q, $e=d/s$ and $r=y-u$, define

$$
 A=\langle r,e\rangle/q,\qquad
 B=\|r-\langle r,e\rangle e\|/q,\qquad
 t=as/q.
$$

For $s>0$ the realized cost relative to staying local, in units q,
equals

$$
 \ell(t)=\sqrt{(t-A)^2+B^2}-\sqrt{A^2+B^2}.
$$

When $s=0$ every distance returns u. Numerical floors handle degenerate
cases. The conditional expectation of this function is convex and
1-Lipschitz, and $\ell(0)=0$. A positive expected gain can be inferred
even if the exact target is irrecoverable. The probability of positive
gain and the expected gain may disagree because the costs of errors
vary. We train both and score them separately. A risk model that
just predicts high confidence is tested by all rejections and reported
alongside the coverage it achieves.

The estimator learns eight positive weighted contacts with signed
locations A and positive widths B. These are components of a fitted
convex cost function. Multiple contact distributions can fit the same
finite set of probes. Compare cost and derivative at seven prespecified
positions and the current decision on each training example. The
contact input is detached. A second supervised loss updates both the
selected forecast and both ends, including rarely chosen actions.
Bisection uses 11 steps on the unit interval and checks both endpoints.
The deployed decision uses the measured trace only. Earlier work here
used [a plane spanned by spatial level and detail](../observatory/h22/CONVEX.md).
The new direction comes from multi-step transfer of the entire
time-space field, with an explicit directly measurable propagation
contrast.

### Restricted guarantee and falsification

Fix x. Suppose the estimated expected cost is uniformly within
$\epsilon(x)$ of the true conditional normalized cost on the segment.
Both are 1-Lipschitz in t. If the distance interval is [0,1], bisection
leaves an error in action no larger than $2^{-12}$ at its midpoint.
A boundary solution is found directly. Comparing the estimate at its
minimum with the estimate at the true optimal action shows that the
excess conditional physical risk over the best segment action is at most

$$
 2q\epsilon(x)+2^{-12}s .
$$

If the predicted improvement over staying local is larger than
$\epsilon(x)$, the true conditional expected improvement is positive.
The method does not know a uniform error bound on an unseen law.
Neither low training loss nor matching several derivative probes
establishes this assumption. The bound says what must be measured.

A different test bypasses calibration altogether. With outcome access
the optimal hindsight distance is the projection of
$\langle y-u,d\rangle / \|d\|^2$ onto [0,1]. This gives a lower bound
on risk for any decision rule on the fitted segment. If the best
hindsight distances still lose to a rival, changing the decision rule
alone cannot close the gap for those predictions. If the hindsight
curve is competitive and realized skill is poor, there is room to
improve selection, with no guarantee that available observations can
deliver it. Keep this diagnostic outside the primary contest.
