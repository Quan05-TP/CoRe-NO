# When does an identifiable response differ from an accurate field?

[Exchange algebra](sibling.py) · [Prototype](harmonic.py) · [Data contract](RESERVE.md)

Consider an unknown physical configuration and a random draw from
a quartet of experiments with the same initial state. The observation
is one exterior history X. The desired Y can be a vector, a quadrature
across all depths or any fixed linear combination of those outputs.
The response of interest is what changes in Y when a hidden intervention
is changed at the same start. This is a statement about recoverability of
**responses** under an experiment distribution. No identification of
unique internal wave poles is needed. In fact [a counterexample](../continuum25/IDENTITY.md)
already precludes such a general conclusion for our prior parametrization.

## Three sources of error

There can be (i) uncertainty of Y given X, (ii) inability to reproduce
a response even after allowing biases common to the same start, and
(iii) an incompatibility between the optimal field estimate and the
optimal within-start contrasts. They have different tests. A model
can be excellent on one and fail another, even with unlimited training.

Take squared integrable functions of the whole experiment and index
i uniformly sampled in {0,1,2,3}. Let P be conditional expectation
given X_i and let V be its image. Fit f in V. A deterministic
prediction cannot see another experiment at evaluation. The population
answer for ordinary squared field loss alone is m = PY. Let S average
over three permutations of the quartet with fixed nonnegative weights
summing to one. The permutations flip sign, flip width, or flip both.
Their order and physical interpretation agree with [the generator](../continuum25/quartet.py).
Each is a self-adjoint isometry since the population retains every
row. Hence S is a self-adjoint contraction and K = I − S satisfies
0 ≤ K ≤ 2I. For e = f − Y,

    E ||e||² + λ ⟨e,K e⟩
    = E ||e||² + (λ/2) Σ_j w_j E ||e_i − e_(flip j,i)||² .

The second part is the squared error of actual paired differences.
For the Hadamard components (common, first, width, joint), the metric
has eigenvalues (0, 2(w₁+w₃), 2(w₂+w₃), 2(w₁+w₂)). Weighting the first
flip also emphasizes the joint response. It cannot selectively isolate
one of the three Hadamard effects. Report all three.

## A correction learnable from single histories

For λ finite and nonnegative the unique minimizer on V solves

    (I + λ P K P) f = m + λ P K Y .

Indeed the first variation tests against arbitrary functions in V.
The operator on the left dominates the identity. With c = f − m,
r = λ/(1+λ), and e₀ = m − Y,

    c = r P [ S(e₀+c) − e₀ ] .

This follows by expanding K and using P e₀ = 0. Subtracting e₀ inside
the expectation is optional for an exact mean. It permits canceling
a potentially large shared error before performing the regression.
That subtraction can **increase** variance for some joint laws.
The fixed-point map is r-Lipschitz on V. After k exact population
iterations from zero its error is at most r^k ||c||. Approximation
errors δ_j in the conditional regressions add at most
Σ_{j=1}^k r^(k−j) δ_j by induction. With a learned, fixed m′, the
same contraction holds for a fixed distribution. The centered solution
can change by at most 2r ||m′−m||/(1−r). A large response weight can
amplify mean estimation error. None of these statements asserts
convergence of joint neural-network training or robustness to a new
physical process.

Training uses all four responses at a start only to form a label.
For a single observation the auxiliary observer predicts the difference
of the mean observer's residual after swapping the intervention
plus the swapped correction. The latter is a stop-gradient bootstrap
target. Deployment computes a single f(X_i), without access to the
paired observations, the swap index, the intervention magnitude,
or a true hidden quantity. The conditional expectation and the swap
generally **do not commute**. If they commute, then P S (m−Y) = 0,
so a correction cannot improve this population objective.

## A falsifiable conflict diagnostic

Let g = P S(m−Y). Its inner product with any normalized h in V is

    ⟨h,g⟩ = E [ h(X_i)ᵀ (S e₀ − e₀)_i ] .

Thus a held-out correlation with a fixed function of the observed
history is a witness. By Cauchy-Schwarz, its absolute value divided by
||h|| lower-bounds ||g|| when h is nonzero. The evaluation start must
be independent of the fit of h and m. With m′ instead of m, this
estimates a defect of m′. It can be nonzero simply due to model error.
Use held-out predictions and report it as a diagnostic of the **fitted**
field, never a lower bound on an unknown physical law.

Compatibility has an exact criterion. For λ>0 the mean m is also
the optimum of the combined objective if and only if g = 0. Otherwise,
the excess ordinary squared risk is ||c||² and the drop in combined
loss is ||c||² + λ ⟨c,Kc⟩. Writing A=I+λPKP on V gives c=λ A⁻¹g.
Consequently the drop lies between λ²||g||²/(1+2λ) and λ²||g||².
A parameter sweep alone cannot make a nonzero population conflict
vanish. In a finite network, a new parametrization **can** outperform
both earlier estimates because neither attained its optimum.

Example. Draw the sign uniformly from {−1,+1} and a shared background
B from the same two values, independently. Let X=B+sign and Y=sign.
A second factor can be duplicated. Swap the sign, retaining B. Then
m(X)=X/2 by exchangeability. The full-amplitude f=X reproduces every
paired difference perfectly. Its ordinary error is 1 in expectation,
twice the 1/2 of m. The unique combined optimum for sign swaps is
f(X)=(1+2λ)X/(2+2λ). A response can therefore be learned exactly
even when Y cannot be reconstructed exactly on a single row.

Run `python -Bm response26.sibling` for a direct finite-population
test of the solution, excess risk and fixed-point implementation
against exact linear solves for 24 different cases.

## What the prototype actually minimizes

For the exact finite-dimensional proof above the response is
unweighted, the ordinary loss is quadratic, the conditional projection
is exact, and the empirical fit is replaced by a population oracle.
The experiment tests whether this idea is useful when these assumptions
are relaxed. In [the prototype](harmonic.py), the center observer uses
a smoothed vector norm at the last central patch plus strip MSE and
per-view supervision. The correction observer uses an empirical
per-family relative quadratic loss and a detached prediction as the
bootstrap target. These modifications change the underlying weighting.
A loss normalizer computed from a minibatch can reweight examples.
There are also direct paired-loss controls, an uncentered target and
a quadratic alternative. The network learns both observers at once,
so the targets change during training. The theorem is an exact motivation
and a testable limit case, **not** a consistency proof for this network.

The upper branch of the prototype maps whitened, reoriented increments
and a level context to a carrier prediction and a background. The other
has a private encoder with access to detached features of the first.
A local map acts on actual visible changes. In the distance transform
the time-average and alternating components are real, while the other
two form a quadrature. In the latter pair the phase depends on depth
through an offset and a slope conditioned on this observation. Two
rounds of real orthogonal rotations implement a cross-band response,
each acting identically on the two quadratures. Positive gains control
amplitude. Fitting those parameters together with a flexible latent
strip does not force their uniqueness. Distance reversal, suppression
and a Cartesian readout must be compared directly. The joint decision
uses only measurable outputs, never an estimate of the true latent poles.
