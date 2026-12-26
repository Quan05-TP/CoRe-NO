# Which proposed update can survive a shift in the source weights?

[Forecast rule](admissible.py) · [Numerical check](duality.py)
· [Historical study](sensitivity.py) · [Measurements](pilots/frontier.csv)
· [Earlier contamination calculation](../escape30/THEORY.md)
· [Directional risk](../relay35/DIRECTION.md)

This is an analysis of a **finite conditional source law**. It was
performed after the [protocol freeze](DECISION.md). It does not modify
the primary, its rivals, the scoring software or the readout. There is
no certificate for an unseen PDE without a condition relating the new
law to the source law. In particular, a mixture of selected source
outcomes cannot contain outcomes missing from the source bank.

## Question

Consider one query. Fix all its features, a collection of neighboring
source cases with positive weights w summing to one and their proposed
fields. Drop cases of zero weight. In case i a common coefficient
vector a produces the normalized increment Aᵢa. The normalized true
change is yᵢ. Norms and adjoints here use the spatial RMS inner
product for fields and ordinary Euclidean coordinates for a. For H38
the four columns are orthogonal parts of that case's own prediction.
The matrix Aᵢ need not be constant over cases. Normalize both prediction
and truth by the same case-dependent positive scalar (see `key`).

For the gain relative to no change define

    gᵢ(a) = ‖yᵢ‖ − ‖yᵢ − Aᵢa‖
    Qᵣ = {q ≥ 0, Σqᵢ = 1, KL(q ‖ w) ≤ r}
    Wᵣ(a) = min_{q ∈ Qᵣ} Σqᵢ gᵢ(a).

Can any **single** a in the signed box [−.60, 1.52]⁴ give Wᵣ(a) > 0?
The coefficient box contains a neighborhood of zero. The result also
holds with any such feasible set, any finite number of basis columns
and any field dimension. Subtract a fixed reference field first to
test improvements over a reference other than no change. The condition
does not generally apply unchanged to a nonnegative box.

## Exact boundary

Let U denote the spatial RMS unit ball and define compact convex sets

    Kᵢ = {Aᵢ* yᵢ / ‖yᵢ‖}     if ‖yᵢ‖ > 0
    Kᵢ = Aᵢ* U                otherwise
    hᵢ(t) = min_{k ∈ Kᵢ} tᵀk.

For zero response hᵢ(t) = −‖Aᵢt‖. A zero response cannot simply be
dropped or replaced by a zero derivative. Define the radius

    R = min { KL(q ‖ w) : q in the simplex, 0 ∈ ΣqᵢKᵢ }
      = sup_t −log Σwᵢ exp(−hᵢ(t)).

Use the Minkowski sum, +∞ for an empty minimum, and natural logs. For
any finite r ≥ 0 there is a strictly improving action **if and only
if r < R**. At equality improvement fails. For nonzero targets the
first problem asks for the least change in probability weights that
cancels the mean normalized signed alignments of the bands. Rescaling
all actions by an invertible linear change of local coordinates leaves
the threshold invariant.

**Proof of the criterion.** The right derivative at zero along t
of gᵢ is hᵢ(t). Concavity gives gᵢ(a) ≤ hᵢ(a) for any finite a.
The union over Qᵣ of ΣqᵢKᵢ is compact. It is convex by mixing q
and conditionally mixing the associated kᵢ, using arbitrary kᵢ at
zero mass. If the union contains zero, for the witnessing law every
a has nonpositive average gain. Otherwise let t be its closest point
to zero. The projection inequality gives Σqᵢhᵢ(t) ≥ ‖t‖₂² > 0 for
every admissible q. The difference quotients gᵢ(αt)/α tend to
hᵢ(t) uniformly over the finite case index. Taking α small enough
makes all expectations strictly positive at once, with a feasible
action. Compactness supplies a minimum whenever cancellation is
possible.

**Proof of the dual.** Define F(z) by minimizing KL subject to
z ∈ ΣqᵢKᵢ. The same mixing argument gives convexity. The epigraph
is closed by compactness of the simplex and all Kᵢ and continuity
of KL on this support. F is proper. Its convex conjugate at −t is

    sup_q [−Σqᵢhᵢ(t) − KL(q ‖ w)] = log Σwᵢ exp(−hᵢ(t)).

The equality follows by subtracting KL to the normalized tilted law.
Closed convex biconjugacy at zero gives the second formula, including
the boundary case with no finite maximizing tilt.

For a **fixed** update the corresponding radius against failure is
sup_{s ≥ 0} −log Σwᵢ exp(−s gᵢ(a)). To see this, if nominal gain
is nonpositive the answer is zero. With both signs and positive
mean, exponential tilting gives a zero mean at finite s. If every
gain is nonnegative, cancellation requires support on zero gains
only, giving minus the log of their total weight, infinite if none.
The fixed-action radius is at most R. The supremum over feasible
actions equals R by the first result. There need not be a finite
update that attains that supremum.

## What the code checks

The submitted rule does not solve for R. It tries six feasible
coefficient vectors (zero included) and seven positive temperatures.
For any η > 0 a lower bound on Wᵣ(a) is

    −η [log Σwᵢ exp(−gᵢ(a)/η) + r].

Subtract the KL to the tilted law to obtain the inequality. The
bound holds simultaneously for every candidate, so selecting the
largest valid bound preserves it for this **same discrete law**.
Floors on vanishing weights in the lower-bound sum only make the
test more conservative. The all-zero update has known gain zero.
No stochastic confidence statement about the unknown test population
follows. A positive mean gain is compatible with a low probability
of beating the reference on an individual window.

The separate `duality.solve` uses scaled Newton steps and evaluates
the unsmoothed dual at each retained tilt, giving lower bounds on
R. It also tries to cancel the moment by an affine reweighting of a
tilted law. The upper estimate requires a vanishing mean of selected
points in Kᵢ within 2 × 10⁻¹¹ in scaled coordinates. This is a
floating-point check, not interval arithmetic. A failure of that
check gives no upper estimate. Near a boundary a small residual
alone need not control the KL error. In the CSV, `strict` and
`impossible` summarize a lower bound above or an upper estimate
below the specified r, by more than 10⁻⁹. The two need not sum to
one. `bracket` records upper minus lower less than 10⁻⁷.

For a sign of +1 with mass .7 and −1 with mass .3, the boundary
is KL((.5,.5) ‖ (.7,.3)) = −.5 log(.84) ≈ .08717669. With positive
field .05 and zero field instead, and the same scalar unit basis,
the forward derivative has these same two values. The reverse
derivative is always negative. The same boundary holds. These,
an origin on a face and 120 random four-band laws are covered by

```sh
python -m pulse38.duality
```

## Retrospective check

Use `sensitivity.run(args, d38, csv_path)` on the [development
fit](DEVELOPMENT.md), exactly the **more** bank and Safe applied
to the raw reader. This differs from the primary that applies Safe
after Full. Use the same correlated blocks for development. There
are 10,880 source calibration rows, 10,880 simulation checks and
12,768 historical windows. These rows do not constitute independent
physical replicates. The 45 overlapping skills for three readers
match the earlier table within 3 × 10⁻¹⁴ points in this reproduction.

The first two percentages refer to the fitted source distribution
at each query. The next is how often a nonzero coefficient choice
passed. Estimated and observed strict wins are conditional on that
choice. Skill counts **every** window, including all abstentions.
Larger skill is better. Hold has zero skill.

|Cone panel|Windows|Any signed action %¹|Unaltered action %²|Selected %|Estimated win %|Observed win %|Skill %|
|---|---:|---:|---:|---:|---:|---:|---:|
|All simulation checks|10,880|83.50|57.16|78.08|71.47|71.77|13.33|
|H31 Devito|328|96.65|85.06|94.82|77.53|81.67|18.91|
|H31 Overthrust|576|87.67|52.08|82.29|69.66|66.03|5.81|
|H31 Mantle 1|873|62.66|0.80|50.97|62.31|68.99|−0.31|
|H31 Mantle 2|927|31.72|9.49|23.62|64.61|47.49|−17.88|
|H28 PIV|320|60.62|22.50|53.12|62.79|44.12|−0.29|
|H29 Roll H|192|68.23|23.44|61.98|64.06|47.90|−0.51|
|H29 Roll V|192|100.00|88.54|100.00|72.80|73.44|9.18|

¹ A lower bound demonstrates existence at this radius. The improvement
may be arbitrarily small. ² The original field has positive worst-case
mean gain under the same fitted law.

On Mantle 2, 294 of 927 neighborhoods admit a signed action by the
lower-bound test, 219 pass the finite search, and 104 of these beat
Hold on their observed window. On Devito the counts are 317, 311 and
254 of 328. A more complete optimization of the finite decision
solves only the search gap, 75 and 6 windows respectively. It cannot
alone fix transfer of the conditional source law or control the size
of rare losses. In particular, counting only wins on Mantle 1 would
obscure the negative all-window skill. This motivates separate tests
of candidate coverage and of which observations actually discriminate
between divergent continuations.
