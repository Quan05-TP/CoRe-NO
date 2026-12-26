# When a decision requires more than pairwise distinguishability

[Projection](action.py) · [Experimental design](design.py) ·
[Tests on physical generators](README.md) · [Directional uncertainty](../pulse38/THEORY.md)

This is a worst-case statement about an explicitly specified set of
alternatives. The performance to protect is improvement over a common
reference on **every** compatible continuation. This differs from
maximizing average prediction quality, the quantity in our main
experiments. It also differs from identifying the entire hidden state.

## Recovery at one exterior record

Let y₁,…,yₙ be possible future changes minus a common reference. An
action a adds the same field to the reference in every case. Use
the RMS inner product, normalized by the number of target cells.
The gain in squared RMS for case i is

    Gᵢ(a) = ‖yᵢ‖² − ‖yᵢ − a‖² = 2⟨a,yᵢ⟩ − ‖a‖².

Write C for the convex hull of the residuals. A single action strictly
reduces RMS error on **all** cases exactly when 0 lies outside C.
The maximum worst-case squared gain is the squared distance from 0
to C, attained by its nearest point p. Indeed ⟨p,yᵢ⟩ ≥ ‖p‖².
Conversely the minimum over i is at most any weighted average, so the
mixture with mean p gives an upper bound ‖p‖² − ‖p − a‖². Randomizing
the action cannot improve the bound because each gain is concave.
The same argument applies to the closed convex hull of a nonempty
bounded set in finite dimension.

With an RMS uncertainty ball of radius u around **each** yᵢ, the hull
expands by the same ball. The nearest point is p shrunk towards zero
by u, clipped at zero. The guarantee becomes (‖p‖ − u)₊². This
bounds the effect of a known output error. We do not get such a bound
merely from small exterior residuals. If a new output is at most u
from a candidate and its measured inputs are compatible, this bound
applies. A missing candidate with no such neighbor can invalidate it.

## Relative improvement

Assume all residual norms are positive. Put Hᵢ = ‖yᵢ‖². The largest
uniform fractional improvement of squared RMS is

    β* = max_a min_i Gᵢ(a)/Hᵢ
       = min_{w in simplex} ‖Σ wᵢyᵢ‖² / Σ wᵢHᵢ.

Thus the largest guaranteed fractional improvement of ordinary RMS
is 1 − √(1 − β*). Do not compare β* directly to percentage reductions
of the mean RMS. One exact zero residual prevents strict simultaneous
improvement, in which case we report zero and predict the reference.

To prove the formula, take any trial level b and minimize
max_i(‖a‖² − 2⟨a,yᵢ⟩ + b Hᵢ). A minimizer exists by coercivity.
At a minimizing a the convex hull of the active gradients contains
zero. Otherwise separation gives a common strict descent direction
for all active terms and the finite inactive set stays below them for
a small enough step. Thus a is a mixture of active yᵢ. Its achieved
value equals b ΣwᵢHᵢ − ‖Σwᵢyᵢ‖². Every other mixture lower bounds the
minimax value by completing the square. The value is nonpositive
precisely when b is at most the stated ratio for every mixture.

An optimal mixture with at most d + 1 cases exists for d target
coordinates. If more are active, their affine dependence permits
a change of weights preserving the barycenter until at least one
weight vanishes. At a fixed barycenter the affine combination of
active values is unchanged. Iterate. In particular if a required
level fails, at most d + 1 cases witness failure. The solver
maintains a sparse active face, checks every constraint and verifies
the achieved gain against a dual mixture. It is numerical and can
reject an ill-conditioned problem. It is not a proof by interval
arithmetic.

## Why pairs can miss the obstruction

Let three responses be equally spaced on a unit circle at angles
0, 120 and 240 degrees. Each pair has β* = .25 and admits an action
reducing RMS by 13.397%. The full triple has β* = 0. No observations
are needed to improve on a known pair. With all three possibilities
one needs an observation that rules out at least one of them. Finding
the identity of the true alternative requires more information. This
example persists under embedding in larger response spaces, and the
positive pair vs zero triple distinction extends to regular simplices.

## What must the new sensors separate?

Each alternative i predicts scalar xᵢⱼ for each candidate report j.
The only uncertainty in measurements is a simultaneous deterministic
box of half-width rⱼ. Choose a subset S before the readings. A subset
T of alternatives can coexist at one reading **exactly** when

    max_{i ∈ T} xᵢⱼ − min_{i ∈ T} xᵢⱼ ≤ 2 rⱼ     for every j ∈ S.

Intervals are closed. Equality admits a common point. Intersections
are coordinatewise, so every clique of pairwise compatible alternatives
admits a joint reading. Pairwise compatibility of **measurements**
therefore suffices to build the competing groups. Pairwise adequacy
of **actions** need not imply simultaneous adequacy.

For any required squared improvement b > 0, call T a conflict if its
optimal value is below b. A schedule guarantees the level on every
possible reading exactly when for every conflict it includes some j
with span > 2 rⱼ over that conflict. Necessity follows by giving the
reader the common observation. For sufficiency, take all alternatives
consistent with that observation and apply the optimal action above.
An empty set detects a failure of the stated observation model.
A nonempty set does not verify that the physical truth is included.
The reference must be common across alternatives with the same
record. In our design optimization it is known and fixed in advance
within each task. The design proof does not assume access to an
observation-dependent reference before selecting a schedule.

This gives a finite minimum-cost hitting-set problem. Start with
required pilot reports. Solve the binary cost problem for the
constraints collected so far. Enumerate maximal compatibility cliques
under the schedule, checking the whole group with the action solver.
Each failure supplies a sparse conflicting mixture and a linear cut
requiring one of its separating reports. An empty cut proves
infeasibility for the proposed pool. Each new cut rejects the current
solution and is necessary for all successful solutions. The first
certified schedule has globally minimal cost within this finite
problem, up to numerical tolerance. The solver can also constrain
the number of distinct sites. Worst-case complexity is exponential.
For multiple named design tasks the **same schedule** must pass
each, but the response sets are checked separately. This does not
give a controller that knows the correct task from its readings.

The tests compare 32 minimum designs with exhaustive enumeration and
60 action problems with primal and dual checks including independent
small convex optimizations. They cover unequal field amplitudes, zero
motion, repeated alternatives, exact ties at the observation tolerance,
nonuniform costs, a maximum site count and unreachable levels.

```sh
python -m hull39.action
python -m hull39.design
```
