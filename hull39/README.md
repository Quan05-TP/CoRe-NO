# A pairwise test can certify the wrong sensing decision

[Theory and proof](THEORY.md) · [Decision code](action.py) ·
[Minimum designs](design.py) · [Historical KL test](../pulse38/THEORY.md)

An observation is valuable here if it rules out an entire collection
of incompatible **decisions**. Identifying the exact physical state
can be unnecessarily expensive. Testing pairs of states for which a
jointly useful correction exists can be too weak.

This study concerns source generators and historical tasks. It was
developed while H36 was training and H38 was queued. Neither trial's
new observations or responses were used. All designs here are
exploratory. In particular the tolerance and candidate constructions
were examined before reporting. Counts of constructed conflicts
are not estimates of their frequency in nature.

## What is being guaranteed?

A forecast must improve on a given reference for **each** physical
alternative consistent with a measured history, by at least b times
that alternative's squared reference error. For b = .1, this means
an RMS reduction of at least 5.13%. This differs from a .1 reduction
in the average RMS. With 16 outputs any failure has a witness with
at most 17 alternatives, independent of the size of the candidate
library. Two alternatives need not suffice. The design algorithm
searches exactly over reports needed to remove these witnesses, under
the box error model in the theory note. It does not search for
the best average error of a learned reader.

## Three directions in a physical null space

[Construction](plane.py) · [All 40 tasks](study/alternatives.csv)
· [Schedules](study/redesign.csv) · [Fixed site count](fixed.py)
· [All 80 fixed-count checks](study/equal.csv)

Start with the original 75 readings through time zero at 20 sites and
the signed change from time +1 to +2 on the hidden central 4 × 4.
The entire 10 × 10 interior remains unmeasured. There are 333 allowed
exterior reports. Use two classes of forward linear maps H for 333
readings and B for 16 outputs.

* Exact [periodic sound and passive transport](../resolve31/OBSERVABILITY.md)
  at spectral radii 5 and 7 and time spacings .5, 1, 1.5. Evaluate
  all sine and cosine modes directly with the specified envelope.
* Local Jacobians from the [previous velocity study](../resolve31/challenge_pairs.py),
  four base states and two planes at time spacing .5. They are
  finite differences of the three-dimensional nonlinear temperature
  response with respect to 112 hidden kinetic directions.

Take the numerical kernel of H on the 75 selected coordinates, at
a relative cutoff of 10⁻¹¹. Map the first two (or third and fourth)
right singular directions of B restricted to that kernel to the
corresponding target plane. Shorten the stronger direction so the
two have equal output norm. Form three directions at angles 0, 120
and 240 degrees. Their coefficient norms are at most one. Within
a triple their target norms coincide and their target sum vanishes.
The original readings coincide up to numerical residual. Check
the actual residuals. Every pair guarantees b = .25, the triple
only b = 0. This is a constructive comparison of finite sets. The
directions were found using a forward operator and hidden derivatives
unavailable to a blind forecast.

Set simultaneous per-scalar error to .1 times the common target
RMS in each **design task**, ranging from 1.65 × 10⁻⁶ to .0762
in the respective units. This is an oracle scaling for the design
study. In preliminary checks, .42 was too large for some triples
even with all 333 coordinates. A common schedule must work separately
for each named triple at the stated tolerance. The case label is
known when testing a triple. No claim about the union of all 120
unlabeled responses follows.

|Constraint|b|Positions|Reports|New reports|Worst b on old tasks|Old triples fully distinguished|New conflicting triples constructed|
|---|---:|---:|---:|---:|---:|---:|---:|
|Keep original 75|.1|22|77|2|.25|35/40|37/40|
|Keep original 75|.5|23|78|3|1|40/40|37/40|
|Keep pilot and count|.1|22|75|2|.25|35/40|40/40|
|Keep pilot and count|.5|23|75|3|1|40/40|40/40|
|Also limit positions to 20|.1|20|75|4|.25|28/40|40/40|
|Also limit positions to 20|.5|20|75|8|1|40/40|40/40|

With all original 20 **locations fixed**, neither level is feasible
even allowing every time in the exterior pool at those positions.
With a cap of 20 positions that can be moved, 75 readings and the
16 common pilot values, the optimal schedule for b = .1 replaces
the four readings of (8,16) by (15,10,−2) and three readings of
(13,17) at −2, −3 and −4, using zero-based indices. This is optimal
for number of replaced reports in the stated problem. Ties in the
mixed integer optimization may change the returned schedule.
Without a site cap, minimizing additions to the common 16 chooses
the same extras as retaining all 75. Fill remaining positions in
original index order for the 75-report comparison.

**Rebuild the ambiguity after freezing the schedule.** Recompute
the kernel of the new layout and construct new triples using the
same singular indices. Retain the original measurement error limits.
With 77 or 78 observations three low-bandwidth transport cases lack
a fourth kernel direction. Leave those entries empty. At equal
counts all 40 triples can be rebuilt. The median ratios of the
new invisible response RMS to the old are 1.015 and 1.022 for the
two 20-position schedules. A finite set of conflicts can disappear
without decreasing sensitivity to unseen disturbances. A statement
that every schedule is useless would also be unjustified.

## Nonlinear check in three-dimensional thermal convection

[Replay](nonlinear.py) · [6,000 combinations of views and controls](study/nonlinear.csv)
· [Independent integrator](../resolve31/replay_pairs.py)

Use the four turbulent simulator starts from the Jacobian construction,
24 × 24 horizontal Fourier points with 16 vertical intervals, fixed
temperatures, no slip, Pr = .7, Ra = 10⁵ and weak high-mode damping.
Hold the starting temperature across three histories and vary only
the velocity. For each of the five 75-reading schedules, construct
a **different** set of three velocity perturbations in the leading
two-dimensional plane. Use energy-orthonormal modes and cap
perturbation RMS at 1, 3, 7, 12 or 18% of the base speed. Use the
full nonlinear evolution to obtain both temperatures and readings.
The Jacobian selects initial perturbations. It never supplies
values for the table. Report each triple in its own plane.

All three measurement boxes can overlap if the largest half-span
over measured scalars is at most .001. A pairwise failure of the
test below means that **all pairs individually** admit a 10%
squared-error improvement but the entire triple does not. Use the
unperturbed trajectory's response as the reference, called Base.
That response is privileged. It measures whether an additional
correction can be made reliably around a good nominal trajectory.

|Perturbation cap|Groups|Shared reading|Shared reading and pairwise test fails|Median b* for triple|Median worst pair b*|Median b* for triple vs Hold|
|---|---:|---:|---:|---:|---:|---:|
|1%|40|40|40|.0001|.2473|.9960|
|3%|40|40|40|.0010|.2425|.9648|
|7%|40|40|39|.0056|.2344|.8340|
|12%|40|35|34|.0160|.2276|.6269|
|18%|40|1|1|.0347|.2204|.4387|

Of the 200 constructed groups, 156 have a shared reading and 154
of those show the conflict relative to Base. With **Hold** as
reference (no change), zero of the 156 display this particular
conflict. With the arithmetic mean of all three responses as
reference the obstruction is automatic, as the origin lies in
the residual hull. Neither Base nor that center is an admissible
forecast for a blind trial. These tests show dependence on the
reference. They do not prove that every method must have negative
skill. Small residuals also make a fractional threshold hard to
interpret. The median residual RMS relative to Base is .00053 at
1% and .00833 at 18%.

|Layout used to generate the alternatives|Fixed|Replace 2|Replace 3|Equal 4|Equal 8|
|---|---:|---:|---:|---:|---:|
|Fixed|32|9|10|15|9|
|Replace 2|30|30|22|14|21|
|Replace 3|32|27|32|13|18|
|Equal 4|19|9|9|31|10|
|Equal 8|17|17|16|15|31|

Entries are groups admitting a common reading, out of 40. The
columns are the measurement schedules. Replacing four reports
reduces the number from 32 to 15 on the original triples. Refitting
the hidden velocity plane brings it back to 31. The rows overlap
in base state. There are four starts, not 200 independent runs.

Replay each initial condition in double precision at steps .0125
and .00625. The table uses the latter. On the 200 diagonal checks
the largest change in half-span is 6.26 × 10⁻⁶ and the largest
change in pair or triple b* under Base is .000220. The joint flags
are unchanged. This is a discrete sensitivity test without a
spatial refinement guarantee. The pilot schedule and the two
unconstrained replacements were checked first. Adding the two
fixed-position-count schedules reproduced all 2,160 entries of the
first check for the action and overlap metrics exactly.

## Reproduction

After [the H31 pair study](../resolve31/pair_study.py) set `base` to
that study directory with its `challenge` subdirectory. Use a fresh
`pathlib.Path` named `dest`. The reference calculations use one
BLAS thread, NumPy, SciPy with HiGHS and PyTorch CUDA. Singular-vector
signs, bases in degenerate subspaces and solver tie breaking can
change individual directions. Use the recorded schedules for exact
layout replay.

```python
from hull39 import plane, fixed, nonlinear

plane.run(base, dest)
fixed.run(base, dest)
nonlinear.run(base, dest)
```
