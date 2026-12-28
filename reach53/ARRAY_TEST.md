# Joint space and time experiment fixed before acquiring these target fields

[Design and derivation](ARRAY.md) · [Training](array_fit.py) ·
[Information contract](array_plan.py)

**Primary question.** Under a fixed total of 75 readings and the same
pre-purchase information, does Bend produce a smaller reconstruction loss
than all 14 constant designs, source Fixed, exact uniform choice and the
seven other policies? Every alternative acts on the same reader. Use Update
as the primary reader and Direct as a separate paired replication. Also
compare the eight readers on identical Back measurements, and on the same
orders from Bend trained with Update. A reader swap is a secondary diagnostic.
The policy controls and fixed actions may require different amounts of
training. Report this cost independently of their information budget.

## Independent material

* Wave uses The Well discontinuous scattering **train chunk 14**, all
  100 trajectories, pressure frames 44–50. Keep each episode as one
  resampling cluster. Use centers at both quarter coordinates in each
  axis, pitches 1 and 3. Add the midpoint alone at pitch 6. All
  distances 4, 8, 14. This is a custom held-out test on new trajectories
  in a studied family.
* Rolls uses total temperature in the layer from [THERMAL](THERMAL.md).
  The six Rayleigh numbers are 30,000, 56,000, 85,000, 130,000, 176,000,
  212,000. Cross these with Prandtl 0.9, 1.25, 2.6 and 3.2. Two new
  starts per pair with seeds 6391931 + 1931 × zero-based row in Cartesian
  order. Treat each pair as one cluster. Use the same 96-point doubled
  grid, stop times 10, 15 and 20, intervals 0.05, 0.25 and 1, seven
  frames per record, periodic horizontal centers 12, 36, 60 and 84,
  vertical centers 20 and 28, pitch 1. Check the signed changes against
  192 points on cases 2 and 42. Include every row. This is parameter and
  initial-condition transfer in an existing solver.
* Plume is a diagnostic using the 19 conditioned PDEArena validation files
  from [the time study](SPAN_TEST.md), rows 8 through 15, smoke at frames
  25–31, pitch 1 at the quarter coordinates and pitch 3 at the midpoint.
  Use one cluster per forcing file. These trajectories differ but share
  the time study's parameters. Do not count them as a newly studied PDE.

Use only first-frame hashes and source identifiers to check overlap. Never
replace an unfavorable or overlapping sample. The two primary questions
require disjoint target trajectories. The comparator list includes the
best tested fixed policy chosen in hindsight at the *aggregate* level.
Only the separate window-wise minimum is excluded as privileged.
Do not compute a weighted win over a tiny subset of easy windows.

## Scoring rule

Same two norms and mixture as [ARRAY](ARRAY.md), normalized by summing
the respective loss of zero on the same targets. Sum before dividing.
The primary stratum is gap 14 pooled across sampling scales in each of
Wave and Rolls. Both budgets, both systems, at least six of eight seeds
against the strongest aggregate competitor, and upper 97.5th percentile
of the excess over the best competing policy below zero in each of the
four cells. Draw 10,000 paired cluster bootstraps within each panel,
with the same indices for all seeds. Reselect the best control on each
draw. Use seed 5328340 plus panel index in the above order. The reported
cross-family average, both other gaps, individual pitches, the other
reader, trace-only reconstruction and comparisons with historical H53
readers on Back are secondary. The H53 readers use different training
budgets. Never count a historical replay as an equal compute win.
Do not change criteria after seeing predictions. This diagnostic joins
the H53 evidence and does not retroactively change the primary study.
