# H29 analysis contract and file guide

The [decision](DECISION.md) governs the primary test. These details
were written while H28 was training, before opening either H28 or H29
outcomes. The [implementation](score.py) is separate from the prediction
programs. The [simulation](simulation.py) exercises all 388 field entries
with random artificial responses, including a factor 10,000 unit discrepancy
between panels. The [workstation check](proof.py) recomputes point and
seed differences and envelope choices from the returned tables. Bootstrap
intervals are computed on the storage host, not independently recomputed
from the compact archive on the workstation.

## Interpreting tables

1. In `risk.csv`, average the RMSE of individual cases, then divide by the
   loss of Hold. `comparisons.csv` contains this comparison against every
   method and `seeds.csv` retains the eight risk ratios. `gain` means
   100 times (rival risk minus nominee risk). `reduction` divides this
   difference by rival risk. Higher is better for both. `envelopes.csv`
   uses the minimum risk in a group on each draw. `decision.csv` keeps
   the registered subset. A macro can have a single rival or a different
   best rival on each panel. The latter governs the decision.
2. The 76 matched entries comprise 48 raw/adjusted competitors from the
   24 alternative fitted readers, their 24 bare predictions, and both
   versions of each of the two linear/zero field substitutions. `prior`
   means the 52 with shared processing, `network` the 24 without it.
   `current` includes 214 prior entries and six classical controls as
   well, making 296. `all` includes all 387 other entries. The 64
   `Inverse` readers include 24 that reuse the nominee's weights. No
   confidence estimate is assigned to a bare network unless scored as
   the actual deployed reader. `units.csv` reports output drift after
   reversing the change of units, in native units and relative to Hold.
3. In `ablate.csv`, compare each intervention with the corresponding
   nominee at the same stage, before or after transport inference.
   `modes.csv` partitions a real orthonormal DCT by squared radial index
   0, 1–3, 4–9, 10 and up. `spatial` combines all nonconstant modes.
   `joint` must recover the field loss. `alignment.csv` contains mean
   signed cosine (zero for zero norms) and the fraction with positive
   dot product. `strip.csv` is descriptive. Only the final center
   receives the full transfer action.
4. `paths.csv` describes the initial routing, before conditional actions.
   Its masses cannot be interpreted as the contributions to the final
   field. `alternative.csv` reports the raw network, both final segment
   endpoints, and a local slow estimate. `mechanism.csv` distinguishes
   the support inequality at the endpoints from its sign on a realization.
   `routes.csv` gives beliefs, validation gains and retrospective error.
   `oracle.csv` permits a hindsight choice from the zero action,
   network, both endpoints, slow response, conditional bridge, packet,
   plume, bridge, preblend, and final estimate. It excludes reversal and
   locked motion from the eligible set, although both are reported.
   Ties go to the first candidate. No target-based choice is deployable.
5. In `diagnostic.csv`, packet compares the two packet directions alone,
   reverse compares the final reversed and forward solutions. Columns
   compares the locked and free bridge banks alone. FreeMotion compares
   the two complete actions. Other rows compare the completed output
   with the indicated deletion in the order in `directions`. A positive
   difference indicates an advantage for the nominal direction.
6. `raw_confidence.csv` and `adjusted_confidence.csv` compare predicted
   probability against that specific estimator's realized strict
   improvement over Hold. `calibration.csv`, `regions.csv` and
   `retained.csv` use the nominee's raw event, with half credit for ties
   in AUROC and fractional membership of retained tie groups. In
   `regions.csv` a positive gain means lower Brier error for chance.
   `frontier.csv` gives descriptive quartiles of nine external statistics.
   Ties in these descriptive quartiles retain original order. A value
   of one in a confidence column does not establish identifiability.

## Paired scales and independent units

Use identical bootstrap seed and cluster multiplicities across all four
views of one slice or thermal start. First three streams draw starts,
then 41 model IDs, one Penobscot ID and six chains. Stream labels in
the reused generator select random seeds only. For each panel retain
the original case-weighted mean even for clusters of unequal size.
`groups.csv` contains the component data for 1,152 clusters per clock.
`unitsensitivity.csv` removes one model or run and selects the best
rival again. This addresses dependence on a single case group.

`view.csv` contains secondary paired contrasts of the **advantage over
a rival**, in Hold-normalized skill points. For each seismic slice compare
3–12 Hz minus 3–6 Hz, 2.0 km minus 1.2 km and the width effect at
3–12 Hz minus that at 3–6 Hz. For each thermal window compare
vertical minus horizontal, H1 minus H0, V1 minus V0. Each sum uses
the same seed and unit draw and each view's own Hold normalizer.
The synthetic test checks equality of weighted case means before
normalization for the four views. These analyses do not promote
individual views to independent tests or change the decision.
