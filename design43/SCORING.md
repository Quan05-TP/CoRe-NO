# Audit of observation choice, replay and the locked score

[Primary decision](DECISION.md) · [Exterior release](curate.py)
· [Commitment](seal.py) · [Disclosure](custody.py)
· [Sufficient statistics](scoring.py) · [Paired inference](bootstrap.py)
· [Report](report.py)

The eight cards have accepted the queue. These scoring instructions
precede H41 and H42 scoring and the first H43 prediction. The simulated
role 2 arrays were split into two sides under [isolation](isolate.py).
The thermal collector is still retrieving the last simulation.

## Observation equality

The common array on the storage host has 83 columns and a fixed
permutation of all windows. No time labels, trajectory or condition
indices are included. Each method reads the 67 common values and eight
others. The inference loop maintains a ledger of the actual queries.
The four possible ordered pairs of stencils permit exact replay.
An ordinary reader gets the eight time completions. The other programs
substitute four normal, four lateral, or all eight spatial measurements.
They have the same number of scalar readings. The number of unique
locations differs. The fixed programs are genuine controls.

For each window, budget and seed, record the two actions of the primary.
In addition to the regular 111 methods, reconstruct six comparison
forecasts by looking up the other readers' forced prediction for
exactly that layout. The table validates the consistency of the
reader's own selected and forced predictions. The replay costs no
extra reports for that comparison. It is an offline comparison with a
shared decision, not a lower training cost. The practical comparison
includes other sensing rules under equal scalar budgets. The same-site
comparison isolates the response models trained with their respective
policies. It does not identify the best imaginable decoder with a
matched training distribution over designs.

## Calculations

Keep sums of the per-window spatial RMS by panel, cluster, seed and
reader. For each draw multiply the seed counts by the independent-unit
counts, sum the errors, and divide by the corresponding sum for Hold.
Counts cancel in this ratio even with unequal numbers of windows
per unit. Equal weight across panels follows normalization. Reselect
a pool minimum per draw and per seed. Give both separate winners by
panel and a single common winner for every grouped comparison.
The two snapshots share all random numbers. Missing denominators
remain undefined. A singleton retains the seed-only interval as a
description and cannot count as evidence of a stable gain.

Regret uses the loss on the exact forced path minus the lowest of
the four losses. Split this difference at the better of the two
paths that share the first action. The cost of the second decision
is the excess over that intermediate minimum. The remaining cost
is the gap between that minimum and the four-way minimum. These
are hindsight bounds. The separate Open rule disables feedback
at the second choice and Static commits both from the prefix.
Report actual gain over these deployable alternatives. Policy rates
use every window, including zeros and ties.

The first risk logit estimates a strict win over zero change.
Report the Brier score, win rate, ten equal-width bins, log loss
and rank area with half credit for ties. Rank area is undefined if
all labels agree. Retain the top 10, 25, 50, 75 and 100 percent by
confidence separately by panel and seed. Round counts up and break
ties by the prespecified shuffle. Recompute both error and the
zero-change denominator on that subset. This checks risk prediction,
not a physical certificate of uniqueness.

## Reproduction and integrity

1. Run the preparations in the reservations. Use
   `laboratory.prepare(root, (2,))`, `waves.prepare(root, (2,))`
   under the physics folder, then `isolate.generate(base)`.
   `curate.release(base, output)` fixes the packet digest.
   `python -m design43.curate BASE` runs the CPU comparisons.
2. Run the [training package](package.py) and [deployment](deploy.py).
   With all eight completion receipts, use `seal.write` to
   authenticate weights, draws, both checkpoints, 660 forecast
   files and the eight device identifiers. Use `custody.approve`
   locally with this archive and three CPU references. Publish the
   combined commitment before calling `custody.courier`.
3. `python -m design43.scorer OUT` builds a separate NumPy reducer.
   Call `scoring.run` on the storage host with the committed hash,
   target packet, packet hash and result path. After transfer run
   `report.run`. It checks the returned hashes, independently sums
   all panel risks by time and scale and recomputes the static local
   errors before writing the tables.
4. For an outcome-free test run `python -m design43.selftest`.
   The synthetic test runs all 1,671 outputs and 96 replays across
   45,660 windows, unequal cluster sizes and stationary subsets.
   It tests both budgets, rank ties, 10,000 draws, leave-one-unit
   diagnostics, replay identity and the two aggregations.

|Item|SHA-256|
|---|---|
|Reducer inventory|4ebde0a06508a6e3fad17efef3c9e9fbc5988f314305b2df8b81d8d65e8aa052|
|Reducer package|e14243abd8fa838090caaa73ff167aa6bfad81331102f5fadcfcc1613299fe15|
|Statistics schema|a3cf3132976df40aa503cb50402fc7500749fef8b50243c57489ba251f7b9a2a|
