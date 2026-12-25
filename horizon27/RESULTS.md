# H27 results on short exterior histories

**The preregistered transfer test failed.** The raw H26 nominee
`Observer.Flow.raw` lost on all four primary panels at both budgets,
including against just the matched readers. It lost on the additional
Maze panel too. There were zero positive seed comparisons in each row
of the [decision table](report/decision.csv). This is a failure of this
reader on this geometry and distribution, not an impossibility result.

## Error relative to the strongest competitor per panel

Values are percentage excess risk, so positive is worse for the nominee.
Risk averages the RMSE over 16 central increments per case, then averages
over cases and seeds, giving equal weight to each Hamburg run. Parentheses
give the central 95% paired interval, with the best comparator reselected
within each of 10,000 draws. The macro is the ratio of two averages of
Hold-normalized risks with a quarter weight per panel. It is not the mean
of the four percentages. Maze has zero weight.

|Panel|Best including classical|300 s|32,768 updates|
|---|---|---:|---:|
|Periodic|TraceJ0|15.55 (12.08, 19.20)|14.01 (10.73, 17.46)|
|Hamburg|FullAKR|6.04 (4.64, 7.52)|6.16 (5.43, 6.80)|
|Spectral|TraceJ0|11.06 (9.12, 13.03)|10.07 (8.09, 11.98)|
|Infrared|Hold|23.02 (16.56, 30.12)|19.46 (15.12, 24.58)|
|Four-panel average|best in each panel|13.87 (11.66, 16.37)|12.38 (10.90, 14.03)|
|Four-panel average|matched learned alternatives only|10.67 (8.70, 13.30)|9.32 (8.11, 10.89)|
|Maze, separate|Hold|62.17 (50.51, 76.38)|57.30 (46.37, 70.71)|

[All risks](report/risk.csv) · [paired estimates](report/comparisons.csv) ·
[composite controls](report/envelopes.csv) · [per-seed values](report/seeds.csv).
Trace and TraceJ0 differ. The nominee beats plain Trace by 21.12% at 300 s
and 22.15% at fixed updates but loses to TraceJ0 by 13.40% and 11.92%.
Calling this a win against the strongest available baseline would invert
the conclusion. The six analytic controls use the same observations.
They have separate costs. The matched group controls the training clock
or number of updates, not every individual instruction or inference cost.

## What went wrong

1. The [event forecast](report/calibration.csv) is overconfident.
   At 300 s, on Periodic the probability of improving on Hold was
   81.40% predicted and 49.91% observed. On Infrared it was 74.50%
   and 22.38%. On Maze it was 76.26% and 8.13%. Their Brier scores
   were .386, .447 and .563, worse than a constant half (.25).
   A probability of beating a baseline is also distinct from the
   expected size of a beneficial or harmful correction.
2. Source-only adjustment reduces the four-panel normalized risk from
   1.104 to 1.015 at 300 s and 1.090 to 1.014 at fixed steps. Even
   the adjusted version loses to zero change on average. The primary
   remains the unadjusted one as registered.
3. Suppressing phase in the [frozen transport law](report/paths.csv)
   lowered deep residual cost on all four main panels at both clocks.
   That metric conditions on the same forecast. In the separate
   retrained point-estimator comparisons the macro effect of removing
   phase or bands changes sign between clocks and its interval includes
   zero. Pair training helps against the no-pair variant at fixed steps
   (3.47% reduction) but is inconclusive at equal time. These data
   do not justify treating the current phase law as transferable.

## Scope and audit

See the [design and sources](RESERVE.md), [observation limits](README.md),
[sealed predictions](commitment/all_predictions27.json), [return](return.json)
and [counts and hashes](report/manifest.json). Eight training seeds
do not turn a fixed thermal run into independent physical systems.
Hamburg has two fixed runs and Spectral has one. All 1,339 Infrared
windows come from one surface recording, using an assumed C-order mask.
Thermal intervals cover only seeds. No claim of recovery at depth in
the physical laboratory follows. Maze uses new starts in a familiar family.

Before sealing, a batch-isolation check on Nyström required fixed
4096-row multiplication shapes. The [implementation](../transport28/blocks.py)
preserved the map and the tolerance. After sealing, a strict equality
check between two independently computed Hold errors detected a
memory-order difference in a float64 summation. No scores had been
accepted. The [fix](score.py) makes both arrays contiguous and preserves
the exact assertion. Reproduce the deployment and final scoring bundles
with `python -Bm horizon27.packet Outside.zip` and
`python -Bm horizon27.packet Score.zip score`. Both packets have been
verified byte for byte. No scoring fix changed predictions, trials,
labels, thresholds or the primary comparison. The [offline verifier](proof.py)
checked all 2,016 paired comparisons and 234 envelope entries from the
returned tables. This verifies reporting consistency without a second
GPU training run.
