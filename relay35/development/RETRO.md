# A direction failure survives amplitude tuning

These are exploratory replays after [H30](../../escape30/RESULTS.md)
was opened, with no selection on the new reserve. The original
[single seed](TRAVEL.md) is joined to [twelve historical H30
replays](replay30.csv). A different seed and 16,384 steps or 74 s
give [18 longer fits](jetslong/scores.csv), [phase](jetslong/phase.csv),
[cost](jetslong/clocks.csv) and [H30 replays](jetslong/replay30.csv).
NoJet and Cues have identical fixed-step scores. Step count and seed
changed together. There is no isolated training-duration effect here.

## How much could a better scalar do?

[Calculation](../corner.py) · [Results](scale30.csv). Use the longer
TravelTrim fit at 16,384 steps. These are single-thread CPU replays.
Compute cosine per sample, then average without energy weights. The
third column is the median RMS of exterior changes divided by the
RMS of centered exterior levels. Skill in percent uses mean spatial
RMSE and no change. Fit a different constant on each panel from
−0.50 through 2.50 in increments of .05. The final column is the
stronger *window-adaptive nonnegative* oracle in [0,2] using the
hidden answer. This oracle disallows sign reversal. Both comparisons
use answers in hindsight.

|Archive and panel|Cosine|Exterior ratio|Skill|Best constant skill|[0,2] oracle|
|---|---:|---:|---:|---:|---:|
|H29 DevitoIn|.773|1.284|49.02|49.1|55.7|
|H29 Roll H|.047|.286|−.82|.04|2.04|
|H29 Roll V|.437|.317|12.18|12.4|23.2|
|H30 Devito|.686|1.487|37.23|37.2|47.7|
|H30 Mantle1|−.145|.004|−4.01|1.6|.8|
|H30 Mantle2|.080|.015|−14.14|.1|3.0|
|H30 AFiD|.010|.219|−11.64|.06|3.72|
|H30 Cube|.104|.053|−11.16|1.8|12.2|

In the same 18-model screen, the best fixed-step Roll H, Mantle2
and AFiD skills are −.37%, −9.79% and −3.57%. On Cube the best
fixed-step model, March, gives +3.58% yet falls to −2.44% at equal
time. AFiD and Cube are single runs. Do not treat agreement across
these models as independent evidence.

## Does an observed change continue with its original sign?

[All traces](corner.csv). Average same-site first differences
with positive Gaussian spatial weights on the known 20 by 20 grid.
The choices include all times, only the most recent differences,
previous differences, flanks, poles and outer rows, with three
localization widths each. On Mantle1 every direction has negative
truth-amplitude-weighted cosine, the best about −.385. Reversing
the sign on these same cases would be a post hoc choice. On Roll H
the best is about +.005. A hypothesis of generic smooth persistence
across the block has little support there. Physical transport, spatial
anticorrelation, omitted dimensions and unobserved interior forcing
are distinct possible causes. These correlations cannot identify one.

Reproduce the first H30 table with
`replay.compare(work35, root30, replay.earlier(), destination)`.
The second uses every jetslong fit under seed 3509749. The two
diagnostics use `corner.tables` and `corner.scaled`.
