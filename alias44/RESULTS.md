# Exterior histories did not support a stable forecast in H44

[Protocol](TEST.md) · [Before access](DECISION.md) · [Prediction archive](commitment/archive.json)
· [Returned aggregates](return.json) · [All tables and raw summaries](TABLES.md)

A 75-scalar history ending at time 0 was used to predict the signed change
between +1 and +2 at sixteen sites deep inside a 10 by 10 unobserved square.
All 12,288 windows were retained. The forecast archive was committed at
4bf9ebf before releasing the held responses. Counts of windows, training
seeds and tests of a model are not counts of independent physical systems.
There are four measured rooms and twelve porous convection simulations.
The two planes share the runs. The test uses 80 new fits and 328 reused
fits. Both snapshots come from the same fits. Inference costs differ.

## Registered outcome

The nominee Resolve.Learned failed the strongest practical comparison
in all three panels and against the competing readouts on exactly the
same acquired scalars. It beat Trace in every panel and training seed
at both training limits. Trace is too weak here to establish leadership.
Positive relative reductions below favor Resolve. Intervals use 10,000
paired draws with comparator reselection and shared draws for the two
planes. They are pointwise. The four-room uncertainty is poorly resolved.

|270 s, all reports|Risk vs zero change|Practical leader|Reduction % [95% interval]|vs Trace %|
|---|---:|---|---|---:|
|Measured rooms|1.01448|Resolve.Mix|−2.33 [−3.29, −0.26]|20.33|
|Porous center|1.15148|Hold|−15.15 [−20.19, −8.68]|44.83|
|Porous near boundary|1.03410|Hold|−3.41 [−7.97, −0.32]|60.46|
|Mean of two systems|1.05363|Per-panel leaders|−5.82 [−7.98, −3.51]|41.86|

The fixed 32,768-update comparison gives −5.41% [−7.57, −3.15] overall.
Even a single common zero action outperformed the nominee by the latter's
5.36% excess error at 270 s. The improved performance over H43 Coupling
on these inputs (+5.34%) does not establish that more steps would resolve
the shortfall. The extreme values for some kernel comparators require
a separate scaling audit before interpreting their effect sizes.

## What survives the interventions

* Removing the wave contribution costs about 1.55% on measured sound.
  Yet a simpler mixture on the very same observations beats Resolve.
  The advantage over zero change is confined to a subset of the sound
  conditions. Keep a signed phase calculation as a control.
* At 270 s the second purchase changes relative to the open policy on
  4.24%, 6.18% and 5.04% of the three panels. The reported gains round
  to −0.00%, −0.01% and −0.01%. No evidence supports the added policy
  complexity on these data.
* The predicted and observed frequencies of a strict win over zero change
  are 82.96/42.18, 77.84/42.59 and 51.97/44.94 percent. The corresponding
  AUCs are 0.476, 0.569 and 0.468. Selecting the top tenth is favorable in
  two panels, but fails in the third. A confidence score cannot be
  interpreted as an observability certificate.
* The center-plane error in excess of zero change increases from 11.09%
  to 19.33% between crop widths 20 and 80. These are changes of spatial
  support at a fixed elapsed time. Both absolute spatial separation and
  the averaging footprint change.

## Diagnostic after unsealing

[Code](../interval46/timing.py) · [All strata](../interval46/timing.csv)

We reconstructed the exact response arrays and verified the 32 common
readings at eight sites in the original histories. For each target cell
linearly interpolate an exterior change at the same row from columns 4
and 15. Compare that vector with the true change. The signed cosine pools
all components and windows before normalization. A large-amplitude episode
has greater influence. RMS risk is the ratio of mean spatial RMS errors.

|Panel|Past cosine|One step later|Contemporaneous|Contemporaneous risk|
|---|---:|---:|---:|---:|
|Rooms|0.013|0.012|−0.000|1.222|
|Center|0.021|0.093|0.509|0.767|
|Boundary|−0.002|−0.084|0.276|1.028|

The three columns use increments ending at 0, +1 and +2. Only the first
is available under the H44 forecast contract. Even supplying the true
past internal change and simply repeating it has pooled cosine −0.333,
−0.020 and −0.041. The negative acoustic lag suggests testing a phase
model. The center-plane simultaneous cosine falls from 0.923 to 0.063
over widths 20 to 80. This motivates separate tests for spatial and
temporal extrapolation. No entry bounds the best nonlinear predictor.
The oracle and fitted scale in the CSV see the answers and cannot enter
the leaderboard. All subsequent work on these same responses is exploratory.
