# H28 results on blind exterior histories

**Zero of six panels passed.** Transfer.Anchor.raw is the predeclared
choice. It lost even against the controls with the same transport bank.
The finite launch phase is useful on a matched periodic wave. We found
no evidence here for general discovery of the propagation law.

[Decision](DECISION.md) · [Overlap audit](OVERLAP.md) ·
[Prediction commitment](commitment/all_predictions28.json) ·
[All decisions](report/decision.csv) · [Independent checker](proof.py)

## Where the error came from

Each case gives 75 exterior measurements up to time zero. No sensor
touches the hidden 10 by 10 block. The outcome is the final signed
increment at its central 4 by 4 cells. Compute the mean of per-window
RMSE, average over eight seeds, divide by the corresponding error of
zero change (Hold). For PIV first compute a ratio per experimental run
and average five ratios equally for each method. Skill is 100 times
one minus that risk. Higher skill is better. The final two columns
give **percent excess error** relative to the strongest practical
alternative per panel. Positive excess is worse.

|Panel|Windows|Skill at 300 s|Best at 300 s|Excess and 95% interval|Excess at 32,768 updates|
|---|---:|---:|---|---:|---:|
|Wave-Layer|384|31.03|Strong.SymWide.raw|6.74 [5.03, 9.22]|6.77|
|Wave-Gauss|384|34.31|Strong.SymWide.raw|14.88 [12.33, 18.87]|14.21|
|Periodic|528|52.97|Transfer.Unpaired.raw|0.00014 [0.00003, 0.00058]|0.00008|
|Maze|200|−0.32|Hold|0.32 [0.13, 0.57]|0.34|
|DEIM|28|37.48|Observer.NoPair.raw|32.58 [29.84, 37.27]|32.08|
|PIV|320|−0.25|Hold|0.25 [0.22, 0.28]|0.25|
|Main mean|1,844|24.06|best per panel|7.89 [7.38, 8.78]|7.85 [7.18, 8.71]|
|Equal-six mean|1,844|25.87|best per panel|6.92 [6.44, 7.77]|6.87|
|Excluding DEIM|1,816|14.62|best per panel|2.12 [1.88, 2.52]|2.10|

Each of the four wave panels gets 1/8 and each thermal panel 1/4 in
the main mean. The excess is computed after aggregation. About 69% of
the main 5.55 skill point deficit comes from the DEIM term alone.
The registered 10,000 paired draws resample seeds and wave starts,
holding the thermal recordings fixed, and reselect the strongest
competitor in every draw and seed. Zero of eight seed contrasts was
positive on each main panel under both budgets. The Periodic difference
is immaterial in size. At fixed updates WideDirect.raw in the Transfer
family is its closest winner. Intervals are conditional on this study,
pointwise and sensitive to the small number of physical sources.

DEIM has one trajectory, with substantial frame overlap with the
earlier H22 challenge. Keep this as repeat evidence. PIV is vertical
velocity from five recordings. Its native skill by file at 300 seconds
was −0.604, +0.252, +0.016, −0.010 and −0.908 in the order 1p1e5,
1p6e4, 2e4, 2p5e5, 5p1e5. No run beats its own strongest control.
We retain 1p1e5 as the file label despite a discrepancy with the source
description. The raw [pooled field table](report/risk.csv) gives
−0.479 for PIV. Use the [run-normalized table](report/seeds.csv) for
the primary metric.

### Comparison sets and cost

* Against Trace, TraceJ0 and FullAKR the mean normalized risk is lower
  by 39.93%, 24.84% and 26.72%, respectively. Against the best **one**
  method over the whole mean (Transfer.Unpaired.raw) it is 2.98% higher
  [2.48%, 3.56%] at 300 seconds and 2.76% higher at fixed updates.
* Against the best per panel within the training-matched pool excess
  is 7.80% and 7.77%. Within the shared transfer controls it is 4.31%
  and 4.22%. Against every other entry it is 7.92% and 7.88%.
  [Envelopes](report/envelopes.csv) · [Pairwise results](report/comparisons.csv).
* The two blind changes of units alter the submitted forecast very
  little. The largest normalized mean change over reported groups is
  below 0.000010. The 300-second per-panel excess becomes 7.39% and
  3.48% as competitors change. [Disagreement](report/units.csv).
* 208 new fits took 17.42 GPU hours summed over workers. The sample
  mean of GPU utilization was 99.14% over 2,096 readings. Anchor has
  3,185,385 parameters and averaged 55,232 updates at the time limit
  versus 66,240 for Unpaired. At 32,768 updates they took 177.75 and
  148.44 seconds. Time and exposure control different resources.
  For 5,532 query rows the time-budget Anchor checkpoint took on average
  0.079 seconds to predict, plus 0.012 for adjustment. Setup included
  0.806 seconds loading, 1.095 calibration inference and 0.071 fitting.
  Strong.SymWide took 0.022 seconds for prediction alone. No equality of
  deployment cost, FLOPs or training cost to Trace is implied.
  [Training](commitment/timing.csv) · [Deployment](commitment/times.csv)
  · [Utilization](commitment/telemetry.csv).

## Which mechanisms survived

1. **Launch phase survived only a narrow test.** On Periodic, removing
   the finite launch cuts skill from 52.97 to 23.12, a loss of 29.85
   points [27.49, 32.16]. Removing the whole wave channel leaves 0.005.
   Cosine falls from .849 to .704 on dephasing. Its effect on each
   heterogeneous wave is smaller than 0.02 points in magnitude. The
   mean speed estimate on Periodic is 2.00015, a candidate already
   present in the basis. The unpaired control obtains the same result
   to three decimals.
2. **Neural information is useful.** The analytical substitution
   Diffuse has skill 4.10 on Layer, 2.79 on Gauss and 9.54 on DEIM.
   The nominee reduces its macro risk by 16.04%. The pairing and
   conditional minimax choices each have weak justification here.
   Nominal gains 0.67 points in the main mean, Free gains 1.81 and
   the first endpoint (Control) gains 1.51. Their advantages persist
   at fixed steps. Averaging the endpoints gains 0.83 points, switching
   to a global decision gains under 0.01. The Same contrast comparison
   changes sign at fixed updates. These are ablations, with dependent
   comparisons across many options. [Modes](report/modes.csv) ·
   [Forecast directions](report/alignment.csv).
3. **Shrinkage hurts when the sign is informative.** On DEIM the
   [pre-decision network](report/alternative.csv) has skill 49.25
   and cosine .879. The final cosine is still .879 but predicted
   norm relative to the target falls from .667 to .465. The first
   endpoint gives 47.55 and 39.61 points on the constant and nonconstant
   parts. Anchor gives 41.32 and 36.02. Gauss also loses 3.75 points
   from network to action. Conversely, on Periodic most of the useful
   estimate comes from the transfer step.
4. **The thermal channel rarely contributed.** On DEIM removing
   drift, band separation or either resolution has no measured effect.
   On PIV the run-normalized change on removal of each of these
   mechanisms is below 0.005 points. Skill on the pooled nonconstant
   part is −0.290. The [route masses](report/paths.csv) assign under
   .001 to drift on either thermal panel. These results cannot validate
   a multiscale thermal propagation law.
5. **The conditional support check does not establish observability.**
   The computed endpoint inequalities hold up to a minimum slack
   above −2.3e−7. On the realized response, the joint bound has a
   negative margin 58.1% of the time on Maze and 56.4% on PIV,
   compared to 5.8% on DEIM. This is a diagnostic of transfer risk.
   Realizations differ from conditional means. [Margins](report/mechanism.csv).

### Could the reader predict a useful action?

The event is a strict improvement over Hold in that window. These
300-second diagnostics average windows and seeds. The PIV event has equal
sample count per run. The retained RMSE ratios pool retained windows.

|Panel|Predicted %|Observed %|Brier|Brier after shrinkage|AUC|Top 25% skill|
|---|---:|---:|---:|---:|---:|---:|
|Wave-Layer|90.41|87.60|.101|.102|.739|47.24|
|Wave-Gauss|94.41|91.44|.074|.076|.742|40.76|
|Periodic|82.31|92.80|.078|.086|.655|59.40|
|Maze|76.65|42.63|.368|.291|.485|−0.78|
|DEIM|94.94|100|.004|.005|undefined|41.47|
|PIV|79.90|45.20|.375|.343|.501|−1.38|

The two failures have near-zero signed alignment (−.017, −.015).
For both the Brier risk is worse than a constant half (.250), even
after the support adjustment. Neither shows a stable advantage over
half in any quadrant under the joint two-clock rule. On Periodic a
constant source frequency achieves .068, ahead of .078. A high source
confidence cannot identify a new intermittent signal. Test conditional
direction and the size of the response separately before trusting a
large adjustment. [Calibration](report/calibration.csv) ·
[Quadrants](report/regions.csv) · [Retention](report/retained.csv).

## Verification

The [commitment](https://github.com/Quan05-TP/CoRe-NO/tree/79c4161/transport28/commitment)
preceded the release of the targets. Its digest is
`94a4668bc87f69f94403cb8ad67bc0e28fcfe51872e78319b72d8b2eb497c25e`.
All 1,715 exports were present. [The local verifier](proof.py) checked
the returned archive, its 17 tables, 18,480 paired comparisons,
816 competitor envelopes and 216 decisions. No testing variant
replaces the registered choice. [Report manifest](report/manifest.json)
· [Archive receipt](return.json) · [Evaluation](score.py).
