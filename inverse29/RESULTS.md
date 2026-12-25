# H29 blind test of exterior-to-interior response

**The predeclared model passed 0 of 6 panels.** An explicit model of wave
travel improves errors over earlier readers on the new systems. Its cost
and its sensitivity to acquisition geometry matter. A simpler network
trained with the same examples is stronger on the most difficult sound
panel. The transfer rule also assigns much too much confidence to the
thermal estimates.

[Decision](DECISION.md) · [Cases](RESERVE.md) · [Scoring](SCORING.md) ·
[Blind commitments](commitment/all_predictions29.json) ·
[Returned results](return.json) · [Independent checker](proof.py)

## Main comparisons

All methods receive exactly 75 readings outside a 10 by 10 block
through frame zero. Predict the signed increment from +1 to +2 in
the central 4 by 4. Compute RMSE for each window and average over
windows and eight seeds. Divide by the mean RMSE of zero change
(Hold) on the panel. Skill is 100 times one minus the resulting risk.
The nominee is **Inverse.Wave.raw**. Higher skill is better. In the
last two columns, positive excess means our error is higher than
the smallest practical competitor error.

|Panel|Windows|Skill at 300 s|Top control at 300 s|Control skill|Excess % [95% interval]|Excess % at 32,768 updates|
|---|---:|---:|---|---:|---:|---:|
|Wave-Layer|288|28.19|Observer.NoBank.adjusted|35.43|11.21 [8.83, 14.93]|11.07|
|Wave-Gauss|288|32.92|Strong.SymWide.raw|41.35|14.38 [11.48, 18.72]|13.21|
|Periodic|528|52.11|Inverse.Anchor.raw|52.13|0.04 [−0.01, 0.85]|0.04|
|DevitoIn|400|34.37|Inverse.Direct.adjusted|35.99|2.53 [1.26, 5.07]|2.07|
|DevitoOut|320|33.59|Inverse.WideDirect.network|40.98|12.52 [10.47, 16.56]|12.95|
|Roll|384|3.09|Inverse.Attention.raw|3.11|0.03 [−0.18, 0.76]|0.08|
|New systems|1,104|18.53|best per panel|20.80|2.86 [2.57, 3.92]|2.90|
|Excluding single geology|784|18.73|best per panel|19.55|1.03 [0.62, 2.17]|0.88|
|Recurring families|1,104|37.74|best per panel|42.97|9.17 [7.99, 11.35]|8.77|

The 300 s budget counts optimization on one A800. The second endpoint
uses a fixed number of updates. The winner can differ between budgets.
See [decisions](report/decision.csv) and [all contrasts](report/comparisons.csv).
The primary new-system risk weights DevitoIn and DevitoOut at 25% each
and Roll at 50%. Removing DevitoOut leaves two panels weighted equally.
The recurring mean gives each of its three archives one third. At fixed
updates the nominee's skills on these three averages were 18.20, 18.52
and 37.02. For the main average it lost on all eight seeds at both
budgets, even against a single fixed alternative, Inverse.Free.adjusted.
That comparison gave 0.80% and 0.79% excess error. Restricting both
methods to the matched transport stage left 1.72% and 1.66% excess.
Against the best bare network on each panel it lost 0.68% and 0.31%.
The unrestricted gaps were 3.01% and 2.98%.

Relative to Trace and FullAKR, main-average error fell **39.43%**
[35.89, 43.89] and **22.57%** [20.65, 24.53] at 300 s. These figures
were 39.18% and 22.25% at fixed updates. Both contrasts were positive
on all eight seeds at both endpoints. Error fell 16.20% [14.01, 18.11]
against the strongest earlier reader per new panel at 300 s and 15.92%
at fixed updates. Earlier readers had different study banks. No part
of that contrast isolates a network architecture. On the recurring
families, the best of the 76 matched alternatives still beats the
nominee on each panel. There is a trade-off across systems.

Each interval uses 10,000 paired draws of seeds and clusters. The
best control is reselected for every draw. All views and times of
one simulation stay together. There are 41 model IDs in DevitoIn,
**one Penobscot model** in DevitoOut, and at most six independent
thermal runs. Intervals for DevitoOut show seed variation only.
Removing each DevitoIn model in turn left 2.24–3.11% excess.
Removing each Roll simulation left contrasts from 0.27% excess to
0.06% improvement. This thermal comparison is inconclusive. Intervals
are pointwise and conditional on the study. No unit encoding, view
or seed is an additional physical system.

## Where the model loses

### Pressure and direction of travel

For the 300 s run, each row below uses a separate Hold denominator.
The network column removes the entire decision step. NoPulse removes
the pulse hypothesis and retains the other processing. These two
interventions answer different questions.

|Geology|Frequency (Hz)|Width (km)|Final skill|Network|NoPulse|Final at fixed steps|
|---|---|---:|---:|---:|---:|---:|
|DevitoIn|3–6|1.2|53.03|57.6|52.9|52.43|
|DevitoIn|3–6|2.0|38.33|29.3|28.5|37.27|
|DevitoIn|3–12|1.2|43.78|38.2|36.6|42.95|
|DevitoIn|3–12|2.0|9.89|−0.7|−0.5|10.39|
|DevitoOut|3–6|1.2|76.50|76.5|73.7|76.05|
|DevitoOut|3–6|2.0|43.77|48.5|47.5|43.03|
|DevitoOut|3–12|1.2|53.60|51.2|49.3|53.09|
|DevitoOut|3–12|2.0|−6.24|8.5|8.2|−7.77|

* The decision adds 6.18 skill points [2.46, 10.23] in DevitoIn
  and costs 5.77 [4.59, 6.68] in DevitoOut. Without the pulse
  hypothesis it loses 7.56 points in the first panel and gains 4.38
  in the second. In the wider, higher-band case, invoking the complete
  decision changes skill by +10.60 and −14.78. These data do not
  justify one fixed correction for each band or width.
* [Reversing target time](report/diagnostic.csv) in the packet alone
  lowers full-model skill by 4.37 points [3.06, 5.77] and 5.28
  [4.86, 5.76]. Removing the packet changes skill by −0.66 and +0.45.
  A directionally correct wave model can still receive excessive weight.
* The paired high-band by width interaction is −19.19 points
  [−24.94, −14.00] and −27.10 [−28.14, −26.00] versus Hold.
  On Penobscot the spatially constant mode improves by 42.11 points
  and the highest DCT bands lose 11.02. The corresponding figures for
  DevitoIn are +37.75 and +16.35. Model-type skills were 44.10 for F3,
  51.98 for Fault, 24.39 for GOM, 39.30 for SEAM and 11.64 for
  SaltCanopy. The bare network is especially weak on SEAM at +7.6.
  [Frequency contrasts](report/view.csv) and [mode risks](report/modes.csv).
* Only the filter's assumed endpoints have a support inequality.
  The worst numerical slack on these three panels is within 5e−9
  of zero on its negative side. On actual outcomes the joint sign
  is unfavorable around 35% of the time on each pressure panel and
  around 54% on Roll. On the highest Penobscot modes it is unfavorable
  about 81% of the time. An envelope over two candidate means cannot
  certify these realizations. [Endpoint checks](report/mechanism.csv).

### Convection and recovery

On Roll, horizontal planes score −1.30 and −1.37, vertical planes
+6.37 and +8.53. At fixed updates these are −1.19, −1.31, +6.63
and +8.20. Vertical minus horizontal gives +8.78 points [5.20, 12.32].
The extra plate information in a vertical view is a plausible explanation.
A causal conclusion about the plates would require a matched intervention.
The six chain-level aggregate gains versus Hold were 2.89, 1.02, 6.75,
1.29, 1.88 and 4.35 points. The high spatial band gains only 0.36.
Mean cosine is 0.17, with a positive dot product in about 64% of cases.

The isolated free-speed bridge outperforms a locked bridge by 3.10
points [1.41, 4.90]. Switching them in the complete output changes
skill by only −0.03 [−0.07, 0.02]. The thermal branch adds 0.15
[0.04, 0.25]. Removing both secant penalties costs 0.85 [0.21, 1.57]
on Roll. The same paired loss does not show a clear acoustic benefit.
Dropping the link improves all three new panels in point estimate.
Increasing parameters from 3.46 to 5.91 million changes the skill by
at most 0.17 on each. The matched-steps result and the mixed effects
of the removals argue against a simple shortage of steps as the
whole explanation. A longer run could still help. [Ablations](report/ablate.csv).

|Panel|Actual strict gain fraction|Mean predicted|Brier|ECE|AUROC|Skill of top quarter|
|---|---:|---:|---:|---:|---:|---:|
|DevitoIn|0.841|0.882|0.120|0.045|0.756|57.61|
|DevitoOut|0.831|0.927|0.125|0.134|0.939|74.52|
|Roll|0.565|0.763|0.283|0.198|0.558|8.05|

The Roll scorer is worse than constant 0.5 on Brier risk (0.25).
High AUROC on Penobscot coexists with substantial overconfidence.
A retrospective selector with access to the true change could attain
about 48.22, 48.63 and 14.89 skill on these panels. This oracle includes
zero change among its choices. It measures an opportunity under perfect
selection and is ineligible for ranking. For new experiments, test a
conditional risk difference against the strongest reference and against
zero, and separate wrong-direction errors from excessive step length.
Keep all cases when reporting population risk.
[Calibration](report/calibration.csv) · [Selection](report/retained.csv) ·
[Oracle](report/oracle.csv) · [Routes](report/routes.csv)

## Cost, checks and reproducibility

* The 320 fits used 27.14 A800-hours summed over workers, with 98.83%
  sample-weighted GPU utilization during the training monitor and a peak
  sampled memory of 31,687 MiB. One trajectory supplies both endpoints.
  Mean timed steps were 53,184 for Wave, 75,904 for Direct, 61,056 for
  WideDirect, 62,976 for Free and 24,320 for Attention. Wave's fixed
  endpoint averaged 185.19 seconds. The shared augmentation averaged
  1.33 seconds. [Timing](commitment/timing.csv) · [Telemetry](commitment/telemetry.csv).
* Median shared setup, source inference and query inference were
  5.006, 3.610 and 0.643 seconds. Charge those to each standalone
  H29 reader. Wave also averaged 0.549 seconds to fit and calibrate,
  0.113 for prediction and 0.009 for adjustment over the three
  encodings. Strong.SymWide needed 0.025 seconds for its prediction
  call without the H29 bank. Training budgets do not equalize deployment
  or FLOPs. [Work log](commitment/times.csv) · [Shared costs](commitment/shared.csv).
* Full-precision layout and isolation checks passed. Mixed-layout TF32
  checks can disagree. No TF32 discrepancies were observed when keeping
  memory layout fixed. Export used TF32 disabled. The largest measured
  relative isolation discrepancy of the shared readers was 1.07e−5.
  The largest nominee discrepancy divided by Hold after undoing a unit
  change was below 3.50e−6. [Probes](commitment/probes.csv) ·
  [Unit stress](report/units.csv).
* The [commitment](https://github.com/Quan05-TP/CoRe-NO/commit/684bc7a)
  covers 2,739 forecast files and 2,736 paired receipts. It preceded the
  target release. The independent workstation check accepted 60,528
  comparisons, 1,566 envelope rows and 216 decision rows. Bootstrap
  draws were calculated on the storage host. The check verifies point
  estimates, selection, intervals for consistency and seed counts from
  returned summaries. It does not independently recreate the draws.
