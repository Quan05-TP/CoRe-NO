# H30 failed on four out-of-family thermal tests

**No stable wins on any of the eight panels.** The prespecified
Escape.DynamicCouple.raw lost on every seed to the per-panel practical
envelope at both clocks. On the main average it also lost to a single
fixed comparator, Escape.NoNet.adjusted. A physics term carries most
of the Devito improvement. The estimated benefit of an update is
badly miscalibrated on convection.

[Protocol](DECISION.md) · [Data](RESERVE.md) · [GeoSim](MANTLE.md)
· [Sealed outputs](commitment/all_predictions30.json) · [Returned
archive](return.json) · [Reproduction](SCORING.md) · [Checker](proof.py)

## Primary test

Each model receives 75 exterior observations through time zero. Every
location inside the ten by ten square is hidden. Predict the signed
change between +1 and +2 on the four by four center. Compute spatial
RMSE for each window and average over windows and eight seeds. Skill
is 100 times one minus that risk divided by the zero-increment risk.
Excess is 100 times the ratio of nominee to best practical competitor
risk minus 100. Positive excess means higher error. The brackets show
pointwise 95% paired percentile intervals with seed and cluster
resampling and reselection of the opponent on each of 10,000 draws.
The comparator name column omits Escape unless another family is used.

|Panel|Windows|Skill at 300 s|Best practical control at 300 s|Control skill|Excess % at 300 s|Excess % at 32,768 steps|
|---|---:|---:|---|---:|---:|---:|
|Wave-Layer|384|34.49|SymWide.network|35.59|1.71 [0.92, 3.19]|0.48|
|Wave-Gauss|384|37.26|SymWide.network|41.77|7.75 [5.79, 10.25]|5.92|
|Periodic|528|54.94|Anchor.raw|54.99|0.10 [0.00, 0.35]|0.09|
|Devito|328|45.83|ControlWide.raw|46.01|0.32 [0.18, 0.73]|0.21|
|Mantle1|108|−20.26|Response.NoStatic.raw|12.19|36.95 [25.59, 53.34]|38.18|
|Mantle2|225|−37.81|Hold|0|37.81 [10.29, 68.21]|36.72|
|AFiD|25|−21.12|Hold|0|21.12 [19.36, 23.29]|20.79|
|Cube|64|−35.30|Inverse.ControlWide.network|4.25|41.31 [39.39, 42.98]|41.67|
|Main mean|750|−3.80|per panel|18.07|26.70 [20.70, 33.59]|26.65|
|Without singletons|661|8.40|per panel|26.05|23.87 [13.99, 35.34]|23.77|
|Recurring mean|1,296|42.23|per panel|44.12|3.37 [2.68, 4.46]|2.29|

[Per-panel comparisons](report/comparisons.csv) · [Decision
table](report/decision.csv) · [Envelopes](report/envelopes.csv)
· [Seed risks](report/seeds.csv) · [Errors](report/risk.csv)

The main average gives one third to Devito, one third to the two
geodynamic groups, one third to the two Rayleigh–Bénard runs. The
second mean gives half to Devito and half to geodynamics. The last
mean gives equal weight to the first three panels. The two thermal
runs AFiD and Cube have one realization each. Their intervals
describe sensitivity to seeds for those cases. Devito groups all eight
views per geology. The two Mantle sets share a solver and have 12 and
25 runs, with nine related windows per run. No inference across the
history of repeated research choices is implied.

* Against the single best fixed practical alternative the excess is
  11.06% [6.25, 16.26] at 300 s and 10.78% [6.00, 15.78] at fixed
  steps. Both have zero wins across seeds. The same comparison to
  NoNet.raw gives 10.21% and 9.93% excess. NoNet removes the learned
  contribution to the raw field while keeping source costs and
  auxiliary information, including possible neural calibration.
* The narrower matched-refit envelope leaves 22.74% and 22.31%
  excess. Applying the shared decision stage to the direct refits
  and including NoNet gives 14.50% and 14.48% excess. Against bare
  direct refits the figures are 11.17% and 10.05%. Against every
  alternative, even members of the new family, they reach 28.25%
  and 28.58%. Failures persist at either training budget.
* Compared to Hold the point estimate of 3.80% excess at 300 s has
  interval [−2.19, 10.02]. Compared to Trace, risk falls 29.33%
  [21.86, 37.89] on the main mean. At fixed steps it falls 29.51%.
  These gains against Trace hold on all eight seeds. At 300 s the
  nominee beats Trace on five panels and loses on Mantle2, AFiD
  and Cube. Its 85.89% advantage over FullAKR is dominated by
  FullAKR's extreme normalized error on the Mantle panels.

## Attribution

[Route diagnostics](report/routes.csv) · [Path weights](report/paths.csv)
· [Candidate errors](report/oracle.csv) · [Training contrasts](report/ablate.csv)
· [Paired margin errors](report/gaps.csv) · [Unit shifts](report/units.csv)

At 300 s the table separates the bare network, omission of the
neural field term, omission of drift, the deployed answer and two
uses of outcomes for diagnosis. Hindsight picks a response per
window from the candidate list including zero. Projection uses the
true center to choose arbitrary linear coefficients in the candidate
span. These last two columns are unavailable at prediction. Neither
measures what a deployable method can infer.

|Panel|Network|NoNet|NoDrift|Primary|Hindsight|Projection|
|---|---:|---:|---:|---:|---:|---:|
|Devito|28.83|45.62|45.74|45.83|57.91|87.29|
|Mantle1|0.74|−21.92|2.54|−20.26|14.92|63.61|
|Mantle2|−55.18|−6.96|−34.75|−37.81|15.12|63.25|
|AFiD|−42.83|−2.78|−28.18|−21.12|4.47|57.28|
|Cube|−107.82|−24.70|−74.09|−35.30|12.35|81.23|

* **Travel direction matters in Devito.** The wave path receives
  .985 average weight. Reversing continuation takes skill to −5.42,
  removing physical directions leaves 28.85, and retaining the
  earlier path without refinement gives 37.52. A Ricker variant
  reaches 47.40 in the unrestricted pool. Under high frequency the
  score drops from 51.77 to 30.25 when the aperture increases. At
  low frequency it falls from 56.72 to 46.44. These are correlated
  views, with extra difficulty over a larger gap.
* **The preferred action changes across media.** Removing drift
  helps Mantle1 but hurts Cube. On Mantle1 the mean directional cosine
  is −.187. Early, middle and late skills are −48.70, −11.29 and
  −4.30. Mantle2 changes from +.09 to −27.93 and −155.12. Late
  Mantle2 predicts 2.06 times the actual mean increment magnitude.
  AFiD improves from −28.49 to −19.64 and −13.46 with longer stride.
  Cube XZ and XY give −54.87 and −23.40. The matched bare ControlWide
  reaches +3.14 in Cube. Increasing the capacity of the shared
  decision rule could still harm transfer.
* **Direction and scale both fail.** Mean directional cosines of
  −.070 on AFiD and −.047 on Cube coexist with amplitude ratios
  .504 and .741. A scalar enlargement will preserve these wrong
  directions. Even perfect retrospective candidate choice gives
  only 4.47 skill on AFiD, despite a 57.28 projection score on
  about 8.7 of 16 dimensions. Fitting coefficients to targets is
  a very weak test of identifiable propagation.
* **Changing the instrument matters.** Adding .5 to every reading
  drops Wave-Layer from 34.49 to −5.68 and Wave-Gauss from 37.26
  to −4.24 without changing the physical target. Scaling by .1 and
  adding .21 gives 9.64 and 9.83 after undoing the scale on output.
  Native level information is not a portable system identifier.

### Expected benefit and real outcomes

[Classification](report/calibration.csv) · [Selection](report/retained.csv)
· [Quartiles](report/frontier.csv) · [Units of resampling](report/groups.csv)

The event is beating the no-change answer. The last column measures
skill over no change among the most confident half. The calibrated
probability refers to the chance estimator. AUROC is averaged over
seeds. All values below use native measurements and the time endpoint.

|Panel|Predicted|Actual|Brier|AUROC|Top half skill|
|---|---:|---:|---:|---:|---:|
|Wave-Layer|.853|.849|.123|.688|43.29|
|Wave-Gauss|.845|.847|.123|.691|41.92|
|Periodic|.866|.936|.062|.738|62.48|
|Devito|.790|.756|.163|.768|53.73|
|Mantle1|.660|.215|.372|.486|−37.54|
|Mantle2|.535|.296|.270|.557|−55.20|
|AFiD|.673|.195|.421|.388|−28.18|
|Cube|.691|.270|.387|.470|−69.76|

No panel has appreciable abstention. The estimated lower margin
on AFiD is +.000573 in raw RMSE units, whereas realized benefit is
−.001145. On Cube these are +.000631 and −.000804. The optimization
gaps on the same scale are about .000004 and .000009. Bias intervals
exclude zero on both Mantle sets and the two individual thermal
runs. The source law does not transfer at the presumed tolerance.
Optimizing that law more accurately cannot close a gap this large.
A different hypothesis is needed for unknown hidden states.

## Costs and provenance

The [identity records](commitment/identity.csv) cover 48 designs times
eight seeds, 384 fits, 32.50 GPU hours. During training the weighted
mean recorded utilization was 99.51% and peak reported memory was
28,605 MiB. The 5,688,774-parameter nominee averaged 45,440 steps in
298.17 seconds and 215.09 seconds for 32,768 steps. Using the entire
shared setup and calibration plus reader costs adds 68.24 seconds,
and shared queries plus prediction and adjustment add 9.22 seconds
per nominee at the timed endpoint, for the three unit conventions
together. The head-to-head clocks cover optimization. They do not
equalize all preprocessing and inference work.
[Time](commitment/timing.csv) · [Deployment](commitment/shared.csv) ·
[Telemetry](commitment/telemetry.csv)

The prediction manifest was published in commit 945dd26 before
answer release. Separate local verification checked the bundle and
all 118,272 comparison rows, 1,890 envelopes and 264 decisions.
The checker verifies paired risks, seed-level wins and bookkeeping.
Recomputing the bootstrap from raw prediction arrays would additionally
require the retained cluster archives. This protocol does not isolate
every interaction or establish generalization to a new law on a
single simulation.
