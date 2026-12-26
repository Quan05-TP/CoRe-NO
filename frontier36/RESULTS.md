# What the exterior innovations did in H36

[Plan](DECISION.md) · [Complete tables](TABLES.md) · [Input commitment](commitment/archive.json)
· [Receipt](return.json) · [Scoring](SCORING.md) · [Startup repair](STARTUP.md)

**Chart.Margin fails the registered transfer test at both budgets.**
The positive result is conditional. On the two recurring pressure
archives and the simulated rooms a network contributes useful changes
beyond the same non-neural rule. On Smoke, tracer and buoyancy it
increases error. No replicated condition passes the two-budget test
against the strongest reader with the shared decision rule.

## Primary comparison

Each query sees the same 75 exterior readings. Estimate the signed
change between two future frames at the central 4 by 4 sites inside
a completely unmeasured 10 by 10 square. Transfer is the registered
weighted mean of risk divided by Hold, weighting Smoke by one half and
each of the two related TIDE configurations by one quarter. Hold
predicts no change. Gain is 100 times one minus the ratio of normalized
risks. Higher favors Chart.Margin. Brackets are pointwise paired 95%
percentile intervals. Refit seeds and physical clusters are resampled
jointly. Reselect the lowest risk per panel in each draw. Keep
correlated TIDE starts together as [specified](DECISION.md).

|Comparator|300 seconds|32,768 updates|Positive seeds at the two clocks|
|---|---:|---:|---:|
|Trace|25.63 [21.98, 29.59]|26.02 [22.33, 30.05]|8, 8|
|Hold|−4.77 [−6.17, −3.49]|−4.22 [−5.58, −3.00]|0, 0|
|FullAKR.Native|−4.49 [−5.88, −3.27]|−3.95 [−5.29, −2.78]|0, 0|
|Free.Margin|−1.35 [−2.27, −.50]|−.82 [−1.62, −.05]|0, 0|
|28 shared-rule readers|−1.50 [−2.66, −1.00]|−1.13 [−2.18, −.69]|0, 0|
|304 practical alternatives|−4.88 [−6.47, −3.75]|−4.33 [−5.87, −3.27]|0, 0|

[Every envelope](report/envelopes.csv) · [Paired gains](report/paired.csv)
· [Individual seeds](report/seed_envelopes.csv) · [Omissions](report/leave.csv)

At 300 seconds Trace has −40.87% skill against Hold. Even a single
common control beats the nominee. Cross.Margin, with 133,255
parameters, has −3.31% skill. Chart.Margin incurs 1.41% more error
than Cross.Margin. Hold wins the common practical
comparison. Choosing a winner per panel is not the reason for failure.
Omitting one cluster at a time keeps the primary practical gain
between −5.25% and −4.50%. With fixed updates it remains negative.
Interpreting H31 versus H36 as a reduction in the same error would be
invalid because the assessment cohorts and weights changed.

## Where the failure occurs

All following numbers use the 300-second checkpoint. These are
diagnostics of the frozen predictions, not other selection criteria.

* **Direct field.** The primary cohort has −12.78% direct skill.
  Direct error is 8.87% higher than the best direct reference
  per panel. The shared local action raises
  skill to −7.54%. The additional risk rule raises it to −4.77%.
  Free.Margin already reaches −3.37% without the neural field.
  A harder threshold gives −3.28%, still worse than zero.
* **Exterior innovation.** Under fixed weights, reading the newest eight
  observations instead of imputing them raises direct error by 1.82%
  [1.28, 2.39] on the primary cohort. Against the pre-reveal estimate
  it raises error by 1.98% [1.42, 2.60]. The measured innovation helps
  on the pressure summary and in simulated rooms, lowering error
  relative to imputation by .93% and 1.48%. Additional information
  cannot hurt an optimal rule allowed to ignore it. These tests show
  a failure of the *learned update*. They do not show that informative
  flow measurements are intrinsically harmful.
* **Distance.** In the native four-increment strip, skill changes
  from 10.94% to −5.61% on Smoke, 11.86% to −4.18% on tracer and
  13.54% to −6.55% on buoyancy from depth 1 to 5. Across all 48
  native readers even the highest depth-5 skill on each of these
  three is negative. The highest first-mode coherence on any of
  the three at that depth is about .10. The same network has 25.82%
  skill at depth 5 in Room. These strip metrics include earlier
  increments. They are distinct from the future change used for the
  main score. Nek makes this especially clear with +23.44% native
  depth-5 strip skill and −22.41% direct future skill.
* **Decision reliability.** On Smoke, the method moves in 90.9%
  of windows. Conditional on moving it predicts a 59.1% chance of
  improvement. Only 36.6% improve, and the active-only AUC is .389.
  On tracer and buoyancy the corresponding AUCs are .476 and .465.
  Keeping the half with highest stated chance gives −13.98%, −2.61%
  and −5.53% skill respectively. In Room it gives +53.59%.
  An AUC that includes exact abstentions can look much better.
* **Propagation.** Reversing temporal phase in the frozen Flight
  basis is harmful in Room and both pressure sets, helpful on average
  on the primary flow cohort. The latter gain of the original over
  the reversed version is −8.38% [−9.89, −6.97]. The pressure gain
  is +33.14% and the Room gain +37.04%. This is a controlled
  sensitivity result. No unique dynamics follow from a sign test.
* **Scale.** At widths 256, 128 and 64 the tracer skills are −.11%,
  −2.01% and −2.27%. Buoyancy gives −1.03%, −2.42% and −4.82%.
  Room gives 35.80% and 20.35% at strides 3 and 5, with March.Hard
  winning the pooled practical comparison at 34.79% versus 26.50%.
  On the single recorded MeshRIR room both strides yield negative
  skill. Star and CBL are also single runs. In Nek the five
  condition estimates range from −44.26% to +6.15%. None of these
  four panels justifies a population claim.

[Depth](report/depth.csv) · [Calibration](report/calibration.csv)
· [Strata](report/strata_pool.csv) · [Interventions](report/contrasts.csv)

## What remains useful

The wave and room comparisons support a learned direction with an
explicit unknown sign. They do not establish a shared flow response.
A more conservative scalar threshold cannot by itself provide a
missing spatial direction. A next test needs a way to distinguish
families that agree at the observed sites but imply different actions
at depth. Test this against Hold, Cross, March, Transport and
non-neural estimates, including the option of ignoring measurements.
H38 had already been fixed and started before this readout.

The 384 training paths took 32.514 summed fit hours. All 772 remote
files, ten local forecasts, 10,620 window identities and 11,067
dependent prediction entries were verified. The [combined
commitment](https://github.com/Quan05-TP/CoRe-NO/commit/fb09c0a)
preceded target scoring. A separate reconstruction from the cluster
error arrays reproduced all main point gains at both budgets.
Reported clocks match training, not end-to-end FLOPs.
See the [resource table](TABLES.md#resource-account). This is an
internal prospective test under common investigators. It does not
constitute independent replication by another team.
