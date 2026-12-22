# H16. Prospective replication of hidden propagation

The principal comparison is a single raw reader chosen by
[nominate.py](nominate.py) among Clock.Full, Evolution.Joint and
Packet.Full. Choose before evaluation, without any H15 or H16 held
outcome or H15 held score. No averaging across seeds at inference.
Report every architecture. A post hoc winner cannot replace the nominee.

## Selection

Each of the 17 development methods receives four seeds on both layouts
at 60 seconds per fit. The choice criterion in percentage points adds
three terms. Use weight 0.375 for gain against Hold on historical acoustic
development with FourHybrid. Use weight 0.375 for gain on Thermal1Now,
averaged equally across oldRB, oldDev and HeatingDev. The last 0.25 is
the mean relative improvement on numerical source validation over both
layouts. Choose the highest mean of four development seeds. Resolve exact
ties by candidate order above. The old six-source development experiment
does not enter the decision.

## Regimes and interventions

* **Both** uses eight numerical source panels, with source balance in
  minibatches. The two test systems come from different numerical codes
  and solvers. This regime is a same-family, different-code transfer.
* **Exclusion** fits on four convection sources for acoustic tests and
  four wave sources for thermal tests. Drop the missing family from
  learned filters, optimizer, validation, calibration and pilot training.
  Reuse the registered nominee. Prior development and geometry used
  knowledge of both classes. Analytic Trace and the analytic part of
  Adaptive retain both physical hypotheses. Exclusion tests a lack of
  matching *training trajectories*. It cannot show that no knowledge
  about the equation was used in method design.
* **Original** trains a balanced six-source model, dropping both the
  new lower-boundary heating source and the new interface source.
  The 75-reading layouts and external cases stay fixed. It has its
  own pilot. Also compare the complete and reduced source models at
  fixed layouts to remove that policy difference.

In every regime the same pilot chooses between two precommitted
retrospective reads of 59 additional scalars after 16 common scalars.
Fit the proxy and policy anew for each training pool and seed. Predict
the value of a real held design-set gain, scaled only by pilot size
and a common stabilized denominator. Do not condition on either candidate
at deployment. Compare selected risk to each fixed plan, a fair coin
in expectation, design-set choice and a non-deployable oracle. Inference
uses one case at a time with neither batch statistics nor target IDs.
The query digest is `a1d887663e6ba3bf9bef683b678010ece77d448bee5630e099f4f4afa7b0ed86`.

## Costs

See [blind_protocol.py](blind_protocol.py) for the complete registry.
Per seed there are 60 main, 56 exclusion and 24 original reader fits,
plus 8 proxy fits. Eight paired seeds give 1,120 readers and 64 proxies.
The training clock includes construction, empirical covariances, graph
setup and checkpoint validation. Each fit has a matched ceiling of
100 A800 seconds for main and original, 66 s for exclusion and 48 s for
a shared design proxy. Validation must finish within that clock to be
eligible. The separate 2,048 update comparison uses the same AdamW
schedule up to the checkpoint, with batch 384. No claim of equal cost
for all development sweeps or equal FLOPs per step. Measure the common
pilot, supplementary calibration, per-method inference and analytic
computation separately. Analytic estimators have no gradient training.
Report elapsed time of the last attempted step or snapshot even when it
exceeds the ceiling. No models are pooled after seeing outcomes.

Each reader gets the same calibration on up to 49,152 disjoint simulated
cases with a 22 s cap. Main forecasts do not use the calibration.
Individually evaluate gating by predicted sign probability, expected
relative squared margin and predicted trajectory loss difference. Each
variant keeps all cases in its risk. Separately evaluate soft adjustment.
A positive transfer result requires more than a within-source validation
gain, correct in-sample station prediction or reduced test RMSE after
label-dependent choices.

## Metrics

The common endpoint is trajectory-mean 16-pixel RMSE of the signed change
between the next two frames, averaged over eight seeds. The held central
10 by 10 square is masked at all times. Identities are described in
[README](README.md). Do not reuse historical or H15 test answers. Publish
the prediction digest before using H16 answers. Acoustic trajectories are
stratified by geometry, 400 per geometry. Thermal inference covers 200
different drivers at one conductive initialization. Resample the driver
as the independent unit. Report the two geometries separately and
condition on heating magnitude as a secondary diagnostic. Never count
repeated cells or seeds as additional held trajectories.

Report gain in percent as 100 times one minus the risk ratio. Compare
against the minimum mean risk of all other same-observation readers,
including the 12 analytic competitors. Repeat with all other fixed
layouts allowed, with only conventional baselines, at exactly 2,048
updates and with calibration. Reselect the competing reader after each
paired bootstrap draw. Use 10,000 draws over trajectories with and
without joint resampling of the eight training seeds. Use the same seed
draws across systems. A stable win requires winning under each seed,
positive 2.5th percentiles and positive equal-system gain. The same-read
and broader fixed-layout comparisons must both pass for an overall best
claim. Exclusion requires its own success for a family-transfer claim.
Confidence intervals describe empirical competition with the tested
library. They do not correct for all previous iterations of research.

Measure phase coherence of the spatial increment, weighted phase error,
and transfer gain in the mean, coarse, middle and finest DCT bands.
Single-step phase coherence alone cannot identify a dispersion relation.
For the same actual forecasts evaluate modal Brier score, rank AUC,
calibration error and realized gains under the learned decisions.
Disentangle pretext station interpolation from extrapolation to depth.
Exact uniqueness is ruled out in a class of admissible models by the
[H15 witness](../h15/uniqueness.py).
