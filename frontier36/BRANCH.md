# When a posterior update disappears

[Joint alternatives](branch.py) · [Scores](../relay35/development/branch/scores.csv) ·
[H30](../relay35/development/branch/replay30.csv) ·
[Phase](../relay35/development/branch/phase.csv) ·
[Clock](../relay35/development/branch/clocks.csv) ·
[Mass diagnostics](collapse.csv) · [Decision diagnostics](decision_branch.csv)

We observed the outcomes of both historical studies. This is a
mechanistic pilot using 24 fits on a laptop. Same seed, same draws at
8,192 training updates, same 40-second alternative clock. Predictions
are from simulation training only. Replayed labels are used in the
reported diagnostics and subsequent design. There are 23 distinct
recipes at most, as BranchExtra duplicates BranchMix. It gives the
same fixed-step scores. Do not treat them as independent votes.

## How much do eight observations help?

Within each fit, hide eight inner-edge values at the last measured
frame. The previous readings of these sites are still present. Predict
a baseline field solely from the other 67 values, then use the 8
readings. Skill equals 100 times one minus the ratio of mean spatial
RMSE to that of predicting no change. The difference **within a fit**
is interpretable as a change in deployed skill, conditional on how
well the model learned to use its early head. A separate fit without
those values can also specialize its representation.

For Branch the update to the early field uses a mixture on paired
future and measured responses. The proposed amplitudes generate both
sides through one rotating basis. The score of each predicted exterior
difference is evaluated using a triangular Gaussian density. An
approximate median over the conditional modes predicts the interior.
BranchFree fits an unrestricted synthesis instead. BranchDirect feeds
the measured innovation to an unrestricted residual head. It has
additional parameters. The residual can also change the baseline
without using these eight readings, so its gain over the early head
does not identify a pure measurement effect.

|Within-model gain, percentage points|Branch|BranchFree|BranchDirect|
|---|---:|---:|---:|
|H29 Devito In|.0100|3.005|3.491|
|H29 Devito Out|.0009|2.051|15.268|
|H29 horizontal roll|.0002|.032|−.053|
|H29 vertical roll|−.0003|.763|4.836|
|H30 Devito|.00004|4.054|2.473|
|H30 Mantle2|−.163|−.255|−2.157|
|H30 AFiD|.004|−.636|−3.023|

These are [CPU replays](diagnose.py), FP32 and one CPU thread. The
estimated win AUROC can be misleading for a change of negligible
size. On Devito Out the Branch posterior divergence gives .721 AUROC
while the mean update norm is only .002% of the average truth norm.
Even a label-assisted oracle that applies each update only if it
helps gains less than .001 point there.

## Effective number of alternatives

Compute the reciprocal of the sum of squared probabilities for each
symmetry view. Average over views, then rows. The following uses
all 2,208 H29, 2,046 H30 and 80 rows per simulator condition for
50 conditions, including the [analytic shear](shear.py) checks.
See [estimator](collapse.py). This is a descriptive pooled statistic
and does not reweight by number of independent systems. Total
variation is half the L1 change in the weights.

|Fixed-step learner|Prior count|Posterior count|Mean largest prior|Total variation|
|---|---:|---:|---:|---:|
|Branch|1.00038|1.00011|.99984|.00036|
|BranchFree|4.733|3.626|.404|.231|
|BranchFlat|8.000|5.277|.125|.305|
|BranchReverse|1.00049|1.00009|.99978|.00056|
|BranchCoupled|1.00118|1.00018|.99951|.00102|

The model effectively selected a single state on average *before*
receiving the final readings. The fully trained mixture can abandon
its inference path while a direct prior head still predicts well.
This helps explain why reversing the query time of the mixture during
training changes the H29 Devito scores only from 44.35 and 48.81 to
44.58 and 48.99. Forcing an exactly uniform prior restores multiple
occupied states, yet scores 43.69 and 47.06. There is no monotone
relationship between effective count and decision quality.

The larger model BranchWide improves Devito Out to 53.06 at equal
steps but reaches only 34.03 at the 40-second endpoint, at 3,072
updates. Its parameter count is 7,072,360 versus 2,909,504 for
Branch. Capacity, step count and inference path all matter.

## Transfer checks

[Local calibration](risk.py) fits orthogonal spatial gains from
labeled simulations with no true query response. Its utility signal
is the actual decrease in spatial RMSE of the action. [Replay](riskdev.csv)
uses six longer fits, one other seed 3509749 and 16,384 updates.
Each source condition contributes 384 calibration rows. On H30
AFiD, Transport goes from −8.5% to −5.7% and TravelTrim from
−11.6% to −6.6% with Bands. Both are still worse than no change.
On the same AFiD windows, TravelTrim estimates .61 probability of
improving on no change, while only .28 do. On synthetic Plume0
the two numbers both round to .65. The nearby simulation distribution
can be badly miscalibrated on a novel physical system. The contamination
radius is relative to estimated source utility only.

[Conditional covariance](catalog.py) estimates means and spatial
contrasts separately from time differences. In [historical replays](catalogdev.csv)
the increment-only filter at multiplier .4 scores 9.4 on H29 Devito
Out versus 3.8 for the filter also using levels. It loses on H30
Mantle2 by 57.6% to no change. Eliminating the static profile alone
cannot explain or solve the transfer problem.

Reproduce the fit with `study.run(args, work35 / "branch",
models=branch.PILOT, expanded=True)` and use the reporting calls
in [Propagation](PROPAGATION.md). The combined tables use
[diagnose](diagnose.py), [collapse](collapse.py),
[risk_pilot](risk_pilot.py) and [catalog_pilot](catalog_pilot.py).
