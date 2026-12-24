# External transfer outcome

The [registered decision](DECISION.md) failed. End had **zero strict
stable wins on five panels**. The best single global comparator Stacked
had skill 51.075%, Center 50.984% and End 50.949%. Changing which model
we nominate after these scores would invalidate the test.

The [prediction commitment](PREDICTIONS_SHA256.txt) precedes access to
answers. [Receipt](results/main/seal.json), [setup](results/main/setup.json),
[block statistics](results/main/blocks.npz), [risks](results/main/risk.csv),
[seeds](results/main/seeds.csv) and [contrasts](results/main/test.csv)
cover 4,990 windows, 1,411 clusters and eight paired fits. This is a test
of new trajectories in known benchmark and simulation families.
There are three family weights, five archive panels, and no independent
replication of the thermal preparation. One method sees 75 distinct
external scalar samples and predicts 16 interior changes from +1 to +2.
No additional interior data are used.

## Relative to zero change and the matched competitors

Larger skill is better. Difference in points equals primary skill less
the maximum competitor skill. Intervals resample the paired seeds and
blocks with re-selection as registered.

|Panel|End|Rank of 71|Best rival|Best|Difference [95%]|
|---|---:|---:|---|---:|---:|
|Wave-Layer|33.126|38|AKRmix|34.146|−1.021 [−1.730, −0.448]|
|Wave-Gauss|29.946|14|Reversed|30.472|−0.525 [−1.216, −0.303]|
|DampedVal|99.99997|1 tied|49 others|99.99997|0 [0, 0]|
|Extreme|99.99998|1 tied|51 others|99.99998|0 [0, 0]|
|Dedalus|21.311|7|Change|21.523|−0.212 [−0.254, −0.170]|
|Family mean|50.949|26¹|panel envelope|51.277|−0.328 [−0.508, −0.239]|

¹ Rank among the 71 individual global models. A panel envelope is an
oracle evaluation reference. End loses 0.674% in relative risk against
it and 0.257% against the best single model. Versus Center its gap is
−0.034 points [−0.162, 0.094]. The repeated exact ties come from shared
numerical inversion with extremely low residuals. DampedVal and Extreme
mean absolute errors are 2.66e−8 and 2.72e−8. These indicate successful
matching of the solver prior. They give no discrimination between
learned refinements.

* The conventional group has different physical priors and cost.
  Against the strongest of these per panel, relative reduction was
  47.764% overall, 27.50% and 21.12% on the two variable wave panels
  and 21.21% on heat. Against Trace alone it was 55.04% overall.
  The two near-exact panels contribute substantially to the average.
* Re-selecting a minimum in each bootstrap sample rewards variability
  even for tied candidates. The intervals for the envelope are not
  pairwise significance tests. [Additional contrasts](results/main/fixed.csv)
  freeze each pair separately. Within each metric take the 95th percentile
  of the maximum absolute centered bootstrap discrepancy divided by
  its bootstrap standard deviation, excluding constant contrasts.
  The resulting approximate simultaneous intervals are exploratory.
  The gaps to AKRmix on Layer and Reversed on Gauss have simultaneous
  intervals [−2.24, 0.20] and [−1.64, 0.59]. Neither clearly separates.
  In heat Change beats End by 0.212 [0.134, 0.290] points while End
  beats Center by only 0.067 [0.008, 0.126].
* Every matched method is charged for executing the entire common
  bank of outputs once, including discarded columns. Individual
  deployment cost may be much less. [CPU charge](results/main/timings.csv)
  averaged 7,680 fit and 2,193 evaluation seconds on Long, 7,746 and
  2,607 on Short, per replicate including the shared computations.
  These are accounting costs for potential arrays, not independent
  wall times, GPU timings or a measurement of a mixed policy in isolation.

## Which mechanism survived?

The [route table](results/main/routes.csv) and [layout comparisons](results/main/policy.csv)
show that Level used Long on both variable wave panels and Short on
every Dedalus window. The primary macro gains over neutral, always long
and always short were 0.63 [0.18, 1.11], 1.00 [0.83, 1.17] and 1.94
[0.98, 2.85] points. This matters practically. Classification from an
absolute temperature level can account for part of this gain. These
numbers cannot establish autonomous learning of unknown physics.

**Phase.** [Path diagnostics](results/main/phase.csv) apply to the
simulated strips. Their skill is a different measurement from the
central task. At depth five on Layer, the ensemble has 31.12 points
compared with −53.25 for a single path. The corresponding Gauss numbers
are 16.40 and −27.29. Near-to-far relative alignment increases from .544
to .760 and from .409 to .592. Averaging can remove distractors without
identifying any unique ray. In the central task End beats Terminal on
Gauss by 1.64 [0.49, 2.78] points with simultaneous intervals. Neither
NoDelay nor NoPhase is consistently worse on both wave panels. Reversed
itself leads on Gauss. A unique direction-of-travel explanation fails.

**Scale and compute.** For the thermal ensemble at depth five, low
and high bands have 27.71 and 23.38 points of phase skill, with
relative alignment .771 and .658. End reaches 20.11 to 22.63 points
across [archive parts](results/main/thermal.csv), but 11.81 to 45.83
by cutoff. Strong drift across simulation ages persists. In the
[paired training ledger](results/main/epochs.csv) timed checkpoints
are later than the 6,144-step checkpoints. All seven improve on
Dedalus under the longer training rule, by 1.23 to 2.11 points.
The [fixed pairs](analysis_fixed.py) show Incoming ahead of
Independent by 0.979 [0.293, 1.665] at equal updates but by only
0.344 [−0.548, 1.236] with the same time budget. At equal time none
of the six contrasts against Independent resolves simultaneously.

**Decision quality.** The [event](SHARING.md) is success of the
frozen Center against zero change. The probability forecaster
JointProjection has macro Brier .09570, worse than the single Analog
reader .09003 by .00567 [simultaneous .00172, .00962]. The empirical
envelope is .08971. Even Rate beats the nominated score on macro
Brier. The four-sector counterpart beats Rate but loses to Static.
Constant success on the homogeneous routes gives no AUROC.

|Panel|Success|Forecast|AUROC|Analog AUROC|
|---|---:|---:|---:|---:|
|Layer|.846|.747|.622|.695|
|Gauss|.846|.742|.640|.654|
|Dedalus|.819|.764|.588|.629|

See [calibration](results/main/calibration.csv), [bins](results/main/bins.csv)
and [selection](results/main/select.csv). Confidence can rank easier
instances, yet the Level policy has no evidence of a uniquely
identifiable full state. Independent [population perturbations](CONTROLLED_RESULT.md)
also exposed failure of signed response prediction under an early
pulse. Further tests need to distinguish sensitivity to a small
physical change from accuracy of the unperturbed field.

## Replaying the statistics

From the repository root, copy results/main to a new directory or run
in place. The first command recomputes the decision and all paired
re-selection intervals. The second runs the additional fixed-pair
analysis. Discrepancies at final floating digits may depend on BLAS.

~~~sh
python -Bm transfer24.analysis_risk transfer24/results/main
python -Bm transfer24.analysis_fixed transfer24/results/main
~~~

The [paired names](judgment.py) have **different meanings** across
routes. For example, NoPhase, NoDelay and Terminal use Reflected, Steps
and PilotOnly respectively on heat. Control8, Control20, Control80,
Anchor, Stack, All and Spatial use Independent, Standing, Incoming,
Outgoing, Symmetric, Scrambled and Backward. Their fixed-update
counterparts carry the Fixed prefix.
