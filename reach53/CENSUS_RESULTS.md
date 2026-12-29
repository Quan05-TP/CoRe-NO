# Census results on trajectory-disjoint data

[Protocol](CENSUS.md) · [Reader and policy](CENSUS_METHOD.md) · [Source history](LINEAGE.md) · [Reproduction](CENSUS_RUN.md) · [Result files](report/census/) · [Verdict](report/census/decision.json)

**Cohort eligible. Joint test failed.** With gap 14 and Reserve purchases, Census has the smallest three-family point estimate among 46 shared readers at both budgets. It is effectively tied with a restricted version of itself. It loses to the best reader chosen separately for each panel. The measurement policy also fails. This evidence does not support optimal recovery, generalization to arbitrary new equations or a universal acquisition strategy.

## Scope

568 records, 16,125 windows at each distance. The evaluation includes 299 pressure trajectories across three acoustic geometries, 160 smoke trajectories, 48 controlled thermal runs and 61 stress segments. For resampling use the original acoustic episodes, 20 smoke files, 24 thermal parameter pairs and two viscoelastic series. The last two series belong to a different system and enter a descriptive sensitivity only. The thermal solver family is represented in training. Public file labels such as train describe the upstream split. These examples never enter this study's fitting or policy targets. History checks are relative to the available ledgers.

The task is to reconstruct the **last signed change** on a 4 by 4 interior patch from 75 exterior values. Each reader receives the same purchased packet. The primary error sums norms of spatially centered residuals and divides by the corresponding sum for a flat prediction, within panel and seed. Smaller is better. A score of one gives no aggregate improvement over zero change. This ratio is distinct from percent gains against another predictor. Equal family weight gives each acoustic geometry 1/9, smoke 1/3 and thermal 1/3. The full-field error is tested separately.

## How a top mean can coexist with six losses

These are the comparisons on identical Reserve purchases. Each cell gives the Census error, rank out of 46, and best alternative. The budgets count time or updates on one training path. The eight paired training seeds use a shared ordering.

| Panel | 78 A800 seconds | 16,384 updates |
| --- | --- | --- |
| Scatter | 0.946913 · 17 · SelfScale | 0.948779 · 13 · SelfScale |
| Maze | 1.000486 · 3 · Zero | 1.000131 · 3 · PilotScale |
| Jump | 0.920432 · 17 · SelfScale | 0.926069 · 20 · SelfScale |
| Plume | 0.996249 · 10 · Adaptive | 0.995666 · 12 · SignedBranch |
| Rolls | 0.921142 · 6 · SignedMLP | 0.930333 · 3 · Uncorrected |
| Elastic, descriptive | 0.461510 · 25 · SelfScale | 0.482498 · 22 · SelfScale |
| Primary macro | 0.957778 · 1 · Coupled | 0.961442 · 1 · Coupled |
| Public primary | 0.976097 · 7 · Chord | 0.976996 · 2 · PilotScale |
| Four families | 0.833711 · 19 · SelfScale | 0.841706 · 21 · SelfScale |
| Primary families, all gaps | 0.809549 · 10 · SelfScale | 0.815522 · 4 · SelfScale |

[All shared results](report/census/shared.csv) · [Time panel scores](report/census/time/gap14/scores.csv) · [Update panel scores](report/census/fixed/gap14/scores.csv)

The first rank is for a single reader shared across panels. The registered envelope can use different readers in different panels and is reselected in each resample. It is a stringent comparator and has access to the scoring groups when choosing the reference. It is not one deployable model. Both comparisons are informative. At the primary distance no panel shows first place for Census under either budget. On Elastic, the relative deficits to SelfScale are 18.97% and 19.82%. Excluding that stress panel from the primary endpoint was specified in advance. Including it changes the ranking sharply.

## Relative improvements

Positive means lower centered error. Brackets show paired 95% percentile intervals using 10,000 resamples of clusters and seeds. Columns refer to identical purchased inputs. Reported changes are **percent**, not percentage points of the spatial ratio. Individual comparators and diagnostics are descriptive and unadjusted for multiple testing.

| Comparator | Seconds | Updates |
| --- | ---: | ---: |
| Trace | +4.862 [3.832, 6.190] | +4.364 [3.452, 5.552] |
| TraceJ0 | +4.740 [3.740, 6.030] | +4.240 [3.357, 5.385] |
| AKR | +3.310 [2.761, 3.958] | +2.907 [2.439, 3.450] |
| DeepONet | +0.831 [0.631, 1.062] | +0.754 [0.548, 0.989] |
| Best per panel in ExternalAndKernel | +0.615 [0.410, 0.839] | +0.623 [0.406, 0.843] |
| SignedMLP | +0.017 [−0.158, 0.198] | +0.128 [−0.004, 0.261] |
| Coupled | +0.0015 [−0.0240, 0.0264] | +0.0022 [−0.0156, 0.0195] |
| All 45 alternatives, Reserve | −0.310 [−0.549, −0.215] | −0.171 [−0.310, −0.128] |
| All 45 alternatives, Even | −0.334 [−0.583, −0.220] | −0.169 [−0.315, −0.125] |

[Time comparisons](report/census/time/gap14/comparisons.csv) · [Update comparisons](report/census/fixed/gap14/comparisons.csv)

The external and kernel group includes DeepONet, Senseiver, Position, SHRED, Trace, TraceJ0, AKR, Kriging, LawMean, Adaptive and Zero. These are implementations under this sparse input protocol. A gain does not establish superiority over all full-grid or published versions. On the two public primary families alone, the time-budget advantage over this group is only 0.082% [−0.054, 0.200]. The controlled thermal task matters.

The four [supplementary spatial readers](CENSUS_CONTROLS.md) extend the common pool to 50. None overtakes the primary macro at gap 14. Against the best of the four by panel, the gain is 2.539% [2.075, 3.017] and 2.314% [1.868, 2.681]. The four include two sparse-input FNO implementations and two graph readers. These secondary contrasts cannot overturn the failed primary gate. See [time](report/census/supplement/time/gap14/comparisons.csv) and [updates](report/census/supplement/fixed/gap14/comparisons.csv).


## Why the mechanism falls short

The [paired decomposition](report/census/audit/scores.csv) uses interior truth only after sealing forecasts. On each test window the model supplies a low-frequency direction, the remaining direction and a nonnegative grid of gains. Project the answer first onto the signed span, then the positive cone, then the finite grid. Average differences of **norms** with exactly the primary normalizer. The following terms sum to observed error up to rounding.

| Source of error | Seconds | Updates |
| --- | ---: | ---: |
| Residual outside both predicted directions | 0.674410 | 0.677021 |
| Restricting the signs | 0.101148 | 0.102001 |
| Restricting the gains to a grid | 0.126369 | 0.132160 |
| Selecting a grid point without the answer | 0.055851 | 0.050260 |
| Actual | 0.957778 | 0.961442 |

Even the hindsight-optimal choice only reduces this loss by 0.05585 or 0.05026 with these directions and this grid. A hindsight grid with separate gains buys only 0.00381 or 0.00337 over a tied gain. Part of the large projection residual can be genuine ambiguity. Optimizing the final threshold cannot rotate the available span. These facts motivate a new directional model, but do not prove it can identify a missing physical state.

* **Input evidence matters.** Relative to NoEvidence the gains are 0.326% [0.240, 0.430] and 0.269% [0.180, 0.371], both 8/8. Against Uncorrected they shrink to 0.060% [0.007, 0.120] and 0.050% [−0.002, 0.108]. Against Coupled the seed wins are only 5/8 and 4/8.
* **Spacing matters.** At pitches 1, 3 and 6, time-budget Scatter goes from 0.7825 to 0.9987 to 1.0003. Jump goes from 0.6617 to 0.9936 to 1.0001. Their directional cosines fall from 0.586 and 0.707 to −0.015 and 0.029. A gap in grid coordinates is not a fixed distance in physical units. The wider spacing loses directional information. This is an observation, not a controlled identification of the cause. [Geometry](report/census/geometry.csv)
* **Recoverability is system dependent.** Reserve's lowest-risk quarter yields 0.725 on Scatter, 1.0002 on Maze, 0.614 on Jump, 0.985 on Plume, 0.830 on Rolls and 0.195 on Elastic under the time budget. Maze has risk rank correlations of −0.059 and −0.081. Census chooses zero spatial change for 89.3% of Maze windows at this distance in the time comparison. It still falls slightly behind Zero. These summaries cannot certify that a particular instance is identifiable. [Coverage](report/census/coverage.csv) · [Grid usage](report/census/audit/span.csv)

## Does Reserve buy better observations?

Hold Census fixed. Reserve ranks 22/37 by time and 19/37 by updates among shared policies, excluding hindsight. It loses to the panel-specific policy envelope by 0.390% [−0.827, −0.150 for the signed gain] and 0.243% [−0.624, −0.105], with 0/8 wins on each. Its gains over Even are 0.022% and 0.005%, each 4/8. Neither interval excludes zero.

[Decision audit](report/census/audit/values.csv). The following changes are absolute differences on the relative-error scale. Positive favors the chosen design.

| Difference | Seconds | Updates |
| --- | ---: | ---: |
| Matched frequencies minus Reserve | 0.000130 [−0.000346, 0.000648] | 0.000026 [−0.000527, 0.000507] |
| Even minus matched frequencies | 0.000081 | 0.000021 |
| Even minus Reserve | 0.000210 | 0.000047 |
| Even minus answer-informed choice | 0.058113 | 0.050115 |

The last row measures benefit from knowing which measurement would work after seeing the hidden answer. It is not a realizable controller. Tiny conditional matching effects and substantial hindsight room can coexist. One must demonstrate predictive value of the pilot, rather than treating large differences across possible outcomes as evidence for a successful policy.

## Evidence trail

The [split](report/census/proof/manifest.json), [orders](report/census/proof/locked.json), [forecasts](report/census/proof/sealed.json), [costs](report/census/proof/costs.csv) and [supplement](report/census/proof/supplement.json) identify the exact artifacts. The procedure is internally staged, with no independent curator. The 3,156 original forecast sets and 384 additional sets are kept separately. The deployment and reruns are documented in the [run record](CENSUS_RUN.md). For the post-seal decision audit, two arithmetic expectations for a zero predictor were allowed 16 machine epsilons after a bitwise test failed. The maximum observed relative discrepancy was below 4.4 × 10⁻¹⁶. Individual deterministic costs and their minimum were checked exactly. No retraining or change to the primary ranking resulted.
