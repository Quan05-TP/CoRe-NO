# How far does the improvement transfer?

**The registered test failed.** Gradient ranked second of 74 shared readers in both training comparisons at the primary distance. It lowered the mean centered error against Trace and adaptive kernel regression (AKR). No family passed against its strongest alternative. Slack did not consistently improve on purchases sampled at the same frequency.

[Design](TRANSPORT.md) · [Model](gradient.py) · [Decision](gradient_policy.py) · [Limits](IDENTIFIABILITY.md) · [Run](TRANSPORT_RUN.md) · [Verdict](report/gradient/decision.json)

## What was tested

A reader estimates the final increment on a hidden 4 by 4 region from one scalar field. It receives 27 exterior measurements at nine positions and three times, then 48 more under one of six designs. The latest reading is simultaneous with the end of the increment. Targets are signed changes. Neither future forecasting nor reconstructing a complete absolute field follows from this experiment.

We held out **692 records** for this follow-up. The four PDEGym panels contribute 96 each. The other panels contribute 100 acoustic episodes, 160 smoke records grouped into 20 files and 48 simulated convection runs grouped into 24 parameter pairs. The counts sum to 14,316 windows at each of three distances. Each original record or group stays together for resampling. Different crops and sensor layouts on that record do not increase the number of independent records. See [panel checks](report/gradient/proof/manifest.json) and [mesh diagnostics](report/gradient/proof/mesh.json). The [earlier frozen transfer](TRANSFER_RESULTS.md) informed the design. New rows from the same archives test replication within those sources. No new-law generalization claim follows.

The selection of [records](TRANSPORT.md) predates extraction. Gradient and Slack were specified before pilot access. The [orders](report/gradient/proof/locked.json) and [training ledger](report/gradient/proof/costs.csv) were committed before optional observations, and the [6,818 prediction hashes](report/gradient/proof/sealed.json) before scoring. This is an internal audit of a staged release. The same team could access the file system. See commits 7b73a12, 56e825d, b34a7ea, db5b3bb and b248dd4 in that order.

## Main comparison

Sum per-window RMS errors after removing the patch mean and divide by the corresponding sum of true spatial magnitudes. Lower is better. A flat patch scores one. Average within each of six equation groups, then across groups. Shock and Gravity each have weight 1/12. Each other panel has weight 1/6. For any pair, positive gain means a reduction in this error. Values below are **time-limited / fixed updates** in that order. All readers in this comparison see the same observations chosen by Slack.

| Panel | Gradient | Rank of 74 | Best other reader | Other error |
|---|---:|---:|---|---:|
| Maze, acoustic waves | 1.00174 / 1.00189 | 6 / 14 | Zero / Zero | 1.00000 / 1.00000 |
| Plume, smoke | 0.99836 / 0.99843 | 1 / 8 | OddGraph / OneSweep | 0.99837 / 0.99820 |
| Rolls, controlled convection | 0.93620 / 0.94446 | 47 / 44 | MeanShell / NoAtom | 0.91648 / 0.93248 |
| Phase, Allen–Cahn | 1.01411 / 1.00922 | 17 / 10 | Zero / Zero | 1.00000 / 1.00000 |
| Forced, Kolmogorov flow | 0.98603 / 0.98748 | 9 / 8 | ExactOnly / NoRadius | 0.98246 / 0.98395 |
| Shock, Richtmyer–Meshkov | 1.00521 / 1.00534 | 9 / 10 | Zero / Zero | 1.00000 / 1.00000 |
| Gravity, Rayleigh–Taylor | 0.50319 / 0.50306 | 5 / 6 | RawPlane / RawPlane | 0.48286 / 0.48481 |
| Six-group mean, one shared model | 0.94844 / 0.94928 | **2 / 2** | NoReject / NoReject | 0.94680 / 0.94793 |

The [single-reader ranking](report/gradient/shared.csv) averages each model over the full cohort. The envelope chooses a competitor on each panel, separately for each resample, metric and seed. It is a stringent comparison with access to test performance, not one deployable model. On Plume the time-limited estimate beats the best other mean by 0.00074%, but the best competing method changes across seeds. No individual seed beats its own envelope. The [paired intervals](report/gradient/time/gap14/comparisons.csv) need not contain a plug-in estimate of a maximum over many nearly tied methods.


### Paired gains in percent at distance 14

| Control | Limited seconds (95% interval) | Equal updates (95% interval) |
|---|---:|---:|
| Zero change | +5.156 [4.404, 5.900] | +5.072 [4.325, 5.790] |
| Trace | +6.437 [5.541, 7.350] | +6.293 [5.461, 7.134] |
| AKR | +5.132 [4.472, 5.782] | +4.972 [4.327, 5.605] |
| Origin | +3.102 [2.609, 3.595] | +3.340 [2.830, 3.835] |
| RawPlane | +1.321 [0.942, 1.731] | +1.255 [0.905, 1.635] |
| OnlyPlane | +0.957 [0.446, 1.498] | +0.890 [0.404, 1.401] |
| Best of the 66 earlier readers per panel | +1.186 [0.606, 1.600] | +1.550 [0.920, 1.899] |
| NoReject | −0.173 [−0.324, −0.028] | −0.142 [−0.273, −0.011] |
| Best of all 73 alternatives per panel | −0.920 [−1.403, −0.661] | −0.683 [−1.139, −0.500] |

These are pointwise paired bootstrap intervals with 10,000 draws over eight training seeds and within-panel units. The panels are fixed. There is no multiplicity adjustment to turn selected exploratory rows into confirmatory tests. For an error reduction to pass the registered guard, the upper 95% bound on the uncentered error ratio must be at most 1.01. Both Trace and AKR pass this additional check in the aggregate. The upper bounds against the earlier 66-reader envelope are 1.0301 and 1.0280, so **even that narrower spatial win fails the joint check**. [Time comparisons](report/gradient/time/gap14/comparisons.csv) · [Fixed comparisons](report/gradient/fixed/gap14/comparisons.csv).

On a common fixed Even design, Gradient also ranks second. Its gains are 5.565 / 5.512% against Trace and 4.832 / 4.779% against AKR. It falls short of the full envelope by 0.956 / 0.723%. At distance 8 under Slack the rank remains 2 / 2. At distance 4 the rank falls to 50 / 51. The closest range therefore rules out a general advantage across distances. On the six public panels at distance 14 the shared rank is 3 / 3.

## Mechanism and decision value

The [geometric replay](report/gradient/audit/scores.csv) evaluates a pure affine prediction, the learned branch inside exactly the same checkpoint and the best hindsight convex mixture of these two and zero. It replays the sealed packets within numerical tolerance. The hindsight floor uses the unknown answer and is specific to this candidate set.

| Time-limited, distance 14 | Actual | Learned branch | Plane | Hindsight floor |
|---|---:|---:|---:|---:|
| Maze | 1.00174 | 1.00343 | 1.02228 | 0.99293 |
| Plume | 0.99836 | 0.99856 | 0.99840 | 0.97612 |
| Rolls | 0.93620 | 0.92515 | 0.98273 | 0.84995 |
| Phase | 1.01411 | 1.01406 | 1.01560 | 0.91693 |
| Forced | 0.98603 | 0.98342 | 1.00121 | 0.92574 |
| Shock | 1.00521 | 1.01083 | 1.01030 | 0.97649 |
| Gravity | 0.50319 | 0.90498 | 0.48286 | 0.35293 |
| Six-group mean | 0.94844 | 0.98042 | 0.96113 | 0.88773 |

* **Waves** have almost no room within this triangle, even with access to the target. Fixed-update floor 0.99311. A new selector alone cannot produce a large improvement while those candidate vectors stay fixed. This says nothing about a different observation geometry or a larger set of candidate directions.
* **Convection** benefits from the learned branch. The mixture makes that checkpoint worse by 0.01106 / 0.00874 in normalized error. The extra shrinkage is also disfavored by the overall NoReject comparison. NoReject has the same 785,039 parameters. Treat its better rank as an ablation finding, without renaming it the registered method.
* **Gravity** has a strong, smoothly extrapolatable component. An affine slope on the measured differences beats the mixture. The contribution of the plane term to the macro gain over zero is 0.04022 / 0.04005. The learned term contributes 0.00673 / 0.00634 and convexity contributes 0.00462 / 0.00433. These terms describe loss arithmetic, not causal attribution. The [identity and limitations](IDENTIFIABILITY.md) matter when interpreting the remaining gap.

### Purchases and risk estimates

All policies face the same frozen Gradient. Slack ranks **19 / 57** by time and **28 / 57** by updates. It changes the centered macro error relative to Even by +0.063% [−0.096, 0.228] / +0.030% [−0.070, 0.128] in the favorable direction. Against a randomized choice with its own purchase frequencies the gains are +0.093% [−0.020, 0.216] / +0.029% [−0.039, 0.098]. Neither interval excludes zero. The panel-wise decision envelope wins by 0.364 / 0.386%. Hindsight is excluded from all rankings.

The [matched replay](report/gradient/audit/values.csv) separates the net gain over Even into frequency preference and targeting. For the limited-time Gradient, the normalized contributions are −0.000283 and +0.000879 respectively. For fixed updates they are +0.000015 and +0.000271. The opportunity available to a chooser with the true label is much larger, at 0.04619 / 0.04294. This is an upper bound on the benefit of a better policy for this frozen reader and these six actions.

The [risk head](report/gradient/coverage.csv) has positive rank correlation with relative error in Rolls (0.281 / 0.268). Keeping the quarter with the lowest predicted risk lowers its error to 0.8372 / 0.8494. In Gravity the sign reverses (−0.180 / −0.173) and the chosen quarter is worse at 0.6742 / 0.6955. Maze also reverses. A pilot-based difficulty ranking is distribution-dependent here. Calling it a general observability test would overstate these results.


## Concentration and budgets

[Post hoc omissions](report/gradient/influence/sensitivity.csv) remove one panel weight at a time, then normalize the other weights. All original bootstrap draws, fits and observation policies remain fixed. With Gravity omitted the mean error is 0.98892 / 0.98985. The reduction against Trace drops to 2.516% [1.753, 3.356] / 2.394% [1.702, 3.144]. Against AKR it drops to 1.154% [0.762, 1.567] / 1.044% [0.676, 1.440]. Against the earlier panel-wise winners the sign changes to −0.772% [−1.241, −0.518] / −0.545% [−0.991, −0.373]. No single omission reverses the loss to the full envelope. No omitted panel replaces the seven-panel result.

The [training ledger](report/gradient/costs.csv) includes 480 reader paths, of which 416 were reused, and 576 new policy paths. Each trained reader uses the same bank and seed schedule. Every learned policy for each checkpoint uses outcomes on a disjoint bank with that clock's frozen Gradient. Reading limits are 78 seconds or 16,384 updates, acquisition limits 24 seconds or 8,192 updates. The two checkpoints are correlated. Analytic methods do not require this training. The limits do not imply matched FLOPs, tuning budgets or deployment latency. For example the Gradient mean reader times are 77.93 s and 46.66 s, compared to 77.78 s and 133.47 s for MaskedFNO. The [separate elapsed-time table](report/gradient/influence/pipeline.csv) includes model loading, all six alternative designs at three distances and file writes for the seven panels. Median times are 1.85 / 1.65 s for Gradient and 0.60 / 0.50 s for DeepONet. This is pipeline time on a shared cluster. A real deployment buys only one option. Model names denote implementations adapted to our inverse task.

## Controlled waves and verification

The separate [wave experiment](WAVE_SUPPORT.md) distinguishes impossibility, a missed purchase and failure to use a revealing packet. Both signs were checked on the final layout. No template was part of the seven-panel result.

A [second implementation](replay_gradient.py) ([replay log](report/gradient/audit/point_check.txt)) reloaded all 6,818 sealed arrays on the compute volume. It reconstructed the primary point estimates for all seven panels and the macro average across three views. It checked the eight per-seed spatial results and the two aggregate norms per entry. All 32,960 numbers agreed to maximum absolute error 8.18 × 10⁻¹⁴ or less. The first replay identified a difference of about 9.65 × 10⁻⁶ in the uncentered error of the **excluded Hindsight** diagnostic on Maze. Hindsight selects actions by the centered error. Its nearly tied actions can have different offsets. In 918 instances CPU and GPU argmin chose different actions with centered loss differences up to 4.34 × 10⁻¹⁹. The replay now checks all six action losses, bounds the discrepancy in centered loss and uses the original tie choice for this diagnostic alone. No reported result was edited. This checks scores, not the physical accuracy of input files or the validity of any statistical model.
