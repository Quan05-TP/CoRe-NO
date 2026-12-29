# Frontier | Where does the recovery signal end?

**[Trajectory history correction](LINEAGE.md).** All 300 acoustic trajectories had been selected earlier in the project. Treat this as a retrospective comparison.

**The primary test failed.** At a distance of 14 grid steps, Resolvent with Exchange ranked 8th and 9th among 38 readers under the two training budgets. It beat the local TraceJ0 and adaptive kernel implementations on both budgets. It lost to the best alternative for each of the five panels. The decision rule also lost to a single, fixed sampling pattern on average. These observations limit the scope of the reconstruction and acquisition claims.

[Protocol](FRONTIER_TEST.md) · [Decision theory](FRONTIER_METHOD.md) · [Eligibility and gates](report/frontier/decision.json) · [Shared alternatives](report/frontier/shared.csv) · [Training cost](report/frontier/costs.csv)

## What was tested

Estimate the last signed time increment in a central 4 × 4 patch from exterior measurements only. The model selects one of six purchases from 27 pilot scalars, then receives the chosen 48 scalars. The reconstruction task uses 75 in total. The criterion measures spatial variation after removing the patch mean. The uncentered increment is checked separately. No test family identity, pitch, equation or internal measurement is given. The scores do not establish recovery of the initial state or of unmeasured trajectories at arbitrary times.

Data include 300 acoustic pressure trajectories from The Well, 160 passive scalar trajectories from PDEArena and 48 new, numerically simulated convection trajectories. These are 508 evaluation trajectories and 13,956 windows at each distance. The five panels represent **three** weighted families. The task is a custom extraction. The PDEArena rows come from public training files withheld from this experiment's fitting. The simulation is a controlled test. None of these numbers is an official leaderboard result. The original history checks and the two convection resolution comparisons passed. The expanded history check failed. The earlier [APERTURE result](APERTURE_RESULTS.md) retains its separate duplicate-start warning.

The protocol was committed in `f7a444f` before field retrieval. The [split](report/frontier/proof/manifest.json), [purchase choices](report/frontier/proof/locked.json) and [forecasts](report/frontier/proof/sealed.json) were recorded in `9da4a51`, `54e3625` and `0bb3132` before scoring. The same team controlled the pipeline. The hashes record ordering and integrity, with no independent party administering the test.

All reader fits use the same ordered source draws and one purchase per row. The separate acquisition bank uses all six outcomes per synthetic case. There were 192 reader fits and 176 policy fits on eight A800s. Reader checkpoints use 90 seconds or 16,384 updates. Each learned policy uses 32 seconds or 8,192 updates per corresponding reader checkpoint. The policies require extra simulation and optimization. A prescription without policy training has lower total cost. Neither clock equates FLOPs, and equal steps do not imply equal time. The paired reader comparison holds the observation purchase fixed and compares like reader budgets.

## Primary result at distance 14

An error of 1 is the zero-increment reference. Smaller is better. Gains are percentages of the reference error. Positive values favor the nominated method. The strongest alternative is reselected independently by panel in every paired bootstrap draw. The resulting envelope is a demanding reference that uses hindsight about the panel. A single shared competitor is also reported.

| Reader or decision being tested | Time gain, 95% interval | Update gain, 95% interval | Seed wins |
| --- | ---: | ---: | ---: |
| Resolvent on Exchange vs 37-reader envelope | −0.467 [−0.889, −0.333] | −0.439 [−0.781, −0.261] | 0/8, 0/8 |
| Resolvent on Even vs 37-reader envelope | −0.334 [−0.640, −0.285] | −0.248 [−0.506, −0.157] | 0/8, 0/8 |
| Exchange with Resolvent vs 31-policy envelope | −0.270 [−0.561, −0.084] | −0.320 [−0.637, −0.077] | 0/8, 0/8 |
| Exchange vs frequency-matched choices | +0.035 [−0.008, +0.080] | +0.010 [−0.031, +0.051] | 7/8, 6/8 |
| Exchange vs Even | −0.195 [−0.469, +0.080] | −0.281 [−0.584, +0.031] | 0/8, 1/8 |

The adaptive reconstruction errors were 0.98008 and 0.97978. PlainHead (0.97773) and Neighbor (0.97827) were the best single shared readers on these purchases. Even was the best shared acquisition rule at 0.97817 and 0.97704. The upper bounds on the ratio of uncentered error to its envelope reached 1.0223 and 1.0211, above the specified 1.01 limit. The three tests each failed separately. Confidence intervals use 10,000 paired draws over seeds and trajectory, forcing-file or parameter-pair clusters. The available clusters do not represent repeated draws of new physical laws.

| Test panel | Time error | Best alternative | Gain | Update error | Best alternative | Gain |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| Scatter | 0.95884 | Neighbor | −0.547% | 0.95855 | Chord | −0.320% |
| Maze | 1.00990 | Zero | −0.990% | 1.00593 | Zero | −0.593% |
| Jump | 0.93750 | FullSlope | −0.730% | 0.93997 | SelfScale | −0.558% |
| Plume | 1.00154 | Kriging | −0.157% | 1.00057 | Kriging | −0.060% |
| Rolls | 0.96994 | SignedBranch | −0.496% | 0.97063 | SignedBranch | −0.781% |

[Time comparisons](report/frontier/time/gap14/comparisons.csv) · [Update comparisons](report/frontier/fixed/gap14/comparisons.csv) · [Time seed scores](report/frontier/time/gap14/scores.csv) · [Update seed scores](report/frontier/fixed/gap14/scores.csv)


## Which parts survive?

| Same purchases as Resolvent | Time, gap 14 | Updates, gap 14 | Time, pooled | Updates, pooled |
| --- | ---: | ---: | ---: | ---: |
| TraceJ0 | +2.517% | +2.566% | +17.629% | +17.280% |
| AKR | +0.934% | +0.943% | +6.288% | +5.898% |
| DeepONet adaptation | +0.323% | +0.056% | +1.326% | +1.182% |
| Chord | −0.118% | −0.066% | −0.612% | −0.294% |
| Uncoupled | +0.013% | −0.074% | −0.174% | −0.146% |

The distant TraceJ0 and AKR comparisons favor Resolvent in eight seeds under each budget. DeepONet has an update-budget interval crossing zero. Gains against the strongest member per panel of the eight standard references are −0.091% and −0.130% at distance 14. Both intervals include zero. The pooled result includes distances 4 and 8 and therefore cannot answer the distant-only question. All baseline names refer to implementations or adaptations in this repository.

**Gain calibration helps an imperfect direction.** Compared with the retrained FreeRay control without amplitude correction, the relative gains were +0.240% [0.165, 0.318] and +0.173% [0.109, 0.242] at distance 14. Each panel's point estimate improved under both budgets, with some individual intervals including zero. Even in Maze the improvements of +0.848% and +0.718% failed to close the gap to predicting zero. The additional angle target was unfavorable in the pooled comparison with Uncoupled. The cross-station products lack a clear isolated benefit.

**Direction fails selectively.** Under the time budget the [low-mode cosine](report/frontier/geometry.csv) on Scatter fell from 0.568 through 0.035 to −0.008 as the pitch increased from 1 through 3 to 6. On Jump it fell from 0.667 through 0.063 to −0.054. Confidence sorting on the time budget improved error for the [most confident quarter](report/frontier/coverage.csv) on Scatter, Jump and Rolls to 0.790, 0.766 and 0.885. Maze and Plume remained above 1, with rank correlations below zero. This is a calibration failure on two panels. It does not prove that every example on those panels is irrecoverable.

## Why did the extra observations not pay off?

This [secondary audit](report/frontier/audit/values.csv) was performed after the primary score, with the sealed predictions fixed. It uses differences in normalized risk, separate from percent gains. Within panel and distance, let M denote random assignment with the same action frequencies as Exchange. The matched frequencies are recomputed in each resample. The exact accounting is

    Even − Exchange = (Even − M) + (M − Exchange).

| Gap 14, Resolvent | Time | Updates |
| --- | ---: | ---: |
| Change due to purchase frequencies, Even − M | −0.002247 | −0.002848 |
| Assignment to the particular window, M − Exchange | +0.000340 | +0.000103 |
| Net improvement over Even | −0.001907 | −0.002746 |
| Even minus selection with the answer known | +0.068778 | +0.054814 |

Changes to the purchase distribution cost more than the estimated benefit of matching choices to individual windows. Neither component has a 95% interval fully on one side of zero. The final row requires the unavailable answers for every action. It gives no guarantee that the pilot can identify those choices.

On the separate [simulated validation bank](report/frontier/audit/source.csv) the mean predicted initial derivative at distance 14 under the time budget was −0.058 on Tracer, with realized value −0.001. On Screened the two values were −0.060 and −0.005. For Packet they were −0.532 and −0.533. This discrepancy already occurs on synthetic data. A model can predict apparent utility along a fitted direction that does not generalize. A useful follow-up would estimate direction and its value from disjoint examples, and directly check calibration of the resulting decision against a fixed plan.

[Reproduction](FRONTIER_RUN.md) · [Audit code](frontier_audit.py) · [Audit hashes](report/frontier/audit/audit.json)
