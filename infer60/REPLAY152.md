# H152 · Does the history distinguish the hidden responses?

[Prospective public results](RUN150.md) · [Earlier identifiable pairs](REPLAY135.md) · [Replay code](pairs152.py) · [Results by law](probes152/replay.csv) · [Intervals](probes152/intervals.csv)

We replayed the time-selected H145 models on the same previously opened controlled experiment, with 128 pairs per law, four laws, two distances and three interventions. There are 3,072 pairs. Each of eight training slots produced one prediction for every observation. The analysis averages scores equally over laws. The marginal intervals use 10,000 resamples of slots and of pairs within law. No result here is an independent replication or part of the H149 primary decision.

Both members of a pair have the same current observation. For a forecast $a$ that cannot access the differing histories,
$$
\|a-y_1\| + \|a-y_2\| \geq \|y_1-y_2\|.
$$
Sum the right side over pairs and divide by the sum of both response lengths. This gives a necessary lower bound for all current-only rules. Beating it certifies a use of additional information under the controls. Missing the bound is inconclusive about whether the forecast depends on history at all. Hidden forcing has identical histories as well. For those rows, both copies use the average of their forecasts to remove accidental floating point differences. The reported identity checks enforce the bound after this correction.

| Gap | Intervention | Transfer | Current-only bound | Bound minus transfer, 95% | Spatial estimate minus transfer, 95% | Earlier Q130 |
|---|---|---:|---:|---|---|---:|
| 14 | Reverse | .99811 | .70449 | −.29362 [−.32027, −.26686] | .00466 [.00244, .00699] | .48456 |
| 14 | Twin state | .99851 | .70037 | −.29814 [−.32463, −.27097] | .00532 [.00280, .00805] | .48937 |
| 14 | Hidden forcing | .99495 | .53493 | −.46002 [−.48492, −.43515] | .00325 [.00025, .00628] | .72669 |
| 4 | Reverse | .94456 | .79215 | −.15241 [−.17714, −.12912] | .03871 [.02504, .05372] | .31271 |
| 4 | Twin state | .93398 | .77763 | −.15635 [−.18233, −.13223] | .03872 [.02849, .04895] | .33916 |
| 4 | Hidden forcing | .81529 | .55251 | −.26278 [−.28637, −.23950] | .01751 [.00920, .02716] | .60449 |

The small improvements over the spatial estimate do not come close to certifying recovery on either of the interventions where a certificate is possible. The earlier state-based Q130 did beat the current-only bound on both. The earlier fit had a different computational cost and a specific dictionary suited to synthetic laws. This is an explanatory comparison, outside the matched H118 comparison. Public and controlled results together expose the trade-off between transferring a local physical model when its candidate space is appropriate and suppressing an unhelpful update under model mismatch.

The initial elapsed-time line in the per-worker progress log subtracted a monotonic start time from a wall clock value. The replay script now uses the same clock for both. This line is printed after saving each output and has no effect on inputs, fits, forecasts, timing budgets or scores. No elapsed-time claim uses these logs.

[Manifest](probes152/manifest.json) · Cluster archive SHA-256 `6b5e831b87c2461246961d8cdfc14ff0409b61164b8f65d754a70bb101bb3e83`.
