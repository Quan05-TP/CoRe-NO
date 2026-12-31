# H103–H106 · Can exterior time series justify a state update?

[Locked protocol](PROTOCOL106.md) · [Method](operator105.py) · [Development ledger](probes106/macro.csv) · [End-to-end measurement](probes106/elapsed.csv) · [Reader checks](probes106/inputs.csv)

Only the twelve earlier development systems enter this report. The six reserved public studies are separate. The public predictor and primary training clock were committed at `8e20214` before forecasting. Training, simulation, inference, time measurement and aggregation all ran on the cluster. Summary archive SHA-256 `84103c41639436d28b30c7861a72c3764d82b382b61c39a29a000827f37d27f4`.

## What the fitted propagation adds

The primary target measures change of shape within an unmeasured 4 by 4 patch. At each query subtract the patch mean from the estimated and true signed increment. Sum RMS errors and divide by the sum of true centered RMS amplitudes. Give each of the six old numerical generators the same weight within its group. Do the same independently for the six earlier public studies. Here the comparison is with the same fitted spatial reader, which already uses directional cues. NoTransfer removes the last state update. NoState uses the same geometry, rates, state search, clock, model weights, projector and local fallback, but replaces the internal state forecast with a prior evaluated on the current packet. NoComponent removes only the matrix correction. These are not independent experiments.

| Development group, time clock | Distance | NoTransfer | NoState | H106 | NoComponent |
|---|---:|---:|---:|---:|---:|
| Six simulations | 14 | 0.84433 | 0.85932 | 0.66196 | 0.65859 |
| Six public panels | 14 | 0.80413 | 0.80413 | 0.80406 | 0.80408 |
| Six simulations | 4 | 0.21760 | 0.20178 | 0.19204 | 0.19313 |
| Six public panels | 4 | 0.53683 | 0.53685 | 0.53689 | 0.53693 |

Without any sensor within the missing patch, a fitted discrete propagator supplies useful information in several periodic simulations. On ZK the time-clock error at gap 14 falls from 0.84970 to 0.26150. On Plate it falls from 0.85656 to 0.71167, on Cattaneo from 0.84139 to 0.60691 and on Alfven from 0.80775 to 0.68959. Internal shows no meaningful gain. Most of the public-panel results are the fallback. At gap 14 on Scatter the error only changes from 0.85834 to 0.85784. Thermal worsens slightly from 1.01149 to 1.01154. A related fixed-step comparison and selection on independent source validation give the same broad conclusion. The [individual reader records](probes106/reader.csv) include all experiments. The [initial scale runs](probes106/dilation.csv) set the spatial fallback to zero. The [spatial adapter trial](probes106/spatial.csv) is a precursor to H106.

The auxiliary fixed grid contains a period of 160, shared with the simulations. H106 starts the search at 142, 157 and 177 only, and estimates dilation. Both use the same class of finite Fourier dictionaries as several development simulations. The gap-14 simulations improve relative to fitting the three fixed periods, from 0.68226 to 0.66196. The closer match to a simulator's basis can materially help both. A favorable change relative to the grid is insufficient evidence of autonomous discovery in a real medium. The simple scalar transfer variant is slightly better than the matrix projector on the far simulations. The frozen optimizer was measured separately on [different periods](DEVELOP102.md). Its missing score in this development replay is deliberately omitted. The locked evaluation includes the actual rerun with the dilation derivative disabled.

## Time and input isolation

For two histories with 10 queries each, the median synchronized runtime over the four warmed repeats at distance 14 is 4.774 s with free dilation, 4.811 s for the frozen optimizer, 4.773 s for the packet control, and 0.358 s for the spatial reader. At gap 4 these values are 4.788, 4.798, 4.820 and 0.338 s. CPU preparation of the classical history estimates in the call is included. Costs depend on device load and caching. The roughly 13-fold cost over the spatial comparator matters when the gain vanishes. Ten requests here share the same history and vary their packet on a source workload. These timings do not include training or serialization.

Changing held-out historical responses did not affect any of the ten neural adapters on the deleted corner in the source check for either gap. The learned current estimator has history disabled internally and receives transfer externally. All other eligible H81 networks can spend the same training clock on histories and use the same adaptation and propagation. A first comparison of duplicate arithmetic paths saw discrepancies up to 8.7e−19 from recomputing the mean a different number of times. Matching the operations gave exact equality before the test was run. The final source check modified a different request and held the first one fixed. The largest normalized discrepancy among the final 100 outputs was below 1e−9. These checks do not establish calibration of the recovery rule.
