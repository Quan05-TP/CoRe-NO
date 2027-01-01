# H233 · Prediction record and independent consistency audit

[Protocol lock](https://github.com/Quan05-TP/CoRe-NO/blob/4cf485021b8c4a7c5ca2ae96f94878372f9a6e49/infer60/RESERVE233.md) · [Every packet digest](probes233/sealed.json) · [Calibration](probes233/calibration.csv) · [Timing](probes233/timing.csv)

All point predictions and intervals are fixed. Across 368 seed, clock and panel files for 5,216 recordings, reversing request and trajectory order produced zero absolute change in the 75 decision outputs and 40 radius outputs on these runs. This replay concerns the final decision module. The individual engines have separate dependence checks. The maximum normalized squared-radius discrepancy between the moment and centered-variance forms was 6.67e−16. The H232 merge reported zero failed engine trajectories.

| Record | SHA-256 | Archive SHA-256 |
|---|---|---|
| H230 | `20ed569c6f03ac52c6b5c063f2f616d21a6ecbf414bb5c46b56206abadd9aee2` | `2431fb7ecad686606dd7d8652941a5735cd0573e413159a273921530fcd26c91` |
| H231 | `a5428f403928bd84eb9fa55439d27dbe14f64a5ed3b285ec3d5cbb202f8d220f` | `5c168186750810afe5824e937e091f4111ee87d5da43c29d085ecdfdc5f27035` |
| H232 | `ade438c8e60b437838dc3b29caaa84ac726b7ef479fa29ebfe51a9e022b27604` | `49877f8c897fe35a95959ebd17fa19f0f46bf84ea689bc833c37608283e5c340` |
| H233 | `fb05004f67a1b5cf38706b81b984bb96df86dd4bd533ec64e0ee238c2ebfe756` | `255d486c925169fe15125d635f178b3afc9b0c7db4fbf55a348a9cfe9c12df07` |

The original 64 coarse simulations included two nonfinite target trajectories. The repaired version uses the same seeds and all 64, with the largest 40 vs 80 step relative difference across eight blocks below 2.08e−7. This checks temporal sensitivity, not grid convergence. The training clocks were isolated from the calibration job. Mean updates at 30 seconds were 5,419 for the radius model, 5,116 for direct weighting and 5,402 for ranking. Maximum measured overrun was .120 seconds.

## H234, observation-only diagnostic added after the point freeze

An independent mathematical critique from Antigravity CLI (Carbon High) suggested quantifying simultaneous incompatibility **before** inflation. It received an abstract description alone. We derived and implemented bounds independently. It also suggested looking for exterior near-recurrences. A divergent exterior continuation does not by itself imply different patch responses. We make no such inference.

For positive radii let $\tau=\inf_x\max_i\|x-v_i\|/r_i$. For any unit simplex weights and any trial point $x$,

$$\frac{\sum_i w_i\|v_i-\bar v_w\|^2}{\sum_i w_i r_i^2}\ \leq\ \tau^2\ \leq\ \max_i\frac{\|x-v_i\|^2}{r_i^2}.$$

For the lower inequality apply the variance identity at the minimizing point. At that point the convex hull of the active squared-ratio gradients contains zero. If $p_i$ are its certificate weights, choose $w_i$ proportional to $p_i/r_i^2$. The barycenter then equals the minimizer and all nonzero terms attain the same squared ratio. This gives equality of the optimized bounds in exact arithmetic, even with coincident points. The two-center threshold is distance divided by summed radii. A triangle with side 1.9 and unit radii passes each pair but requires $1.9/\sqrt{3}>1$ jointly.

[H234](compat234.py) uses the worst pair for initialization and 112 weight exchanges. Each exchange increases the dual numerator minus the current quotient times the denominator, by an exact line step toward the largest discrepancy from the smallest supported discrepancy. Retain the best lower and upper witnesses. On both the pre-screen pool within a factor of two of the smallest radius and the admitted set, mark failure for a lower endpoint above $1+10^{-7}$, feasible to tolerance if the upper endpoint is at most that threshold, and uncertain otherwise. Recheck a triangle, unequal radii, coincident centers and a singleton. Compatibility is necessary for joint coverage. It cannot establish accuracy. Compare this flag to actual joint violations only as a diagnostic. This procedure cannot change predictions, the acceptance rule or confidence multipliers.

## Reproducing the decision

Use the existing stage paths of the [engine records](RECORD192.md), [additional branches](RECORD203.md), [sequential replays](AUDIT216.md), and [directional and spectral programs](DEVELOP227.md). With one visible CUDA device per job, run the following in separate empty stage directories on shared storage, using slot IDs 0 through 7. Run the same command with `summary` in place of the slot after each stage. H231 data and simulation initializations are independent of H230. The time-limited weights depend on hardware and runtime. To replay a new fit on new storage, explicitly update the relevant input hashes and preserve them as a new experiment.

```sh
python -Bu -m infer60.fit231 fit231a . "$i"
python -Bu -m infer60.calibrate230 cal230a . "$i"
python -Bu -m infer60.bank232 bank232a . "$i"
python -Bu -m infer60.predict233 pred233a . "$i"
python -Bu -m infer60.compat234 compat234a . "$i"
```
