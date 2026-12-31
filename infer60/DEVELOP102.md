# H93–H102 · How far does fitting propagation get us?

[Full development archive](probes102/manifest.json) · [Unknown laws](movie94.py) · [Response theory](RECOVERY95.md) · [Paired control](paired90.py) · [Scale fitting](scale99.py) · [Budget control](matched100.py)

These are opened panels and synthetic checks. The new public splits and the sealed pair draw played no part in this work. The archive SHA-256 is `e975cd7b3134138f573b7021f9eb55e1739ff0a67a64465bff07a193302d2eeb`. It contains summaries computed on the supercomputer. It excludes measurements and weights.

## What is being fitted?

[H93](propagation93.py) uses simultaneous measurements of midpoint and increment to initialize a signed spectrum, checked at a five-frame lag. The [direction ledger](probes102/direction.csv) contains repeated diagnostics on the same latent cases, including Exchange for which the direction comparison is not meaningful. [H94](movie94.py) profiles the nonlinear evolution coefficients while solving for the linear state amplitudes. A second independent amplitude for opposing waves in [H97](double97.py) makes the initial state richer, at the cost of increasing ambiguity. Only the exterior history and the current request enter. The [component reconstructions](probes102/history.csv) assess 12 previously opened studies, two gaps, eight paired seeds of the spatial reader and three source selections. Descriptive extra H94 and H97 rows in this table use just the first early seed. The [diagnostics](probes102/diagnose.csv) have the same restriction.

The following comparison uses the early clock, including all eight slots. The values are mean ratios of summed centered spatial RMS error to summed centered target RMS per study. The historical spatial fallback is H89 Bridge.

| H98 option | Gap 14 | Comment |
|---|---:|---|
| Spatial | 0.8191 | No state correction |
| Active | 0.7412 | Validation, clock and packet support |
| Stable | 0.7323 | Larger influence of packet fit |
| OffGrid | 0.8073 | Exclude the middle scale of each order in the fixed dictionary |

The strongest gain of Stable is on ZK, from 0.8421 to 0.3339. Cattaneo changes from 0.8290 to 0.5995, Plate from 0.8466 to 0.6730, and Alfven from 0.7972 to 0.6745. At gap 14 the error remains about 0.8294 on Scatter, 0.9967 on Thermal and 1.0460 on Drop. The correction is often negligible on external signals that fit none of the propagation candidates. The middle grid parameter 160 coincides with a simulator period. A fixed-grid win on those cases is a weak test of autonomous identification. The [earlier pairs](probes102/identity.csv) use a zero fallback, so their numerical scores cannot be transferred to the full predictor.

## Continuous scale with a matched optimization control

Each of eight evolution profiles with six periods, two gaps and four source widths generates a new history. There are 384 histories. The same 384 appear in the [initial grid comparison](probes102/vary.csv) and again in the [cost-matched comparison](probes102/matched.csv). Each arm is evaluated on the same arrays. The initial periods of the fixed and floating fits are 141, 155, 171 and 186. Extra includes 162 and gets a fifth fixed fit. Every spatial choice runs two orders, one with opposing latent states. Frozen repeats the full floating optimizer with the dilation direction zeroed. Without a fallback, score the state itself. The [summary](probes102/period.csv) uses a pooled RMS ratio across the 192 cases within each gap. Timings below are median seconds per history, based on four-history calls repeated across lengths and laws.

| Gap | Arm | Error | Exact clock | Median period error | Seconds |
|---|---|---:|---:|---:|---:|
| 14 | Floating | 1.0552 | 57.29% | 7.87 | 3.427 |
| 14 | Frozen | 1.5518 | 41.15% | 17.70 | 3.374 |
| 14 | Extra | 1.5077 | 42.19% | 17.70 | 3.377 |
| 4 | Floating | 0.5299 | 41.67% | 11.67 | 3.411 |
| 4 | Frozen | 0.7270 | 33.33% | 11.00 | 3.444 |
| 4 | Extra | 0.7037 | 32.81% | 11.00 | 3.343 |

A smaller error at the short gap coexists with a worse median period estimate. The long gap is worse than predicting zero overall even though fitting a period helps. The free period is therefore one component of a reader. Its physical meaning can be lost under aliasing, nonstationarity and an incorrect state model.

## Other hypotheses and costs

[H101](probes102/front.csv) conditions a moving profile on offsets from a curved wavefront. [H102](probes102/kernel.csv) fits a mixture of 7,161 covariance alternatives. Each method has its own exterior check as well as the actual development error. Local flexibility helps some smooth fields. It cannot establish that a disturbance from outside the measured region has reached the interior. [The timing study](probes102/elapsed.csv) includes 800 synchronized summaries from eight A800 workers at two batch sizes and two gaps. With one history and one request, the median of per-worker warm medians over both gaps was 1.31 ms for AKR, 394 ms for Bridge, 2,373 ms for the state profiles and 2,923 ms for the joint bank. The bank computes alternatives together. It would be incorrect to use the time to slice its result as the cost of a deployment. A partial pilot timing attempt failed writing its summary, so the complete timings here use a separate directory.

The public task calls for a full information comparison and separate matched interventions. Improvements above were measured after inspecting the development studies. They cannot support an independent generalization claim.
