# H81–H85 · Exterior predictions and the value of signed motion

[Public holdout protocol](RESERVE80.md) · [Source ledger](probes81/fits.csv) · [Weights](probes81/weights.json) · [Old-system errors](probes81/neural.csv) · [Theory](RECOVERY84.md)

This is an exploratory analysis of twelve previously opened systems. None of the six reserved public panels was used in these fits or evaluations. Training, physical data processing, verification and aggregation ran on the cluster. This [manifest](probes81/manifest.json) describes the exported summaries. The archive SHA-256 is `578457c4bccf322fdd0cc7761b07efa445cbf47d24133047c4ff0d68d8913a65`. Training weights and per-packet forecasts remain on the cluster.

## Does the extra history change the estimate?

The registered observation is a 4,060-scalar history plus 75 current readings. Spatial offsets and common measurement drift can swamp motion. The primary score is the ratio of the sum of centered spatial RMS errors to the sum of centered target RMS over an entire study. Average first within study over seeds and then over studies. All arms receive the same packets, including the nine earlier measurements. A control can ignore part of a packet. The Chart variant uses the geometry of the H53 reader. Independent historical and directional paths allow the signed component to be suppressed at test.

[Training](train81.py) used ten alternatives, three learning rates, eight paired seeds, 245,760 source rows per seed and 81,920 validation rows. The mixed source uses analytical and numerical trajectories. Each of the 240 paths supplied estimates at 512, 2,048, 8,192, 16,384 and 32,768 updates and the last completed 64-update block within a 210-second training allowance. Initial setup is included in this latter clock. Data generation, preprocessing, evaluation and serialization are separate. No path is counted six times. The [early selection](probes81/selected.csv) minimizes the common source loss over the five update counts and three rates. Fixed update and time selections use just the three rates each. These choices are shared across all old systems and all seeds. The first selector invocation shadowed a path function. It stopped before saving weights. Rerunning the selection from the same source ledger gave SHA-256 `6c3a508f450f07ee001a6a52490e851af5c018dd7511e36db51215eaa0acde38`.

| Reader | Far 32,768 | Far 210 s | Far early | Early seed SD | Far early full change |
|---|---:|---:|---:|---:|---:|
| Path | 0.93342 | 0.96965 | 0.90739 | 0.00929 | 0.82620 |
| Even | 0.93278 | 0.97020 | 0.90827 | 0.01020 | 0.82685 |
| Chart | 0.93715 | 0.97045 | 0.91182 | 0.00516 | 0.83712 |
| Attention | 0.93417 | 0.99817 | 0.91796 | 0.00615 | 0.85091 |
| Ridge | 0.94173 | 1.01025 | 0.92220 | 0.00318 | 0.85904 |
| Fourier | 1.04112 | 1.14499 | 0.95905 | 0.00559 | 0.88800 |

The [complete table](probes81/macro.csv) includes interventions. With the same early Path weights at gap 14, suppressing the signed term scores 0.90710, reversing order scores 0.90752 and scrambling the five historical samples within a corner scores 0.90758. At gap 4 reversing scores 0.43890 against 0.43904 unmodified. Thus a source validation advantage or architectural dependence on the observations does not establish useful sensitivity to the direction of propagation. The SD column describes variation across the eight seed-specific macro averages. It cannot stand in for sampling uncertainty across physical regimes.

## Fixed spatial covariances and conditional motion

In the [oriented spectral experiment](probes81/polar.csv), excluding the three analytical checks Travel, Bend and Null, replayed predictions using the fitted midpoint coupling score 0.85697 at gap 14 and 0.47200 at gap 4. Disabling that coupling scores 0.84537 and 0.45093. The saved angle on Travel compares the signed frequency moment with the velocity. With the convention exp(i k·x − i k·v t) these moments have opposite signs. The reported −0.99508 on the small prior-choice probe has to be negated to describe velocity alignment. The change in reconstruction risk is calculated directly on the fields. Additional [polynomial-generator](probes81/generator.csv) and [residual](probes81/residual.csv) probes are separate.

The [intervention bank](probes81/proxy.csv) has 25 spatial or dynamical proposals on each of four matched paths. Pure spatial prediction using the fitted marginals scores 0.82963 at gap 14, allowing every conditional correction scores 0.83632, and using the exterior uncertainty test scores 0.83401. Fusing an exposure check and a current estimate scores 0.82710 at gap 14 and 0.40819 at gap 4. Weighting the unthresholded direction by just the spectral and derivative signature (NoCovariates) scores 0.82671 and 0.41175. These are choices tried on the old studies.

* For ZK at gap 14 the spatial estimate scores 0.86550 and enabling all directions scores 0.83697. On Arena the corresponding values are 0.89910 and 0.98217.
* Scatter scores 0.95340 with the spatial average and 0.83280 under the early Chart fit averaged over seeds. Thermal scores 1.01149 with that spatial average and 0.98764 with the old H53 network. A zero spatial change scores 1. Scatter and Thermal are both worse at the long gap than at the short gap.
* In [Thermal](probes81/witnesses.csv) the mean current exterior RMS is 17.51 times its historical analogue. The target RMS is 87.49 times the earlier proxy-center RMS. Only the former ratio is observable at inference. The correlation between measured efficiency at deleted near pairs and efficiency at the actual center is −0.0312 for Thermal and −0.0316 for Scatter. This is weak evidence for using local prediction as an estimate of distant recovery.

The [conditional risk argument](RECOVERY84.md) includes an explicit distribution assumption. The [LP and projection checks](probes81/verify.csv) and [held-out-input checks](probes81/retained.csv) verify implementation. They do not justify a universal claim about that assumption. The additional matched H83 fit is a separate experiment. Its [input and parameter checks](probes81/checks.csv) precede training.

To rebuild the summary with the existing cluster records, create an empty destination and invoke `python -Bu -m infer60.wrap81 DEST . KEY 81` with the selection digest above. All 24 study-gap combinations × 3 selection rules × 8 seeds are rechecked against their prediction manifests.
