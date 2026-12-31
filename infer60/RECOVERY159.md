# H157–H159 · Fit the change process and test it outside its fitting window

[Single scale](law157.py) · [Old records](dev157.py) · [Controlled fields](law158.py) · [Scale mixture](scale159.py) · [Replay](dev159.py)

## Why difference first?

Write a signal as $U(x,t)=s(x)+u(x,t)$ with an arbitrary static background. The map $U(x,t)-U(x,t-1)$ removes $s$ exactly. All 4,060 exterior history readings form 2,120 one-step contrasts including earlier pilot differences. Each request gives 42 contrasts from 75 scalars. The corresponding null space contains arbitrary time-independent offsets, including independent offsets at every location. It is even larger across time windows separated by gaps. This invariance costs information when a time-persistent field helps infer the actual generator. [H156](RECOVERY156.md) had attempted to model its covariance separately.

For a homogeneous evolution with linear time-independent propagator $P$, the differences have the same propagator. This follows from $Pu_t-Pu_{t-1}=P(u_t-u_{t-1})$. Under nonlinearity the local evolution may depend on the discarded state. Interactions, forcing and changes of law can invalidate the fit. The same identity for a linear affine step with constant forcing follows by cancellation.

## Implementation

Use half of a spatial Fourier disk and the implicit conjugate. Fit the complex amplitude and a real intercept by ridge regression, profiling for the velocity and decay. Six candidate exponents have phase proportional to $v\cdot k$, the same with quadratic damping, pure quadratic damping, pure fourth-order damping, $(v\cdot k)|k|^2$ and a single radial branch $c|k|$. The last is a traveling branch on a chosen half-plane. It cannot express all possible superpositions of counterpropagating waves. The fit uses a damped projected Gauss–Newton iteration. It has no global optimality guarantee. Each candidate is fitted on four windows, evaluated at the fifth, then refined on all five. The history-conditional initial field predicts a grid of possible delays. Each request chooses its own clock without receiving a timestamp. In a linear least-squares posterior, condition the amplitudes further on the paid query differences at that clock. The comparison that discards the state still uses the fitted law.

For H157 one radius of 9 is used. H158 is a synthetic diagnostic from eight cases. At each of two generating radii, 48 recordings per case and three requests per recording are tried at two gaps. The same generated parameters underlie the two gaps. Wave numbers are integer harmonics of a common 128-cell period, with a Gaussian envelope. Six dynamics belong to the candidate family. Split assigns a different propagation sign across wave vectors. Turn reverses the phase evolution after the last historical window. The first request frame can have an elapsed time of 24 relative to the fitting origin, just outside the scanned range 25–108. It is retained. A fitted drift and a fitted advection-diffusion law with negligible diffusion can coincide. Raw clock and law hit rates therefore have limited meaning. The H158 spatial comparator used float32 while the law fit used double. Its results are diagnostic. H159 uses exactly the same float32 instrument for all methods.

H159 considers four disk radii 6, 9, 14 and 18, for a total of 24 propagation candidates with separate fitted rates, delays and regularization. The spectral templates include the two generating radii. No new synthetic test is claimed for changing resolution on this set. In addition to the historical holdout, fit the current clock using 33 increments and predict the previous increments at the nine pilots, with all the same spatial positions as in the actual instrument. This is a prediction check under shared raw readings. The two differences at a pilot involve a common time sample. The historical predictor has access to the other time windows at the same sites. Neither discrepancy is an independent test of generalization to the center.

## Outcomes

[H157 by panel](probes157/scores.csv) · [H157 diagnostics](probes157/diag.csv) · [H158 by law](probes158/scores.csv) · [H159 group means](probes159/group.csv) · [All H159 results](probes159/scores.csv) · [Transfer weight](probes159/diag.csv)

| Far panel, first H53 replica | H157 fit | H157 fifth-window error | H159 fixed spatial rule | H159 adaptive | H159 forced propagation |
|---|---:|---:|---:|---:|---:|
| Wake | .95075 | 1.8317 | .80522 | .80522 | .91757 |
| Layer | 1.24060 | 1.5903 | .97899 | .97899 | 1.14139 |
| Scatter | 1.20585 | 3.0822 | .89039 | .89040 | 1.05579 |
| Thermal | 1.75514 | .7017 | .99883 | .99882 | 1.21620 |

The H157 second column gives the mean weighted forecast error on the held-out window, with law weights informed by the current packet. Its fit error uses a centered scale for the in-sample regression. Held-out error uses the uncentered fifth window as the denominator. Neither is a directly comparable estimate of the primary centered spatial loss. The H157 screen ran with the partial flag, using the first eight named studies.

| Gap | Group | H159 spatial | H159 adaptive | Without shift discount | Forced | Change sign | Smooth kernel |
|---|---|---:|---:|---:|---:|---:|---:|
| 14 | Old simulations | .84193 | .84193 | .84193 | 1.23314 | .84193 | .84195 |
| 14 | Eight narrow synthetic laws | .75589 | .18879 | .18227 | .26740 | 1.65834 | .77740 |
| 14 | Eight broad synthetic laws | .93617 | .83803 | .82533 | 1.17343 | 1.07790 | .96494 |
| 4 | Old simulations | .47311 | .47311 | .47311 | 1.11499 | .47311 | .48841 |
| 4 | Eight narrow synthetic laws | .02975 | .01539 | .01301 | .11946 | 1.01201 | .02664 |
| 4 | Eight broad synthetic laws | .10738 | .10233 | .10301 | .48265 | .33451 | .10558 |

The shift discount in Adaptive reduces the transfer when the current error is large compared to the historical holdout. Conditional omits this discount. Both use current fit, held-out fit, disagreement and pilot prediction. Reverse changes the sign of the propagated response at the same gate. It does not reverse and refit the training movie. On far narrow Radial, error falls from .75513 to .00612 using Adaptive. On the narrow Turn case the mean transfer coefficient is .0030 despite excellent historical fit. On far Thermal and Scatter the transfer is nearly disabled. We have evidence of a conditional mechanism inside this synthetic family, with little transfer to the older public recordings. The remaining question concerns its effect on new recordings.

Archives [H157](probes157/manifest.json) `aa6e0149016f7693ad063b6ffdb3b58f271f20d307182e0af1f368e7e311243e`, [H158](probes158/manifest.json) `39072c5e683ed3af9c5aec21429d3118902e6fe66d34821fb9cb6dbd4980dd30`, [H159](probes159/manifest.json) `9e1251738074b970f0a5d46fc3f292ce096c30bdbac60c30bfb08273e00e52d7`.
