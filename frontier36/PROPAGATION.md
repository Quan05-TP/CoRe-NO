# Does an exterior fit identify the interior phase?

## Summary of exploratory comparisons

Train on simulated fields only. Reuse [H29](../inverse29/RESULTS.md)
and [H30](../escape30/RESULTS.md) as historical development sets. These
are 44 fits with a common draw at 8,192 updates and one seed 3509681.
The independent unit is not the number of fit variants. Each number
is skill in percent over no change, based on the mean of within-window
center RMSE. Report both the fixed and 40-second trajectory endpoints,
all 44 simulator settings and the other historical panels in the
linked tables. No new reserved evaluation was opened to prepare this
document.

* [Estimated modal power](../relay35/dispersion.py) uses a common
  rotating synthesis at the observed and query coordinates. Compare
  [scores](../relay35/development/dispersion/scores.csv),
  [shift](../relay35/development/dispersion/replay30.csv),
  [depth](../relay35/development/dispersion/phase.csv) and
  [costs](../relay35/development/dispersion/clocks.csv).
* [Predicted phase and line step](bridge.py) starts with a conditional
  complex amplitude and then assimilates differences. Compare
  [scores](../relay35/development/bridge/scores.csv),
  [shift](../relay35/development/bridge/replay30.csv),
  [depth](../relay35/development/bridge/phase.csv) and
  [costs](../relay35/development/bridge/clocks.csv).

The first six columns are H29. The last four are H30. In and Out use
different Devito evaluations. H30 D is the separate H30 Devito panel.

|Model|Layer|Gauss|In|Out|H|V|H30 D|Mantle1|Mantle2|AFiD|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Dispersion|18.20|17.60|41.14|46.77|−2.33|6.97|25.68|−4.90|−16.16|−5.11|
|DispDirect|23.70|23.24|45.98|52.27|−2.49|11.43|33.73|−7.85|−19.96|−2.39|
|DispSkip|24.38|22.68|43.94|50.48|−2.66|8.07|31.32|−2.41|−21.63|−0.83|
|DispHybrid|24.22|22.44|47.31|52.83|−2.08|10.44|33.05|−2.02|−22.55|−3.03|
|Relay|23.89|22.45|46.08|49.19|−2.63|11.03|31.17|−6.49|−17.77|−2.25|
|RelayPrior|23.40|22.80|45.64|51.97|−2.22|10.13|33.06|−2.29|−20.02|−2.48|
|RelayZero|18.38|18.98|32.10|38.77|−1.96|8.06|21.98|−6.20|−23.12|−4.28|
|RelayNoLag|23.30|21.97|46.36|52.10|−2.35|11.14|31.07|−6.32|−23.46|−1.69|
|RelaySwap|22.79|22.03|45.50|53.34|−2.08|10.89|31.92|−6.05|−16.45|−0.82|
|RelayNative|24.16|23.43|45.84|51.42|−1.16|13.35|31.96|3.68|−17.47|−10.07|

For the line step let H map coefficients to observed changes, let W
be positive diagonal and let e be the residual around the estimated
coefficients. Write g = Hᵀe and u = Wg. A step of size

    (gᵀu) / (‖Hu‖² + λ gᵀu)

minimizes ‖e − αHu‖² + λ α² uᵀW⁻¹u along u when the denominator
is positive. A positive floor in the implementation can shorten
the step. The objective still cannot increase in exact arithmetic.
There is **no corresponding guarantee** in the unseen region. A mode
in the null space of H can have a large query response. Also, if
two states give exactly the same H observation and distinct desired
outputs y₁ and y₂, any single reconstruction has maximum error at
least half their distance by the triangle inequality.

RelayZero shows that removing the proposed latent coefficients hurts
on the two H29 Devito sets. However, training with permuted targets
in the synthesis (RelaySwap, never permuting actual labels) still
produces 53.34 on Out. The model can compensate by changing the
estimated coefficients. Removing the explicit lag cue leaves the
full history in the model. It does not isolate time information.
The weak performance of Dispersion against DispDirect, and the
strength of RelayPrior, caution against interpreting a reduction in
exterior error as evidence of interior transmission.

## A more explicit arrival model

[Arrival hypotheses](arrival.py) use projected travel time, source
curvature, unknown peak time, frequency and a delayed component.
Each hypothesis integrates four amplitudes under a linear Gaussian
model of centered levels and marginalizes scale. The truncated
mixture retains the 32 most likely hypotheses. Compare [16,384](arrival16.csv)
and [65,536](arrival65.csv) samples of the latent parameter space.
Temperature in the file is a multiplier on log posterior evidence.
The reverse control changes only the unobserved propagation direction
using the same exterior information and weights. The high subset
uses an above-median exterior projection per development panel,
so this column does not describe a deployable decision.

At 65,536 hypotheses and multiplier .115, the early synthetic pulse
scores 15.96 versus −3.63 with the propagation reversed. Making the
pulse diffuse scores −1.99 versus −10.63. For Devito In the figures
are 13.56 and −5.44, for Devito Out −.93 and −2.14 and for H30 D
4.64 and −8.35. Mantle1 gets 92% peak projection but predicts about
46 times the correct average magnitude, losing badly. This estimator
can distinguish some directions in the wave simulator. Inferring a
usable change on arbitrary systems requires more than a likelihood
over plausible arrivals.

Reproduce using [arrival_pilot.pilot](arrival_pilot.py),
[study.run](../relay35/study.py), [history.compile_models](../relay35/history.py)
and [replay.compare](../relay35/replay.py). Use the PILOT lists of
dispersion and bridge with expanded=True. The two temperature lists
are (.4,) on CPU and (.115,.4,1.) on CUDA respectively.
