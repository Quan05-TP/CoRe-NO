# Do recovered observation coordinates transfer?

These are development measurements on already scored archives. The
newest eight flank readings are part of the original budget of 75.
Neither a new sensor nor an interior label is supplied. See
[the reader](chart.py), [reveal interventions](chart_value.csv),
[development fits](../relay35/development/chart/scores.csv),
[second archive](../relay35/development/chart/replay30.csv),
[depth](../relay35/development/chart/phase.csv) and
[cost](../relay35/development/chart/clocks.csv).

## Observation chart

Using the remaining 67 readings, each of four reflected views
forecasts an eight-vector μ and a lower triangular L with positive
diagonal. The response coordinates z = L(o − μ) are bijective in the
unseen measurements o, prior to saturation. The held-out likelihood
uses ‖z‖²/2 − log det L. The response is an early field plus a map
with no constant term in a polynomial feature map of bounded z. In
each view o = μ forces zero update. In measurement units the four
estimates of μ can differ. Use one least squares imputation in physical
units across the views and evaluate the complete model again. This
is more stringent than measuring performance against the early head.

One local seed 3509681, 8,192 steps or 40 seconds, batch 32 per block,
uses the expanded bank without the last shear extension. Historical
skill is 100 times one minus the ratio of mean spatial errors to
holding the last value. Positive value below means fewer errors using
the actual readings, in percentage points of that skill. Fixed steps,
native units. Small numerical differences arise from CUDA and CPU
replays. No uncertainty across fits can be inferred here.

|Panel|Chart skill|Value of eight actual readings|
|---|---:|---:|
|H29 Wave-Layer|23.98|1.09|
|H29 Wave-Gauss|22.71|.24|
|H29 Devito In|45.69|.10|
|H29 Devito Out|50.33|1.46|
|H29 Roll H|−.96|−.26|
|H29 Roll V|11.99|2.07|
|H30 Devito|31.72|about 0|
|H30 Mantle1|−6.5|−3.46|
|H30 Mantle2|−10.3|1.02|
|H30 AFiD|−6.7|−.79|
|H30 Cube|−3.9|.77|

The coordinate map guarantees neither useful measurements nor unique
propagation. Reversing the orientation and refitting, or using an
unconstrained output, can do as well in deep cells. ChartNoAdapt and
ChartPure implement one function. ChartField and ChartLoose also
duplicate one another. Do not count these as independent evidence.

## Three source partitions

A covariance law fitted on the same histories as the action table
can seem far more predictive there than at deployment. Split simulated
groups before sampling 192 cases in each of 50 strata for each role.
The three roles are fitting the law, fitting the decision and checking
the realized improvement of that fixed decision. The last role uses
held-out outcomes to estimate a grid of step sizes including zero.
The forecasts never fit any evaluation labels or use other evaluation
cases. The robust step is a sensitivity analysis to contamination,
not a calibration guarantee on arbitrary physics.

[Controlled replay](overlap.py) · [equal-count results](overlap.csv)
· [broader screen](splitdev.csv). The equal-count intervention changes
the 9,600 rows of the covariance fit alone. The local motion memory
and wave searches are reduced in both arms. The broader screen uses
the same disjoint configuration. Reproduce with overlap.run and
audit.run using size 192, tiny true and the development model list
at this commit. The H29 and H30 panels used here are development data.

|Chart, fixed steps|Full reused|Full disjoint|Verify reused|Verify disjoint|
|---|---:|---:|---:|---:|
|H29 Roll V|−7.11|11.18|2.58|11.34|
|H30 Wave-Layer|10.63|23.21|12.54|22.79|
|H30 Devito|34.45|40.76|36.35|40.73|
|H30 Mantle1|−4.99|−.30|−3.62|−.42|
|H30 Mantle2|−106.47|−12.01|−34.94|−10.23|
|H30 AFiD|−28.32|−2.32|−.83|−3.54|
|H30 Cube|−10.81|−2.21|3.09|1.69|

The effect on unverified actions is substantial. The verification
stage also has failures. The thermal results leave a directional
problem even after controlling for the reuse of source trajectories.
On H30 Devito, removing the wave terms lowers Full to 31.5 and
turning their propagation around lowers it to 31.3. Free.Verify,
which discards the neural field, already gets 40.3. The new model
has yet to show an independent advantage over the shared physics.
