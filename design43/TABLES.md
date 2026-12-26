# H43 paired comparison

[Protocol](DECISION.md) / [Checks](SCORING.md) / [Receipt](return.json) / [Data](report)

One prespecified predictor, **Coupling.Learned**, at 75 measurements. Each risk is the mean spatial RMS error of the signed central change, divided by the corresponding zero-change error. Positive percentages of relative error reduction favor the nominee. Brackets give paired 95% pointwise intervals from 10,000 resamples. Counts give positive paired signs among eight training seeds. Reselection within a control pool occurs for every seed and resample.

## Registered checks

A pass requires all eight gains and the lower confidence limit to be positive at both 32,768 updates and the 270 s training cap. For broad transfer, every one of the five replicated external panels and the equal-weight mean must pass. The five share some physics and instruments.

* Per-system practical leaders **fail**

* Practical and exact readout replay **fail**

* Rotating convection against practical leaders **fail**

* Rotating convection and exact readout replay **fail**

|Control pool|Passes on five panels|Passes on their mean|All six|
|---|---:|---:|---:|
|practical|0/5|0|no|
|same|0/5|0|no|
|fixed|0/5|0|no|
|adaptive|0/5|0|no|
|study|0/5|0|no|
|trace|5/5|1|yes|
|stack|5/5|1|yes|
|hold|3/5|1|no|
|single|0/5|0|no|
|ablation|0/5|0|no|

## Fixed comparison by panel

Air (one room) and Control (one independent group) are descriptive only. Roll and Pulse are additional held states from development simulators. The practical pool compares methods with equal report budgets. Same replays six decoders with the nominee's exact observations.

|Panel|Groups|Risk|Best practical|Gain %|Best same|Gain %|
|---|---:|---:|---:|---:|---:|---:|
|Cylinder|72|0.90147|Choice.3|0.15 [-0.43, 0.62] 5/8|Choice.Replay|0.26 [-0.24, 0.61] 4/8|
|Control|1|0.94980|Attention.Only|-1.61 [-2.00, -1.25] 0/8|Choice.Replay|-0.40 [-0.82, 0.05] 1/8|
|FSI|5|0.97983|Attention.Only|-2.65 [-4.45, -1.36] 0/8|Balanced.Replay|0.02 [-0.62, 0.19] 2/8|
|Foil|6|0.80905|Choice.Cap|-0.26 [-1.32, 0.63] 2/8|Choice.Replay|0.02 [-1.08, 0.72] 2/8|
|Air|1|0.75074|Balanced.3|-5.90 [-7.24, -4.66] 0/8|DensePolicy.Replay|-2.97 [-3.98, -1.97] 0/8|
|RIHAC|9|1.09565|Hold|-9.56 [-12.82, -6.63] 0/8|DensePolicy.Replay|-1.53 [-2.51, -0.81] 0/8|
|Heated|23|0.71179|Position.Only|-2.13 [-4.53, -0.16] 1/8|Focused.Replay|0.29 [-3.10, 1.86] 2/8|
|Roll8|32|0.86393|DenseSpace.Only|-1.24 [-3.84, 0.52] 1/8|Focused.Replay|-0.02 [-2.34, 1.71] 3/8|
|Roll14|32|0.57611|DenseSpace.Only|-1.57 [-6.67, 1.72] 0/8|Paths.Replay|1.98 [-1.62, 3.71] 5/8|
|Roll13|32|0.31053|DensePolicy.Slope|-5.44 [-14.44, -1.24] 1/8|DensePolicy.Replay|-5.40 [-13.36, 1.50] 0/8|
|Pulse2|576|0.44950|Balanced.Learned|1.57 [-0.76, 3.25] 8/8|Paths.Replay|1.64 [-0.81, 2.90] 5/8|
|Pulse6|576|0.48396|Choice.Cap|-0.14 [-3.16, 1.14] 1/8|Choice.Replay|-0.04 [-2.19, 1.71] 2/8|
|Pulse14|576|0.66756|Choice.Learned|0.06 [-2.27, 1.35] 3/8|Choice.Replay|0.74 [-1.12, 1.73] 5/8|

## Fixed pooled risks

The per-panel rule takes the mean of different best comparator risks. Common uses the same comparator in every panel. Both use equal panel weights. Study includes current variations and ablations. Public and Flow include a singleton, so the displayed intervals cannot capture its sampling uncertainty.

|Group|Pool|Risk|Per-panel gain %|Common gain %|Common selection|
|---|---:|---:|---:|---:|---:|
|Flow|practical|0.91004|-1.14 [-1.74, -0.70] 0/8|-0.09 [-0.48, 0.23] 3/8|Choice.3|
|Flow|same|0.91004|-0.03 [-0.41, 0.14] 2/8|-0.01 [-0.32, 0.29] 5/8|Choice.Replay|
|Flow|study|0.91004|-1.39 [-1.94, -1.02] 0/8|-0.60 [-0.88, -0.32] 0/8|Focused.1|
|Flow|trace|0.91004|19.40 [16.85, 20.68] 8/8|19.40 [16.85, 20.68] 8/8|Trace|
|Flow|stack|0.91004|99.98 [99.98, 99.98] 8/8|99.98 [99.98, 99.98] 8/8|CenterAKR|
|Flow|hold|0.91004|9.00 [6.68, 10.22] 8/8|9.00 [6.68, 10.22] 8/8|Hold|
|Flow|single|0.91004|-0.37 [-0.63, -0.21] 0/8|-0.36 [-0.58, -0.12] 1/8|Coupling.1|
|Public|practical|0.88548|-3.22 [-3.96, -2.60] 0/8|-0.79 [-1.27, -0.34] 0/8|Balanced.3|
|Public|same|0.88548|-0.60 [-1.13, -0.38] 0/8|0.20 [-0.26, 0.30] 1/8|Balanced.Replay|
|Public|study|0.88548|-3.50 [-4.28, -2.96] 0/8|-0.90 [-1.32, -0.64] 0/8|Paths.3|
|Public|trace|0.88548|47.92 [45.76, 49.54] 8/8|47.92 [45.76, 49.54] 8/8|Trace|
|Public|stack|0.88548|99.98 [99.98, 99.98] 8/8|99.98 [99.98, 99.98] 8/8|CenterAKR|
|Public|hold|0.88548|11.45 [10.02, 12.31] 8/8|11.45 [10.02, 12.31] 8/8|Hold|
|Public|single|0.88548|-1.06 [-1.51, -0.78] 0/8|-0.78 [-1.17, -0.43] 0/8|Coupling.3|
|Convection|practical|0.58352|-2.07 [-4.99, -0.67] 0/8|-1.63 [-3.98, 0.36] 1/8|DenseSpace.Only|
|Convection|same|0.58352|-0.25 [-2.58, 1.17] 0/8|0.89 [-1.29, 2.03] 6/8|DensePolicy.Replay|
|Convection|study|0.58352|-2.24 [-5.50, -1.77] 0/8|-1.63 [-4.06, -0.57] 0/8|DenseSpace.Only|
|Convection|trace|0.58352|44.38 [39.34, 48.86] 8/8|44.38 [39.34, 48.86] 8/8|Trace|
|Convection|stack|0.58352|99.98 [99.98, 99.99] 8/8|99.98 [99.98, 99.99] 8/8|CenterAKR|
|Convection|hold|0.58352|41.65 [36.43, 46.33] 8/8|41.65 [36.43, 46.33] 8/8|Hold|
|Convection|single|0.58352|0.77 [-0.16, 1.24] 2/8|0.94 [0.01, 1.48] 2/8|Coupling.3|
|Echo|practical|0.53367|0.43 [-1.21, 1.05] 3/8|0.85 [-0.44, 1.69] 5/8|Balanced.Static|
|Echo|same|0.53367|0.76 [-0.59, 1.40] 5/8|1.26 [0.07, 1.96] 7/8|Choice.Replay|
|Echo|study|0.53367|-0.49 [-2.17, -0.37] 0/8|-0.39 [-1.54, 0.01] 1/8|NoLong.Learned|
|Echo|trace|0.53367|67.34 [65.44, 69.13] 8/8|67.34 [65.44, 69.13] 8/8|Trace|
|Echo|stack|0.53367|99.99 [99.99, 99.99] 8/8|99.99 [99.99, 99.99] 8/8|CenterAKR|
|Echo|hold|0.53367|46.63 [44.70, 48.46] 8/8|46.63 [44.70, 48.46] 8/8|Hold|
|Echo|single|0.53367|0.68 [-0.25, 1.41] 8/8|0.68 [-0.21, 1.56] 8/8|Coupling.0|
|Transport|practical|0.90372|-6.51 [-8.69, -4.50] 0/8|-0.58 [-2.19, 0.34] 3/8|Position.Only|
|Transport|same|0.90372|-0.81 [-2.26, -0.00] 2/8|0.05 [-1.42, 0.71] 2/8|Balanced.Replay|
|Transport|study|0.90372|-6.99 [-9.39, -5.01] 0/8|-1.18 [-2.53, -0.62] 0/8|Paths.3|
|Transport|trace|0.90372|56.12 [51.14, 59.77] 8/8|56.12 [51.14, 59.77] 8/8|Trace|
|Transport|stack|0.90372|99.98 [99.97, 99.98] 8/8|99.98 [99.97, 99.98] 8/8|CenterAKR|
|Transport|hold|0.90372|9.63 [7.86, 11.29] 8/8|9.63 [7.86, 11.29] 8/8|Hold|
|Transport|single|0.90372|-0.84 [-1.92, -0.18] 0/8|-0.74 [-1.77, -0.00] 0/8|Coupling.3|
|Replicated|practical|0.89956|-3.13 [-4.12, -2.29] 0/8|-0.08 [-0.77, 0.53] 3/8|Balanced.3|
|Replicated|same|0.89956|-0.26 [-0.96, 0.04] 1/8|0.22 [-0.39, 0.62] 2/8|Focused.Replay|
|Replicated|study|0.89956|-3.51 [-4.55, -2.71] 0/8|-0.46 [-0.95, -0.16] 0/8|NoPhaseJet.Learned|
|Replicated|trace|0.89956|39.86 [35.85, 42.79] 8/8|39.86 [35.85, 42.79] 8/8|Trace|
|Replicated|stack|0.89956|99.98 [99.98, 99.98] 8/8|99.98 [99.98, 99.98] 8/8|CenterAKR|
|Replicated|hold|0.89956|10.04 [8.01, 11.24] 8/8|10.04 [8.01, 11.24] 8/8|Hold|
|Replicated|single|0.89956|-0.60 [-1.07, -0.34] 0/8|-0.23 [-0.65, 0.06] 0/8|Coupling.3|

## Fixed direct contrasts

Gains in percent. Single fixes one of four programs using the same weights. The last three columns remove long-path consistency, the propagated phase output, or the gradient features. Refer to the named interventions in [the model](continuum.py) for exact definitions.

|Panel|Hold|Trace|Best AKR|Best static program|NoLong|NoPhaseJet|NoJet|
|---|---:|---:|---:|---:|---:|---:|---:|
|Cylinder|9.85|16.39|99.97|-0.20|-0.16|-0.21|0.77|
|Control|5.02|17.90|99.98|-0.16|-0.23|-0.48|0.61|
|FSI|2.02|10.28|99.98|-0.44|-0.01|-0.18|0.08|
|Foil|19.10|31.98|99.98|-0.74|0.35|0.03|0.21|
|Air|24.93|77.02|99.99|-5.15|-1.67|-0.66|-1.49|
|RIHAC|-9.56|63.88|99.98|-1.55|-0.53|-0.28|-0.64|
|Heated|28.82|34.45|99.97|0.24|-0.45|-2.02|1.41|
|Roll8|13.61|19.84|99.98|-0.03|-1.05|-0.43|1.89|
|Roll14|42.39|43.48|99.98|0.92|-1.02|-1.02|1.72|
|Roll13|68.95|70.43|99.99|2.63|-1.51|-2.47|1.70|
|Pulse2|55.05|74.98|99.99|0.71|-1.41|-0.36|-0.14|
|Pulse6|51.60|66.11|99.99|1.74|-0.01|-0.07|0.03|
|Pulse14|33.24|60.19|99.99|-0.11|0.01|-0.03|0.28|
|Replicated|10.04|39.86|99.98|-0.60|-0.17|-0.46|0.28|

## Fixed information value

First space is the fraction requesting four normal measurements first. Second space is the fraction buying lateral measurements at the second stage. Switch is the frequency of changing the second choice relative to Open, which cannot react to the four new values. Gains use the ratio of seed mean risks. The last two columns split the gap to the four-way hindsight minimum as percentages of the zero-change error. That minimum is unattainable.

|Panel|First space %|Second space %|Switch %|Gain vs Open %|vs Static %|vs Uniform %|First gap|Second gap|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Cylinder|99.35|38.90|6.56|0.02|0.01|0.11|3.39|3.11|
|Control|99.47|38.87|6.57|-0.02|-0.02|-0.05|4.09|3.87|
|FSI|99.45|41.84|5.48|0.04|0.04|-0.09|4.63|4.05|
|Foil|96.36|33.87|7.55|-0.05|-0.05|-0.30|4.84|3.97|
|Air|84.94|20.17|6.17|-0.01|-0.05|-2.55|9.19|6.73|
|RIHAC|76.72|15.19|6.35|0.06|0.07|-0.51|6.91|8.59|
|Heated|97.27|38.13|6.67|-0.01|0.00|3.54|2.68|3.94|
|Roll8|99.67|47.72|2.54|-0.04|-0.04|1.56|3.98|3.51|
|Roll14|97.50|45.10|2.86|-0.19|-0.18|4.15|3.25|2.74|
|Roll13|91.04|39.54|5.97|-0.05|-0.04|6.78|3.07|2.03|
|Pulse2|74.13|23.81|8.68|-0.07|-0.10|4.52|3.52|3.43|
|Pulse6|85.05|28.84|5.90|-0.13|-0.16|3.17|4.05|3.49|
|Pulse14|72.33|20.70|6.45|0.07|-0.00|0.97|4.50|4.88|

## Fixed confidence and retained cases

The event is a strict win against zero change. The Brier score, ten-bin absolute calibration gap and rank AUC are averaged across seeds. Any seed with constant labels gives an undefined panel AUC. Retained skill is the mean percent error reduction over zero change after keeping the most confident cases in each seed. It does not establish observability.

|Panel|Actual %|Predicted %|Brier|Calibration gap|AUC|Top 10%|Top 25%|Top 50%|All|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Cylinder|54.94|82.89|0.3350|0.2833|0.5306|24.18|18.57|13.99|9.85|
|Control|56.48|86.30|0.3427|0.3012|0.5090|16.24|10.18|6.87|5.02|
|FSI|46.72|80.77|0.3837|0.3460|0.5065|9.08|5.03|2.92|2.02|
|Foil|52.51|78.66|0.3280|0.2744|0.5844|34.14|28.74|23.45|19.10|
|Air|67.18|82.13|0.2430|0.1843|0.6626|78.72|64.63|45.25|24.93|
|RIHAC|39.94|79.09|0.4279|0.4123|0.4963|2.27|-12.06|-13.53|-9.56|
|Heated|63.12|90.06|0.2931|0.2746|0.7071|33.23|31.64|30.25|28.82|
|Roll8|54.14|94.58|0.4080|0.4102|0.6386|49.93|36.09|24.51|13.61|
|Roll14|77.34|96.87|0.2050|0.1955|0.7690|75.74|68.78|61.02|42.39|
|Roll13|96.29|98.27|0.0359|0.0232|0.6976|91.43|89.88|83.91|68.95|
|Pulse2|80.36|84.62|0.1093|0.0654|0.8781|76.74|72.53|64.21|55.05|
|Pulse6|85.98|95.61|0.1188|0.1003|0.8080|76.90|73.27|66.08|51.60|
|Pulse14|76.04|91.65|0.1901|0.1680|0.7908|71.27|64.73|52.54|33.24|

## Time comparison by panel

Air (one room) and Control (one independent group) are descriptive only. Roll and Pulse are additional held states from development simulators. The practical pool compares methods with equal report budgets. Same replays six decoders with the nominee's exact observations.

|Panel|Groups|Risk|Best practical|Gain %|Best same|Gain %|
|---|---:|---:|---:|---:|---:|---:|
|Cylinder|72|0.90847|DenseSpace.Only|0.46 [-0.13, 0.86] 6/8|Focused.Replay|0.39 [-0.05, 0.80] 6/8|
|Control|1|0.96125|Attention.Only|-0.56 [-0.97, -0.14] 1/8|Choice.Replay|0.33 [0.02, 0.61] 5/8|
|FSI|5|0.99310|Attention.Only|-2.52 [-4.06, -1.16] 0/8|Focused.Replay|0.29 [-0.29, 0.71] 5/8|
|Foil|6|0.81776|DensePolicy.2|0.42 [-0.75, 1.13] 5/8|Choice.Replay|0.51 [-0.62, 1.07] 5/8|
|Air|1|0.78340|Balanced.3|-4.25 [-5.73, -2.83] 0/8|Paths.Replay|-1.02 [-2.42, 0.58] 1/8|
|RIHAC|9|1.11719|Hold|-11.72 [-15.65, -7.88] 0/8|Focused.Replay|-0.28 [-1.44, 0.22] 0/8|
|Heated|23|0.72162|Position.Only|-1.81 [-5.08, 1.43] 1/8|Focused.Replay|-0.69 [-2.77, 0.96] 1/8|
|Roll8|32|0.87085|DenseSpace.Only|-0.98 [-3.57, 0.86] 1/8|Focused.Replay|-0.03 [-2.06, 1.72] 4/8|
|Roll14|32|0.57733|DenseSpace.Only|-1.84 [-6.24, 1.67] 0/8|Balanced.Replay|2.25 [-1.84, 4.67] 6/8|
|Roll13|32|0.31013|DenseMix.Only|-2.54 [-11.93, 1.29] 2/8|DensePolicy.Replay|-0.27 [-9.72, 3.60] 5/8|
|Pulse2|576|0.44948|Balanced.Learned|1.99 [-0.86, 4.29] 6/8|Paths.Replay|1.03 [-1.50, 3.10] 4/8|
|Pulse6|576|0.48878|Choice.0|-0.30 [-3.45, 1.24] 1/8|Choice.Replay|-0.43 [-3.00, 1.56] 2/8|
|Pulse14|576|0.67709|DensePolicy.2|-0.34 [-2.91, 0.82] 1/8|DensePolicy.Replay|0.01 [-2.22, 1.20] 2/8|

## Time pooled risks

The per-panel rule takes the mean of different best comparator risks. Common uses the same comparator in every panel. Both use equal panel weights. Study includes current variations and ablations. Public and Flow include a singleton, so the displayed intervals cannot capture its sampling uncertainty.

|Group|Pool|Risk|Per-panel gain %|Common gain %|Common selection|
|---|---:|---:|---:|---:|---:|
|Flow|practical|0.92014|-0.60 [-1.18, -0.19] 0/8|0.57 [0.18, 0.83] 7/8|Choice.3|
|Flow|same|0.92014|0.38 [0.04, 0.57] 7/8|0.57 [0.22, 0.77] 8/8|Choice.Replay|
|Flow|study|0.92014|-0.96 [-1.52, -0.63] 0/8|-0.27 [-0.63, -0.03] 0/8|Focused.1|
|Flow|trace|0.92014|18.51 [15.88, 19.84] 8/8|18.51 [15.88, 19.84] 8/8|Trace|
|Flow|stack|0.92014|99.98 [99.98, 99.98] 8/8|99.98 [99.98, 99.98] 8/8|CenterAKR|
|Flow|hold|0.92014|7.99 [5.54, 9.30] 8/8|7.99 [5.54, 9.30] 8/8|Hold|
|Flow|single|0.92014|-0.02 [-0.35, 0.06] 0/8|0.05 [-0.16, 0.16] 5/8|Coupling.1|
|Public|practical|0.90040|-3.01 [-3.94, -2.28] 0/8|0.26 [-0.30, 0.74] 6/8|Balanced.3|
|Public|same|0.90040|-0.03 [-0.53, 0.23] 1/8|0.32 [-0.07, 0.66] 5/8|Focused.Replay|
|Public|study|0.90040|-3.85 [-4.82, -3.14] 0/8|-0.94 [-1.53, -0.62] 0/8|Focused.3|
|Public|trace|0.90040|47.04 [44.91, 48.65] 8/8|47.04 [44.91, 48.65] 8/8|Trace|
|Public|stack|0.90040|99.98 [99.98, 99.98] 8/8|99.98 [99.98, 99.98] 8/8|CenterAKR|
|Public|hold|0.90040|9.96 [8.42, 10.92] 8/8|9.96 [8.42, 10.92] 8/8|Hold|
|Public|single|0.90040|-0.99 [-1.50, -0.68] 0/8|-0.88 [-1.32, -0.53] 0/8|Coupling.3|
|Convection|practical|0.58610|-1.53 [-4.26, -0.13] 0/8|-0.91 [-3.31, 1.11] 2/8|DenseSpace.Only|
|Convection|same|0.58610|0.69 [-1.86, 1.80] 3/8|1.23 [-0.63, 2.51] 6/8|Focused.Replay|
|Convection|study|0.58610|-1.99 [-5.16, -1.26] 0/8|-0.91 [-3.64, -0.15] 0/8|NoLong.Learned|
|Convection|trace|0.58610|44.13 [39.10, 48.63] 8/8|44.13 [39.10, 48.63] 8/8|Trace|
|Convection|stack|0.58610|99.98 [99.98, 99.99] 8/8|99.98 [99.98, 99.99] 8/8|CenterAKR|
|Convection|hold|0.58610|41.39 [36.18, 46.08] 8/8|41.39 [36.18, 46.08] 8/8|Hold|
|Convection|single|0.58610|0.56 [-0.18, 1.00] 2/8|0.88 [0.03, 1.28] 3/8|Coupling.3|
|Echo|practical|0.53845|0.33 [-1.51, 1.09] 1/8|0.71 [-0.71, 1.78] 5/8|Balanced.Open|
|Echo|same|0.53845|0.16 [-1.28, 0.98] 2/8|0.93 [-0.32, 1.74] 6/8|Paths.Replay|
|Echo|study|0.53845|-0.74 [-2.46, -0.55] 0/8|-0.54 [-1.74, -0.06] 0/8|NoLong.Learned|
|Echo|trace|0.53845|67.05 [65.16, 68.83] 8/8|67.05 [65.16, 68.83] 8/8|Trace|
|Echo|stack|0.53845|99.99 [99.99, 99.99] 8/8|99.99 [99.99, 99.99] 8/8|CenterAKR|
|Echo|hold|0.53845|46.16 [44.20, 47.99] 8/8|46.16 [44.20, 47.99] 8/8|Hold|
|Echo|single|0.53845|0.67 [-0.40, 1.28] 7/8|0.67 [-0.25, 1.54] 7/8|Coupling.0|
|Transport|practical|0.91941|-7.61 [-10.39, -5.13] 0/8|-0.28 [-1.99, 0.68] 2/8|DenseMix.Only|
|Transport|same|0.91941|-0.44 [-1.62, 0.21] 1/8|-0.44 [-1.49, 0.53] 3/8|Focused.Replay|
|Transport|study|0.91941|-8.48 [-11.29, -6.02] 0/8|-1.51 [-3.25, -0.64] 0/8|Focused.3|
|Transport|trace|0.91941|55.36 [50.47, 58.98] 8/8|55.36 [50.47, 58.98] 8/8|Trace|
|Transport|stack|0.91941|99.98 [99.97, 99.98] 8/8|99.98 [99.97, 99.98] 8/8|CenterAKR|
|Transport|hold|0.91941|8.06 [5.91, 10.07] 8/8|8.06 [5.91, 10.07] 8/8|Hold|
|Transport|single|0.91941|-1.07 [-2.34, -0.10] 0/8|-1.07 [-2.31, -0.02] 0/8|Coupling.3|
|Replicated|practical|0.91163|-3.33 [-4.55, -2.35] 0/8|0.75 [-0.06, 1.19] 7/8|DenseSpace.Only|
|Replicated|same|0.91163|0.06 [-0.55, 0.36] 1/8|0.17 [-0.36, 0.70] 3/8|Focused.Replay|
|Replicated|study|0.91163|-3.95 [-5.19, -2.99] 0/8|-0.31 [-1.01, -0.04] 0/8|Coupling.3|
|Replicated|trace|0.91163|39.05 [35.08, 41.94] 8/8|39.05 [35.08, 41.94] 8/8|Trace|
|Replicated|stack|0.91163|99.98 [99.98, 99.98] 8/8|99.98 [99.98, 99.98] 8/8|CenterAKR|
|Replicated|hold|0.91163|8.84 [6.67, 10.16] 8/8|8.84 [6.67, 10.16] 8/8|Hold|
|Replicated|single|0.91163|-0.47 [-1.07, -0.11] 0/8|-0.31 [-0.81, 0.07] 0/8|Coupling.3|

## Time direct contrasts

Gains in percent. Single fixes one of four programs using the same weights. The last three columns remove long-path consistency, the propagated phase output, or the gradient features. Refer to the named interventions in [the model](continuum.py) for exact definitions.

|Panel|Hold|Trace|Best AKR|Best static program|NoLong|NoPhaseJet|NoJet|
|---|---:|---:|---:|---:|---:|---:|---:|
|Cylinder|9.15|15.74|99.97|0.06|-0.08|-0.24|0.76|
|Control|3.87|16.91|99.98|0.09|0.19|-0.39|0.83|
|FSI|0.69|9.07|99.98|0.07|0.24|0.07|0.31|
|Foil|18.22|31.24|99.98|-0.36|0.27|-0.14|0.47|
|Air|21.66|76.02|99.99|-5.61|-1.33|-0.67|-0.61|
|RIHAC|-11.72|63.17|99.98|-1.62|-0.00|0.04|-0.33|
|Heated|27.84|33.55|99.97|-0.22|-1.60|-1.49|1.11|
|Roll8|12.92|19.20|99.98|-0.15|-0.87|-0.63|1.34|
|Roll14|42.27|43.36|99.98|0.98|-0.43|0.13|2.90|
|Roll13|68.99|70.46|99.99|1.75|-1.94|-1.42|1.05|
|Pulse2|55.05|74.99|99.99|0.81|-0.94|-0.45|0.60|
|Pulse6|51.12|65.77|99.99|1.20|-0.64|-1.12|0.13|
|Pulse14|32.29|59.62|99.99|0.18|-0.21|-0.06|-0.19|
|Replicated|8.84|39.05|99.98|-0.47|-0.17|-0.28|0.40|

## Time information value

First space is the fraction requesting four normal measurements first. Second space is the fraction buying lateral measurements at the second stage. Switch is the frequency of changing the second choice relative to Open, which cannot react to the four new values. Gains use the ratio of seed mean risks. The last two columns split the gap to the four-way hindsight minimum as percentages of the zero-change error. That minimum is unattainable.

|Panel|First space %|Second space %|Switch %|Gain vs Open %|vs Static %|vs Uniform %|First gap|Second gap|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Cylinder|99.29|41.18|4.95|0.00|-0.00|0.27|3.62|3.34|
|Control|99.52|40.78|4.85|-0.05|-0.04|0.15|4.37|4.19|
|FSI|99.51|43.94|4.31|0.01|0.01|0.06|4.92|4.43|
|Foil|97.24|35.27|6.54|-0.05|-0.05|-0.01|5.06|4.40|
|Air|86.56|19.40|4.24|0.01|-0.00|-2.92|10.33|7.72|
|RIHAC|78.97|14.38|4.67|0.06|0.07|-0.49|7.88|9.68|
|Heated|97.94|36.70|6.31|-0.03|0.00|3.07|2.98|4.12|
|Roll8|99.72|46.94|2.52|0.05|0.06|1.80|3.82|3.75|
|Roll14|95.46|42.60|5.16|-0.28|-0.28|4.28|3.11|2.68|
|Roll13|86.48|35.42|7.12|0.01|-0.02|6.28|2.66|1.91|
|Pulse2|75.33|23.42|7.10|-0.20|-0.19|4.49|3.89|3.19|
|Pulse6|84.96|28.23|3.65|0.08|0.02|2.32|4.36|3.89|
|Pulse14|74.41|21.27|4.84|-0.01|0.02|1.02|4.81|5.25|

## Time confidence and retained cases

The event is a strict win against zero change. The Brier score, ten-bin absolute calibration gap and rank AUC are averaged across seeds. Any seed with constant labels gives an undefined panel AUC. Retained skill is the mean percent error reduction over zero change after keeping the most confident cases in each seed. It does not establish observability.

|Panel|Actual %|Predicted %|Brier|Calibration gap|AUC|Top 10%|Top 25%|Top 50%|All|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Cylinder|52.99|88.26|0.3810|0.3539|0.5284|21.05|16.77|12.75|9.15|
|Control|54.34|91.10|0.3897|0.3693|0.5109|11.80|8.11|5.47|3.87|
|FSI|43.30|87.29|0.4539|0.4420|0.5060|5.65|3.34|1.72|0.69|
|Foil|49.58|84.63|0.3841|0.3571|0.5800|30.91|27.07|22.69|18.22|
|Air|65.44|87.40|0.2769|0.2447|0.6561|77.02|60.18|41.10|21.66|
|RIHAC|37.54|85.79|0.4983|0.4965|0.5053|0.96|-12.79|-15.19|-11.72|
|Heated|62.00|93.16|0.3276|0.3164|0.6684|25.87|27.82|28.80|27.84|
|Roll8|53.69|96.76|0.4325|0.4341|0.6163|44.87|31.43|21.27|12.92|
|Roll14|77.76|97.95|0.2081|0.2025|0.7561|72.24|65.78|58.71|42.27|
|Roll13|96.44|98.74|0.0346|0.0271|0.6761|90.28|87.20|80.90|68.99|
|Pulse2|79.21|86.51|0.1192|0.0917|0.8829|75.66|70.97|64.84|55.05|
|Pulse6|85.79|97.39|0.1267|0.1181|0.7995|71.75|70.20|65.22|51.12|
|Pulse14|75.52|94.39|0.2058|0.1974|0.7853|66.56|59.46|49.96|32.29|

## Measured costs

Median over eight cards. Forecast seconds apply to all 45,660 windows on one card for the indicated rule at the time snapshot. They include the query ledger. Snapshots share the same fit. The fixed-step snapshot can exceed 270 seconds. Simulator and storage costs are outside the cap.

|Method|Parameters|Fixed seconds|Timed steps|Timed seconds|Forecast seconds|
|---|---:|---:|---:|---:|---:|
|Paths.Learned|3348440|131.17|67584|269.42|0.837|
|Coupling.Learned|3382680|145.29|60928|269.68|1.014|
|Focused.Learned|3382680|145.12|60928|269.80|1.019|
|March.Only|5602998|100.57|88064|269.59|0.303|
|Chart.Only|3683845|87.36|101376|269.64|0.353|
|Conv.Only|2183198|74.82|118528|269.62|0.203|
|Fourier.Only|2249822|75.90|116736|269.61|0.189|
|DeepONet.Only|4989286|58.75|150784|269.87|0.154|
|Attention.Only|2124190|93.10|95232|269.73|0.217|
|SymWide.Only|5153478|74.73|118528|269.78|0.181|
|Regress.Only|2679600|50.64|175360|269.80|0.154|
|TravelBig.Only|4192928|70.94|124928|269.78|0.246|
|OrderDense.Only|4105728|70.72|125440|269.83|0.262|
|OrderHybrid.Only|2521472|61.45|144384|269.77|0.261|
|Cone.Only|4016640|79.25|111872|269.77|0.336|
|Window.Only|4058192|87.34|101376|269.71|0.394|
|Branch.Only|2909504|79.84|111104|269.55|0.343|
|Repeat.Only|2887960|118.49|74752|269.60|0.608|
|Diagonal.Only|2887960|118.18|75008|269.59|0.583|
|Bridge.Only|2887960|118.34|75008|269.66|0.584|
|Position.Only|2887960|117.87|75264|269.77|0.608|
|DenseTime.Only|4216472|106.02|83712|269.56|0.483|
|DenseEdge.Only|4216472|106.03|83712|269.62|0.476|
|DenseMix.Only|4216472|106.10|83584|269.65|0.475|
|DenseSpace.Only|4216472|105.92|83712|269.51|0.475|
|Choice.Learned|2887960|117.40|75520|269.50|0.595|
|DensePolicy.Learned|4216472|105.10|84352|269.53|0.483|
|Balanced.Learned|2901080|108.55|81664|269.29|0.637|
|Junction.Learned|2901080|108.15|82176|269.88|0.634|
|NoPhaseJet.Learned|3382680|147.01|60160|269.54|1.030|
|NoLong.Learned|3382680|145.84|60672|269.31|1.040|
|NoJet.Learned|3382680|145.35|60928|269.42|1.031|
|Backward.Learned|3382680|145.52|60928|269.52|1.013|
|NoContinuation.Learned|3348440|132.79|66816|269.62|0.810|
|NoClosure.Learned|3348440|131.79|67328|269.64|0.846|
|NoDirection.Learned|3348440|131.64|67328|269.53|0.815|
|OnTime.Only|3382680|146.73|60416|269.49|1.017|
|OnEdge.Only|3382680|146.81|60288|269.24|0.989|
|OnMix.Only|3382680|146.77|60416|269.48|1.052|
|OnSpace.Only|3382680|146.17|60672|269.78|1.051|
|PathsTime.Only|3348440|132.63|66816|269.44|0.803|

[All inference times](report/inference.csv) include the CPU comparisons and each adaptive program separately. [Training log](report/training.csv) lists every checkpoint.

[Unit risks](report/units.csv) / [Omit one unit](report/leave.csv) / [Scale and stride](report/strata.csv) / [All direct comparisons](report/paired.csv) / [Confidence bins](report/bins.csv) / [Action frequencies](report/sensing.csv)
