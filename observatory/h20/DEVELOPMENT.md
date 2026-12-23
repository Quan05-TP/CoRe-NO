# Development using previously observed cases only

These experiments use 132,864 simulation windows for training and
8,448 each for validation, design and calibration. Sources receive
equal batch weights. The [reduced bank](../h19/local.py) uses
`replacement="pulse_regular"` and contains 28,416 labeled space-time
patches in the fitting partition. The first 16 readings have no exact
matches across splits except for constant zero rows (eight in training,
one in design). No pilot in the 432, 1,200 or 66 additional exterior
rows matches a training, validation, design or calibration pilot, or
another additional pilot. Exact comparison does not exclude near matches.
The [separate provenance checks](DATA.md) have a different purpose.

## Acquisition

The decision space consists of [64 arrays](packets.py). Each begins
with 26 measurements including 16 mandatory readings. The next action
selects 24 and the last selects another 25. For each simulation in
the design and calibration folds, [cache](pilots.py) the predictions of
12 readers on all possible arrays. Average risks, never predictions.
Train the [second action](utility.py) on design and the first on the
realized results of that rule on calibration. Only the selected signal
is returned to the policy before the next choice. This is retrospective
selection from archives. It assumes the measurement values are
retrievable on request.

Percentage improvement vs predicting zero change averaged across readers.
Rows for learned acquisition average all 20 settings in
[menu_dev](menu_dev.py). Cases are six historical panels, in order
128, 128, 400, 96, 273 and 40. These means say nothing about seed stability.

|Rule|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Long, fixed 0|9.49|19.37|0.52|−2.00|17.53|3.99|
|Recent, fixed 9|8.77|17.29|0.57|−1.00|16.73|1.44|
|Fixed 2 selected on these data|9.83|19.24|0.49|−1.84|17.88|4.06|
|Fixed chosen on calibration|7.87|17.74|0.64|−1.00|17.32|2.38|
|One decision|9.16|18.66|0.71|−0.96|17.33|3.48|
|Binary|9.14|19.01|0.68|−1.42|17.04|3.25|
|Greedy initial, adaptive last|8.95|18.91|0.77|−1.06|18.00|3.37|
|Two decision values|8.81|18.75|0.78|−1.01|17.62|3.47|

Choosing two actions has so far transferred less well than fixed 0 on
both wave media and on forced heating. The design advantage on simulated
targets does not justify choosing a different array on each real system.

## Spatial symmetry and level

Six arrays (0, 9, 2, 18, 23, 55), two seeds (422173 and 745403),
8,192 updates per fit, 288 examples per update. [Gauge](gauge.py)
uses signed and unsigned reflections with shared weights. Average
percentage improvements over Hold from [the screen](gauge_dev.py).

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|pace-direct|9.39|19.37|0.68|−1.28|19.27|6.28|
|absolute-direct|10.16|20.79|0.61|−1.61|18.24|6.51|
|pace-phase|10.01|20.51|0.78|−1.18|19.68|3.46|
|pace-rigid|9.93|19.24|0.68|−1.21|20.47|5.03|
|common-direct|9.95|19.72|0.67|−1.36|19.36|6.79|
|equal-direct|9.91|19.88|0.60|−1.30|18.90|7.28|
|floor-direct|9.63|19.14|0.80|−1.48|19.11|4.00|
|absolute-phase|9.54|19.85|0.97|−1.38|18.45|3.84|

Using absolute level can inform some wave predictions, but loses
invariance to a common unknown scalar offset. The unsigned/signed
gate has no clear advantage on these data. In particular the
unconditional equal mixture has a larger mean gain on heating.

## Is the forecast preferable to predicting zero?

[Fit a joint law of directional projection and perpendicular norm](DECISION.md).
Average 10 model fits (five variants, same two seeds), fixed 0. The
[separate calibration](reliability.py) uses only simulated calibration
episodes, sampled uniformly over the 64 arrays. The Brier score is
smaller for each panel. There is little evidence that the calibrated
probabilities order the recoverable wave examples well. In particular
a lower Brier score does not imply a higher AUROC.

|Metric|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Raw Brier|.224|.200|.254|.297|.166|.259|
|Calibrated Brier|.222|.195|.248|.265|.165|.243|
|Raw AUROC|.515|.552|.538|.447|.742|.621|
|Calibrated AUROC|.513|.555|.539|.451|.750|.599|
|Gain when raw utility is positive|10.04|20.53|0.67|−1.90|19.41|5.43|
|Gain when calibrated utility is positive|10.05|20.52|0.65|−1.60|19.43|5.42|

The last two rows use zero predictions elsewhere and count all cases.
