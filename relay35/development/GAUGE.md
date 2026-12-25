# Unit, zero and forecast amplitude

These tests use only historical H29 and the simulators. H35 held-out
outcomes remain sealed. All percentages are skill relative to predicting
zero increment, with the mean per-sample spatial RMSE as risk. A
negative value is a loss to the no-change predictor.

## Is the measurement unit a shortcut?

[Reader](../gauge.py) · [Scores](gauge/scores.csv) ·
[Depth](gauge/phase.csv) · [Clock](gauge/clocks.csv)

For a per-sample change of unit and offset x' = a x + b, a > 0, a
change forecast should transform by a whenever the offset and unit are
arbitrary. Subtract the exterior mean from the levels and divide by
their RMS. Independently normalize differences by the exterior RMS
change t and return a multiple of t. Dimensionless rates, ratios of
slope magnitudes and acceleration, and a candidate orientation estimate
are unchanged by the action on x. The fitted whitening and network are
held fixed. Thus this construction transforms exactly away from the
floating-point floors. Test the transformation over 12 orders of
magnitude and verify zero output for a constant history. ClockMean
deliberately restores the measured mean and log amplitude in place of
two dimensionless statistics. Cues also changes the reflection rule.
The alternative soft parity rule ClockMix uses a weighted sign on the
reflected views. It attenuates ambiguous contributions.

|Model|Layer|Gauss|Periodic|Devito in|Devito out|Roll H|Roll V|
|---|---:|---:|---:|---:|---:|---:|---:|
|Clock|22.02|22.25|13.11|45.69|50.45|−1.61|10.45|
|ClockMean|22.49|22.62|12.64|45.27|50.45|−.70|10.76|
|ClockMix|21.10|20.50|12.83|47.17|50.25|−1.58|10.84|
|ClockOdd|19.15|20.56|12.01|46.12|50.56|−2.06|10.78|
|ClockCuesBig|23.31|23.32|12.34|46.88|52.26|−1.76|9.91|
|ClockScale|21.95|22.82|14.51|44.53|48.11|−1.17|10.63|
|[Cues](chain/scores.csv)|22.16|22.96|12.66|46.19|50.96|−.76|12.70|

One seed, exactly 8,192 updates. The identical draw hash also appears
in the earlier Cues trial. All 18 arms lose on Roll H on both clocks.
There is a price to discarding native scale in this development setting.
A difference between these arms cannot tell whether scale remains a
valid clue in an unfamiliar instrument. For ClockScale the target RMS
enters only the training objective.

## Finite decisions between two stages of training

[Code](../snapshots.py) · [Scores](selection.csv) ·
[Ranking and reliability](reliability.csv)

Replay eight H34 training trajectories on CPU. The same moving-average
checkpoints at 8,192 and 24,576 updates give forecasts A and B. The
action space contains zero and 35 nonzero choices r[(1−b)A + bB].
For each action estimate its expected reduction of spatial RMSE divided
by max(RMS(A), RMS(B)), and its probability of beating zero. The scale
is known at prediction, so the expected scaled reduction maximizer is
the same as for unscaled conditional risk at fixed inputs. The triangle
inequality bounds each label by 1.25 in absolute value. Fit 32 randomized
regression trees on 384 observations in each of 32 simulator calibration
conditions. The two heads use a shared partition. Maximize expected
reduction, not the probability of a win. No measured-field outcome is
used for the fit. Only unit-sensitive models also get a separate
post-training unit conversion test.

|Panel|A|B|Mean of A,B|Decision|Wins against B|AUROC|
|---|---:|---:|---:|---:|---:|---:|
|Layer|23.21|25.06|24.92|24.91|2/8|.542|
|Gauss|22.08|24.43|24.16|24.25|2/8|.502|
|Periodic|12.92|12.35|13.89|13.53|7/8|.539|
|Devito in|50.30|53.62|52.81|53.41|1/8|.721|
|Devito out|53.77|57.57|57.13|57.39|3/8|.702|
|Roll H|−1.44|−3.04|−1.74|−.96|8/8|.449|
|Roll V|10.40|6.90|10.06|10.24|8/8|.520|

Means over the eight models, native units. These are correlated
comparisons with one seed each. The AUROC asks which windows beat
no-change after the decision. On Roll H the top half by confidence
still scores −1.82%. Among these methods, attenuation can reduce
the harm of late training without identifying horizontal propagation.
This replay uses two inference passes and additional calibration and
is not a wall-clock win.
