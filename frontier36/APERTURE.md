# What does the last exterior observation buy?

This is an exploratory analysis of **already scored** H29 and H30
records plus synthetic examples. It uses no H32 to H36 test outcomes.
Nineteen fits use the same seed (3509681), shared training draws, and
both 8,192-update and 40-second checkpoints on one laptop GPU. See
[settings](../relay35/development/aperture/clocks.csv),
[historical and synthetic scores](../relay35/development/aperture/scores.csv),
[H30 transfer](../relay35/development/aperture/replay30.csv), and
[phase measures](../relay35/development/aperture/phase.csv).
The series of fits should not be counted as independent replications.

## Evidence from teacher-free interventions

[Aperture](aperture.py) predicts eight conditional means and a
triangular precision factor given the other 67 exterior readings.
Its residual branch can use the history even if there is no surprise.
Compare an otherwise identical evaluation with those eight readings
replaced by the model's means. Convert the predictions of the four
symmetry views back to a *single physical* set of readings by least
squares, using the same normalization and signs. Run the same network
again, including all of its side paths and parameters. Also replace by
the last observation and reflect each reading about its estimate.
The contrast can reflect imputation artifacts. It is not a randomized
measurement experiment. All views share the same actual reading.

The skill is the percent reduction in mean spatial RMSE from holding
the state fixed. The last column is the difference in skill between
true and imputed readings with the same Aperture weights. The Direct
control sees all 75 values jointly. Past uses the other 67. The last
two controls are retrained, so neither is a direct measure of marginal
information. This table uses the 8,192-update point.

|Archive|Aperture|Direct|Past|No phase|True minus imputed, pp|
|---|---:|---:|---:|---:|---:|
|H29 Wave Layer|23.84|23.82|22.96|24.82|1.27|
|H29 Wave Gauss|22.88|23.35|22.86|23.95|0.37|
|H29 Devito in|46.65|47.76|46.25|46.37|0.13|
|H29 Devito out|50.43|55.43|50.42|51.16|0.40|
|H29 horizontal|−0.71|−0.89|−0.75|−0.44|−0.05|
|H29 vertical|12.15|11.77|10.16|12.34|2.51|
|H30 Devito|33.12|35.12|32.80|35.31|0.04|
|H30 Mantle1|−5.73|−3.99|−1.20|−4.38|−1.65|
|H30 Mantle2|−11.73|−10.33|−14.23|−11.01|−0.91|
|H30 AFiD|−8.25|−9.59|−4.75|−7.75|−0.06|
|H30 Cube|−3.68|−10.52|−6.54|−3.07|0.67|

The 19-way hindsight envelope at fixed updates still loses to
persistence on the horizontal panel and all four H30 thermal tests.
Discarding labels after selecting the winner would conceal this
failure. A good wave mean can also conceal that the newest physical
observations are largely unused.

For [Branch](BRANCH.md), a separate prior head and a conditional
head can express very different responses when one of the paths can
learn a correction from the past. On H29 Devito out the BranchDirect
head comparison gives 15.27 pp but the same-path observation contrast
is only 1.66 pp. Inspect [all interventions](reveal.csv) and the
[implementation](reveal.py). The former number measures the joint
contribution of architecture and readings.

## Next mechanism under test

[Chart](chart.py) makes each new reading a coordinate of the response
map. For each history let L be triangular with strictly positive
diagonal, m the estimated exterior increment, and z = L(e − m).
Every exterior increment e has unique coordinates, given the history.
A shared set of oriented phase and transport fields and a learned
nonlinear response convert z to an interior correction. At e = m
the correction of the main architecture vanishes identically within
each view. An exact inverse on the eight observed coordinates gives
no inverse on modes that are invisible from outside. Their contribution
to the center still depends on how the training distribution transfers.
The tests in chart.check cover past isolation, triangular inversion,
zero innovation, state restoration and gradient finiteness.

[Decision](decision.py) proposes an action in a span that includes
the network, physically motivated estimates and covariance filters.
[Verification](trust.py) estimates the performance of the *whole*
decision on disjoint source trajectories. This includes the errors
incurred by selecting the action. A source estimate may be badly
biased under domain shift. A separate outcome audit is essential.
