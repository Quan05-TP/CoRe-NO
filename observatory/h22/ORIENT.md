# Can the signed direction of propagation be separated from pace?

[Code](orient.py) · [Tests](tests_orient.py) · [Historical results](orient22raw.json)

A small diagnostic uses the original [historical bank](HISTORICAL.md)
with the first 12, 12, 384 and 320 training files from the four
crossed sources, prior to [timing repair](RESOLVABLE.md). All evaluation
below is on reused public development cases. No penetration into the
locked test set, model choice, new posterior or primary claim.

### Fixed-coefficient experiment

Decompose the centered 75-reading trace into the time average at each
station, a separate linear slope at each station and the remaining
curvature. All slopes use the real sampling offsets, including the
long gaps. Under a given temporal sampling, these are orthogonal
projections. Normalize each component by its RMS plus .004 on the
standardized trace. Distinguish a global reversal from a single
slope sign change, which reverses just one subspace. Neither operation
is equivalent to replacing the observed history by samples at earlier
physical times.

Fit one regularized signed linear map per simulation source using these
components, an intercept and three speed summaries. Targets are divided
by an observed speed unit and clipped. In the decoder the speed unit
is restored. Estimate Gaussian directional and rate affinities and an
oriented flow from the skew part of the training cross-covariance
between the field and slope. These affinities are unchanged by reversal
of all contrasts. This means the three projected components give the
odd part of the predictor exactly. Its intercept and rate-dependent
terms equal the even part. Select one scalar multiplier for the intact
mapping on old simulation calibration examples with equal sample count
per source. Freeze it for all component removals.

The table gives reductions of the same central vector RMSE vs Hold, in
percent. Slope reversal is an intervention on the readout at fixed
likelihood, rate and units. A real intervention on the measurements can
alter the rate and hence the weights. The last column drops the two
signed cross-product terms in the affinity. The other columns retain
them. All results are single deterministic fits.

|Array|Archive|Intact|No slope|Flipped slope|Even only|Odd only|No current|
|---|---|---:|---:|---:|---:|---:|---:|
|Long|Layer|5.42|4.11|0.83|1.14|4.56|5.46|
|Long|Gauss|12.27|5.46|−5.85|2.26|10.84|12.03|
|Long|Heating|3.08|4.27|3.96|−0.06|3.12|3.06|
|Long|Ocean|−0.70|0.17|0.59|0.01|−0.70|−0.57|
|Short|Layer|4.44|2.50|−1.14|2.59|1.98|4.43|
|Short|Gauss|7.47|6.59|−0.61|7.85|0.60|7.43|
|Short|Heating|3.42|2.08|−0.18|−0.31|3.69|3.38|
|Short|Ocean|−0.32|−0.21|−1.28|−0.04|−0.29|−0.33|

Three distinct observations emerge. Time orientation matters in
long-window Gauss, including after retaining all rates. A pure
orientation-insensitive part already recovers the full short-window
Gauss gain. A sign change on the slope can make things **better** on
the long Heating window. The mixture's skew term changes little.
An ablation testing only the effect of current would therefore miss
the strong sensitivity to slope. A direction predicted by a weighted
average of simulator estimates can still be wrong in sign.

~~~sh
python -Bm observatory.h22.orient SIM BLOCKS orient22raw.json
python -Bm unittest observatory.h22.tests_orient
~~~
