# What is transferred by motion and interventions?

Development with [historical public cases](HISTORICAL.md) only. CPU,
one thread per fit. No additional GPU use during [H21](../h21/PROTOCOL.md).
A **negative** entry indicates higher mean central vector RMSE than
predicting zero increment. One seed. Checkpoints maximize unweighted
mean simulation gain and are scored once on historical data.
The fitted problems have equal optimizer steps and minibatch size.
They have unequal compute costs. Full runs use both budget tests.

### Is a change of units sufficient?

[Moving](movement.py) splits a centered trace into orthogonal contrasts
of height, time-independent texture, temporal slope and curvature by
least squares in the observed geometry. A neural controller modulates
their combination using their sizes and innovation sizes. The output
uses the geometric mean of two observed rates times a learned positive
factor. Units uses a learned power, Hybrid uses the Flow gain and
adds predictive innovations. Direct is Hybrid with a fixed loss floor.
The strong recovery on slow simulations does not transfer uniformly.
See [orthogonality, inference and scaling checks](tests_motion.py).

Each run below has 3,072 steps of 96 training rows with a common
short layout. Four sources are the new [crossed blocks](CROSSED.md).
Eight adds rolls, closed, labyrinth and plumes from the reduced
[simulation bank](../h20/DEVELOPMENT.md). The earlier pairs are sampled
in groups of four but have no crossed interpretation or supervision.
See the [four-source log](mixed22c.json), [eight-source log](wide22match.json)
and exploratory [3,584-step run](wide22d.json). The additional data
also reduce the share of gradients from the four new sources.

|Sources|Method|Simulated slab|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|4|Flow|59.45|11.36|17.64|−16.01|−14.07|−28.46|10.54|
|4|Moving|88.65|11.84|17.00|−8.87|−13.62|−22.25|3.47|
|4|Direct|78.48|9.83|16.24|−13.54|−15.58|−36.08|2.90|
|8|Flow|68.31|9.09|14.31|−2.32|−2.55|−1.06|5.34|
|8|Moving|88.72|7.83|13.01|−1.28|−3.74|0.27|6.30|
|8|Units|84.53|6.41|12.77|−0.40|−1.93|4.31|10.97|
|8|Hybrid|89.82|8.83|14.80|−1.21|−1.72|0.44|8.76|
|8|Direct|75.52|9.38|14.69|−1.43|−2.05|0.43|12.73|
|8|Arrival.Fixed|58.87|7.76|11.87|−1.18|−2.70|1.19|8.98|

An observed change can scale motion that has already been identified.
On these cases the rate fails to predict weak motion in a different
system. Comparing the strength of two signals does not identify the
sign of an unmeasured future change.

### Can the same exterior be decomposed into intervention effects?

[Fit](schur.py) only to the four crossed sources. For a block of four
rows let $X$ be the normalized exterior, $Y$ the normalized response
and $P_j$ the four mutually orthogonal projectors on Walsh characters.
The characters represent level, material, excitation and interaction.
For a uniformly sampled row within each block the best linear ridge
prediction of component $P_jY$ from the single corresponding row of
$X$ uses the matrix

$$
B_j = (G+\lambda I)^{-1}C_j,\qquad
G=E[X^\top X/4],\quad C_j=E[X^\top P_jY/4].
$$

Indeed expanding the sum of the four squared errors plus a ridge
penalty gives the same Hessian for all j. Replacing Y by X gives
the corresponding predicted trace components. No independent donor
assumption is needed. Summing the four forecasts recovers ordinary
ridge with the same penalty. Splitting changes which components
the nonlinear controller can attend to. Hence shuffling block
members, keeping paired rows and the marginal predictor **exactly**
unchanged, is an important ablation. [Tests](tests_schur.py) include
this identity. For unobserved laws there is no guarantee that the
four conditional predictors remain correct. These are contrasts in
per-trace standardized units rather than estimates of forcing or
material parameters in physical units.

~~~sh
python -Bm observatory.h22.screen BLOCKS SIM c.jsonl Thermal1Now 4 12,12,96,48 3072 Moving,Flow,Units,Hybrid,Direct,Affine,Fused,Arrival 702179 96 112 24 3
python -Bm observatory.h22.widen BLOCKS SIM match.jsonl Thermal1Now 12,12,96,48 3072 Flow,Moving,Units,Hybrid,Direct,Affine,Fused,Arrival 702179 96 112 24 3
python -Bm observatory.h22.widen BLOCKS SIM d.jsonl Thermal1Now 12,12,96,48 3584 Flow,Moving,Units,Hybrid,Direct,Affine,Fused,Arrival 702179 96 112 24 3
~~~

### Historical development, one seed

[Short](resolve22short.json) and [long](resolve22long.json) fits use
the same eight sources and 3,072-update schedule as the table above.
FalseBlocks changes the training partition in the normal equations.
Marginal replaces the four maps by equal quarters of their sum.
NoTargets suppresses the estimated central effects and their magnitudes
while retaining the exterior contrasts. NoReturn suppresses feeding the
exterior component estimates into the orientation features.

|Layout|Method|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---|---:|---:|---:|---:|---:|---:|
|Long|Resolve|11.87|19.65|−4.82|−5.81|−3.44|6.34|
|Long|FalseBlocks|13.11|19.93|−4.23|−4.80|−2.69|4.92|
|Long|NoTargets|13.79|19.32|−4.20|−4.83|−2.69|6.27|
|Long|Hybrid|12.04|20.14|−1.41|−2.22|1.04|9.42|
|Short|Resolve|7.78|15.63|−1.55|−4.12|−3.59|5.00|
|Short|FalseBlocks|8.89|16.34|−1.57|−3.13|−1.20|10.63|
|Short|NoTargets|8.84|15.49|−1.65|−3.40|−1.23|13.94|
|Short|NoReturn|9.57|15.39|−2.13|−2.43|−0.82|7.91|

The two shuffled fits have higher Layer and Gauss gains on both arrays.
This test fails to support the hypothesis that access to this decomposition
produces more accurate single-cell forecasts. It does not show that the
decomposition fails to predict its own components.

~~~sh
python -Bm observatory.h22.widen BLOCKS SIM short.jsonl Thermal1Now 12,12,96,48 3072 Resolve,FalseBlocks,Marginal,NoTargets,NoReturn,ResolveRate,Chronos,Duo,Residual 702179 96 112 24 3
python -Bm observatory.h22.widen BLOCKS SIM long.jsonl Twelve 12,12,96,48 3072 Flow,Direct,Resolve,FalseBlocks,NoTargets,NoReturn,Marginal,Hybrid 702179 96 112 24 3
~~~
