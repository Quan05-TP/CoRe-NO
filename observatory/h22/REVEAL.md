# Is the next observation useful deeper inside?

[Reader](reveals.py) · [Tests](tests_reveals.py) ·
[Historical and simulated diagnostics](revealtest.py)

Condition on one of the two complete experimental layouts. Reveal the
exterior readings in five batches at their physical times. The estimand
stays fixed at the same future interval when comparing cuts. Compare
predictions after two and four batches to the prediction after five.
These are offline nested comparisons within a layout. The layout
selection itself uses the 16 pilot readings including the present.
Therefore an early decision claim requires the fixed-layout results.
A pilot-routed early prediction could receive information from later
readings through the choice. Score those early forecasts **only on fixed
layouts**. Neither intermediate forecast enters the main competition.

## Information and projections

Let $H_j$ be the orthogonal projector onto contrasts supported on the
first j batches. Let $C$ be the positive definite equal-population
second moment of standardized training readings plus $.006 I$. Write
$P$ for the full contrast projection. For row inputs the map

$$
M_j=H_j(H_j C H_j+I-H_j)^{-1}H_j C P
$$

is the least-squares prediction of the full contrast $XP$ from $XH_j$
for a centered random row with second moment C. Indeed, $M_j H_j=H_j$
and $H_j C(P-M_j)=0$. Because the supported contrast spaces are
nested, $J_j=M_j-M_{j-1}$ have pairwise zero cross second moments
$J_i^\top C J_j$ for $i\ne j$. Set $M_0=0$. The sum is P. The additive
gauge is unobserved within each partial history. This statement holds
for the reference metric, not necessarily for the shifted traces.
The nonlinear encoder can represent non-additive responses.

Form conditional extrapolations of the exterior contrasts and their
successive innovations. Predict signed fields from fixed masked
geometry, scale, and signed innovations through the orientation and
channel mixing of [Balance](CONVEX.md). Normalize each partial trace
with its **own** observed mean and SD. Infer missing speeds from the
conditional estimate. A zero-filled missing pair would falsely imply
exactly zero observed speed. The earlier predictions read only the
appropriate prefix. Tests change later input values by a factor of
thousands and require all earlier predictions and values to agree
exactly. Simulation labels can use the later response during fitting.

## What value is learned?

At a chosen spatial scale let a and b be early and late forecasts.
For target y and spatial RMS distance d, supervise

$$
G=\frac{d(a,y)-d(b,y)}{d(a,y)+d(b,y)},\qquad
R=\frac{d(a,b)}{d(a,y)+d(b,y)}.
$$

Use zero for the zero-over-zero case, with small numerical floors in
implementation. The triangle inequalities give $|G|\le R\le 1$.
Measure at the endpoint, each disjoint outer-to-inner ring, and five
orthonormal signed time coordinates including the in-phase and
quadrature components of the last four increments. In the harmonic
diagnostic weight the spatial mean separately from the detail.
Do not confuse a predicted large revision with likely error reduction.
Separate targets estimate these conditional expectations using squared
loss with a detached teaching target. A negative realized value is
possible. Among truly Bayes-optimal forecasters the *conditional
expected unnormalized* risk cannot increase in a nested experiment.
That assertion follows by retaining the older action if preferable.
It does not imply monotonic normalized G, individual improvements,
or Bayes optimality of this model.

A quarter of the training rows, one per quartet, receive an additional
earlier forecast, alternating between cuts. Final response loss is
applied on all rows. Include losses for the alignment of the revision
with the old residual and the signed time coordinates. All inputs and
times in the final experiment are unchanged. RandomReveal permutes
batch membership with the same size sequence. BackwardReveal reverses
time order. NoReveal disables both the additional features and losses.
FinalReveal retains the ordered features with full-data supervision
only. Additional removals distinguish the effects of alignment,
innovations and temporal coordinates. With a fixed number of optimizer
steps the extra forward passes cost compute. A second equal-time
comparison is essential.

## Results on development sets only

[Long](order22long.json) and [short](order22short.json) use identical
[screen conditions](SHARE.md). These are single-seed pilot results,
with dev-selected checkpoints. Percent reductions of mean central RMSE
versus Hold after the **full** 75 readings.

|Layout|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---|---:|---:|---:|---:|---:|---:|
|Long|Ordered|13.05|22.42|.68|−1.83|17.65|11.57|
|Long|Random order|14.45|23.16|.32|−1.58|16.08|9.66|
|Long|No prefixes|15.80|23.79|.82|−1.35|17.84|11.71|
|Long|Final only|13.58|23.42|.44|−1.69|15.12|10.27|
|Short|Ordered|13.94|20.16|.31|−.60|14.58|12.46|
|Short|Random order|13.62|20.31|.22|−.57|16.15|11.76|
|Short|No prefixes|14.25|20.64|.33|−.54|15.35|12.97|
|Short|Final only|13.31|18.60|.28|−.45|15.76|12.24|

Keeping a prefix objective did not improve the overall point forecast
on these historical cases. Scoring a different decision reveals a
strong contrast. On the **short simulation design fold**, using four
batches to forecast the added value of the fifth at the deepest ring
gives the following numbers for the ordered model. G here refers to
the signed value on the 2 by 2 ring at the common endpoint.

|Simulator|Mean realized G|Pearson r, predicted vs realized G|
|---|---:|---:|
|Strata|.017|.055|
|Smooth|.049|.013|
|Heated|.046|.125|
|Slab|.712|.697|

Only Slab has a large association. These simulation cases are grouped
by block. The correlations pool rows and do not provide independent
replication. Also, high average value need not imply accurate targeting.
On historical short Layer and Gauss, the correlations for the **4 by 4
center** at the same cut are .117 and .094. Both are weak. Use the
predefined fixed-layout comparisons to test transfer. No value score
was used for a new acquisition at deployment.

~~~sh
python -Bm observatory.h22.broad SIM BLOCKS long.jsonl Twelve Revelation,RandomReveal,NoReveal,BackwardReveal,DirectReveal,NoSigned,NoChords,NoTiming,FinalReveal 2304 929419
python -Bm observatory.h22.broad SIM BLOCKS short.jsonl Thermal1Now Revelation,RandomReveal,NoReveal,BackwardReveal,DirectReveal,NoSigned,NoChords,NoTiming,FinalReveal 2304 929419
~~~
