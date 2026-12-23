# How much ambiguity can the 75th scalar remove?

[Code](last_reading.py) · [Tests](tests_last_reading.py) · [Numbers](last_reading.json)

This experiment has the same total number of readings as the benchmark.
It assumes that a specified finite set of candidate laws contains the
true law, just as in the [interval experiment](INTERVALS.md). Its target
is the constant spatial coefficient in the central 4 × 4 increment. It
makes a minimax decision conditional on the first 74 readings. An optional
extension allows a velocity component at equal price for the last reading
only. This extension is a mathematical design experiment. Public benchmarks
use one scalar channel throughout.

## Why a new measurement can distinguish laws

After 74 observations, the set of latent coefficients under each law is
a translated ball in the null space. Let e be the direction of the new
sensor projected into that null space, normalized to unit length. Project
the target row on e and its orthogonal complement. In the plane of new
reading r and latent target z the entire feasible set under one law is

$$
 r=c+s x,\qquad z=m+a x+b y,\qquad x^2+y^2\leq 1.
$$

Here c,m are the reading and target at the minimum-norm state. The current
residual radius multiplies the sensor norm to give s, the signed target
component to give a, and the norm of the remaining target to give b.
The extremal targets at a given x have $y=\pm\sqrt{1-x^2}$ and are
attainable. For a given recorded value, use the midpoint of all compatible
targets as the minimax scalar forecast.

Let L and U denote the lower and upper arcs. If the last reading has
unknown additive error bounded by $\delta$, the worst posterior absolute
error before buying it is

$$
 \tfrac12\max_{j,k}
 \max_{r_1,r_2:\ |r_1-r_2|\leq 2\delta}
 \{ U_j(r_1)-L_k(r_2)\}.
$$

Two potential true measurements can yield a single recorded value iff
their error intervals intersect. That proves both directions of the
formula, including when the union of response sets has gaps. Checking
only j=k omits precisely the ambiguity between laws. If the two
unconstrained optima are compatible, take their difference immediately.
Otherwise the maximum is on the closer boundary of the strip, since
moving any interior pair towards its unconstrained optimum preserves
feasibility for small steps and increases its value. The remaining
one-dimensional objective is concave on the overlap of the available
support intervals. Empty overlaps are skipped. We bisect the slope 40
times. The tests check independent null projections, analytic examples,
incompatible supports and dense grids. We report floating-point results.

The sensor minimizing this worst remaining radius is optimal in the
finite menu at the stated budget and criterion. It uses the observation
history, candidate maps and error bound. It never uses a possible
future answer or the 75th observation in choosing a sensor. The
optimal value cannot be higher than that of the best fixed sensor.
The empirical question here is whether there is a meaningful strict gap.

## Independent model experiment

Use the first 74 readings in each layout. Generate 256 common 74-entry
histories with seed 915073 per layout and law family and an independent
reference set of 96 with seed 981093. Use the same whitened sampling
rule as the interval test with the last row removed. Four histories of
the last sensor are available at lags 0, 2, 7 and 12, across 16
preselected exterior sites. Include the original last reading, omit
duplicates. The menu has 188/184 entries on long/short acoustic plans
and 124/120 on thermal plans including the optional velocity channels.
The second-law design assumes one law (wave speed .66 or Ra 2450),
but is then tested against all four. The best fixed measurement uses
the whole evaluation batch of 74-entry histories for selection. A
reference choice is separately selected on the 96 earlier draws.

Each reduction is one minus the **ratio of mean worst radii** to the
74-measurement reference, in percent. The final column changes the
denominator to the most competitive fixed sensor, re-selected on
each of 10,000 paired bootstrap draws. The intervals reflect variability
under the specified trace distribution only.

|Family and plan|Original last|Best fixed|Assume one law|Adaptive scalar|Adaptive all|Adaptive all over best fixed, 95% interval|
|---|---:|---:|---:|---:|---:|---:|
|Acoustic long|0.004|1.443|0.081|0.811|1.456|0.013 [0.005, 0.023]|
|Acoustic short|0.401|1.441|0.651|1.215|1.441|0.000 [0.000, 0.0001]|
|Thermal .02 long|0.584|8.024|7.784|5.543|8.399|0.408 [0.193, 0.671]|
|Thermal .0125 long|0.492|5.369|3.229|5.921|5.984|0.650 [0.465, 0.872]|
|Thermal .02 short|3.566|11.783|8.045|17.205|20.191|9.530 [7.321, 11.044]|
|Thermal .0125 short|2.768|13.185|0.981|19.256|23.376|11.739 [10.550, 12.673]|

With the menu restricted to scalar readings, the reductions over the
best scalar-only fixed point for the two short thermal cases are 7.048%
and 6.993%. With the full menu, a last-reading error up to 1% of the
reference median trace RMS leaves improvements of 8.648% and 12.408%
over the respective noise-aware fixed sensors. All 74 preceding readings
are exact in both tests. These guarantees are conditional on a scalar
target and this limited prior. They do not carry over automatically to
unknown nonlinear flows, pressure fields, noisy preceding measurements,
the whole 16-element response, or a model fitted to data.
