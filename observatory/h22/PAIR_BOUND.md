# Can two observation records be consistent with different updates?

[Implementation](pairbound.py) · [Tests](tests_pairbound.py) ·
[Historical nearest records](historical_neighbors.csv) ·
[Historical lower bounds](historical_ambiguity.csv)

### A lower bound that adds across examples

Fix one layout. Write $x_i$ for the 75 measured entries and $y_i$
for the 16-vector of hidden signed responses. All norms below are
spatial RMS, including RMS over sensor readings. Define
$s_i=\max(10^{-8},\|x_i-\overline{x_i}\|)$ using the same denominator
floor as [the model](../h15/source.py). Distinguish two stress tests.

* **Physical.** The admissible sensor report is any $v$ within distance
  $\rho s_i$ of $x_i$. The decision is $f(v)$. Set
  $(a_i,t_i,r_i,w_i)=(x_i,y_i,s_i,1)$.
* **Standardized.** A corruption acts *after* centering and normalization.
  $v$ lies within distance $\rho$ of $(x_i-\overline{x_i})/s_i$.
  The reconstruction is $s_i f(v)$. The original, uncorrupted amplitude
  can be used only for this output scaling. Set
  $(a_i,t_i,r_i,w_i)=((x_i-\overline{x_i})/s_i,y_i/s_i,1,s_i)$.
  Here the estimator has no access to the absolute level. The perturbed
  vector need not have unit variance. This is an error model for the
  standardized input, not the image of the physical noise ball.

For either test write $e_i=\sup_{\|v-a_i\|\le \rho r_i}\|f(v)-t_i\|$.
The robust mean loss on the empirical support is
$\sum_i w_i e_i/n$. Two balls meet precisely when
$\rho\ge \rho_{ij}=\|a_i-a_j\|/(r_i+r_j)$. A shared point is the
weighted segment fraction $r_i/(r_i+r_j)$ from i to j. At this point
the output must be the same. The triangle inequality gives
$e_i+e_j\ge d_{ij}=\|t_i-t_j\|$. These inequalities need not have a
common intersection point. Each holds for the **same worst-case losses**
$e_i$, so they can all be imposed at once. They also hold for a
randomized algorithm with worst-case expected losses by integrating over
a common random seed. The estimator must see just the reported history
without unique side information.

Choose nonnegative weights $z_{ij}$ on eligible pairs with total incident
weight at vertex i at most $w_i$. Then

$$
  \frac1n\sum_i w_i e_i\ \ge\
  \frac1n\sum_{ij} z_{ij} d_{ij}.
$$

This does not double-count a trajectory that participates in many
pairs. Fractional packing helps even for three equally conflicting
histories. The packing can use weight one half on every edge of the
triangle. An integer matching would use just one edge. Maximize the
bound by solving the dual covering problem with one variable per
example. This is a **lower bound**, even at its optimum. The covering
problem only enforces pairwise triangle constraints.

Verify the vertex capacities after projection of numerical dual
multipliers onto the nonnegative orthant and a common downward
rescaling. Also check the covering objective, the gap, and monotonicity
as the radius grows. A near-constant historical trace exposed the need
for preconditioning. Solve in raw loss units $w_i e_i$ and multiply
each inequality by $\min(w_i,w_j)$ before optimizing. Coefficients are
bounded by one and at least one is exactly one in real arithmetic.
An early implementation omitted the model floor and produced a
vacuous, decreasing numerical answer for maze pressure. The corrected
results use the explicit floor and the feasible packing objective in
float64. As with other numerical checks, this is not an interval proof.

### Relationship to observed errors

Use radii 0, .001, .01, .05, .10, .25, .50, .75 and 1.
Preserve both fixed layouts. No threshold is optimized using an answer.
For the external trial exclude pairs from the same cluster, and skip
the single-run stress set. The resulting bound is still valid since
we discarded constraints. Within each archive the groups have equal
sizes. The historical preview below, without full cluster keys, uses
all rows as possible partners.

Before looking at responses, nearest partners are determined by the
smallest radius with ties to the lower index, without self-pairs.
These partners need not be mutual. Sort rows by this radius, retain
the closest 10%, 50% and all, and measure conflicts in the **clean**
benefit of an update. Include clean risks with and without the frozen
probability rule, Brier loss, probability difference and, on pairs
with opposite utility signs, the fraction ranking the useful case
higher with a half credit for ties. These are descriptive. Reused rows
are not independent evidence. They do not enter the packing weights.

A large forced error at a large radius does not bound the clean error.
A small or zero bound may just mean the sample is sparse. Two close
records at small tolerance can demonstrate a limitation, whereas
failure to find such a pair cannot certify recoverability. The exact
[designed wave probes](TWINS.md) answer a complementary question about
a larger class of initial data. No archive labels, neighborhoods or
solver outputs are given to a deployed predictor.

### Historical preview

Entries below report the smallest overlapping radius (in percent of
the reading scale), and the worst-case mean RMSE lower bound at 10% and
50% divided by the RMSE of the zero update (in percent). Only the first
calculation uses raw measurements. These are finite-sample stress tests,
with no asserted sensor precision for any archive.

|Panel|Layout|Minimum raw|Raw 10%|Raw 50%|Minimum standardized|Standardized 10%|Standardized 50%|
|---|---|---:|---:|---:|---:|---:|---:|
|Wave-Layer|Twelve|35.79|0.00|31.95|34.67|0.00|41.03|
|Wave-Layer|Thermal1Now|24.76|0.00|53.94|21.35|0.00|76.66|
|Wave-Gauss|Twelve|25.48|0.00|53.83|23.62|0.00|66.45|
|Wave-Gauss|Thermal1Now|21.18|0.00|64.94|19.29|0.00|73.45|
|pressure|Twelve|28.01|0.00|37.47|27.02|0.00|64.56|
|pressure|Thermal1Now|22.92|0.00|60.43|17.56|0.00|82.56|
|maze|Twelve|42.04|0.00|3.16|37.96|0.00|8.77|
|maze|Thermal1Now|33.95|0.00|9.36|24.58|0.00|27.64|
|ocean|Twelve|2.34|0.67|60.00|2.17|0.78|88.30|
|ocean|Thermal1Now|2.28|0.85|77.47|1.77|1.09|92.11|
|heating|Twelve|13.44|0.00|81.72|13.40|0.00|81.72|
|heating|Thermal1Now|22.82|0.00|43.86|21.19|0.00|48.30|

No acoustic or heated row had a compatible partner at 10%. The ocean
records do, yet the packed lower bounds there stay below 1.1% of
the Hold risk. At the much larger 50% tolerance the short array
on layered acoustics gives 53.94% of Hold in raw coordinates and
76.66% after standardization. These are **different uncertainty sets**.
Subtracting the two numbers cannot identify the cost of removing
amplitude or mean as model inputs.

~~~sh
python -Bm observatory.h22.pairbound dev SIM HISTORICAL_OUTPUT
python -Bm unittest observatory.h22.tests_pairbound
python -Bm observatory.h22.pairbound score TRIAL PIN OUTPUT SIM
~~~
