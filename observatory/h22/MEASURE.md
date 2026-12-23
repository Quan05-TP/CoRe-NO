# Reallocate the same 75 observations

This is a separate prospective simulation check of [the paired
obstruction](TWINS.md). It gives no solver, new sensor, equation label or
extra measurement to the reader on public test cases. [Code](openings.py)
and [locked designs](menu22a.json). SHA-256 of the original metadata
is 26e85d6e276a442db9ce160a456f03dd85cc082b1fca9f7fb687f0d219755f36. Each array consists of the 16 shared
readings and 59 other readings. The candidate menu extends the 124-site
union to 300 combinations of position and time. It includes the four
exterior edges at six recent times. No interior reading is available.
Every method uses the same frozen array across new backgrounds.

### Selection and verification

For each material pair take A and Y to be half the differences
of exterior and interior mappings as in [TWINS](TWINS.md), with
Y divided by four to put output length in RMS units. Initial source
coordinates use the same unnormalised Gaussian basis with unit
coefficient budget in each world. Two maps correspond to the **same**
coefficient, one in each world. The maximum equal-law minimax lower
bound remaining after selecting rows S is

$$
d(S)=\left\|Y\,P_{\ker A_S}\right\|_2
$$

by choosing the most ambiguous compatible coefficient. It is a lower
bound for the full class of unknown materials. A smaller value of this
bound need not imply smaller actual prediction error.

To select rows, let $K=(I+A_S^\top A_S/\lambda)^{-1}$. Use $\lambda=0.0002$
unless stated otherwise. By the rank-one inverse identity the next row
a reduces $\operatorname{tr}YKY^\top$ by
$\|YKa^\top\|^2/(\lambda+aKa^\top)$. At each step maximize the mean of
this quantity divided by $\operatorname{tr}YY^\top$ over the twelve
design pairs, six of each kind. This is Target. No global optimality
claim. Use the same ranking restricted to the original 124-entry menu
(Within), replace the paired maps with the separate forward maps
(Direct), reduce the variance of the current top response mode
(Worst), weight by remaining relative trace (Gap), use the
log-determinant criterion (Volume), or predict all offered exterior
readings (Novelty). Also report regularizers 0.000002 and 0.02 for
Target, both registered static layouts and 16 uniform random draws.

Test on indices 6 through 13 of both families. All 16 share design
parameters with the prior and have distinct seeds. Repeat at 80 and
160 grid nodes per axis, without changing the selected rows. The two
resolutions are paired sensitivity tests. Report the worst ratio
$d(S)/\|Y\|_2$, the exact remaining squared Frobenius fraction and
the within-criterion regularized trace ratio. Average over the 16
new pairs. Give the highest priority to the worst ratio. If the
per-reading error radius is e, then
$w^\top K^{-1}w\leq 1+|S| e^2/\lambda$ for any compatible coefficient
of length at most one. This yields a conservative upper bound on the
corresponding pair obstruction under noise, capped at $\|Y\|_2$.
These are conditional measures within the given finite linear maps,
not bounds for unknown coefficients under unrestricted laws.

~~~sh
python -Bm observatory.h22.openings create CASES 0 14 80
python -Bm observatory.h22.openings train CASES CONFIG
python -Bm observatory.h22.openings create CASES 6 8 160
python -Bm observatory.h22.openings test CASES SHA256 CONFIG grid80.json 80
python -Bm observatory.h22.openings test CASES SHA256 CONFIG grid160.json 160
~~~


### Results on the fixed menu

The 16 held material pairs at [80](sensor22_80.json) and [160](sensor22_160.json)
gave the following means of the normalized worst obstruction. Lower is
better. Random averages the sixteen arrays on each material pair.

|Grid|Target|Twelve|Thermal1Now|Volume|Random|Small penalty|
|---|---:|---:|---:|---:|---:|---:|
|80|.81114|.84950|.81449|.82125|.82239|.80931|
|160|.80934|.84825|.81050|.81975|.82119|.80615|

Target helps against the long array on 15/16 and 14/16 pairs, and against
Volume on 12/16 at both resolutions. Against the short array the counts are
8 and 7. Pointwise 95% paired bootstrap intervals for the reduction in
percentage points are [2.45, 5.17] and [2.48, 5.25] vs long,
[0.53, 1.53] and [0.54, 1.58] vs Volume and [-1.34, 1.96] and
[-1.67, 1.83] vs short (10,000 means, NumPy generator 74312,
unstratified resampling of paired media). These diagnostics do not justify
choosing a different penalty on the evaluation data. Neither a universal
acquisition win nor a forecast improvement is established. The ambiguity
left even after targeting is large, conditional on the source basis.
