# What can the trace possibly determine?

[Code](interval.py) · [All 48 coordinate checks](intervals.json) · [Tests](tests_interval.py)

Consider a finite bank of linear laws $j$. A law maps unknown modal amplitudes
$b_j$ to $x=A_j b_j$ and a scalar future change $z=H_j b_j$, with a
separate unit Euclidean ball for each law. In this experiment every matrix
has full row rank. For a general bank retain each law satisfying the range
condition and $\|b_j^0\|_2\le 1$ where $b_j^0=A_j^\dagger x$.
Write $P_j=I-A_j^\dagger A_j$. The exact feasible interval is

$$
 I_j=\left[H_j b_j^0-r_j,\ H_j b_j^0+r_j\right],
 \qquad r_j=\sqrt{1-\|b_j^0\|^2}\,\|H_jP_j\|.
$$

Every compatible perturbation is orthogonal to the minimum norm solution.
Cauchy–Schwarz on that residual ball gives the bound. Perturbations parallel
to either sign of $P_j H_j^\top$ attain the two endpoints. The union across
laws may have gaps. Write $m$ and $R$ for the midpoint and half range of
its convex hull. Then, for every scalar prediction $a$,

$$
\sup_{j,b_j}|z-a|=R+|a-m|.
$$

The midpoint attains the minimax error. A strict sign can be certified
precisely when $|m|>R$. The worst error of predicting zero exceeds the
minimax error by $|m|$. The improvement of an arbitrary action over zero
on **every** feasible instance under absolute error is bounded below by

$$
\min_z(|z|-|z-a|) = \min\left(|a|,\ 2\max(0,\operatorname{sgn}(a)m-R)-|a|\right).
$$

Indeed this difference is monotone in the oriented response
$\operatorname{sgn}(a)z$, saturating at both ends. Thus a nonzero action
wins strictly and uniformly iff the oriented lower endpoint exceeds
$|a|/2$. The largest uniform gain is $\max(0,|m|-R)$ and is attained by
the endpoint closest to zero when the sign is known, by zero otherwise.
These two operating points serve different objectives. A prediction can
reduce worst error but lose on some compatible instances.

We report $\max_j r_j$ for the hardest known law and
$R-\max_j r_j$ for the additional ambiguity due to uncertainty about
the law. This second term is always nonnegative. It can vanish even
when restricting to one specific law would enable a useful decision.

## Numerical construction

Use [periodic linear pressure waves](../h15/uniqueness.py) with speeds
0.45, 0.66, 0.84 and 0.98, and [stress-free linear thermal
perturbations](../h18/observability.py) with Rayleigh numbers 1800,
2450, 6200 and 11000. Each contains all modes defined in those scripts.
Their normalizations define the unit ball separately. Real nonlinear
flows, absorption, forcing, geometry and sensor noise can all change
the feasible set. The observation locations and endpoint timing follow
the [blind receiver task](DATA.md). The central coefficient is the sum
of 16 increments divided by four. Two transverse contrasts and five
four-cell depth averages use unit norm weights.

For each complete layout separately, whiten the stacked minimum norm
solutions, draw 256 Gaussian directions and rescale each so the largest
law-specific norm is uniform between .20 and .99. All laws must match
the **same nonzero trace**. Compute the pilot interval from its first
16 readings. Verify nesting, both endpoint realizations and unit norms
in float64. The maximum absolute residual across checks was below
$1.3\times10^{-10}$. Use a well-resolved thermal frame interval .02 and
repeat at .0125. A preliminary .08 case was rank-truncated and was
excluded from exact numerical examples. Because conditioning changes
the synthetic histories, only the 16 to 75 comparisons *within* rows
are paired. Comparing rows cannot establish an optimal layout.

## Central increment

|Law, frame interval|History|Median radius reduction|Sign known after 75|Sign under second law only|Extra ambiguity positive|
|---|---|---:|---:|---:|---:|
|Waves|Long|14.4%|0%|0%|3.9%|
|Waves|Short|16.5%|0%|0%|8.2%|
|Thermal .02|Long|68.4%|0.8%|23.8%|15.2%|
|Thermal .02|Short|94.3%|9.0%|82.0%|47.3%|
|Thermal .0125|Long|61.6%|0%|5.5%|41.0%|
|Thermal .0125|Short|91.3%|2.7%|62.1%|63.3%|

All pilot center intervals contain zero. In the short .02 thermal case
the center sign is determined for 210 of 256 histories if Ra = 2450 is
given. Only 23 survive allowing the other three possible laws.
For waves, even supplying that one speed does not certify the sign.
This suggests two distinct research targets. Learning the admissible
laws can matter dramatically for thermal decisions, whereas a broad
wave prior can leave an unresolved source even after velocity is given.
Whether a learned prior actually isolates the right states is an
empirical test. A calibrated probability of positive gain under a
distribution is a different claim from a uniform certificate.

~~~sh
python -Bm observatory.h19.interval new_intervals.json
python -Bm unittest observatory.h19.tests_interval
~~~


## Stress test of the frozen readers

The [input archive](witness.npz) fixes the float64 exterior traces in
both layouts. Its SHA-256 is
`931f7c09486064d6e76c8b235630f6c3041df14bb1402623b1aae80d344198ef`.
The [evaluation code](uncertainty.py) casts each trace to float32 once
for the model and keeps the original float64 values for endpoint
construction. A function of the rounded readings is still a function
of the exact readings. The interval over all indistinguishable rounded
traces may be wider. There are 256 traces per family and frame interval.
For this check, run every neural method in the mixed bank separately in
each layout and seed. Do not choose the layout or method using these
histories. The deterministic intervals are conditional on the finite
modal class. They do not constrain the other components of a real
benchmark readout.

Save all actions on the constant DCT mode and its estimated probability
of beating zero, before joining the public outcomes. For a scalar action
evaluate the two endpoints of its interval. Report average excess over
the minimax risk, average guaranteed gain, the fraction of actions with
guaranteed strict gain, and the fraction of all queries covered by these
actions. Include zero decisions in every average risk. Negative
guaranteed gain measures possible failure in the bounded family. It
does not imply that the model is miscalibrated under a smaller law
support or under a different probability distribution. In particular
the 0.70 policy thresholds probability of success for the original
coefficient. It is distinct from a claim of success on all possible
outcomes. No auxiliary predictions or interval endpoints participate
in the primary tournament.


The [last reading experiment](LAST_READING.md) uses independent
74-scalar histories. It asks whether an exterior measurement can
resolve compatible trajectories when the propagation law is unknown.


[Full field separation](SEPARATION.md) gives an exact condition for
improvement over zero on all compatible responses. It permits a joint
field decision when no individual cell can be certified.
