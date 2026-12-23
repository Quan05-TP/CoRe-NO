# Same source and exterior medium, different internal response

A construction for [variable-speed wave propagation](crosswave.py).
This is a synthetic inverse problem. The materials are known to the
analyst, never revealed to the deployed reconstruction. It asks whether
a single response is identifiable even if the excitation were known.

## The two worlds

Let $u(0)$ be the same combination of 196 Gaussian deposits in both
worlds, with zero initial velocity. Coefficients may have either sign
in the first two experiments. We also solve with nonnegative coefficients.
Two speed maps have the same background, either layers or smooth
inclusions. They differ by factors $1\pm0.28b(x,z)$, where b is a
squared cosine window in both directions supported entirely in the
blind square. Every exterior medium value, every excitation parameter,
and every initial and boundary condition is shared. We use the same
outgoing condition and numerical scheme at fixed spatial resolution.
Step counts in the first experiment depend on speed. The independent
grid replay uses equal step counts in both worlds.

At a fixed discretization let $X_\pm$ take excitation coefficients
to **all 124** scalar instrument readings in the union of the two
acquisition layouts, and $Y_\pm$ take them to the unmeasured
16-component signed increment. Let $A=X_+-X_-$ and $H=Y_+-Y_-$.
These maps are linear even for an irregular heterogeneous speed
grid. For any basis V of $\ker A$ with orthonormal columns,
the greatest possible response difference over indistinguishable unit
coefficient vectors is $\sigma_{\max}(HV)$. A right singular vector
of HV, mapped by V, attains it. Using the kernel of A stacked with
$Y_++Y_-$ enforces opposite increments as well. At least 56 dimensions
remain. **Dimension alone does not prove a nonzero response.** Test
the singular value and replay both forward solves. For positivity
maximize the absolute difference of spatial averages over nonnegative
coefficients summing to one with an absolute exterior gap limit of
$2\times10^{-6}$ before RMS rescaling. This is two linear programs.
Keep unsuccessful cases. Rescale both solutions by the same factor
so that the initial field has RMS one on the 80 grid.

### Consequence for actual mean trajectory RMSE

For any two forward solves, let $\eta=\max_i |x_i^+-x_i^-|/2$.
Allow unknown error bounded coordinatewise by $\eta$. If the instrument
reports the midpoint, its full transcript is consistent with both worlds,
including when a policy adaptively asks for a subset of these entries.
By induction it receives the same next answer whenever it requests the
same next coordinate. With the same distribution of private random coins,
the reported estimates also have the same distribution. For every action q,

$$
\frac{\|y_+-q\|_{\rm RMS}+\|y_--q\|_{\rm RMS}}2
 \geq \frac{\|y_+-y_-\|_{\rm RMS}}2 .
$$

The midpoint attains the lower bound under the two-point law. This also
lower bounds the larger error. When the targets are opposite, forecasting
zero attains both minimax and equal-weight optima. No claim about typical
noise, independent Gaussian measurement errors, or average error on another
distribution follows from this adversarial obstruction.

### Independent replay with fixed coefficients

[Initial experiment](twins.py) and [12 results](twins22a.json).
[Refinement](refine.py) and [all coefficients](refine22a.json).
Six backgrounds of each kind with seed $541787+97j$ for $j=0,\dots,5$.
Fit on the 80 grid with twofold substepping. No refitting during replay.
Normalize the required maximum error by the RMS of the midpoint of the
124 exterior readings. The lower bound is reported relative to the
two-world average zero-increment risk. Columns report **medians**.

|Construction|Feasible|Time step ×1/4, error|320 grid, error|320 grid, bound / Hold|320 grid, error ≤1%|
|---|---:|---:|---:|---:|---:|
|Opposite|12/12|0.114%|0.521%|99.89%|10/12|
|Largest gap|12/12|0.073%|0.327%|90.09%|11/12|
|Nonnegative|10/12|0.041%|0.263%|76.18%|9/12|

The 320-grid opposite cases span 0.109–2.874% error and 95.34–100%
of Hold. The middle 50% is not an uncertainty interval. At least two
opposite cases require more than 1% after spatial refinement. Resolution
changes the exact cancellation. The first linear-algebra statement is
for finite measurement maps. The final bounds use the measured residuals
of float32 forward replays. They are not interval-arithmetic guarantees
for a continuum PDE. The construction deliberately chooses unusual initial
fields. It is separate from tests on the original wave archive.

~~~sh
python -Bm observatory.h22.twins audit.json 6 80 14 2
python -Bm observatory.h22.refine scale.json 6
python -Bm unittest observatory.h22.tests_twins
~~~
