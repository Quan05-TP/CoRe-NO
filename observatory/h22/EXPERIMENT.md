# When do conditional bounds survive the wrong prior?

A [mathematical decision problem](DECISIONS.md), separate from the
competitive benchmark. No external labels were used. These numbers
cannot qualify a public panel as a win.

Use the [six earlier sets of identical observations](../h19/INTERVALS.md),
two layouts by three dynamics, 256 distinct histories each. For every
history, take the four ellipsoidal sections from [H19](../h19/separation.py).
Use a finite conditional probability model. In the 16-dimensional
unit-ball parameterization of each section sample 12 directions uniformly
on its sphere, plus their antipodes. Each of those 24 responses per law
is feasible, not necessarily equally likely in nature. Normalize the scale
within each history by the mean RMS of all 96 responses. The acoustic
step is one frame. The name 0.02 in the acoustic file keys is an unused
thermal API argument.

## Radius and distribution

[Known moments](ambiguity.py), [results](envelopes.json). Query six
relative radii (.04, .15, .35, .65, 1, 1.65), score 40 directions at
each, and average across all six radii. The per-direction gain intervals
shrink relative to the quadratic bounds. Mean widths, as percentages
of the mean RMS of the target, follow.

|Layout|Dynamics|Earlier|Two-moment|Certified no improvement at radius|
|---|---|---:|---:|---:|
|Long|Wave|1.833|1.689|78.84%|
|Long|Thermal .0200|2.743|1.613|27.99%|
|Long|Thermal .0125|2.558|1.652|31.18%|
|Short|Wave|1.874|1.719|75.52%|
|Short|Thermal .0200|3.728|1.548|12.63%|
|Short|Thermal .0125|3.682|1.448|12.83%|

The final column is the proportion of history-radius pairs with a
strictly negative numerical upper test (threshold −1e−8) over the
whole sphere. Neither the optimization gap nor cases with no
positive action on the finite grid were counted as proofs of
impossibility. There were no violations at correct moments.
Changing frequencies to (.025, .075, .15, .75) raises the proportion
of updates harming expected loss to 15.10% of **all** history-radius
pairs in the short .0200 setting. This can happen without adding any
previously impossible trajectory.

## Unknown mixture and mismatch

[Simultaneous decisions](shift.py), [results](minimax.json). Compare
actions that maximize the minimum lower bound across laws to those
that maximize the equal-weighted lower bound. The latter may trade
failure on one law for improvement on another. Use the same six
radii and add .01 and the zero action. At each radius use four
single-law directions, the pooled direction and a minimax direction.
One query now produces one decision. The weakest-law column uses the
minimum **expected gain** across the four laws at every query,
divided by the mean RMS of the equally weighted population. Larger
is better.

|Layout and dynamics|Pooled weakest|Robust weakest|Pooled equal|Robust equal|Robust vs omitted|Robust vs within-law shift|
|---|---:|---:|---:|---:|---:|---:|
|Long wave|−0.123|0.086|0.151|0.093|94.53%|80.08%|
|Long .0200|−0.576|6.158|11.480|8.176|26.17%|9.77%|
|Long .0125|0.276|4.465|7.452|5.449|34.77%|18.36%|
|Short wave|−0.173|0.063|0.219|0.081|72.66%|82.03%|
|Short .0200|−15.410|14.081|25.015|17.890|32.81%|0.78%|
|Short .0125|−9.975|15.622|24.493|19.396|33.20%|0.00%|

The four central columns are percentage gains. The last two columns
are fractions of **all queries** harmed in expectation under at least
one law, lower is better. In the omission test the reader has access
to the first three conditional laws and faces all four. In the shift
test all four are supplied but the first half of each antithetic
distribution receives 96% of the mass at evaluation. In the matched
case the simultaneous method satisfies all six panels' lower bounds.
With an independent redraw of the 12 antithetic directions, expected
gain stayed nonnegative under each law, but the numerical lower margin
was overclaimed on 43.75–88.28% of queries. Benefits under changes in
mixture weights do not imply benefits under changes within components.

An infinitesimal direction in the 15-dimensional mean-free subspace
was common to all laws on every trace by the primal test. For the
constant direction alone the fractions were 2.34%, 54.69%, 48.44%,
12.50%, 44.14% and 30.47% in table order. Thus stable infinitesimal
directions can coexist with tiny actionable improvements. In waves
even the median of the 96-point population (Weiszfeld estimate at
equal weights) improves by only 0.173% and 0.251% on the two layouts.

~~~sh
python -Bm unittest discover -s observatory/h22 -t . -p 'tests_*.py'
python -Bm observatory.h22.ambiguity envelopes.json
python -Bm observatory.h22.shift minimax.json
~~~
