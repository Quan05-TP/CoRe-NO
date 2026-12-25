# Moving a sensor can resolve one ambiguity and leave another

[Locked comparison](PAIR_DESIGN.md) · [All replays](views.csv) ·
[New challenges](challenge.csv) · [Code](../pair_study.py)

These are constructed examples in a reduced 3D convection simulator
with two horizontal periodic directions and isothermal, no-slip plates.
They neither estimate how often ambiguity occurs in nature nor measure
the prediction error of a trained model.

## A lower bound in the nonlinear model

For each sign, start at time −4 with the same temperature field, box,
damping and fluid parameters. Add opposite increments of a prescribed
RMS to the velocity. Integrate to time +2. Use 75 exterior temperatures
through time 0 and the central 4 by 4 temperature increment from +1 to
+2. The frame spacing is 0.5 in free-fall units. Each view has its own
velocity search. The two views do not observe a single common pair.

Let x⁺ and x⁻ be the noiseless vectors, y⁺ and y⁻ the responses,
and d = (x⁺ − x⁻)/2. If the absolute error on each scalar can reach
‖d‖∞, both histories are consistent with (x⁺ + x⁻)/2. For that reading,
the triangle inequality bounds the mean of the two RMS errors from
below by RMS(y⁺ − y⁻)/2. The same bound holds in expectation for a
randomized estimator that receives the common reading. Divide by the
pair's mean error of predicting zero to get the relative floor.
This statement needs neither a local linearization nor a Gaussian
prior. It does require simultaneous bounded errors and only applies
at the stated tolerance.

At 18% perturbation, the largest half-gap over all 16 start and view
combinations at half step was 0.000226. All allow a common reading at
0.001. The relative floor averaged 0.7685, with range 0.5067 to 0.9084.
At 1, 3, 7, 12 and 28% perturbations the means were 0.0907, 0.2577,
0.5095, 0.6899 and 0.7866. At 28%, two of 16 exceeded 0.001 and
cannot support the bound at that tolerance. At origin 0 and 18%,
quarter-step replay gave half-gaps of 0.00000825 and 0.00000927 and
floors of 0.8686 and 0.9083. See [construction](../velocity_pairs.py)
and [double precision replay](../replay_pairs.py). Resolution checks
are numerical sensitivity tests, not proofs of a continuum solution.

## Testing against known alternatives

For independent centered Gaussian noise with common standard deviation
s and the two centers known with equal probability, project the data
onto their difference vector. The exact optimal probability of choosing
the wrong sign is Φ(−‖d‖₂ / s). A method that must infer its candidate
set has no access to this oracle. The table gives means over six
velocity magnitudes and two views per start. Designs use 75 scalars
and share the first 16. Different designs acquire different information.

|Layout|Pilot error, s = .01|Other starts, s = .01|Other starts, s = .001|Other starts admitting a common reading, tolerance .001|
|---|---:|---:|---:|---:|
|Original|.49755|.49122|.44542|.95833|
|Move one|.23213|.31370|.10404|.27083|
|Move four|.14692|.17715|.01830|.06250|
|Pilot greedy|.06574|.07114|.00014|.02083|
|Only current additions|.07787|.07728|.00017|.02083|
|High variance|.13070|.11262|.00367|.08333|
|Random, 256 layouts|.11410|.10662|.00196|.04744|

At s = .01 the four other starts have greedy errors .1050, .0716,
.0478, .0602 against random .1334, .1151, .0745, .1035. Only four
new starts are available. The original layout was deliberately targeted.
Almost any different layout helps under these circumstances.

## Search again after each layout is fixed

We then ran an additional [challenge](../challenge_pairs.py) on four
new starts at 24² × 16. For each of the six fixed designs and four
random ones per start, refit a hidden velocity direction. Include
both views and perturbations of 7, 12 and 18%. The derivatives cover
112 kinetic coordinates, using a relative numerical cutoff of 0.0002.
Each of four updates uses a capped correction followed by projection
back to the initial perturbation norm. Compute both forecasts by
nonlinear integration. This secondary challenge uses the original
single-precision time step. It lacks the independent replay of the
locked comparison.

|Layout targeted|Pairs|Mean relative floor|Mean retained tangent norm fraction|Own pairs allowing .001|Original pairs allowing .001|
|---|---:|---:|---:|---:|---:|
|Original|24|.6794|.4557|24|24|
|Move one|24|.6725|.4491|24|0|
|Move four|24|.6726|.4382|24|0|
|Pilot greedy|24|.6944|.4951|24|0|
|Only current additions|24|.7061|.4694|24|0|
|High variance|24|.7275|.5324|24|0|
|Random|96|.7261|.5301|96|0|

The tangent column is the Frobenius norm of the target Jacobian
restricted to the numerical measurement null space, divided by its
unrestricted norm. For the last column each new design measures
the original design's difficult pairs on the same four starts.
All alternative designs separate every one of those original pairs
at this tolerance. All 240 fresh challenges admit a common reading
for the layout they target. The greedy design barely changes the
mean lower bound in the wrong direction. Removing these particular
confusions and reducing general reconstruction risk require different
evidence.

From the repository's research423 directory, use
`python -m resolve31.pair_study WORK` with an empty writable directory
and a CUDA GPU. Keep the layout file fixed. Small step and GPU
differences can affect the nonlinear search.
