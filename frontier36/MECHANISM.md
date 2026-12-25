# What the exterior constrains

All numbers here describe development. Previously scored H29 and
H30 cases, simulated cases, one seed and reduced catalogs on the
laptop are used to choose a proposal. No new archive outcomes enter
the calculations. Prior [observation coordinates](CHART.md) and the
[directional criterion](../relay35/DIRECTION.md) motivate two checks.

## Distinguish reliance on phase from identifying it

[Flight](flight.py) predicts a coefficient a before seeing the newest
eight flank changes. H and C evaluate the same damped quadratures on
those eight and the 160 hidden changes. There is no free output
matrix in Flight. For a residual r and a positive diagonal metric W,
use g = W Hᵀr, η = ρ rᵀHg / (‖Hg‖² + .003 rᵀHg + 1e−9), and take
a ← a + ηg. Repeat once. Here 0 < ρ ≤ 1. The measured squared error
decreases by 2ηrᵀHg − η²‖Hg‖² ≥ 0. There is no corresponding inequality
at C. A zero residual is fixed. Reversing temporal phase keeps H
exactly fixed at t = 0, so this change preserves the entire correction
in coefficient space.

[Training](../relay35/development/flight/scores.csv) ·
[H30](../relay35/development/flight/replay30.csv) ·
[phase](../relay35/development/flight/phase.csv) ·
[frozen interventions](../relay35/development/flight/direction.csv) ·
[measurement value](../relay35/development/flight/reveal.csv) ·
[clock](../relay35/development/flight/clocks.csv).

On H29 Devito Out, Flight scores 49.31% relative to Hold and 16.32%
on the deepest band of the four-increment strip. Reversing phase with
the same weights scores 3.24% and −6.01%. Fitting the reversed
dictionary from scratch scores 50.19% and 24.67%. A free output gets
36.87% at depth and a static dictionary gets −7.81%. On H30 Devito
the original and refitted reverse score 30.30% and 30.23%. Feeding
measured rather than imputed readings to Flight buys about .51 points
on H29 Devito Out and about zero on H30 Devito. Removing temporal
phase under fixed weights can be devastating, while alternative
coefficients after training can deliver similar predictions. The
data do not identify an absolute physical direction by this test.
The main proposal therefore keeps a free early forecast.

## Test a physical explanation of the sign error

A derivative of a stationary Gaussian potential exhibits a covariance
proportional to (1 − r²) exp(−r²/2) along its derivative direction.
With flow, r is the appropriate translated, standardized displacement.
This permits an internal response with the opposite sign to the
exterior in a smooth field. [Test](curl.py) with 1,024 pairs and
[results](curldev.csv) at likelihood powers .24, .55 and 1 use
identical transport parameters with and without the derivative.
At .55 the posterior mixture scores −7.2% on Mantle1 and −67.9%
on Mantle2. The derivative arm alone scores −11.1% and −64.8%.
A simple stationary derivative prior is not sufficient.

The internal to external RMS increment ratio on Mantle2 has median
.162. Most simulated convection strata have much larger medians.
[Heterogeneous exchange](exchange.py) modulates a transport field by
an interface with independent position, scale and orientation. Single
signed, derivative and spatially compensating tendencies are included.
The unmodulated derivatives have integral zero in the differentiated
coordinate. No conservation law is claimed after spatial modulation.
The solution is synthetic. It does not simulate a particular DNS.
Comparable medians for the localized strata 0, 3 and 5 are .318, .251
and .426 in the CPU pilot. Use this distribution for every method.

The [expanded replay](split56dev.csv) adds six source strata to each
of the three 9,600 row development partitions. The networks themselves
still have the earlier training weights. Under Chart.Verify the change
on Mantle2 is −10.23% to −8.48%, on Cube +1.69% to +4.05% and on
Mantle1 −.42% to −3.27%. Quantity as well as composition changes.

## Test recovery separately at four spatial scales

[Margin](margin.py) decomposes the first proposal at the 4 by 4
center into its constant, along-face, across-depth and interaction
projections. They are mutually orthogonal for the common spatial RMS
inner product. For a validation source i write Bᵢ for those four
column vectors, yᵢ for its true response, both in local units. The
validation bank is disjoint from both the simulated law bank and the
first decision table. For query-local nonnegative weights summing to
one and a contamination budget ε, the lower gain estimate of a common
coefficient vector c is

    Σᵢ wᵢ [(1 − ε)(‖yᵢ‖ − ‖Bᵢc − yᵢ‖) − ε ‖Bᵢc‖].

This is the exact infimum when a fraction ε of each conditional
outcome can change arbitrarily at fixed Bᵢ. The reverse triangle
inequality gives the bound, attained by a zero replacement. It does
not address misspecified B, shifts of the conditioning law, query
selection or extrapolation error. The lower estimate is concave and
the quadratic majorizer of its smoothed negative separates in four
coordinates. Run nine bounded updates with a small ridge. Accept the
computed coefficients only if the unsmoothed estimated bound is
positive. Zero remains a valid prediction. No exact convergence or
population coverage is assumed. Predicted win probability is a
weighted source frequency and is itself tested.

[Historical results](margindev.csv) include eleven scale rules, a
whole-field step, a conservative whole-field step and the original
proposal. For Chart, fixed at 8,192 steps on the development bank

|Decision|Devito Out|H30 Devito|Roll V|Mantle1|Mantle2|AFiD|Cube|
|---|---:|---:|---:|---:|---:|---:|---:|
|Full|50.2|40.8|11.2|−3.1|−9.7|−2.5|1.0|
|Verify|50.1|40.7|11.2|−3.3|−8.5|−2.9|4.1|
|Margin|50.7|40.4|11.1|−2.9|−6.0|−.3|5.3|
|Hard|50.0|40.0|10.5|−2.5|−3.6|.05|5.7|

Across the four H30 thermal panels, the unweighted mean gain is
−.96% for Margin and −.07% for Hard. Coverage averages .782 and
.494. Doing nothing can improve a Brier score mechanically because
the probability of strict improvement for zero is zero. Report the
nonzero rate and actual error. Chart.Margin wins none of these seven
historical columns against *all* models with the same Margin rule.
Choose it as a balanced falsifiable proposal. Keep Hard as a separate
risk control, along with every unverified network and Free.Margin.
All means refer to the individual panels, never a claim of replication.

Reproduce with study.run on flight.PILOT and expanded=True, then
direction.results. Generate Layered using exchange.generate for
Study, Cal, Check. Use audit.run with size=192, tiny=True and extra=True.
Run prepare_pilot.run before scale_test.run. Checkpoints and
measurements stay outside Git.
