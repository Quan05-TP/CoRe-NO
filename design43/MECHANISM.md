# Which measurement distinguishes two response hypotheses?

[Ensemble](transport.py) · [Sequential policy](sense.py) · [Audit](audit.py)
· [Convection](laboratory.py) · [Pulses](waves.py)

Here the budget is **67 fixed readings followed by eight adaptive
requests**, all exterior to the central 10 × 10. The 288 options are
distinct current readings that did not appear in the prefix. The first
eight would complete the old 75 observations. No past reports are
requested retroactively. A movable instrument with instantaneous
readout is assumed. At most eight more physical sites can be needed
than the 20 in the original arrangement. Report this separately.
No claim of lower installation cost follows from equal reading counts.

## Estimation and design use the same conditional laws

Fit a soft partition of normalized, observed history contrasts on
the training fold. Within each cell learn a joint second moment of
the prefix, available readings and signed change in 16 cells. Add
diagonal regularization and condition on the prefix. Keep the k
most supported cells using only prefix statistics. No label for
physics, parameters, source, timestep, or position is supplied.
This is approximate inference with an empirical library. Neither
its components nor its weights have to be the true physical modes.

For each remaining option X and desired response Y define conditional
means xᵢ and yᵢ and local cross covariance cᵢ for component i, given
the readings to date. Let pᵢ be the current normalized weights and
bars denote weighted averages. With vᵢ the conditional variance of X,

    c = ∑ pᵢ cᵢ + ∑ pᵢ (xᵢ − x̄)(yᵢ − ȳ)
    d = ∑ pᵢ vᵢ + ∑ pᵢ (xᵢ − x̄)².

For any vector a the expected reduction in total squared error from
the affine update a(X − x̄) to ȳ is 2aᵀc − d‖a‖². For d > 0 the
optimal linear gain is c/d and its value is ‖c‖²/d. This is our
one-step **score**. Very uncertain measurements need not improve a
specific response. Two modes predicting distinguishable reports but
identical responses make no contribution to the second term in c.
Opposite directions can also cancel. The Between, Within and Volume
comparisons isolate these mechanisms.

On a request, update each law by its own rank-one innovation, then
reweight using tempered t likelihoods on the standardized residual.
The deployed estimator uses this nonlinear mixture. Its exact risk
reduction can differ from the affine design score. The Gaussian
conditioning steps with tempered robust weights are a working model.
The derivation does not imply optimal sequential control, calibrated
uncertainty on unknown systems, or optimality for the mean of per-case
RMS errors. Judge decisions by the actual response loss.

The audit rebuilds the conditional regression directly from every
queried submatrix. It replaces all unrequested readings with NaNs and
reverses batch order, checks replay of realized designs, changes signal
gain, sign and offset, and enforces a four-new-site sensitivity check.
These tests concern implementation. Physical nonuniqueness remains
possible even under known dynamics, as the [constructed
pairs](../span41/AMBIGUITY.md) demonstrate.
