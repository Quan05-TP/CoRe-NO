# Linear response at a learned context

The [ordered propagation experiment](TRANSIT.md) gave no reason to
force the entire solution through a single estimated strip. A competing
hypothesis is that one can identify a linear propagator **for a change
in the exterior record**, on a small subspace and conditional on the
current context. The solution itself need not be a linear function.
[Measured rates](rates.py) and [multiple orientations](lift.py) implement this
hypothesis. Both return a 160-value increment strip. Only the last frame's
16 central entries specified by the core index score the main task.

Let D subtract the adjacent available timestamps at each receiver,
divided by the square root of the lag, with zero columns for missing
pairs. Let W be a regularized inverse square root of a mixture of
ordinary and within-start motion covariance. The conditional operator
maps row-vector v to

    L(x) v = ((v D W) R ⊙ w(x)) B Q(x).

Here R and B are learned and shared, w is context-dependent, and Q
can include [real Fourier quadratures](transit.py) with a depth phase
accumulated on a shallow and deep path, followed by rotations between
transverse scales. Q need not be present. Bias-free variants predict
L(x) x, which is zero on a time-independent exterior even when its
spatial values differ. We explicitly test this restriction against
direct and offset models. Signals with no visible change but a changing
interior are a possible counterexample, particularly on waves.
Reflection variants combine four oriented actions after undoing the
coordinate transforms. An unknown scalar polarity is estimated from
the absolute exterior level. Keep the pressure and temperature
conventions, a no-level control and individual orientations distinct.

For every training quartet the contrast operator H has three
nonconstant orthogonal rows. Compare both H f(X) with H Y, and
each L(x_i) applied to H X with H Y. These objectives differ because
the first changes the context and the second freezes it. In the
second, the minimal unconstrained training residual is the projection
of H Y onto the orthogonal complement of the column space of H X D.
With X and Y stored row-wise the floor is

    ||(I − A A⁺) H Y||²_F,     A = H X D.

This follows by fitting the columns independently by least squares.
Unrestricted interpolation when A has full row rank is a weak test.
It neither identifies directions outside that span nor guarantees
small amplification. Actual inference observes one row, never a
quartet. In particular L(x) is not asserted to be the derivative of
the composite function. Near-rank deficiency and the ability to
predict *which* contrasts will be correctly reconstructed require
separate tests. In Lift the last three detached logits learn the
three elementary success events for a quartet from one row.

## Development only

[Schedule](tune.py) covers two old layouts and two seeds for 32
hypotheses with 32,768 updates each. The 32 short runs are clock
tests at 2,048 updates, insufficient to compare accuracy to the
long runs. No external blind reference or input enters this stage.
Each worker receives the same three study banks, with distinct
whole groups held for development, calibration and confirmation.
The development bundle list in [the receipt](development.json)
also covers the [reader interface](reader.py) and [clock](meter.py).
