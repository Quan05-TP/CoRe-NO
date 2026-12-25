# What can two measured depths tell us?

Choose a temporal frequency ω and a normal wavenumber κ in inverse
sample and inverse cell units. Hold the transverse mode fixed. At
the nearer exterior depth let the two complex amplitudes be A and B.
The next measured depth is one cell farther away from the blind region.
In exact complex coordinates the two observations are

    a = A + B
    b = exp(−iκ) A + exp(iκ) B.

The squared singular values of the two-depth matrix are 2 ± 2|cos κ|.
Indeed both columns have squared norm 2 and the magnitude of their
inner product is 2|cos κ|. In the absence of noise, the amplitude
difference follows from i(b − a cos κ)/sin κ whenever sin κ is nonzero.
With a single depth it is completely free. At a requested inward
distance d, the response depends on the ambiguous direction only
through i sin(κd) (A − B). A badly identified parameter can therefore
coexist with a well identified component of the response. Error
from the b coordinate has gain |sin(κd)/sin κ|, bounded by d at integer
d. The upper bound follows by induction from the addition law. The
near-singularity can still destroy accuracy over a long path.

This calculation assumes the correct frequency and complex observation.
[The model](path.py) gets real data. It removes per-site means and solves
a regularized four-column problem per combination of transverse, temporal
and normal modes. All of these local calculations can be compiled into
one real matrix. It keeps the symmetric and antisymmetric coefficients
separate and modulates both from the observed history. It then propagates
the selected terms to every radius and time and differences the field
before predicting. Same output coordinates under all four reflections.
A residual handles effects outside these subspaces. No inference of
the true wave speed or of the direction of heat transport is implied.
Adjacent mode fits can be strongly dependent. At zero temporal
frequency mean removal would eliminate the signal entirely.

The [tests](tests.py) verify degeneracy for a one-depth branch, identical
encoders for spatial and temporal continuation controls and permutation
of target addresses across modes. OneFace retains the original 75
readings in the common network. Its *physical branch* gets only the
near layer. NoTime freezes phase in time, keeping the increment filter.
NoTravel freezes the spatial phase, keeping attenuation. NoTurn removes
the directional difference. Mirror has an unrestricted decoder without
the branch. Static retains the average of the two fitted directions,
a fixed output transformation, and a learned residual. Spin mixes both
quadratures. A win over a restricted variant alone would not validate
the mechanism.

The decision head compares several strengths of one fixed field.
For error defined by a norm the realized gain is concave in strength
and its slope magnitude cannot exceed the norm of the proposed
direction. Our training labels divide by that norm after numerical
smoothing. The probability of a win is a separate event. [Loss](losses.py)
never needs a second row for the new models. Confidence predictions
are detached from the encoder in the main directional comparison.
