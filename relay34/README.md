# Exterior constraints and learned response directions

[Reservations](RECORDS.md) · [Identifiability](OBSERVABLE.md) ·
[Physical kernels](KERNEL.md) · [Training duration](development/STEPS.md)

Development uses 2,208 already released H29 windows and independent
simulation checks. No forecast has been scored on the newly assembled
reserves in this study. There is a single 20 by 20 slice, a completely
unobserved central 10 by 10 and exactly 75 point values through cutoff.
The 16 central predicted increments are a subset of a strip with four
times, four rows and ten depths. Full strips are synthetic training
targets and support independent diagnosis in the evaluator.

## Fitted response directions

For each of eight simulator strata form a regularized matrix
W = (E[xxᵀ] + .007 I)^(−1/2) from the normalized and reflected exterior
features. Fit its cross moment with the oriented strip,

    W E[xyᵀ] = U Σ Vᵀ.

The input directions have shape 168 × 64 in W U. The corresponding
output directions are the leading 64 columns of V. These implement a
rank-64 regularized least-squares response. The test checks agreement
with ridge for all 160 directions. Projection onto a column vⱼ has
explained second moment proxy σⱼ² / E[(vⱼᵀ y)²]. This moment is
regularized, estimated in-sample and evaluated on amplitude-clipped
normalized training responses. It cannot certify structural recovery
of a test signal. Directions with a very small proxy have less influence
on the modulation. Neither temperature level nor temporal phase can
be inferred from that proxy alone.

[Rotate](subspace.py) computes these exterior projections on each
measurement. It learns relative weights across the eight sources,
moves signed coefficients within adjacent pairs and can add a free
field. The pairs are ordered by singular value. No quadrature
relationship between two such directions is assumed or established.
Break shuffles synthesis directions within each stratum. Channels
has diagonal modulation. Recover omits the free field. Fitted retains
only the nonlinear mixture of the original ridge maps. Learned and
Random replace the empirical paired directions. Plain uses only the
direct residual architecture. All are supplied with the same examples.
The risk probe predicts win events and clipped, normalized gains
under a separate smooth loss. In the first screen the forecast is
always used in full. A confidence score cannot remove bad cases.

## Reproduction

Use the [H32](../aperture32/README.md) and [H33](../reach33/README.md)
development sources and released strip cache. From research423, with
the same CPU and CUDA dependencies and single-threaded BLAS, run

~~~sh
python -m relay34.tests_data
python -m relay34.verify
python -m relay34.test_space
python -m relay34.replay ./work34 ./work33 ./work32 ./tables34
~~~

[Solver](material.py) and [packet](packets.py) simulations add varied
speeds, grids, paths and transverse scalar fronts. Training and extra
checks use distinct seeds and files. Pressure blocks have four separate
initial conditions. Other blocks may share a latent geometry. A reader
cannot access any other block member at inference. Models in these
tables are experimental retrainings. H31-prefixed models do not include
the H31 production policy. Timings depend on model order and runtime.
The method-specific fit clock counts whitening, mode fitting, model
construction, graph capture, training and averaging. Common simulation,
data I/O and evaluation occur outside this clock.
