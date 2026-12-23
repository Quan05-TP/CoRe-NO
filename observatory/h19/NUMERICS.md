# H19 numerical checks before blind fitting

## Pressure

[Wave-Layer](https://huggingface.co/datasets/camlab-ethz/Wave-Layer)
and [Wave-Gauss](https://huggingface.co/datasets/camlab-ethz/Wave-Gauss)
model a scalar wave in a medium with variable propagation speed, as
described in [Poseidon, Appendix B](https://arxiv.org/html/2405.19101v2).
The challenge here is an interior increment inferred from exterior
pressure. We do not use the speed grid, the solver's state at the
cutoff or the official full-information operator learning metric.

The [new simulation](wave.py) has independent random sources, media
and clocks. Training episodes have a five-point stencil per axis
away from the edges, leapfrog propagation, a first-order outgoing
boundary condition and independent shifts of the forecast cutoff.
Each GPU sweep is cross-checked against a Torch reference on five
steps. The dimensionless Courant number is at most 0.53. Increasing
the number of steps per reported frame from 17 to 51 at a fixed
grid changes the final central increment by 0.318% and 0.212% of
its mean trajectory RMS in the two reference samples, respectively.

Only the [first 128 official training samples](source_scales.json)
per source informed simulation design. We adjusted source support,
location and speed ranges after exploratory draws. The remaining
mismatch is part of transfer. Here are sample medians for the frozen
[192 simulations](sim_scales.json) per family at one frame interval.
The coarse speed is the positive square root of the nonnegative
least squares slope of second differences against a discrete Laplacian.
It depends on dispersion, damping and the grid.

|Statistic|Layer public|Layer simulation|Gauss public|Gauss simulation|
|---|---:|---:|---:|---:|
|Cells per frame|0.647|0.649|0.807|0.777|
|Initial support above 20% of peak|43|43|42|35|
|Last / first field RMS|0.373|0.366|0.392|0.416|
|Last two increment cosine|0.683|0.666|0.458|0.530|
|Last central increment RMS|0.01841|0.01661|0.01697|0.01704|

## Three-dimensional thermal prior

Use a periodic slab, two horizontal Fourier dimensions and a mirrored
vertical coordinate. Pressure projection removes potential velocity,
then two parity-specific lifts correct tangential velocity on both
plates within the divergence-free subspace. The perturbation about
a conductive profile is odd. Velocity, temperature and the other
seven disjoint slices remain hidden from the test reader. A training
trajectory and all its time shifts and plane cuts stay on one partition.
The four grids have 24, 28, 32 and 40 nodes per periodic axis and half
that many physical cells in height. These are training approximations.

An [early integrating-factor prototype](refine.json) had small boundary
errors while the step-halving discrepancy of the center reached
9.1–22.4%. It split diffusion from the boundary projection. We rejected
that solver. [Joint projection and third-order time integration](plumes.py)
give [0.00136–0.00350%](refined_rk.json) across the four grids on
the same checks. This is a temporal consistency test at fixed resolution.
It does not bound spatial errors, transfer discrepancies or long-time
trajectory error. The initial wave comparison in the rejected trial
used 17 and 18 microsteps, superseded by 17 and 51 in the final check.

[Reproduce the final tests](precision.py) on a CUDA host with CuPy.

~~~sh
python -Bm observatory.h19.precision new_checks.json
python -Bm unittest discover -s observatory/h19 -t .
~~~


## Forced walls on four grids

One quarter of the 384 roll batches use static wall variations
from [the sine Galerkin simulator](../h16/heated.py). Another
quarter use moving forcing. The remaining half covers slow and
broad regimes. The static branch has 24 batches for each
resolution. At the shortest and longest spacing in each grid we
ran the actual GPU path on 12 trajectories with two adjacent
origins. All 8 checks found finite field values, identical
overlapping intervals and exact center labels. The largest
reported wall residual was 1.70e−7. A small wall residual does
not measure interior accuracy.

|Resolution|Short-step endpoint SD|Long-step endpoint SD|
|---|---:|---:|
|96 × 64|.07316|.04324|
|120 × 80|.05668|.04211|
|144 × 80|.09427|.03997|
|160 × 96|.05670|.04580|

The [CUDA control test](preflight.py) also checks output shape,
finite values and the zero Hold rule for the 13 non-SGD readers
under both acquisition layouts. It uses 1,140 synthetic design-fold
queries selected from a reduced training archive for each layout.
Reproduce on the [development](DEVELOPMENT.md) archive with
`python -Bm observatory.h19.preflight DEV_ROOT plates controls`.
