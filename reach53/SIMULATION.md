# Synthetic source fields

These are training distributions and development stress tests. They are
not high-fidelity DNS or additional independent experimental results.

Each random initial state evolves on a periodic 128 by 128 grid. The
simulator saves 11 times and extracts many patches at randomized centers.
Each target contains the last three signed, one-tick changes. Every
reader receives only its selected 75 scalars, sampling metadata and the
same supervision. The reported native clock of a virtual field is a
random choice of time units independent of its family. The solver's
internal step length, vector velocity, coefficient fields, latent state,
source identity and simulation seed are absent from the training packet.
Windows from one realization are dependent. Never count them as trials.

* Acoustic propagation uses pressure at cell centers and harmonic face
  averages of inverse density. It advances a variable-coefficient wave
  equation from zero velocity with small artificial viscosity applied
  to the pressure increment. The initial displacement is a sum of rings
  with an optional correlated background. The speed in grid units per
  micro-step is bounded by 0.445. In the inviscid update the largest
  eigenvalue of minus the spatial operator is bounded by twice the
  maximal row diagonal, below 16 times the squared speed cap. The
  viscosity experiment is checked numerically.
* A passive tracer follows a time-modulated divergence-free velocity
  derived from a stream function. Bilinear backtracing is followed by a
  forward-backward correction clipped to the donor-cell range, a small
  explicit damping step and persistent spatial forcing.
* A periodic active scalar drives the vorticity through a horizontal
  buoyancy derivative. The two fields advect each other via the velocity
  of the inverse-Laplacian stream function. Use two-thirds dealiasing
  and third-order Runge-Kutta. Set each trajectory's uniform timestep
  before integration from its initial peak advection speed, and reject
  the whole generation job if the maximum monitored Courant number
  reaches one. This is not the isothermal layer used in evaluation.

The source ablation uses 524,288 packets per method and seed. In the
analytical arm each packet is a fresh draw. Each numerical shard has 16
batches of 128 realizations and 128 spatial and temporal draws from each
realization. The all-numerical arm uses two shards. The mixed arm uses the
first numerical shard and an equal number of analytic packets. Differences
in independent simulator draws are a limitation of this comparison.
