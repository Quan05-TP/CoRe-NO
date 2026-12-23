# What a useful observation can resolve

The examples in [observability](observability.py) use the same sensor
geometry as the experiment. These are analytic diagnostic problems with
known basis functions and a separate one-reading design experiment. They
do not change the budget of the public tasks.

Let a coefficient vector b generate an exterior record Ab and an interior
change Hb. For any unit b in the kernel of A, two coefficients ±b have
identical histories and opposite changes. The triangle inequality forces
at least one of the two errors to be at least ‖Hb‖₂/4 in trajectory RMSE.
The largest such bound here is the first singular value of H restricted
to ker A, divided by four. This extends the [H15 example](../h15/uniqueness.py)
with thermal modes and a measurement decision. The bound applies only to
the specified solution class with both signs allowed.

For a standard Gaussian coefficient prior and independent observation
noise with standard deviation 0.003 in these units, the posterior
covariance is P = I − Aᵀ(AAᵀ + σ²I)⁻¹A. The rank-one posterior update
after observing row r gives the reduction in total target variance

    D(r) = ‖HPrᵀ‖₂² / (σ² + rPrᵀ).

The row maximizing D need not distinguish a particular collision best.
We check the rank-one update by appending the winning row and repeating
the full solve. All exterior sites in the 20×20 grid at times 0, −1,
−2, −4, −8, −16, −24 are eligible except sites and channels already
observed. Channel 0 denotes the scalar. Channels 1 and 2 denote scaled
horizontal and vertical velocity in acoustics. Channel 2 denotes vertical
velocity in the thermal example. Changing velocity units or the noise
model changes these rankings.


## Solutions and time scales

The pressure model is the H15 finite superposition of exact traveling
solutions of the periodic wave equation with speed 0.21 cells per time
step. The thermal example has period 2 horizontally and unit height.
It retains horizontal wavenumbers k = π, …, 9π and vertical sine modes
m = π, …, 7π with stress-free, fixed-temperature plates. Put d=k²+m²,
a=d√(Pr/Ra) and b=d/√(Pr Ra). The free-fall linearized convection
equations give W' = −a W + k² Θ/d and Θ' = W − b Θ. Thus a mode with
Θ proportional to exp(λt), W=(λ+b)Θ and (λ+a)(λ+b)=k²/d solves both.
Use the slower branch, Ra=2450, Pr=1, and both horizontal quadratures.
Fields are averaged over cells. Each temporal exponential is scaled by
its largest value on the measurement and prediction horizon. There is
no inference here for nonlinear turbulence.

In [the full numerical check](observability.json) every coefficient
norm is fixed in its own representation. For pressure, the two layouts
give collision gaps of 0.215 and 0.218. The maximum one-reading variance
reductions are 1.22% and 1.12%. At a thermal interval of 0.01, the gaps
are 0.00404 and 0.000362, and the reductions are 10.54% and 7.80%.
A large reduction in expected squared error does not imply a large
worst-pair gap. The first thermal check at interval 0.5 gave negligible
ambiguity on this normalized family. Seven intervals from 0.002 to 0.5
are included to expose sensitivity to cadence and numerical rank.
Never compare absolute amplitudes across different basis normalizations.
A null-space mismatch at floating-point resolution is numerical evidence
for finite-basis ambiguity. Near zero singular values the quoted rank
depends on tolerance. Run with

~~~sh
python -Bm observatory.h18.observability OUTPUT.json
~~~
