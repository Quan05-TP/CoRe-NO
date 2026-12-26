# Can the same exterior history imply two different internal changes?

[Constructive examples](pairs.json) · [Perturbation and measurement maps](ambiguity.py)
· [Run](pairs.py) · [Question about a common improvement](../anchor40/NORM.md)

We can produce nearly indistinguishable histories in **one fixed
nonlinear discrete no-slip convection model**. We change only the
initial temperature. An estimator that knows the governing equations,
the clock and the initial velocity still faces ambiguity if observations
have finite accuracy. This is a worst-case statement, with a pair of
initial states constructed to expose the aperture. It gives no estimate
of the average error on the independent transfer experiment.

## Why there must be an error on at least one state

Let O(s) be the 75 exterior readouts and R(s) the central 16 changes.
Use the maximum absolute error per report and spatial RMS over 16
response cells. For any admissible states s₁ and s₂, put

    ε = ‖O(s₁) − O(s₂)‖∞ / 2
    b = RMS(R(s₁) − R(s₂)) / 2.

If an error of ε per observation is allowed, the midpoint of the
two exterior histories is compatible with either state. At this
midpoint every reconstruction has worst-case RMS error at least b.
This follows immediately by the triangle inequality. It also holds
in expectation over independent estimator randomization, and under
a prior giving the two observations equal probability at the midpoint.
The observed vectors need not be exactly equal. The code computes both
O and R by two nonlinear forward integrations. Numerical roundoff
applies. We did not certify an interval enclosure for either solve.

## How to construct such states

Represent a temperature perturbation by 189 real coefficients in
the plate-compatible vertical polynomial basis with nine orders,
and horizontal Fourier modes through wavenumber ten. Weight higher
frequencies less. Use the same fixed initial velocity for the pair.
At the reference state s let A = DO and B = DR in these coordinates,
and N be an orthonormal basis for ker A. The largest hidden change
from a unit perturbation invisible to first order is ‖BN‖₂. A right
singular vector of BN lifted by N attains it. If A has full row rank
and BN is nonzero for a continuously differentiable system, the
implicit function theorem also gives an exact local solution curve
with constant observations and varying responses. A numerical rank
check alone does not prove these hypotheses for the continuous PDE.

Here the temperature and velocity evolve together. Approximate A and B
using centered difference steps of 10⁻⁶ with the actual integrator.
Generate s ± δNv and recompute the nonlinear responses without a
Taylor approximation. Under smooth dynamics the two exterior readings
differ by at most order δ³ plus the error in the linearization along
v. The response difference has a first-order term when BNv is nonzero.
This calculation can be made on a different forward code whenever the
two observation maps and admissible perturbations are specified.

## What was measured

One randomized start at each of Ra 13,000, 140,000 and 800,000, three
physical aperture widths and three time intervals per start. These 27
conditions are dependent. The solver uses 64 × 96 spectral coordinates,
time step .005, float64, and a .03, .075 or .15 reporting interval.
One fresh integration is started after the randomized spin-up, taking
its own startup step for each variation. Every 75 × 189 exterior
matrix has numerical rank 75 at relative cutoff 10⁻¹¹. Use the field
R(s) at the unperturbed start as the normalization, keeping its RMS
in the file as `base`. The following are separate marginal medians
over nine settings for δ = .02.

|Aperture width in original cells|Median ε|Median b / RMS(R(s))|Remaining largest linear gain after 8 extra reports|
|---|---:|---:|---:|
|60|1.69 × 10⁻⁸|62.68%|19.94%|
|40|3.03 × 10⁻¹⁰|3.08%|15.89%|
|20|4.44 × 10⁻¹¹|0.20%|14.78%|

Widths 60, 40, 20 correspond to `nz` = 20, 30, 60 in the file,
since the vertical grid changes while every window spans 20 sites.
For Ra 800,000, width 60 and interval .03, ε is 2.317 × 10⁻⁹,
b is .0012860, and RMS(R(s)) is .0020517 to about five significant
digits. These perturbations need not be typical trajectories. We
make no claim that the percentage is a lower bound on population
risk or that an arbitrary *noiseless* history is irrecoverable.

## Which measurement could help

Let c be the derivative of one candidate report with respect to the
same perturbations. If u = cN is nonzero, conditioning on this
report restricts v to the orthogonal complement of u. The reduction
in squared Frobenius norm of BN is exactly

    ‖BN uᵀ‖² / ‖u‖².

The local design recomputes this score greedily after each selection.
It uses a **known reference state**. It minimizes the sum of squared
singular values at one step, without claiming global optimality for
eight steps or for the largest singular value. The candidate points
are on a wider exterior grid outside the same central 10 × 10 square,
at times −3 through 0. Report indices are zero-based. The final
column is the ratio of largest singular values, a different diagnostic.
The file also records the largest half-separation anywhere in that
pool for each finite pair. The chosen coordinates and the largest
separation need not correspond. Eight extra sensors are a mechanism
diagnostic and are **excluded** from the 75-report competition.

Use `pairs.study(directory)` then `pairs.collect(directory, output)`
to reproduce all 27 examples and all four perturbation sizes.
