# Temperature solver checks and record custody

[Reservation](TEMPERATURE.md) · [discretization](boussinesq.py) ·
[solver checks](accuracy.py) · [all refinement checks](convergence.json) ·
[temperature inventory](temperature.json) · [auditor](inspect_temperature.py)

The source checkpoint contains Fourier and Chebyshev coefficients in
boundary-adapted spaces. We reconstruct the clamped normal velocity,
Dirichlet tangential velocity and homogeneous temperature perturbation.
Let θ = T − (1.5 − .5z). For Fourier mode k ≠ 0 with normal velocity w,
incompressibility fixes u = i w′/k. The mean has w = 0 and a separate
tangential velocity. With B a clamped test function, the velocity mass
and viscosity forms multiplied by k² have matrices

    M = k² I + ⟨B′, B′⟩
    S = k⁴ I + 2 k² ⟨B′, B′⟩ + ⟨B″, B″⟩

in an orthonormal basis. With ζ = ∂z u − ∂x w use the equivalent
rotational forcing (−wζ, uζ + θ). Apply the velocity test to this
forcing, with the horizontal term −ik ⟨B′, −wζ⟩. Heat forcing is
−u ∂x θ − w ∂z θ + w/2. Integrate products with Gauss–Legendre
quadrature and padded Fourier transforms. The linear diffusion step is
Crank–Nicolson and nonlinear terms use second-order Adams–Bashforth
after a one-step startup. The stored field consists of exact cell
averages of this finite polynomial and Fourier expansion. No high
resolution simulation field enters a reader.

On the **training** file 42 at Ra = 10⁶ the basic 80 × 144
discretization at dt .005 has 2.930% relative change RMS difference
from the chosen 112 × 240 at dt .0025. From that latter discretization,
doubling the time resolution gives .0836%, increasing space to 144 × 288
gives .0345% and doing both gives .0904%. At Ra = 10⁴ and 10⁵, going
from basic to chosen gives .00057% and .0124%. Each denominator is the
RMS of the finer field changes across 15 time/interval pairs and all
native cells, before coarse graining. They are not error bounds for a
particular interior crop or any held state. Test the no-slip basis,
stationary conduction solution, kinetic energy and scalar variance
conservation of nonlinear terms, and nested cell averages with
`accuracy.test_solver()`. The entries of the linked JSON are in the
order specified by `accuracy.check`.

All 36 distinct test checkpoint hashes and the separate mantle example
were accounted for. Each file contributes the reserved windows. There
are 4,905 new IDs, bringing the total to **16,298**. The repeated
suffixes across Ra are retained as blocks. 37 distinct file hashes
do not guarantee 37 independent physical systems. Checks verified
byte hashes of observations and answers without decoding test values
for model decisions. Temperature inventory SHA-256
`22f538a9ebf1962c0783f5e71303f59858ad15360a0878c7864c9cae7b6e7cd3`.
