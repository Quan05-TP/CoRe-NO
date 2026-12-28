# Withheld heat convection

This authored evaluation uses the nondimensional two-dimensional
Boussinesq equations from [the earlier thermal study](../parity52/layer.py).
The velocity is $(\psi_z,-\psi_x)$ and $-\Delta\psi=\omega$. Evolve

$$
\partial_t\omega + u\partial_x\omega + w\partial_z\omega
=\partial_x\theta+\sqrt{Pr/Ra}\,\Delta\omega,
\qquad
\partial_t\theta + u\partial_x\theta + w\partial_z\theta
=w+(Ra\,Pr)^{-1/2}\Delta\theta.
$$

Use horizontal period two and stress-free, isothermal walls at heights
0 and 1. The measured quantity is total temperature $1-z+\theta$.
The computational grid doubles the vertical interval and extends
temperature anomaly and vorticity by odd symmetry. Evolve in Fourier
space with two-thirds truncation and fourth-order Runge-Kutta, imposing
the symmetry after each step. Integrate in double precision, preserving
the original temperatures for refinement diagnostics.

The archive uses Rayleigh numbers 24,000, 42,000, 72,000, 116,000, 156,000
and 192,000 and Prandtl numbers 0.8, 1.4, 2.2 and 3.5. There are two
random initial perturbations for every pair. These coefficients and
perturbations differ from the development ones. This is a new-parameter
test in an already studied simulator. Never count these 48 trajectories
as 48 independent coefficient choices. Each of the 24 pairs is a single
resampling unit. Additional centers, times and time scales are nested.

Use a 96 by 96 doubled mesh with a step of 0.005 free-fall units. At the
lowest and highest Rayleigh number for Prandtl 1.4, repeat the first
perturbation on a 192 by 192 mesh with step 0.0025. Compare fields at the
same nodes. Record the maximum defect of the wall condition, a maximum
stage-wise Courant number, the linear diffusion stability diagnostic and
high-frequency thermal power. Compare the signed changes themselves at
all measured time intervals and times 10, 15 and 20. Large changes under
refinement limit physical claims even if a coarse-grid result is strong.
A single convergence comparison cannot establish convergence for every
condition. No cases are selected by their error.
