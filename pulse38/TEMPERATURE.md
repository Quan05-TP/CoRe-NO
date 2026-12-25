# Prospective continuation and temperature checks

The [room and laboratory reservation](RESERVE.md) is unchanged. The
laboratory plane measures velocity, so add these independent sources of
temperature dynamics. H31 is released. H36 is training. None of the
H38 readings or outcomes have been used for choosing these rules.
Source code, paths and file headers, and **training** baseline 42 for
each Rayleigh number have been inspected. We will keep all test cases.
The numerical experiments are our own continuations. These are not
scores on the original providers' prediction tasks.

## Rayleigh–Bénard initial-value experiments

Start from the [public checkpoint files](https://github.com/SAIL-project/RayleighBenard-Dataset/tree/5119f3e64a8a034daf1ab0fdc1a89b1317d42427/data/checkpoints)
in the test folders, all integer suffixes 67 through 78 for each of
Ra = 10⁴, 10⁵ and 10⁶. Use temperatures and divergence-free velocities
to start the solver only. Never give a predictor any initial field,
Ra, clock, source label or another case. Use two to five frames per
site under the same instrument design as before. A total of 75 scalars
through relative time zero, a hidden
10 × 10 square, and the final signed change in the central 4 × 4.
A fresh sensor starts with each seven-frame window.

Use [the coupled solver](boussinesq.py) with Pr = .7,
ν = √(Pr/Ra), κ = 1/√(Pr Ra). No controls, no imposed mean flow,
no added noise or extra heat. Horizontal periodicity 2π, no slip
at z = ±1, T = 1.5 − .5z at the plates. Keep 112 polynomial
coefficients, 240 Fourier grid points before 3/2 padding, dt = .0025.
Calculate exact finite-volume averages of the spectral field on
60 vertical by 180 horizontal cells. Form centered subarrays of
60, 40 and 20 vertical and horizontal cells about row boundary 30
and column boundaries 30, 90 and 150. Uniformly average disjoint
bins to 20 by 20. Use the plate-normal direction first. The cutoff is
.6 j for j = 1 to 5. The report intervals are .03, .075 and .15 in
integration units. Seven samples per window from −4 to +2 intervals.
This gives 3 × 12 × 3 × 3 × 5 × 3 = 4,860 windows.

Resample 12 initial-state suffixes with replacement, paired across
Rayleigh numbers. Report all three levels and scale and clock cells.
The suffixes identify starts. Do not assume chaotic independence of
all starts or use overlapping views as independent replication.
Check repeated files and distinguish nearly steady low-Ra cases.
Numerical error checks at training suffix 42 are diagnostics, without
selecting starts or fitting any model. If the spatial and temporal
refinement is inadequate, report the discrepancy and qualify conclusions.

## One external mantle example

Use the [published example](https://github.com/kong-chenxi/mantle-convection-neural-operators/blob/4eefc68938462dcce1a55a6ea1fcf3b8a8b00f76/data/examples/convection_temperature_sequence_01.npy)
at Git blob d73405dc715412da046d21c9f7d92915ce95231c.
Use all 13 time slices in stored axis order. Take widths 240, 160
and 80 with origins at the four corners of the 257 by 257 array and
floor-centered on both dimensions. Use successive slices 0–6 and
6–12 and every other slice 0–12. Average disjoint bins. This gives
45 windows of a single example, for description only. No claim of
independence from all prior mantle simulators, and no confidence
interval based on the 45 crops as if they were 45 simulated systems.

## Custody

Check the public revisions and Git object hashes before conversion.
Keep source hashes, time indices and IDs. Save observations and answers
separately and publish digests only. If any case fails, document and
fix it before release. The predictions and eligibility rules for
primary comparisons will be frozen separately before the H38 test.
The combined count is 16,298. The solver experiment can falsify
temperature transfer on a physical simulation. It cannot substitute
for a new instrumented laboratory measurement of temperature.
