# Thermal ambiguity at common physical resolution

Consider a two-dimensional Boussinesq box of aspect ratio four,
periodic on the sides, fixed plate temperatures, no slip. Both worlds
have the same known material, the same conductive temperature at the
start and opposite unobserved velocities. The unknown is a
**finite-amplitude hidden state**, not an unknown equation. An example
in this subclass suffices to show a limit for the larger class.

## A pair-dependent obstruction

For the two vectors of all 124 exterior temperatures $x_\pm$ let
$\epsilon=\|x_+-x_-\|_\infty/2$. An adversary with that error budget
per reading can present the same midpoint to both worlds. This holds
for adaptive queries within this union too, by induction on the
query index. Write $y_\pm$ for the two central 4 by 4 changes. For
any estimate a, the average of its two RMSEs is at least
$L=\operatorname{RMS}(y_+-y_-)/2$ by the triangle inequality, also in
expectation over any randomization. Predicting the response midpoint
would attain the bound **if given the pair**. This does not characterize
the risk over all other possible worlds or the probability of either
world under a public data distribution.

## Construction

Use the signed Fourier coefficients of a stream function with factors
$\cos(2\pi i x/4+p\pi/2)\sin^2(\pi z)\sin(j\pi z)$, with $1\le i\le12$,
$1\le j\le10$ and $p$ either zero or one. Both velocity components
vanish on the plates. [Initial solver and tangent](turnover.py).
The [first implementation](turnover22b.json) uses cell approximations
and nulls the tangent observation matrix on one 48-point grid. Its
external cancellation does **not** survive refinement in general.

[Fixed spatial integrals](cellwise.py) use the exact integral of
each Fourier-sine basis over each rectangle. Fit a shared velocity w
on grids 48, 72 and 80, with time steps .025, .0125 and .025/3.
The tangent at conduction splits by horizontal frequency. With
$X_i$ the 124 exterior and $Y_i$ the 16 interior linearized functionals,
optimize

$$
\frac{\operatorname{RMS}(\operatorname{mean}_i Y_i w)}
{\sqrt{\operatorname{mean}_i\operatorname{RMS}^2(X_i w)+
 10^{-8}(\|V w\|^2+10^{-10}\|w\|^2)}}.
$$

Here V maps coefficients to velocity with norm equal to its RMS. Use
the leading singular vector after whitening. Normalize to unit velocity
then scale by each amplitude. Fit only with the tangent. Use the full
nonlinear [solver](../h16/heated.py) to produce both worlds and compute
the true discrepancy. [Tests](tests_cellwise.py) check the cell
average, the tangent against a full spectral step and finite differences,
and the joint objective. Neither refinement is a proof of a continuum
limit.

## Independent discretization checks

[All coefficients and results](multi22a.json). Amplitude .01 in
free-fall units. Temperature in units of the imposed difference.
The 96- and 120-point grids use .025/3 and .025/4 time steps. At
120 the maximum wall velocity over the whole study is below
$10^{-15}$. The second grid has smaller spatial cells in the solver
and the same physical sensor footprint.

|Ra|Pr|Frame gap|L/ε at 96|ε at 120|L at 120|L/ε at 120|L / zero-update error at 120|
|---:|---:|---:|---:|---:|---:|---:|---:|
|100000|1|.2|14.29|1.42e−5|1.91e−4|13.41|.994|
|100000|10|.5|22.92|8.97e−6|1.47e−4|16.42|.997|
|2000000|1|.2|42.16|4.83e−5|1.95e−3|40.37|.871|
|2500|.7|.5|1.16|8.23e−6|9.09e−6|1.10|1.000|

The fourth signal is tiny in absolute units. At amplitude .03 the
ratios on the 120 grid fall to 1.36, 1.93, 3.26 and 1.09. A linear
null direction need not remain hidden during stronger nonlinear
motion. Gaps are in simulation time units. The positions are the same
as the public tasks. The paired trajectories begin at conduction
and are not public data.

~~~sh
python -Bm unittest observatory.h22.tests_cellwise
python -Bm observatory.h22.turnover coarse.json
python -Bm observatory.h22.cellwise joint.json
~~~
