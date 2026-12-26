# Which eight observations can resolve internal changes?

[Prior ambiguity examples](AMBIGUITY.md) · [Fold definitions](design.py)
· [Measurements](readouts.py) · [Policies](selection.py) · [Evaluation](active.py)

Separate simulator diagnostic. No H38 or H41 evaluation archive enters
this calculation. We fix choices after looking at examples from the
first fold. Keep the second fold as validation and the third for a
single report. Each fold uses one state at each of three controls,
three widths and three clocks. The 27 rows per fold share **three**
underlying states. Do not pool them as independent realizations or
claim significance across systems.

## Instrument and timing

The task is to reduce local ambiguity about the future signed changes
on the central 16 cells. The whole central 10 by 10 region is hidden.
First take 55 earlier readings and 12 current readings. A policy can
then query eight distinct locations from 288 remaining points on the
exterior, at the **same current time**. Idealize these acquisitions as
instantaneous. Queries cost one scalar each. There is no access to the
future, to an earlier unobserved measurement, to an interior label or
to the physical clock, state, sampling scale or control value. Check
that replacing every unrequested value with a NaN leaves the chosen
sequence unchanged. Location lists and seeds are public.

The prefix uses 20 distinct sites. Only eight surviving candidate
locations are already installed. At a strict cap of 20 sites there
is **no choice** if each final reading must be unique. Report the
original 20-site array, an allowance of up to four new sites and an
allowance of up to eight. A comparison with the 20-site array mixes
location budget with policy. The principal comparison shares the
allowance of eight new locations. A common number of reports does
not fix travel, instrument or computation costs.

## Training and inference

Each training trajectory supplies A (67 by 189), C (288 by 189),
B (16 by 189), the derivatives of the prefix, candidate and response
with respect to the same smooth initial temperature coordinates as
in the earlier examples. Treat the coefficient covariance as the
identity. For a fixed list of locations and a positive noise scale σ
in these coordinates, put H equal to A extended by the chosen rows of
C. The conditional covariance in the local Gaussian model is

    P(H) = I − Hᵀ (H Hᵀ + σ² I)⁻¹ H.

At zero use the orthogonal projector onto the numerical nullspace of
H at relative cutoff 10⁻¹¹. At each training state normalize the
response derivative by ‖B P(A)^(1/2)‖F. For a remaining candidate
row c and normalized derivative b, the decrease in the normalized
trace of the response covariance is exactly

    ‖b P(H) cᵀ‖² / (c P(H) cᵀ + σ²).

This follows by a rank-one covariance update. Use σ = .001 to plan.
Store the cross-covariances of responses and candidates at all design
states. A common policy can score any candidate by averaging these
reductions without running a solver on the test state. A first estimate
of model weights uses local logarithmic ratios of temporal and spatial
increments in the prefix. After each report reweight by the innovation
in standardized current temperature using the heavy-tailed rule in
[selection.py](selection.py). Retain a .12 uniform mixture. The
weights represent a similarity heuristic, not an exact posterior.
This is greedy at each step. It need not minimize final risk globally.

## Locked assessment

Use **Adaptive** as the proposal. Measure the ratio

    ‖B P(H)^(1/2)‖F / ‖B P(A)^(1/2)‖F

at σ = .001 on the held fold. Lower is better. Average the ratio
equally across the 27 settings, and give paired counts by state,
width and clock. Require a lower mean than each of Pooled, Prior,
Inner, Spread, Volume, ConditionalVolume and Uniform to claim the
additional value of adaptation on this fold. Report all results,
including the alternate Spectral policy with extra weight on leading
directions. Compare the four-site allowance only with its matched
counterpart. Give both the Frobenius and spectral norm ratios at
σ = 0, .001 and .03. These are local sensitivities at the realized
design, **not errors of a deployed field predictor**. The unknown
state's derivatives enter scoring and the explicitly privileged
Oracle alone. The local Gaussian noise scale is used in the risk
criterion. Site choices are evaluated along noiseless nominal histories.

* Original uses the 75 fixed reports. Inner covers four faces. Spread
  greedily maximizes distance to current sites. Uniform averages the
  same 100 uniform random designs without replacement for each state.
* Pooled uses uniform weights with the same response Jacobians.
  Prior freezes weights after the prefix. Volume and ConditionalVolume
  maximize sensor information with uniform or adaptive weights and
  ignore the output map. Oracle uses the true local derivatives for
  a greedy design, which is not a lower bound on other designs.

Reproduce with `design.prepare(dest)`, `readouts.prepare(dest, (0,1,2))`
and `active.run(dest, role, file)` for roles 1 and 2. All methods are
defined before evaluating role 1. The simulation jobs can generate
derivatives separately. The choices of settings and implementation
are common to the investigators and do not establish independent
replication.
