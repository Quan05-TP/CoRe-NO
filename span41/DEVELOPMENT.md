# Learning observations of different orders

[Prediction reader](axes.py) · [Phase reconstruction](rays.py) ·
[Crude no-slip solver](rolls.py) · [All pilot rows](history.csv)

These are post-release screens on H36, previous benchmarks and the
**same single initial state** per Ra already used for H38 numerical
tests. There are 900 strongly dependent views of each control
initialization. No H38 or H41 evaluation readings are used. All
clips and simulator choices were made with development outcomes
visible. These are not independent or preregistered comparisons.

## Where the gain comes from

Mean spatial RMS of the last increment over the central 16 sites,
as a percentage reduction from predicting zero change. One seed
412243, 32 quartets per bank per update on an RTX 4060. Pilot timing
includes model-specific setup and ends at the last 256-step checkpoint
before 34 seconds. The fixed checkpoint is 8,192 steps. Keep the
paired sampler sequence even when changing training physics.

|Physics and reader|Budget|Room, raw|Room, hybrid|10⁴|10⁵|10⁶|
|---|---|---:|---:|---:|---:|---:|
|Earlier H38 data, Cone|steps|30.97|82.40|40.27|26.63|3.76|
|Additional waves and rolls, Cone|steps|45.46|83.46|80.85|71.68|28.88|
|Add near sources, Cone|steps|60.36|83.22|80.37|69.88|28.42|
|Match roll scales, Cone|steps|59.41|83.21|87.50|80.02|28.82|
|Same, AxisPlain|steps|52.67|82.82|88.24|77.30|26.10|
|Same, AxisMulti|steps|59.36|83.08|90.13|80.11|29.79|
|Same, AxisWide|steps|58.44|83.15|90.62|81.40|29.93|
|Same, Cone|time|51.69|82.75|84.73|73.91|24.89|
|Same, AxisFast|time|58.80|83.12|90.81|81.64|29.43|
|Same, AxisMulti|time|59.67|83.11|90.18|80.45|30.04|

Changing the simulator matters much more than changing the reader.
Even a frozen acoustic projection alone gives 78.10% on the rooms.
It is **conditioned on the known instrument**. A separation into
moments on the two axes and time sometimes improves on the neural
control, especially under the short clock. At fixed updates,
AxisMulti trails Cone on Room. It remains poor on the older Smoke
and tracer problems. Nothing here supports general recovery of
internal motion across arbitrary media.

## What exactly was changed

* The H38 data are the 3-bank simulator from the prior trial. Every
  additional class is inserted with a fixed random permutation while
  keeping the total number of examples and drawn indices. This tests
  the combined effect of mixture weights, replaced examples and new
  physics. The first new variants constrain source distance too much.
  They use `near=False` in [fronts](fronts.py) and `pairs=False` in
  [rolls](rolls.py). More distant phase sources are compared with
  broader phase sources, also varying strengths and secondary arrivals.
  There is no isolated identification of a distance effect.
* From H36 only, a diagnostic using true distance and orientation
  identified a portion of error at short range. This information
  never enters predictions. For the reported hybrid, fix the pitch,
  candidate strides 3 and 5, delay grid and idealized instrument
  response. Use a quadratic nuisance background. Draw 16,384
  hypotheses per clock and nominal delay. Profile amplitude and
  refine the top seven per group by nine constrained steps with
  monotone acceptance on penalized exterior fit. If the positive
  peak explains over .978 of detrended energy and predicted
  amplitude stays below 72 times the detrended RMS, substitute it for
  the native response. All methods receive the same projection.
  We chose the numerical thresholds on these development cases.
  No assertion of polarity invariance is intended for this rule.
* Roll training uses independently generated states and a different
  discretization and timestep than the public continuation. The final
  variant lengthens spin-up, changes clocks and scales, emphasizes
  second-harmonic periodic rolls and samples the three study Ra
  values. These are known training priors. No checkpoint is used for
  fitting. Thus a test of this process can measure transfer to other
  initial conditions with compatible physics. It cannot test discovery
  of a PDE whose structure has never been seen.
* Axis uses separate orthogonal time, across-face and lateral
  polynomial contrasts. Local energies are divided out before
  taking signed products across orders. This exposes the small
  departures from a static spatial profile. An invariant conditioner
  acts on signed sources and emits coefficients of a spatiotemporal
  expansion, alongside a free correction. AxisMulti adds a conditional
  linear map between latent orders. AxisPlain removes the explicit
  order signatures. Different widths and depth cost different amounts
  per update. All share the original measurement mask.
* Axis, RelayX and Span were each developed after H36 scoring. The
  older release also informed failed screens such as the conditional
  packet decoder and a two-stage phase change. Include all results in
  the CSV, including the neural controls with strongly negative gain.
  No cross-seed ensemble is used.

To reproduce, generate the start-42 reference with
`checks.reference(h38/"sail", h41/"ref.npz")`. Pass the H38 and
H36 directories, verified H36 answer archive, and this reference to
`pilot.run` as `inputs`. Choose `modify=None` for first,
`stream.mix` for near and axis, and
`stream.paired` for pair. Use `fronts.bank(...,near=False)` for
mix, relay and span only. The axis folder uses the same sources as
near. Use `history.run` to reconstruct the per-panel results, which
also check the paired draw hashes.
