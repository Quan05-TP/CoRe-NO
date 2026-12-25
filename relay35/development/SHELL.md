# Conditional gains on the previously released archives

The [population result](../DIRECTION.md) motivates estimating what
improvement is possible. The training criterion estimates a directional
conditional moment in each bin in addition to field and strip losses.
The dedicated loss is proper for each component in isolation. The
whole training objective has no such guarantee. H29 and H30 have
both been used for development. Nothing below is a prospective result.

## Historical comparison

[23 Shell fits](shell/scores.csv) · [H30](shell/replay30.csv) ·
[Depth](shell/phase.csv) · [Costs](shell/clocks.csv) ·
[20 Floor fits](robust/scores.csv) · [H30](robust/replay30.csv) ·
[Depth](robust/phase.csv) · [Costs](robust/clocks.csv).

One paired training draw on the expanded simulation bank, seed 3509681,
8,192 updates. Values are percent mean spatial RMSE savings over zero
change. The first and last columns below use H29. The middle five
are retrospective CPU computations on H30, native units. H30 Devito
uses 328 views from 41 groups. AFiD and Cube have one run each.
These tables do not support extrapolation over systems or seeds.

|Method|Roll H|Devito|Mantle1|Mantle2|AFiD|Cube|Roll V|
|---|---:|---:|---:|---:|---:|---:|---:|
|ShellDirect|−1.42|32.90|−8.48|−18.83|−1.97|.28|11.51|
|WidePoint|−1.40|34.92|−1.94|−17.43|−1.51|.26|12.07|
|Shell|−1.28|30.46|−.46|−16.35|−.55|−.92|10.59|
|FloorAux|−1.96|33.21|−3.08|−16.58|−.84|2.46|10.63|
|Floor|−1.14|29.18|−1.76|−9.20|−.75|.96|10.46|
|FloorSample|−.96|25.36|1.46|−6.03|−.18|−.45|9.87|
|FloorHead|−1.10|34.17|.15|−7.23|−1.49|3.11|11.02|

ShellDirect is an unrestricted strip predictor. FloorAux keeps the
moment supervision and returns the direct output, so changing its
prediction also changes the primary training gradients. FloorSample
drops the main field loss, retains auxiliary strip-center error and
fits the bin probabilities and unit directions. It reaches the lowest
Mantle2 and AFiD error among Floor variants at both endpoints, yet
loses to no change there. FloorHead increases width and adds a hidden
layer to the moment head. It loses part of its wave performance at
equal time. At 40 seconds FloorHead scores 29.06 on H30 Devito and
−6.81 on Mantle2, compared with 33.20 and −15.72 for FloorAux.
Floor and Shell perform 7,680 and 7,936 updates within 40 s on this
laptop. ShellDirect performs 9,728. Clocks include initialization,
preprocessing specific to the reader and capture.

There is some evidence of relative phase improvement in a subset
of systems. At depth 5 in Roll V the signed quadrature correlation
changes from .378 with ShellDirect to .465 with Shell. At the same
depth Roll H changes from .020 to −.005. Reporting a common direction
or a uniform advantage from this test would be unjustified.

## Reproduce

Use the [source generators](../source.py) and [expansion](../regimes.py)
as for [Travel](TRAVEL.md). The two tables have independent directories
and the same training schedule. The output of each fit has a draw hash,
clock trace and both parameter snapshots.

```python
from relay35 import study, shell, robust, replay, history

# args is (work35, work34, work33, work32)
for module, name in [(shell, "shell"), (robust, "robust")]:
    folder = work35 / name
    dest = tables / name
    study.run(args, folder, models=module.PILOT, expanded=True)
    history.compile_models(args, folder, dest, module.PILOT, expanded=True)
    replay.compare(work35, root30, [(name, k) for k in module.PILOT],
                   dest / "replay30.csv")
```
