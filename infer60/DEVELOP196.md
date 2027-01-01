# H193–196 · Independently discretized development cases

[Generator](simulate193.py) · [Time refinement](probes193/checks.csv) · [Earlier solver](probes194/base.csv) · [Extended solver](engine195.py) · [All exploratory runs](probes196/sweep.csv)

These 256 recordings are a development set, 32 per experiment. They are unrelated to the two unopened [public transfer collections](RESERVE187.md). The generator advances a scalar field on a 256 square with a fourth-order spatial stencil and three-stage SSP Runge–Kutta. We average disjoint 2×2 cells to 128 and apply the same 3,916 historical and 75 contemporaneous readings. No interior response is observed. The observation age is drawn without replacement within each pair from 13 to 18. Time refinement checks the first trajectory in each condition only. The source distributions, functional forms and smooth spatial spectrum were chosen deliberately. Development data cannot count as a replication of generalization.

H194 transfers H185 unchanged and scores only the centered output as intended. Its auxiliary full score lacks the shared level and must not be compared to an estimate of the actual level. H195 estimates 11 continuous coefficients together with the initial trigonometric modes. The simulation uses a different integrator and spatial scheme from the inverse. All H195 outputs share one set of rollouts. The projected correction attenuates the update in nuisance-adjusted coordinates. The ordinary Schur solution, without attenuation, must match a direct solve. The driver records the largest target difference. The first eight coefficients have different physical units. Their Euclidean error is diagnostic and does not identify a unique physical generator on misspecified data.

| Development experiment | Earlier Coupled185 | H195 projected | H196 trial 2 projected |
|---|---:|---:|---:|
| Drift | 1.6411 | .11571 | .000007 |
| Flux | 1.4212 | .42568 | .18916 |
| Source | 1.3830 | .13856 | .04701 |
| Mixture | 1.1728 | 1.33851 | 1.29585 |
| Saturation | 1.7110 | 1.14607 | 19.87690 |
| Sine | 1.7038 | 3.01455 | 26.77612 |
| Switch | 1.6270 | 2.04292 | 2.89597 |
| Hidden | 1.0110 | .99245 | .99156 |

H196 trial 2 is an illustration of the trade-off, not a selected winner. It correctly assigns 64 of 64 ages for Drift and only one for Switch. A law fit can have vanishing error on the early history and still forecast the wrong sign after an intervention. Raising the bandlimit helps a correctly specified smooth drift but also gives excess capacity to an inaccurate closure. The two Hidden responses share exactly the same observed values and differ by spatial RMS .05. The mean absolute spatial RMS loss over the two is bounded below by .025 for every deterministic rule, by the triangle inequality. The bound also holds in expectation for randomization independent of the intervention. This is a stress test of identifiability, not a claim about the probability of that intervention in a real system.

The default H195 arguments were followed by the five H196 tuples below in order. The arguments are the initial bandwidth, frequency weight, spatial side, substeps, coefficient regularization and batch size. The six development rows per case and per readout are all preserved.

```
5 0.12 40 3 1e-8 8
6 0.12 48 3 1e-8 6
5 0.19 56 4 1e-9 8
6 0.17 64 5 1e-10 6
4 0.1 48 4 1e-9 8
```

On the cluster use `python -m infer60.simulate193 sim193a . SLOT` on each of eight slots with CUDA visibility restricted to that device, then invoke the same module once with `summary` replacing the slot. The H194 and H195 modules are `base194` and `dev195`. Start each setting in its own directory. Supply the tuple after the slot for each H196 trial. The archive combines the resulting per-trial data tables with a trial identifier. Archive SHA-256 `7200bae72aa61db4a53f0259c4d0818faa8c3ff444231eff8c204a4f53d98441`. The regional and temporal release responses remain excluded.
