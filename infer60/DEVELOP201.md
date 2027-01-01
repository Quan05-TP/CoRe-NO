# H197–201 · Unknown fluxes and changes in the transmission law

[Extended model](engine197.py) · [Development sweep](probes197/sweep.csv) · [H199](probes199/data.csv) · [Corrected version](engine200.py) · [Rerun](probes200/data.csv) · [New draws](probes198/checks.csv) · [Fresh prediction job](predict201.py)

## What is learned from exterior measurements

The first fit estimates a smooth initial state and a common 17-term generator from one measured history. The two extra flux functions in each direction are cubic and quartic divided by a quadratic denominator. Two extra rates model local reactions. These are informed by the H193 development cases. An intervention that reverses transport after time 10 cannot be inferred from history alone. H199 tests a continuous two-component velocity update, initialized at zero, for each of eight candidate ages. It uses the phase shift of each spatial mode under a translation, tests the predicted change on 11 held-out pairs, then refits using all 33 pairs. For fixed spatial sources an exact Galilean translation is generally invalid. A second rollout inserts the estimated shift into the generator after time 10. Each query has its own update. No other request is used.

The original H199 used the scale of all query points to normalize the subset regressions. H200 estimates each scale from just its own subset, including the normalization for estimating the velocity change. Only the actual refit, power checks and final prediction may use all measurements. The H200 framework still knows when a shift may begin, the periodic geometry, and the prior basis. A shift at a different time or under different forcing is a separate hypothesis.

| H193 development case | H197 trial 1, projected | H200 moving | Switched out of 64 |
|---|---:|---:|---:|
| Drift | .005124 | .001018 | 0 |
| Flux | .091937 | .047751 | 0 |
| Source | .015708 | .012535 | 0 |
| Mixture | .461567 | .289172 | 0 |
| Saturation | .114709 | .082882 | 0 |
| Sine | .330638 | .262915 | 0 |
| Switch | 2.857523 | .056862 | 64 |
| Hidden | .991559 | .991557 | 0 |

H200 uses a different response correction and amplitude limit as well as the new switch. Isolate these controls separately. Matching the Hidden lower bound to nearly eight decimal places in mean absolute error does not mean that the intervention was detected. A silent perturbation cannot be identified even in principle without a restriction on the allowed class. In particular the algorithm signaled no switches in Hidden. Multiple requests from one record are correlated.

On the H173 public development records, Moving has excellent performance on Heat and Reaction, yet large error on Burgers and Navier. The two ordinal halves of Burgers scored .72749 and .82582, Navier .21715 and .22249. These are poor compared with H185. The development log fields law_med and law_max on these four public panels refer to norms relative to zeros for bookkeeping. No true coefficients were used there. Do not interpret them as physical parameter errors. H201 computes 31 H200 outputs for all 5,216 reserved recordings and the 86 H185 outputs on 2,048 new simulations. H190 has already locked H185 on the 2,400 periodic cases. All scoring remains separate.

## Configuration and provenance

The four additional H197 developmental configurations in order use the argument convention of [H196](DEVELOP196.md).

```
5 0.17 48 4 0.000001 8
5 0.25 64 6 0.000001 6
4 0.21 48 4 0.000001 8
5 0.12 64 6 0.00001 6
```

Simulation inventory SHA-256 `f8b571857e9d4ab4e3a95f8c590920b9aeaf5f3d9be0d50e794250203788afd8`. The public [field settings](https://github.com/ru1ch3n/PDE-OBS/blob/main/src/pdeobs/settings.py) were consulted while developing the spectral controls. The library deliberately covers a range of spatial bandwidths and a zero-mean restriction. These are informed priors, not evidence of unsupervised invention of the governing physics.
