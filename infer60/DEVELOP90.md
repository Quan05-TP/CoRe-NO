# H86–H90 · Transfer under matched observations

[Pair argument](RECOVERY90.md) · [Manifest](probes90/manifest.json) · [Complete macro table](probes90/macro.csv) · [Earlier development](DEVELOP81.md)

Every result here was used for development. In particular the old public runs, the 576 constructed pairs, and the fitted source models used to process those pairs are outside the pending [public test](RESERVE80.md). This table cannot support statistical significance for any chosen model. The archive digest is `b00e1bcd22ac25c2112549a67b9202ef8c42389c20acf62385d47537d3077b32`. No model or sensor was selected by holding out some queries from another view of the same new public file.

## Spatial scale, fronts and alignment

* [H86](transport86.py) transfers a distribution over orientation and scale of the measured midpoint to the distribution for the spatial change, using a common bank of covariance shapes. Match to the 20 proxy pairs and omit the entire historical corner on cross-prediction. At gap 14 on the twelve old studies this scores 0.86223, versus 0.86309 using marginal probabilities and 0.86323 for time-shuffled responses. [Simple tempered pooling](probes90/spectrum86.csv) scores 0.85750. At gap 4 shuffling beats the paired mapping. SignedOnly86 is an old diagnostic tag for the subset using statistical dependence. The scale law itself cannot infer a velocity sign.
* [H87](front87.py) uses a latent Gaussian field and a directional derivative with a shared anisotropy, unknown relative amplitudes and opposing branches. Profile the two amplitudes separately on each measured square. For a fixed branch, the quadratic energy in the two inverse standard deviations has coefficients $s,t,e$ from the diagonal and cross blocks of the precision. At a nonsingular optimum $s/\sigma_m^2=t/\sigma_d^2$, so the multiplier converting the midpoint to response units is $\sigma_d/\sigma_m=\sqrt{t/s}$. With 32 contrasts per channel the profiled log score, up to constants independent of law, is $-\frac12\log\det C-32\log[(\sqrt{st}+e)/32]$. Use the other sign of $e$ for the reflected branch. Opposite and masked ablations keep the fitted posterior over the axes fixed. Free gives the no-correlation readout for matched spatial parameters. Pure independently refits weights from both channels with zero cross-correlation. All lower-level amplitudes are normalized independently of other queries. [Simulation and replay results](probes90/front87.csv) include Travel, Bend and Null, excluded from the twelve-study comparison.
* On the 48-case Travel direction check the mean cosine with the true velocity rounds to 0.998. Far reconstruction with the local signed model scores 0.90501 against 1.39963 reversed and 0.92355 with the matched free readout. This demonstrates association under a particular law. At the same distance in old acoustic scattering, the best H87 variant scores 0.89567. The earlier learned Chart scores 0.83280. On thermal convection all the H87 long-range variants score above one.
* [H88](resolve88.py) uses proxy losses to combine the matched spectral, front, history, learned and spatial proposals. [Recomputing the Chart head on CPU](probes90/replicate.csv) with zeroed history as allowed by its disabled transfer path agrees with its archived GPU output within 2.82e−5 relative to the maximum absolute entry of each output file. The procedures use different arithmetic. A zeroed history cannot be used for the active Path head.
* [H89](bridge89.py) separates the choice of local versus transported estimates from spectral phase weighting. The difference between the proxy losses of the chart and the spatial predictor, the shift in exposure and local support determine the interpolation. Some auxiliary variants reuse outputs, including a pair of identical H88 History and NoGate controls. In H89 the diagnostic called ChartOnly includes a small signed local front. Clean and NoCross remove specified added response terms. These interventions do not remove every feature correlated with dynamics.

| Method | Gap 14 early | Gap 14 fixed | Gap 14 timed | Gap 4 early | Gap 4 fixed | Gap 4 timed |
|---|---:|---:|---:|---:|---:|---:|
| H88 Resolve | 0.83351 | 0.83525 | 0.83917 | 0.37492 | 0.37542 | 0.37843 |
| H88 without motion | 0.83688 | 0.83847 | 0.84271 | 0.37784 | 0.37835 | 0.38149 |
| H89 Bridge | 0.81906 | 0.82337 | 0.82832 | 0.37092 | 0.37334 | 0.37832 |
| H89 NoCross | 0.82176 | 0.82599 | 0.83099 | 0.37448 | 0.37686 | 0.38187 |

All comparisons here give a common measurement budget. Training clocks are the ones used by Chart81. These methods have additional, unequal inference costs. Other variants in the [H88](probes90/resolve88.csv) and [H89](probes90/bridge89.csv) ledgers can do better. In particular the H89 gap-14 early gain from coupling is concentrated in ZK (0.84214 vs 0.87004) and Scatter (0.82942 vs 0.83530), against essentially zero difference or losses on most other studies. Thermal remains at 0.99643 vs 0.99636. These data do not establish a universal benefit.

## Interventional stress test

[576 pairs](probes90/pairs.csv) on four laws × two gaps × three interventions × 24 draws, with one source seed to qualify the procedure. Maximum relative mismatch before assigning the common packet was below 4.33e−15. All Unseen outputs passed the same-history check. [Every reader and intervention](probes90/eval90.csv) remains visible. The bound and errors are first formed in each law and then averaged over the four laws.

| Gap | Pair | Current-only lower bound | Spectral posterior | Swapped history | H89 Bridge | Old unadapted Trace |
|---|---|---:|---:|---:|---:|---:|
| 14 | Reverse | 0.6640 | 0.9612 | 0.9959 | 0.9742 | 1.0000 |
| 14 | TwinState | 0.6851 | 0.9709 | 0.9998 | 0.9835 | 0.9997 |
| 4 | Reverse | 0.7717 | 0.7135 | 1.1563 | 0.8795 | 1.0242 |
| 4 | TwinState | 0.7694 | 0.6642 | 1.1505 | 0.8352 | 1.0085 |

On short gaps, at least one previously studied spectral estimate goes below the floor for all current-only predictors **in the mean**. This is an exploratory result on conditional simulations, not an effect size at natural prevalence. The gap-14 swap association alone cannot demonstrate such an advantage. As a consequence [H91 training](train91.py) explicitly penalizes errors on pair differences in additional disjoint sources. The validation score still compares reconstruction under a common per-world loss. A future confirmatory trial requires sealed additional paired states and unseen public tests separately.

For a recheck with the cluster archives, invoke `python -Bu -m infer60.wrap90 DIR .` in the shared experiment root, where DIR is an empty destination. A first export stopped on an empty, inapplicable cosine for physical simulations. The final exporter leaves this field blank and rechecks every prediction hash.
