# What failed on scattering and buoyancy?

[Development reservation](RESERVE69B.md) · [Purchases and predictions](COMMITMENTS.md) · [All paid, decision and joint results](well_checks69/effects.csv) · [Ranks](well_checks69/ranks.csv) · [Calibration](well_checks69/summary.csv) · [Activity strata](well_checks69/activity.csv)

These are diagnostics on two previously used validation archives from The Well, [acoustic scattering](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions) and [Rayleigh–Bénard convection](https://huggingface.co/datasets/polymathic-ai/rayleigh_benard). The thermal variable is buoyancy. Neither archive is an independent H69 endpoint. There are 20 pressure trajectories from one chunk and 35 convection cases. Each distance has 1,080 and 1,890 queries respectively. Keep trajectories intact when resampling. All eight slots are included.

The two primary observables are the centered signed change and its full counterpart over the final time step of a 4 × 4 patch. Centered error below 1 beats a constant zero change in the pooled RMS ratio. A value above 1 is worse. Rank and gain refer to the centered criterion. Identical current readings across readers are enforced by replaying Innovation's choices. Negative gains mean increased error. The paired comparison limits challengers to the other nine new heads fitted to the same training budget. The open pool contains 100 alternatives including older readers trained with different source distributions.

| Gap 14 | Training clock | Transport | Rank / 101 | Best paid reader | Gain vs best | Gain vs paired best | Innovation vs best choice on Transport |
|---|---|---:|---:|---|---:|---:|---:|
| Pressure | time | 0.99890 | 85 | OldSelfScale | −20.63% | −2.64% | −1.32% |
| Pressure | fixed | 0.92582 | 62 | OldNoOrigin | −10.26% | −1.42% | −0.92% |
| Buoyancy | time | 1.08915 | 95 | OldExactH53 | −10.37% | −0.53% | −0.47% |
| Buoyancy | fixed | 1.03298 | 99 | OldNoEvidence | −4.65% | −0.66% | −0.37% |

The proposed reader does not win any of the eight paid comparisons including gap 4. The additional estimator and action rule both have room for improvement. The larger deficit is upstream of action choice. The best alternative for a fixed reader is far less helpful than switching readers on exactly the same purchased values. Hindsight selection would have a larger effect, but requires the unobserved answers.

## Distinguishing training transfer from the history correction

Keep the MeanShell architecture, learning rate, batch, training seeds, 32,768 updates and measurement vectors fixed. Switching the older source recipe to the new one changes centered pressure error from 0.84449 to 0.93313 and buoyancy from 0.98944 to 1.03231. Under the time cap the corresponding changes are 0.83821 to 0.99540 and 0.98849 to 1.09243. At that cap the additional Transport correction changes the latter values to 0.99890 and 1.08915. These comparisons establish sensitivity to source construction. Source size, dependence, numerical dynamics, noise and temporal sampling change together. They do not isolate the cause to a single variable. Extra iterations on the same analytic generator do not have a demonstrated remedy here.

For gap 14 the time-limited forecast assigns 74.59% mean probability of beating zero on buoyancy but realizes 51.26%. Selecting its top half increases pooled centered error to 1.16373 from 1.08915. Pressure has a 68.06% forecast and 48.94% win rate. A high classifier score fails as a certificate of recovery. Relative to uniform, the mean fraction of the hindsight opportunity attained is only 0.93% and 3.7% for pressure and 0.59% and 2.96% for buoyancy across time and step clocks. The hindsight bound never enters a deployed score.

## Execution cost

[Isolated A800 timings](service69/amortized.csv) use live time-limited weights, 17 repeats, eight slots and no cached history features. At gap 14 one query with its own history takes 26.45 ms for Innovation and 17.76 ms for Transport at the reported medians. PilotMLP and FitMeanShell take 2.60 and 4.21 ms. With 32 holes and 14 simultaneous queries per hole, Innovation and Transport take 0.06356 and 0.04405 ms per query. This batch is an offline scenario. Neither time includes collecting measurements or training. Equal optimization clocks do not equalize inference cost.

The original overlapping timing archive `0566fea0b872d72c6e6c3bc4b525a8819f31ebcc2270d461b8450589cb30c477` is excluded. The isolated replacement has SHA-256 `b25fdfaca731b901a650c6938541dfc64780647abac2ea2ef2f7ceecef5f56e8`. The development score archive has SHA-256 `7800b5f14c0e93c693236489cc77b7112f66ecdb7fb0d9c0b049d087dfd2fadc`. Only aggregate tables and integrity receipts are published.
