# External reconstruction with shared response calibration

**The primary endpoint failed.** Transport ranked first on zero of five tasks with the full set of equal-input methods. It did improve over the two-step prior and the localized kernel on all four simulations. The known-equation four-update control was both competitive on runtime and substantially more accurate. The only new public test, SC, showed strong dependence on source supervision from its own system.

[Fixed protocol](PROTOCOL.md) · [Paired results, including all winning controls](paired.csv) · [Implementation and run instructions](README.md)

## Fixed results

Each panel contains 880 forecasts from 22 methods, five tasks and eight repeated seeds. The two primary metrics use 2,024 objects and 1,012 disjoint pairs. Repeats share the objects. Of the five tasks, four are generated from a single steady transport family. Combined, the held-out combination of advection and radiation, used no development examples at all. The four others influenced development. Pooled and leave-one-out Combined share all sources. Do not count this replication twice. The predeclared winning control is the minimum over all other methods, including ablations and the randomly reweighted version of Transport.

| Panel | Field ratio to winner | Difference ratio to winner | Field ratio to LocalKernel | Difference ratio to LocalKernel |
|---|---:|---:|---:|---:|
| Pooled | 1.0113 | 1.0208 | 0.8992 | 0.8984 |
| Leave one out | 1.1408 | 1.1469 | 0.9290 | 0.9238 |

These are equal-task geometric means of mean object RMSE ratios, lower is better. The simultaneous 95% intervals for leave-one-out against the full control minimum were [1.1304, 1.1847] on fields and [1.1336, 1.2065] on differences. The bounds apply to separate families for each panel and metric. They resample the existing objects and seeds, not a population of unseen systems. Transport produced exactly one distinct prediction per task and panel. Repeating deterministic fits does not establish training stability.

| Leave one out | Transport | Strongest alternative | Alternative RMSE | Ratio to LocalKernel [simultaneous 95%] |
|---|---:|---|---:|---|
| Drift | 0.00017348 | Band | 0.00017206 | 0.908 [0.858, 0.962] |
| Radiant | 0.00010079 | Bootstrap | 0.00010070 | 0.913 [0.837, 0.996] |
| Exchange | 0.00010333 | Bootstrap | 0.00010280 | 0.841 [0.765, 0.925] |
| SC, K | 0.35441 | Third | 0.18614 | 1.035 [1.032, 1.038] |
| Combined | 0.00013420 | Bootstrap | 0.00013413 | 0.958 [0.903, 1.017] |

Bootstrap is a reweighted fit of our own method. Excluding only this variant as a sensitivity check gives three point wins in both panels, on Radiant, Exchange and Combined. This does not alter the primary conclusion. For the new configuration Combined, the apparent 4.22% improvement over LocalKernel could be sampling uncertainty. SC uses the official independent MIMONet subchannel objects with a custom sparse-training protocol. Pooled SC error was 0.03827 K versus 0.03648 K for Band. Removing its source labels increased Transport error to 0.35441 K, 90.4% above the third raw estimate. Retain all rows. In the 3,200 candidate training cases we observed a concentration of unusually large temperature offsets. The fixed study used 512 source cases. We made no post-hoc alignment adjustment.

## Why transfer failed

The compatibility weight on the increment model averaged at least 0.999999 on all four simulated panels and 0.004718 on SC. For the former, the six known estimates satisfy the additive identity by construction. For the latter, the alternatives change the wall model or quadrature and violate that identity. The shared rule effectively falls back to a calibration learned from similar response profiles. It cannot infer the wall correction when no such source exists. The observed gains are evidence for a correction in compatible discretizations. They do not demonstrate a general reconstruction mechanism across unknown equations.

The additional six historical systems came from previously used data. Training their correction jointly yielded no first places in the 14-arm validation panel. Omitting both tasks in each branch during correction training hurt lid-driven cavity by 72.07% against its anchor. Each legacy physics adapter still used training objects from its own system. With all ten development systems sharing a fit, the heat exchanger trailed ridge by 2.99%, cavity trailed the anchor by 2.67%, cylinder trailed the neural increment model by 9.65% and airfoil trailed the anchor by 14.39%. The tiny Poisson point win had an interval spanning parity. See the histlegacy, branch and jointall rows in the table. Legacy validation is normalized by training channel scales and must remain separate from blind testing.

## Compute

All neural controls used 3,072 updates of 32,768 scalar draws per update. All accepted fits passed the 60-second ceiling. Pooled Transport took 0.396 s on average using a CPU. It estimates six coefficients and a small set of templates. The neural comparisons used A800 GPUs. Equal training caps are upper bounds, not exact parity of total operations. Repeated calls to analytic controls are not additional independent models.

| Single-thread ms per object | Transport | Step2 | Step3 | Step4 | Grid24 |
|---|---:|---:|---:|---:|---:|
| Drift | 5.70 | 5.25 | 5.60 | 5.41 | 7.38 |
| Radiant | 8.27 | 7.88 | 8.45 | 8.32 | 11.44 |
| Exchange | 11.13 | 10.51 | 10.68 | 10.69 | 15.21 |

Six timed repeats after warm-up, interleaved, same 32 validation objects. Inputs to predictions include the physics computation and neighborhood features. At close to the same time, four local residual evaluations beat Transport on all four simulated test panels. Its leave-one-out error divided by Step4 was 1.830 on fields and 1.813 on differences. A practical improvement needs to beat this allocation of the compute budget.

## Audit

The first attempt aborted because the budget check classified ridge as a neural model. We changed the registry to an explicit list, kept the cap and step count, and reran from empty directories. The accepted training source corresponds to 23ad95a. Predictions were sealed before provisioning SC test labels and before fine synthetic scoring. The two SHA-256 commitments were `6170d5c2a2fc5c06e5b9f14dce00956fa7a441a9d2063163648926c1464c0c55` and `21d84b75d6f3076bca21e2a213f7c5e346cfa8d9971f0d0b719d7cd10a19676c`. The SC target SHA-256 was `3add5874d0e44baafe473708a9777f3bac3f993460623dd7fdfffa2b10bf4573`. Out of 176 pairs of repeated Combined forecasts, three Kernel predictions differed at seeds 53, 113 and 163. Maximum absolute discrepancy was 0.001632. Both panels are reported without selecting a repeat. The wrapper was syntax checked. The cluster used the equivalent staged commands and separate scoring processes.
