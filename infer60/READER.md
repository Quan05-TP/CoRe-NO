# H60 reader nomination

Prior to pilot access, nominate **Resolve**, the first element of [solver.ARMS](solver.py). Use the 16 controls in [fit.CONTROL](fit.py), 11 ablations and the 14 analytic competitors in [horizon_forecast.LINEAR](../reach53/horizon_forecast.py). No model is selected on the test archive, including among ablations. All 41 alternatives count against the new method. The 14 analytic readers require no training. The H53 Gradient architecture is both retrained standalone and trained jointly inside Resolve. The fitted Gradient weights are never transferred as additional supervision. Initializing the embedded H53 or a policy from any test-tuned checkpoint is prohibited.

Each trainable reader draws from the same source bank (earlier numerical and analytic simulations plus the new eight source families). Paid inputs, batch order, seed, batch size 128, AdamW, learning rate 0.00054 and checkpoint averaging agree. Report two endpoints on that trajectory, the last checkpoint within 165 seconds and update 32768. Include specialization and construction of all method-specific matrices in the timing. The clocks compare training opportunity. They do not imply equal floating-point work, memory, or deployed latency. Report setup, time, parameter counts, peak memory and forward timings. Rows are shared within each seed, with cyclically shifted method order. Warmups are discarded. Do not run clocks simultaneously on one card. Report precomputation, all diagnostic arms and source-only validation separately.

## What enters the mechanism

* Gradient supplies the common mode, a signed spatial proposal and observable scale. Every case has one paid packet, no fitting across target windows. The 27 initial and 48 purchased values go to Gradient. The differential fit uses the last pair on each symmetric station, omitting the asymmetric landmark. A rule depending on older observations remains possible through Gradient and the pilot statistics.
* Infer an unknown coefficient of a local differential operator at the measured scale on each example. Enumerate six lengths and nine generators per length, including a no-coupling control. Inject the **signed** latent coefficient into the predicted field, propagate coefficient uncertainty, then use a learned distribution to combine candidates. The admissible operators are not learned from scratch. They form a hypothesis class. No family ID, time scale in physical units, pitch, coefficient or simulator information is provided by the held-out data.
* Infer a conditional derivative of the norm loss along the proposed response. Construct a monotone function by cumulative masses, invert it on an uneven grid, and retain the nonsmooth decision at zero. Predict utility and direction validity separately. The one-dimensional idea appeared in [Ray](../reach53/frontier.py). The distinguishing question is whether the conditional differential fit recovers directions that a flat or fixed continuation misses. The theory needs to address directions off this ray too.
* Report conditional fit, ablations, exact controls and all failures even if another candidate would give a better headline. Findings only apply to the registered measurements, one scalar per point, six retrospective acquisitions and a signed one-step increment. A system's unique evolution law cannot generally be inferred from these data.

## Diagnostic retraining

| Ablation | Change |
|---|---|
| NoGenerator | Only independent change priors across lengths |
| FixedSlope | Fix transported coefficient at zero, keep generator-specific residual priors |
| NoEnergy | Suppress direct evidence and its gain attributes |
| PointMass | Suppress explicit posterior spread features |
| NoRay | Return the proposal before conditional step fitting |
| NoSupport | Remove zero mix and impose a positive step floor on a nonzero ray |
| NoAnchor | Remove the H53 spatial proposals, retain the base mean and scales |
| OnlyFirst | Free and first derivatives only |
| LowNoise, HighNoise | Perturb the covariance ridge in either direction |
| PureEvidence | Fixed-temperature profile weights for continuation, retain learned merge |

The full arm and its variants are separately optimized, never ensembled. A training-only diagnostic may provide indirect information about a removed statistic. An ablation measures dependence on the implemented path and does not establish a causal decomposition of a PDE.
