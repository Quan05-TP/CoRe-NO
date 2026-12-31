# H80 · Separating propagation evidence from fitting time

[Reserved releases](RESERVE80.md) · [Theory](RECOVERY80.md) · [Source ledger](probes80/cost.csv) · [Old-system averages](probes80/macro.csv) · [Digest list](probes80/manifest.json)

These experiments reuse the twelve opened H76–H79 systems to design the next estimator. No numbers below are results on the six [reserved public splits](RESERVE80.md). All protocol changes and model choices after exposure to the development systems are exploratory. All data handling, fitting, validation, and scoring ran on the supercomputer. A single archive of summaries, with SHA-256 `e7072f5c406a1075de9f23ea9258ea40f7423f86909128e424ad0650a84271db`, was exported. It excludes raw physical trajectories, target fields, per-query forecasts and trained weights.

## Neural and non-neural history controls

Each episode exposes 4,060 historical scalar addresses outside the target and its surrounding gap, then 75 current measurements at Dense geometry. There are only two complete snapshots within a request and nine additional earlier readings. A historical response on a corner is a paid exterior measurement. It is never a response on the current target. The three other corners predict the held-out corner in deletion fits. Four corners under one evolution are dependent.

The [first set](network80.py) implements separable branch/trunk regression, a GRU sequence decoder, a Fourier convolution over five time windows, self-attention on 20 exterior tokens and the query, and learned iterative ridge regression. These are task-specific implementations. The temporal Fourier network does not operate on a dense spatial grid. The [second set](pencil80.py) adds matched signed-moment, even-moment, shuffled-time, and history-disabled controls. Also evaluate interventions without refitting. The [classic controls](memory80.py) keep five original predictions beside six full-history extensions each, including block-held-out residual kriging. [Original preservation and deletion checks](classic_dev80.py) were run for the first paired seed. The history-disabled neural and original classic methods have access to less information by design.

* [Support](probes80/history.csv) contains 786,432 analytic source episodes across eight slots, two roles, two distances and twelve simulation types. Training and source-only selection each use 49,152 examples per slot. No tuning on the new public splits.
* Nine models × three rates × eight seeds yield 216 long paths. Each yields both a 32,768-update state and the last state measured at or before 180 seconds, checked every 64 updates. Training time runs from before model construction through synchronized training, excluding source conversion, validation and serialization. Faster models can see many more batches under the time limit. A separate set of 216 paths probes 256, 1,024, 4,096 and 8,192 updates. The [choice file](probes80/choice.csv) repeats total path costs for checkpoints from the same runs. Count each unique path once. The 1,296 ledger rows are checkpoint evaluations. Within each arm a single rate and checkpoint is chosen on mean source validation loss over both gaps and all slots. Identical stream, source, validation, step and weight hashes are checked where applicable. Path-specific timing includes GPU scheduling effects.
* H80 selection SHA-256 `d49c0d58cf48fb2890b0ad56648a914c20ce93bda1587880751da2c60517322d`. The original baseline-only selection had a name collision at the entry point, corrected before selection. Failed attempts yielded no scored model. All deliberate repeats and test-time reversals are secondary analyses.
* Endpoints differ in architecture, source cost, and inference latency. A training cap alone does not equalize the full cost of deployment.

### Old-data spatial error

For each system take the sum of the spatially centered RMS errors divided by the sum of centered target RMS. Average these ratios equally across systems and seeds. Zero response scores 1 when the denominator is positive. [Per-system, per-seed results](probes80/neural.csv).

| Reader | Gap 14 fixed | Gap 14 time | Gap 14 early | Gap 4 early |
|---|---:|---:|---:|---:|
| Temporal Fourier | 1.20900 | 1.24714 | 0.94226 | 0.62383 |
| Attention | 1.07790 | 1.09455 | 0.96305 | 0.50427 |
| Ridge | 1.14047 | 1.20600 | 0.95950 | 0.52144 |
| Signed moments | 1.10436 | 1.11087 | 0.94381 | 0.51597 |
| Even | 1.08691 | 1.10107 | 0.93780 | 0.51388 |
| Shuffled | 1.10234 | 1.11487 | 0.94262 | 0.51385 |
| No history | 1.03061 | 1.07059 | 0.91530 | 0.51206 |

Earlier stopping helps, yet the gap-14 signed path is worse than even moments and than the history-disabled network. Reversing order only at test changes its early score to 0.94382. The source loss minimum alone would favor signed moments by a small amount. These observations motivated the H81 paired numerical sources and H53 geometry control.

### What is actually identifiable?

[Signed spectrum test](probes80/signals.csv) uses independent draws of synthetic states within each condition. Conditions share random numbers. At gap 14 the fitted direction agrees with all 128 advection cases (average cosine 0.99985) but speed has median ratio 1.140. On the frequency-dependent transport probe the cosine is 0.99692, with a ratio of 1.866 relative to the generator parameter, which is not a constant propagation speed. The corresponding errors are 0.77861 and 0.66397 with signed cross spectra, 0.81775 and 0.70510 with the imaginary term removed and 1.17152 and 0.86420 with reversed phase. The superposition null gives a cosine of 0.01385 relative to an irrelevant sampled direction. This is evidence for the restricted experiment only.

[Conditional risk solver](probes80/dual.csv) compares 480 cases at three iteration counts with independent numerical optimization. At 24 candidates the maximum relative gap after 48 iterations is 0.03012. Solver bounds concern a finite collection. [Model calibration](probes80/sample.csv) can fail independently of optimization. The lower bound was rewritten using a centered second moment after cancellation at small scales. Regression stacking in [opened holdouts](probes80/holdout.csv) uses a regularized Cholesky solve with residual checks after an initial numerical failure.

A [screened three-channel readout](probes80/gate.csv) scores 0.83760 at gap 14 against 0.83865 with the dynamic cross terms removed. Its large benefits on one dispersive case cannot establish general propagation learning. Holding the spatial contrasts fixed, [fitting the mean increment](probes80/level.csv) by block replay changes the average full-response error from 1.00367 to 0.79207 at gap 14 and from 0.65337 to 0.49927 at gap 4. The acoustic and thermal deficits remain compared to [stronger controls](probes80/classic.csv).

To repack the results from the archived stages, create a destination directory and run `python -Bu -m infer60.wrap80 DEST . KEY` at the experiment root, with KEY equal to the selection hash above. Training shards, weights and raw records remain on the cluster. Exact wall times will differ in a new run.
