# H91 · Does explicitly training on ambiguous measurements recover propagation?

[Physics pairs](source91.py) · [Contrast loss](basis91.py) · [Readers](dynamics91.py) · [Selection](probes91/selected.csv) · [Twelve development studies](probes91/neural.csv) · [Means](probes91/macro.csv)

All six networks use 204,682 parameters and the same input pipeline. The paired and unpaired losses see the same observations. A step uses 64 pairs, equivalent to 128 individual predictions. The additional loss penalizes the norm of half the difference between two errors with coefficient 0.72 on matched observations. The two forwards see individual observations, with the pairing used only in the source loss. All 4,060 historical readings enter the processing, including 20 time and corner windows with a separate normalized lag. Block normalization and contrasts discard some absolute-level information.

Each seed uses 278,528 training and 90,112 validation examples, counting both members separately. Analytic coincidence pairs add 16,384 training pairs and 4,096 validation pairs per seed. Repeated draws using the same law are dependent. All 144 fit paths span eight seeds and three learning rates per model. There are five fixed checks through 24,576 steps and a separate 162-second training endpoint. The source selector chose 24,576 steps in all six arms at the early clock. The fixed and early columns therefore coincide. The fixed endpoint costs 88.23–88.50 seconds on average by selected model, apart from preparation, selection and validation. The same code evaluates the loss terms at zero coefficient. This comparison controls optimizer budgets within H91. Comparisons across study generations can have different costs.

| Reader | Far fixed | Far timed | Near fixed |
|---|---:|---:|---:|
| Transport | 0.86423 | 0.87004 | 0.41815 |
| No pair loss | 0.86465 | 0.86781 | 0.41233 |
| Symmetric | 0.86915 | 0.88582 | 0.42476 |
| Direct | 0.85364 | 0.87182 | 0.41249 |

The paired loss has a small source contrast advantage over NoPair on the far gap, 0.69370 vs 0.69694, but Direct scores 0.68101. The fixed far-gap Transport weights give 0.85945 with their path suppressed, 0.86298 with the opposite direction, and 0.86033 with the lag disabled. Removing the path also improves the near result to 0.41469. No evidence here supports attributing an improvement to learned directional propagation. Some earlier development procedures score better at both distances. We retain the negative result and test explicit inference of the latent state and elapsed time separately.

These averages use the old studies only. The selected weight inventory digest is `67e0b44d68e5d688aa0aa10d424a36d5a0c343c408d555e10163a3de50c559c3`. Running `python -Bu -m infer60.wrap81 DIR . 67e0b44d68e5d688aa0aa10d424a36d5a0c343c408d555e10163a3de50c559c3 91` in the training workspace checks the records. The exported [summary archive](probes91/manifest.json) has SHA-256 `d16fee427c0e3ba3cd95d52aaa3db545a0875fd13884285fa743843efa766954`. Model weights, training observations and per-instance records remain on the cluster.
