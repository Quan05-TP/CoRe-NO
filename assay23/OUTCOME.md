# H23 decision report

[Nomination and budgets](LOCK.md) · [Sealed forecasts](https://github.com/Quan05-TP/CoRe-NO/commit/48460ad) · [Paired risks](results/main.csv) · [Families](results/families.csv) · [Diagnostics](results/means)

ResolvePath did not beat the strongest same-observation alternatives.
No primary panel passed. The two acoustic media share an equation.
There were 480 distinct wave starts and 40 held-out groups with five
forced thermal trajectories each. Thirty additional windows from five
mixing runs remain descriptive. These experiments do not establish
transfer to arbitrary governing laws.

### Time-matched results

Percentage reduction of the panel's mean error relative to each
comparison. Brackets give the paired joint intervals from 10,000
resamples, with competitor selection repeated. Positive is favorable.
The macro uses the predeclared 1/4, 1/4 and 1/2 weights on panel
ratios. All candidates use the identical 75 exterior values for the
main comparison. Ranks are among 53 readers.

| Target | vs Hold | vs Trace | vs conventional | vs all | Best rival | Rank |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Layer | 17.23 | 28.25 | 10.19 | −0.68 [−2.01, 0.06] | Sharing | 7 |
| Gauss | 20.47 | 36.06 | 4.34 | −0.70 [−2.19, −0.05] | Origin | 7 |
| Forced | 10.03 | 22.00 | 0.26 | −3.02 [−4.63, −1.73] | Sector | 21 |
| Weighted | 14.44 | 27.08 | 3.76 [2.08, 4.87] | −1.86 [−2.94, −1.20] | per panel | |

The conventional comparison is stable on the two acoustic panels.
At 768 optimizer updates the weighted gains are −2.15% against
conventional and −3.55% [−4.94, −2.80] against all. Against any
reader on any of the three policies, the weighted results are −3.08%
for time and −4.36% for steps. These last comparisons allow different
sample locations at fixed cost.

### What failed

* **The learned action saturated.** Mean action along the local to
  transported segment was 0.979, 0.942 and 0.982. Even a per-case
  hindsight choice on this same segment could recover only 0.14,
  0.19 and 0.83 points of Hold-normalized error respectively. For
  Forced the actual gap to Sector is about 2.64 Hold points. An
  improved gate alone on the frozen segment cannot close it.
* **The observation choice transferred poorly.** The pilot score had
  correlations 0.093, −0.052 and −0.101 with the empirical contrast.
  The pilot lost 0.19, 1.59 and 1.16 Hold points relative to the
  better fixed layout. Both layouts should accompany future analysis.
* **Small calibration bias did not guarantee useful ranking.**
  Calibrated probabilities of beating Hold had means 0.761, 0.770
  and 0.671 against realized rates 0.719, 0.792 and 0.688. ROC
  areas were 0.524, 0.453 and 0.590. Requiring positive utility
  and a probability above one half released over 97% on all panels.
  This does not isolate recoverable cases.
* **The gap grows across distance.** On the quarter harmonic for
  inward rays from depth one to five, near alignment was 0.624,
  0.640 and 0.447. Relative alignment was 0.359, 0.441 and 0.242.
  These are diagnostics with a particular basis and conditioning
  convention. They motivate a signed response test with direct
  measurements of propagation in the output, and cannot prove the
  uniqueness of any latent physical mechanism.

### Execution and replay

The [sealed manifest](results/design.json) links the inputs,
nomination and record identities. A failed 768-step budget check on
slot three interrupted two attempts for Passage.Fixed with the
Twelve array and seed 826921 (213.265625 and 213.3125 process
seconds). The completed prefix was retained. The remaining jobs on
that slot ran pinned to CPU 2, with the same 212-second cap, seed,
inputs, selection and loss. The retry consumed additional development
compute. No label was scored before sealing. Among the 640 completed
fits the largest recorded time at step 768 was 198.55 seconds, the
largest eligible checkpoint time was 212.0 seconds and final block
overrun was at most 2.063 seconds. No over-cap checkpoint was selected.
See [runtime](results/runtime.csv) for per-fit details. Numerical
results and diagnostic aggregates are [here](results).
