# Sharing on six independent panels

[Protocol](PROTOCOL.md) · [Nomination](NOMINATION_SHA256.txt) ·
[Signed predictions](PREDICTIONS_SHA256.txt) · [Main comparisons](results/main.csv) ·
[Family comparisons](results/families.csv) · [Cluster replay](results/cluster.npz)

Sharing failed the registered superiority rule on all six primary
panels. It had a useful average improvement over a separately specified
set of conventional readers. The deficit to the full field was largest
in Volume. The earlier small-network experiment used one RTX 4060
Laptop GPU throughout. Do not combine its clocks with the H25 A800
campaign.

## Main result

Relative reduction in mean 4 by 4 endpoint RMSE, percent, positive
in favor of Sharing. Rank includes the nominated model. The six-panel
macro averages reductions with equal weights. The time column uses
the source-selected checkpoint within 39 seconds. The other clock uses
exactly 1,024 updates. The 70 neural readers each used 8 seeds and
two arrays for 1,120 fits. Including 13 analytical controls yields
83 readers. There is one policy choice for all methods on a case.

| Panel | Time rank | vs Trace | vs conventional | vs full | Best other | Fixed vs full |
|---|---:|---:|---:|---:|---|---:|
| Wave-Layer | 4 | 24.09 | 5.70 | −0.39 | Polarity | −0.46 |
| Wave-Gauss | 5 | 42.67 | 7.02 | −0.45 | Balance | −0.96 |
| Forced | 8 | 36.79 | 7.42 | −0.86 | SourceOnly | −0.26 |
| Volume | 24 | 20.53 | 3.63 | −10.83 | First-pace-coherent | −8.71 |
| Elastic | 65 | −5.03 | −5.33 | −5.33 | TraceJ0 | −2.09 |
| Turbulent | 48 | 18.16 | −4.04 | −7.76 | Full-pace-direct | −4.01 |
| Macro | | 22.87 | 2.40 | −4.27 | | −2.75 |

In the original 10,000-draw comparison, the paired 95% joint
interval against the full field is [−6.37, −3.62]% for the time
budget and [−4.12, −2.14]% at the common step. A zero-crossing
interval for a particular wave panel is inconclusive. In the separate
[family analysis](../../assay23/FAMILIES.md) the timed macro intervals
are [20.39, 25.07]% versus Trace and [0.14, 3.35]% versus conventional
controls. The time-budget conventional wins were stable on the two
wave panels and Forced. Only Wave-Layer met that narrower rule at both
clocks. Check the panel, training budget and comparison set together.

Convection has just one independent source trajectory. Sharing ranked
16th, with RMSE 0.02563 vs 0.02439 for NoAffinity and 0.05073 for
Hold. Those numbers cannot establish out-of-trajectory thermal transfer.

## Why the average is misleading

* **Travel phase.** In the [frozen attribution](../../assay23/FACTORS.md)
  of the four-increment quarter-frequency component from depth one to
  five, the Layer error was 78.84 points of true energy. Amplitude,
  anchor and relative phase contributed 8.30, 16.75 and 53.79. For
  Gauss the corresponding quantities were 9.67, 19.67 and 42.11. Only
  relative phase was supplied in a second oracle check for Layer. Its
  isolated gain was 25.83 points. Shapley contributions and attainable
  gains have different meanings. All of these checks use the reference
  and are excluded from the comparisons. [Full decomposition](results/means/factors.csv).
* **Reliability.** On Elastic the model predicted a 56.1% chance of
  improving on Hold, with an observed 33.4% rate and mean AUROC
  0.456. On Turbulent, the corresponding values were 62.2%, 54.6%
  and 0.507. A high confidence prediction did not reliably rank these
  out-of-family cases. [Probability audit](results/means/prob.csv).
* **Measurement decisions.** Compared with the better fixed layout
  per panel, the policy improved timed RMSE only on Forced (+1.23%).
  It lost 0.84% and 1.34% on waves and 6.94% on Turbulent.
  The correlations between predicted and realized acquisition advantage
  on the two wave panels were just 0.013 and 0.015. The fixed comparator
  is a descriptive panel minimum, with no use of a per-case oracle.
  [Acquisition replay](results/acquire.csv).

Elapsed fit, selected model, inference and calibration times appear in
[the complete log](results/runtime.csv). The 39-second opportunity is
not the selected model's elapsed time. The range of selected steps was
64 through 88,128. Giving the same update count left a substantial
deficit and changed some rankings. The two clocks cannot isolate a
universal training-length effect. The next test must preserve strong
siblings, withhold new trajectories and separate actual perturbation
recovery from a correct-looking mean forecast.
