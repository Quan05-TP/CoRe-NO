# Can a model tell when a new measurement will help?

One pilot seed, H29 **development** outcomes, 39 checks per endpoint.
[Clocks](mart/clocks.csv) · [Forecasts](mart/scores.csv) ·
[Depth](mart/phase.csv) · [Incremental value](mart/benefit.csv) ·
[Theory](../IDENTIFICATION.md). Fit the same three training streams as in
[Chain](CHAIN.md), with identical samples through step 8,192. In the
40-second arm the sample prefix is shared up to the earlier endpoint.
OnlyOuter sees 67 distinct measurements, every other model gets 75.
The 67-value predictor inside Score shares its weights with the second
stage. Each win below compares two outputs on the same held-out window.

|H29 panel|Added benefit %|Win fraction|AUROC for benefit|With hindsight %|
|---|---:|---:|---:|---:|
|Wave-Layer|5.14|.615|.510|7.64|
|Wave-Gauss|2.18|.573|.509|6.41|
|Periodic|1.53|.540|.554|5.58|
|DevitoIn|1.42|.495|.392|3.60|
|DevitoOut|11.62|.831|.514|14.65|
|Roll H|−.24|.443|.439|.80|
|Roll V|2.57|.536|.517|6.71|

In this table the fixed-step Score output is replayed on CPU from
its saved state. Added benefit measures one minus the ratio of the
mean spatial RMSEs after versus before revealing the eight values.
The AUROC uses the inner product of the learned direction with the
actual proposed update, before observing a target. With hindsight
select the better of the two outputs separately for every target.
This is not a deployable comparator. The two AUC columns in the CSV
that use the predicted direction are uninformative by construction
for arms that disable direction supervision. Other measures include
the exterior residual, cosine alignment and fraction with a 15% gain.

## Matched comparison

The table below uses skill relative to no change on the center, in
percent. The first five rows use 8,192 steps. The others use the last
completed checkpoint under 40 seconds. They are read directly from
the original GPU scores. There is no adjustment for selecting among
18 models on these same historical sets.

|Model|Steps|Layer|Gauss|Periodic|Devito in|Devito out|Roll H|Roll V|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Score|8192|23.03|22.63|15.18|45.60|51.31|−.99|11.70|
|NoScore|8192|23.78|23.07|14.90|46.75|49.99|−1.29|11.77|
|Cubic|8192|24.51|22.44|16.14|45.65|50.87|−.94|11.72|
|DirectPlus|8192|22.81|23.39|12.64|45.34|48.98|−.79|12.47|
|OnlyOuter|8192|21.66|21.89|11.22|45.63|49.63|−.97|9.36|
|Score|5632|21.23|21.38|15.08|41.05|47.68|−1.21|10.80|
|NoScore|6144|22.29|21.71|14.51|44.25|47.55|−1.24|11.02|
|Cubic|6144|22.46|21.18|15.03|42.75|48.82|−.98|10.85|
|DirectPlus|9984|23.60|23.77|12.98|47.48|50.60|−.82|13.47|
|OnlyOuter|9984|22.39|22.58|11.16|47.17|51.09|−.95|9.96|

Score wins three of seven fixed-step panels against NoScore. Its
second stage improves its own first-stage predictions on six panels,
yet loses six of seven under the same time to an unrestricted direct
reader. A weak first stage can inflate apparent incremental benefit.
The largest gain, DevitoOut, comes from a single group. It cannot be
regarded as 320 independent confirmations. The paired directional score
does not reliably rank decisions. Further work should evaluate the
expected **finite** change of loss and give the identical decision
procedure to strong competitors.
