# H53 development evidence

These screens motivated the [frozen evaluation](RESERVE.md). They reuse
development cases and have different source banks or durations. Do not
pool them into the independent test. The six archived studies have
744 fits (224, 168, 48, 160, 104 and 40), each recorded at two checkpoints.
[development.py](development.py) produces tables at seed resolution. The
results below use raw means before rounding. Smaller error is better.

## What changed the spatial score?

At identical row counts, adding simulated fields to the analytic
distribution lowered mean contrast error across two pressure panels and
buoyant smoke, in every one of the seven matched architectures and eight
paired seeds at each clock. The gain was much smaller in the deepest
region. [Numerical comparison](numeric_study.py), 55 seconds or 16,384
updates. These three panels have equal weight here.

|Model|Time improvement|Time, gap 14|Updates improvement|Updates, gap 14|
|---|---:|---:|---:|---:|
|SingleHead|1.42%|0.42%|1.19%|0.23%|
|EnergyOnly|1.84%|0.66%|1.57%|0.44%|
|DeepHead|1.32%|0.24%|1.25%|0.14%|
|Flow|1.44%|0.36%|1.33%|0.27%|
|NoShrink|1.33%|0.40%|1.38%|0.35%|
|NoCorrelation|1.28%|0.23%|1.24%|0.18%|
|NoModes|1.29%|0.17%|1.22%|0.08%|

The more elaborate propagation constructions did not deliver a comparable
shift. On the base distribution, Flow scored 0.90578 against SingleHead
at 0.90311 on time and 0.90607 against 0.90644 on updates. On the merged
phase study, Transport scored 0.89331 against EnergyOnly at 0.88860 on
time and 0.89535 against 0.89687 on updates. The reversal matters when
claiming a mechanism rather than a speed–accuracy trade.

In the [last reader screen](relay_study.py), pressure was averaged first
and given one third alongside buoyant smoke and an earlier thermal layer.
Use 95 seconds or 24,576 updates. The comparison below is centered spatial
risk, with full increment risk in the final column.

|Reader|Time|Time, gap 14|Updates|Updates, gap 14|Full, time|
|---|---:|---:|---:|---:|---:|
|RelayPlain|0.83311|0.94849|0.83953|0.95025|0.76245|
|NoProduct|0.83315|0.94927|0.84005|0.95089|0.76365|
|SingleHead|0.83559|0.94961|0.84163|0.95128|0.76545|
|Relay|0.83689|0.95089|0.84030|0.95085|0.76608|
|DeepHead|0.83675|0.94819|0.83899|0.94905|0.76679|
|Transport|0.83965|0.95007|0.84092|0.95016|0.76907|

RelayPlain beat SingleHead in seven of eight paired seeds at both clocks.
Its time edge over NoProduct is only 0.00004 at displayed precision.
DeepHead led on updates, including gap 14. These are reasons to test
against each close rival, not evidence that the propagation law was found.

## What additional information is worth buying?

The [conditional-moment study](learn.py) estimated joint covariance of
candidate traces and the response. On the three development panels the
adaptive Innovation policy increased mixed loss versus its own source
fixed design by 0.2615% on time and 0.2008% on updates. JointFree added
a direct loss head and changed this comparison to a 0.0826% increase and
a 0.0029% reduction, respectively. A policy can be good at predicting an
outcome without learning which purchase affects it. The reserved experiment
fixes each reader first and then regresses paired differences of losses
for that reader, with a matched direct control and reader swaps.

In the [designed two-pulse task](PULSES.md) the signal indicating the
direction and the hidden sign can be varied independently. The same
JointFree network is evaluated with the broad component intact, removed,
independently permuted, or with additive noise in the measurements.
The table gives reduction in normalized mixed error relative to its fixed
design. The last column is the probability that both informative sites
were chosen. Every row uses eight training seeds. Thermal simulations,
public evaluation archives and the reserved acquisition policy are outside
this diagnostic.

|Condition|Time gain|Updates gain|Positive seeds, time|Both sites, time|
|---|---:|---:|---:|---:|
|New speeds, aligned broad wave|10.12%|10.01%|8/8|51.65%|
|Noise 0.005|7.11%|7.24%|8/8|49.49%|
|Noise 0.025|−1.02%|−0.71%|0/8|23.08%|
|No broad wave|−0.46%|−0.10%|2/8|3.57%|
|Permuted broad wave|−0.87%|−0.78%|0/8|3.58%|
|Wider pulses, gaps 8 and 14 only|18.26%|17.78%|8/8|68.92%|

At the new speeds the time-clock mixed costs are 0.8565 for JointFree,
0.9020 for its variance heuristic, 0.9529 for source fixed, 0.9636
for uniform selection and 0.9937 for the original layout. The fixed
design hits both sites 3.57% of the time, and the exact uniform rate
over 45 pairs is 2.22%. With noise 0.025 the learned selector still
locates the sites more often, yet the cost already exceeds that of fixed
selection. This separates two failure modes. Locating a trace does not
ensure stable decoding of the signed response, and a direction cue can
cease to be predictive. A hit metric alone overstates the scientific gain.
