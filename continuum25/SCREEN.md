# Development training on the paired simulation bank

[All 1,152 checkpoints](results/screen/curves.csv),
[training identities](results/screen/identity.csv),
[final averages](results/screen/means.csv),
[full replay comparisons](results/screen/replay.csv) and
[local archive receipt](results/screen/archive.sha256).
This screening of 192 fits is for **development only**. No member of
the [public reserve](RESERVE.md) or closed simulation set is evaluated.

Each of 8 layouts has 3 seeds × 8 arms. Each update uses the same
indices for all arms in a seed, with 96 quartets per family and
1,152 individual cases. Training blocks 0–223, simulation
development blocks 224–227, all eight shards. The historical
development cases have 128 layer starts, 128 Gaussian starts, 840
plate windows and 1,280 pulse windows. The outcomes are shared
across layouts and fitting seeds. The 24 combinations are **not**
independent trajectory replicates. Compare equal steps here. GPU
seconds differ and include compilation on initial use. Every model
uses the 75 values of the corresponding layout, with the DC removed.

The initial CUDA graph capture failed. The fallback without graphs
completed 21 fits before verified same-stream replay took over.
All 21 × 6 stored losses and all 21 × 6 × 21 development metrics
agree exactly. The median ratios of recorded elapsed times gave
9.29× acceleration (range 4.77–11.15). The old timings include
contention during the brief overlap. No weights or optimizer state
were transferred from the slower process. See [verification](verified.py)
and [extraction](measure.py).

## Mechanism

Mean historical reduction in average per-case RMSE relative to zero
change, in points, at update 16,384. Signed measures use reduction
in MSE of response differences versus zero signed response. They are
a separate endpoint and have a different denominator.

|Arm|Layer|Gauss|Plate|Pulse|Pulse signed|Simulation plume signed|
|---|---:|---:|---:|---:|---:|---:|
|Coherent|29.35|31.36|13.19|7.41|−4.96|−7.84|
|Ordinary|28.70|30.47|12.50|6.87|−10.60|−16.31|
|Independent|28.50|31.54|13.14|7.25|−3.86|−6.43|
|NoMix|29.44|31.69|13.13|7.45|−4.61|−7.54|
|NoPhase|28.94|31.42|13.29|7.32|−4.88|−7.08|
|Reverse|29.20|31.89|13.20|7.13|−3.62|−6.70|
|Dense|29.33|31.76|12.74|6.96|−7.34|−9.76|
|Scramble|29.19|31.02|13.19|7.45|−4.27|−7.56|

1. The contrast loss improved signed response relative to Ordinary
   on 23 of the 24 layout/seed pairs for historical pulse and on
   all combinations for all three simulated sign contrasts. Negative
   thermal values indicate more error than predicting no effect.
2. Coherent surpassed NoPhase on layer by 0.41 points (16/24).
   On Gauss the gap was −0.06 (11/24). Removing mixing improved
   both wave averages. Reversing the traversal often helped. There
   is no convincing evidence for the latent phase interpretation.
   Every depth had a separate innovation capable of bypassing the
   recurrent update.
3. Pulse accuracy rose from 5.52 to 7.41 between steps 4,096 and
   16,384. Signed skill fell from 0.06 to −4.96, with a comparable
   drop on the small held-out simulation split from 0.24 to −7.84.
   Improving a common background does not certify recovery of a
   weak intervention. On a matched pair, the signed prediction error
   is the difference between two ordinary errors. Its size depends
   on their alignment. Equal ordinary norms can yield zero or twice
   that norm in signed error.
4. [The next development trial](evolution.py) removes the additional
   injections, controls for a level cue, and expands the training
   bank. Its comparisons with this panel mix multiple changes and
   are not a causal estimate of the effect of more data.

The two charted changes differ deliberately. The historical sign
endpoint uses the two old siblings, the simulated plume endpoint
the two signs averaged over two widths. A single prediction never
receives the partner's trace. A direct claim about physical cross-scale
phase would additionally require a test in observable coordinates.
