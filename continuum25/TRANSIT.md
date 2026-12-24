# Does an ordered depth recursion improve the forecast?

[Development sweep](transit.py) on eight arrays at one seed, 32,768
updates of 160 quartets per family. Source data and step indices are
paired. The reader receives only one instance. We rechecked each of 128
checkpoint digests before moving the [records](results/transit/identity.csv).
The [curves](results/transit/curves.csv) include 896 observations of
the optimizer and [the final means](results/transit/means.csv) retain
each array. These are exploratory outcomes, not blind predictions.
The median instantaneous utilization during synchronized evaluation and
logging was 68%. This is not a continuous GPU trace.

| Reader | Layer | Gauss | Plate | Pulse | PulseSign | NewSign |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transit | 32.71 | 35.87 | 18.25 | 11.81 | 7.24 | 5.05 |
| NoDelay | 32.90 | 35.71 | 18.19 | 12.01 | 7.31 | 4.52 |
| NoScale | 32.63 | 35.76 | 18.28 | 11.72 | 7.20 | 4.75 |
| NoStep | 33.86 | 36.09 | 18.34 | 12.13 | 7.44 | 4.59 |
| NoSign | 32.46 | 35.51 | 18.40 | 11.93 | −2.35 | −8.88 |
| Free | 33.12 | 35.10 | 18.48 | 11.92 | −1.69 | −8.87 |
| Broad | 32.92 | 35.36 | 17.55 | 11.36 | 8.38 | 7.24 |
| Direct | 35.43 | 38.84 | 19.15 | 12.51 | 7.53 | 5.48 |
| Mismatch | 32.75 | 34.77 | 17.76 | 11.48 | 7.39 | 4.62 |
| Short | 34.66 | 37.20 | 18.84 | 12.34 | 7.74 | 4.82 |

Ordinary columns are percentage reduction in mean per-case RMSE over
zero change. PulseSign and NewSign measure reduction in pooled squared
error for the thermal response to a signed intervention. See the
[development definitions](EVOLUTION.md). If two predictions are equally
wrong with opposite signs the ordinary and contrast errors behave
differently. All columns weight layouts equally.

1. **Do not force the entire solution through a single initial
   strip.** The gap to the unconstrained Direct on Layer and Gauss
   at 4,096 updates was −3.61 and −1.70 points, and at the end was
   −2.72 and −2.98. The final gaps favor Direct in 8 of 8 arrays
   on both tasks. For the first four time components, a zero vector
   at a particular temporal frequency across both walls and all
   bands stays zero under the homogeneous transition. There is no
   external source at later depths. The first strip is a prediction
   and can hide energy to circumvent this constraint. These scores
   cannot distinguish spatial aliasing, wrong inductive bias and
   optimization difficulty. Short reverses the order of the depth
   chain and improves both wave averages. Removing quadrature delay
   moves Layer and Gauss in opposite directions. Neither observation
   supports a special role for the proposed direction of travel.
2. **Retain contrast learning.** With the recursion held fixed,
   dropping signed supervision gives −8.88 on NewSign. Removing
   teacher supervision as well gives −8.87. In contrast Transit
   reaches +5.05, with gains over Free on all arrays. Broad
   outperforms Direct by 1.76 points on NewSign (8/8 arrays) and
   loses 1.15 points on ordinary Pulse (7/8). This is a tradeoff,
   not evidence that the recursion is needed. On Thermal1Now, Broad
   reaches 10.86 on NewSign and Direct 8.14. Direct's 5.48 across
   the layouts shows the importance of a matched loss comparator.
3. Direct still evaluates the discarded path under a zero multiplier.
   This controls for operations in development. A genuine unpadded
   direct network, including a matched contrast loss and more updates
   if the clock allows, belongs in the comparison.
