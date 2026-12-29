# Does a learned choice justify a third measurement?

**[History correction](LINEAGE.md).** Inclusions validation chunk 32 was in the earlier trajectory ledger.

After receiving 25 observations at times −2 and 0, a policy spent the remaining 25 readings at −1 (Mid) or −4 (Past). The two options were held back until the [orders](report/evidence/forkOrders.json) were committed. Both branches were then evaluated and [predictions](report/evidence/fork.json) committed before releasing the answers. See the [protocol](FORK_TEST.md) and [results](report/fork/).

The primary comparison used Leverage with RelayPlain as the policy's source reader and deployed reader. We evaluated the deepest distance (14) with pressure and Rolls weighted equally. The two acoustic panels share the pressure weight. Thermal was supplementary. Positive gain means lower centered error. Intervals below use 10,000 paired cluster and seed draws.

| Training budget | Leverage | Per-panel envelope | Gain (%) | 95% interval (%) | Wins |
|---|---:|---:|---:|---:|---:|
| 28 s | 0.94118 | 0.93846 | −0.290 | [−0.555, −0.178] | 0/8 |
| 8,192 updates | 0.94659 | 0.94459 | −0.212 | [−0.424, −0.113] | 0/8 |

**The policy failed the deployment test.** Against always buying Mid its gains were −0.105% and −0.022%, each with an interval spanning zero. Against always buying Past the gains were +0.759% and +0.756%. Comparing to a randomized assignment with the same within-layout frequencies gave +0.329% [0.036, 0.618] and +0.214% [0.010, 0.417]. All eight seeds beat that frequency control under both budgets.

The frequency comparison indicates that placing the same purchases more selectively can help. The comparison to Mid asks the more important question of whether that advantage pays for moving away from a good default. Here the answer is negative. Losses for the two actions can differ on individual examples without the pilot identifying which action wins reliably enough. These contrasts are conditional on the specified reader, families and budgets. The full comparison includes alternative policy architectures and reader swaps.
