# Separating mean and spatial variation in a learned reconstruction

**[History correction](LINEAGE.md).** Inclusions validation chunk 33 was in the earlier trajectory ledger.

[Protocol](CENTER_TEST.md) · [Run](CENTER_RUN.md) · [Pre-answer ledger](report/evidence/center.json) · [Scores and contrasts](report/center/)

All three panels met the input requirements. PartitionFocus failed the performance and mechanism criteria. No panel passed the joint requirements. The same eight paired seeds were used in both training budgets. Positive percentages denote reductions in normalized centered error. The macro statistic gives Scatter, Rolls and Plume equal weight.

| Budget | Layouts | PartitionFocus | Best alternative per panel | Gain (%) | 95% paired interval (%) | Wins |
|---|---|---:|---:|---:|---:|---:|
| 135 seconds | All | 0.85226 | 0.84935 | −0.342 | [−0.51, −0.25] | 0/8 |
| 16,384 steps | All | 0.86379 | 0.86034 | −0.401 | [−0.59, −0.26] | 0/8 |
| 135 seconds | Distance 14 | 0.96212 | 0.95748 | −0.485 | [−0.80, −0.36] | 0/8 |
| 16,384 steps | Distance 14 | 0.96555 | 0.96038 | −0.538 | [−0.80, −0.38] | 0/8 |

The full comparator includes all 69 other readers and reselects within every paired resample.

| All layouts | Best timed reader | Timed deficit | Best fixed-step reader | Fixed-step deficit |
|---|---|---:|---|---:|
| Scatter | CenterOnly | 0.272% | FlowFocus | 0.635% |
| Rolls | RelayFocus | 0.868% | RelayFocus | 0.540% |
| Plume | CenterOnly | 0.027% | FlowFocus | 0.092% |

## Which change matters?

* Holding the protected aggregation constant, Focus improved spatial risk by 0.304% [0.129, 0.470] and 0.57% [0.42, 0.72] against Partition. All eight seeds improved on each clock. This contrast tests the combination of lead weighting and training objective.
* Holding the Focus objective constant, the protected aggregation **increased** risk by 0.280% and 0.16% against NoProductFocus. All eight seeds lost at each budget. The theoretical guarantee that a constant cannot induce a spatial artifact under this aggregation is real. Removing that pathway also discards potentially useful information in differences between chart means.
* Gains over the 12 application readers were 2.774% and 2.623%. Against the 20-reader envelope they were only 0.037% [−0.160, 0.196] and 0.154% [−0.023, 0.291]. Against the AKR implementation they were 8.209% and 6.966%. A positive result against the narrower sets cannot qualify as a win over the 69-reader set.

These data favor retaining the centered training objective as a candidate for further work. They argue against making protected aggregation mandatory. On Plume even the strongest reader has error above 0.98. The main scientific gap is how little of that spatial change is recoverable from the given observations.
