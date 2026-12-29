# Repeated trajectories under fixed exterior sampling

This is a retrospective robustness check. The single common reader nomination is Census, the initial proposal under the expanded trajectory history. This comparison was planned after its own outcome and the Path study. It cannot repair a failure in any prospective experiment. It asks whether the *same trained function*, with a fixed Even layout and no learned acquisition policy, continues to recover deep variation across three different data selections. Check all file hashes for the same learned readers in all three cohorts. Include all 46 methods in the initial Census pool. Keep the later, larger pools in the individual studies.

* The common primary panels are Maze, Plume and Rolls. Scatter and Jump appear only in Census. Elastic shares very few sources and is descriptive in the full reports. Do not pool the individual macro scores of cohorts with different weights.
* In each cohort and each distance, compute the summed centered error ratio relative to predicting zero change. Give the common panels equal weight and report the two public panels separately. For each panel and each comparison give the three cohorts equal weight so that the three independent draw counts within a cohort need not match each other.
* Keep the eight training seeds paired across all comparisons and all three samples. Keep each acoustic episode, smoke source file and thermal parameter pair together. The Census and Origin smoke cohorts use different records in the same files. Couple their file resampling weights by exact URL, even when the rows differ. Retain a common seed draw but separate file resampling for the distinct Path smoke files. Check every cluster mapping and the actual point losses against the locked ledgers.
* Percentile intervals use 10,000 draws with seed 5803021. At each draw the envelope can choose the best rival for each cohort and panel independently. Report all named comparisons, the best individual shared rival, all three distances, both training clocks and the full-error ratios. No ranking over unseen physical families can be inferred. Original external implementations are adapted to this custom information interface. Longer training of a competing system could change these rankings.


## What repeated

[Point scores](report/repeat/cohorts.csv) · [Paired comparisons](report/repeat/comparisons.csv) · [Receipts](report/repeat/checked.json) · [Code](repeat.py)

All shared training hashes and registered losses repeated. Census ranked first of the original 46 on the three-panel macro at gap 14 under both clocks. The gap to the strongest single shared method was within uncertainty. A different reader for each panel and sample remained more accurate. The thermal improvement dominates the macro. Public mean error is only just below one and the Maze result is reliably worse than one.

| Panel | Time error · rank | Update error · rank | Time / update gain vs Zero |
| --- | --- | --- | --- |
| Maze | 1.001240 · 3 | 1.000938 · 3 | −0.124% / −0.094% |
| Plume | 0.997045 · 10 | 0.996492 · 4 | +0.295% / +0.351% |
| Rolls | 0.922597 · 8 | 0.930818 · 4 | +7.740% / +6.918% |
| Public | 0.999143 · 1 | 0.998715 · 1 | +0.086% / +0.128% |
| Macro | 0.973627 · 1 | 0.976083 · 1 | +2.637% / +2.392% |

Relative macro gain (%) for Census with paired 95% intervals. For each shared comparison we allow the strongest alternative to change between bootstrap draws. Rank at the point estimate alone can be misleading, especially among close variants.

| Reference | Time | Fixed updates |
| --- | ---: | ---: |
| Trace | +2.994 [2.377, 3.744] | +2.749 [2.181, 3.449] |
| AKR | +1.735 [1.424, 2.093] | +1.488 [1.224, 1.786] |
| DeepONet | +1.154 [0.994, 1.351] | +0.895 [0.754, 1.066] |
| ExternalAndKernel, best per panel and cohort | +0.523 [0.387, 0.654] | +0.436 [0.307, 0.553] |
| Best single shared rival | +0.0058 [−0.0692, 0.0148] | +0.0017 [−0.0129, 0.0046] |
| All rivals, best per panel and cohort | −0.247 [−0.437, −0.186] | −0.084 [−0.210, −0.076] |

Coupled and NoZeros had the best shared point estimates among rivals respectively. In the full envelope comparison Census lost all eight paired seeds at each budget. On Maze the gains against predicting zero were −0.124% [−0.225, −0.030] and −0.094% [−0.181, −0.013]. On Plume they were +0.295% [0.169, 0.420] and +0.351% [0.242, 0.459]. This is weak recovery in absolute terms even where it is statistically distinguishable.

To reproduce on the original shared volume, pass the three decision SHA-256 values from the receipt, in chronological order, to a single A800 process.

```sh
CUDA_VISIBLE_DEVICES=0 python -Bu -m reach53.repeat "$RUN" "$RUN/repeat58a" "$CENSUS" "$PATH_DECISION" "$ORIGIN"
```

The table uses the 46 readers present in all three main releases. It does not add the four spatial controls predicted in the separate Census supplement. Later model comparisons are reported in full on their own data. Multiple analysis choices in this retrospective check preclude using it as an independent confirmation of a ranking.
