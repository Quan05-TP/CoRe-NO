# Inward propagation on the larger bank

[Screen](SCREEN.md) · [Code](evolution.py) · [Record identities](results/evo/identity.csv)
· [Curves](results/evo/curves.csv) · [Final means](results/evo/means.csv)
· [Archive](results/evo/archive.sha256)

Development data only. There are 96 fits, 12 arms on each of eight
layouts, one common fitting seed. All use 40,960 updates of 160 quartets
from each of three simulation families. The study bank uses 1,408 file
indices on eight shards. The validation split uses four other indices.
Contiguous siblings always stay together. All 96 weight digests were
checked on the cluster. Median GPU utilization at 672 checkpoints was
93%, a sample that includes evaluation. It is not a continuous average.
One training job per device ran after staging the bank. Differences in
evaluation time and head size make these **step-matched** comparisons.

### Mean development scores

Positive numbers are improvements in points over zero change. The
four ordinary columns use mean vector RMSE. The last two columns
use pooled squared error in a signed response. PulseSign is based on
the previous simulator and paired signs. NewSign uses the larger bank's
held-out development quartets, with both widths averaged at each sign.
A readout never observes its counterpart. All means weight layouts
equally and are descriptive.

| Reader | Layer | Gauss | Plate | Pulse | PulseSign | NewSign | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cascade | 36.18 | 38.52 | 20.49 | 12.81 | 3.43 | −4.07 | 165 |
| No pairing | 35.71 | 38.08 | 20.63 | 12.78 | −0.46 | −9.14 | 165 |
| No rotation | 35.70 | 38.26 | 20.61 | 12.39 | 3.25 | −3.27 | 166 |
| No band exchange | 35.83 | 38.34 | 20.67 | 12.84 | 2.92 | −3.42 | 165 |
| Readout | 36.59 | 39.28 | 20.81 | 13.03 | 0.42 | −4.20 | 109 |
| Direct | 36.42 | 39.18 | 20.61 | 12.96 | 2.01 | −4.17 | 107 |
| Refine | 36.63 | 38.63 | 20.87 | 12.85 | 2.22 | −3.85 | 171 |

1. Forcing the network to propagate a single incident state loses to
   Readout on average across all four ordinary tasks, and costs about
   half as much again. Rotation improves both wave means slightly
   relative to no rotation, yet the cheaper direct model remains a
   necessary control.
2. Pairing improves both signed tests on eight of eight layouts
   relative to CascadeSplit. That difference alone does not certify
   recovery. On new thermal perturbations even zero response beats the
   final Cascade forecast on average. From 4,096 to 40,960 steps
   Cascade improves on Pulse from 8.24 to 12.81 while NewSign drops
   from 2.14 to −4.07. This is a signal to separate ordinary and
   differential training risks.
3. For the twelve-model average the longer original layout reaches
   40.50 on Layer, 20.13 on Plate and 3.30 on NewSign. The shorter
   original layout reaches 31.49, 26.13 and −8.54. The benefit of
   observing recent flow does not imply a better estimate of the
   effect of a perturbation. On Gauss the best layout mean, 41.34,
   comes from Greedy. There is no universal winner.
4. The next [experiment](transit.py) tests observable quadrature,
   direct supervision of one step in the strip and normalized errors
   across the three independent quartet contrasts. None of these
   experiments is a measurement on the public reserve.
