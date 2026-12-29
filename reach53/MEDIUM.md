# How much of the gain comes from the source simulations?

The [spatial model](shells.py), [policy](choice.py) and independent [calibration](DISJOINT.md) are development studies on the same released Frontier episodes. The [older trajectory audit](LINEAGE.md) applies throughout. We do not claim an independent win.

## Spatial extension

The source list adds [a new simulation bank](medium_source.py) to both original reader sources. Its 675,840 windows per role come from waves with barriers, rough media and interfaces, passive or active transport, and bounded thermal simulations. The thermal training equations belong to the same family as the controlled Rolls evaluation. Every reader gets that prior. The comparison cannot establish transfer to a novel equation in Rolls.

Shell fits three geometric continuations of the observed differences on each of eight axis systems. They use a plane, a quadratic and a pilot acceleration. The model can combine these with a signed residual and the lack of fit of a plane on individual sites. Dropping groups of these features provides eight matched variants in total. Every method has the same ordered data, batch size 128 and seed within a lane. The outcomes below use the Even layout at gap 14. Relative centered error is averaged by panel, with equal total weight on acoustic, transport and thermal examples. Smaller is better.

| Reader | 50 seconds | 12,288 updates |
| --- | ---: | ---: |
| SignedMLP | 0.962619 | 0.966320 |
| Neighbor | 0.962629 | 0.966773 |
| SelfScale | 0.963005 | 0.967465 |
| Chord | 0.963434 | 0.968375 |
| FullSlope | 0.964601 | 0.970216 |
| Shell without local residual input | 0.966150 | 0.967500 |
| Shell | 0.968384 | 0.969874 |
| DeepONet | 0.970179 | 0.971377 |
| Shell limited to fitted Taylor terms | 0.972715 | 0.973847 |

[All 16 arms, every panel and distance](report/disjoint/shell55a/scores.csv) · [128 training paths](report/disjoint/shell55a/paths.csv) · [Proof](report/disjoint/shell55a/summary.json)

The geometric terms did not justify their cost. Shell lost to SignedMLP on both clocks and improved over DeepONet only modestly. SelfScale led Jump and Scatter at gap 14 under both budgets. SignedMLP led Rolls but was worse than zero on Maze and Plume. The FullSlope result here is stronger than the earlier FullSlope result. Several factors changed together including the prior, optimizer paths, model seeds and budgets, so the difference is not a causal estimate of the prior effect.

## Acquisition

This study uses the earlier FullSlope proposal plus Wide SplitRoot. Its score with Even should reproduce [the disjoint study](DISJOINT.md). The reader is fixed across all decisions. Policies fit to 1,290,240 separate stage-2 simulation windows, divided into four known source regimes during training only. Each policy sees all six simulated outcomes in training. It uses 27 paid scalar values, gap and timing at deployment. The 48 remaining exterior values come from exactly one action. Matched is the expected error of an assignment independent of the window with the same marginal action frequencies within the panel, distance and seed.

Fraction estimates, in each regime and for each action, the improvement over the fixed Even design. The spatial prediction distance bounds the absolute realized improvement. Movement-weighted soft signs and a movement regression estimate conditional gain. The pilot predicts regime weights. With a correctly specified finite mixture, subtracting 0.55 times the weighted standard deviation of the conditional gains gives a lower bound on gain under regime reweightings with chi-square divergence at most 0.55 squared. This follows by applying Cauchy–Schwarz to the centered gains and the density ratio minus one. There is no protection from a wrong conditional model or a different regime space. Relative divides that bound by estimated movement. It no longer optimizes absolute gain directly. All parameters and scores are learned using simulated trajectories alone.

| Policy | 16 seconds | Matched | 8,192 updates | Matched |
| --- | ---: | ---: | ---: | ---: |
| Even | 0.973530 | 0.973530 | 0.975562 | 0.975562 |
| Relative | 0.973992 | 0.974636 | 0.976642 | 0.976779 |
| Fraction | 0.974157 | 0.974661 | 0.976704 | 0.976747 |
| Exchange | 0.974584 | 0.974833 | 0.978016 | 0.977504 |
| Old | 0.975087 | 0.975087 | 0.978469 | 0.978469 |

[23 policies](report/disjoint/choice55a/macro.csv) · [Scores and purchase rates](report/disjoint/choice55a/scores.csv) · [Checksums](report/disjoint/choice55a/summary.json)

The fixed Even design had the lowest distant error at both budgets. Even also needs no policy training. Fraction and Relative have favorable point estimates against their own matched allocations. The small assignment gains do not pay for the change in action frequencies. No test of superiority over Even passed on these data.

## Run order

With the earlier [disjoint run](DISJOINT.md) complete, launch eight slots 0 through 7 with one visible GPU each. Redirect each slot log to the output folder as lane0.log through lane7.log and create the folders first. In each row set HOME to ROOT followed by the given folder. Invoke the last three modules again with the slot argument replaced by collect after that stage is finished.

| Folder | Module | Positional arguments |
| --- | --- | --- |
| medium55a | reach53.medium_source | HOME SLOT ROOT/fcheck55a |
| shell55a | reach53.shell_fit | HOME SLOT ROOT |
| choice55a | reach53.choice_fit | HOME SLOT ROOT |
| gain55a | reach53.medium_check | HOME SLOT ROOT |

The last two workers of the Shell trial needed a longer unscored warm-up after startup exceeded three seconds. The archived scores use the same 50 seconds and 12,288 updates on every GPU. The later gain study moved the discarded warm-up to a fixed number of batches after a similar startup failure. The scored calibrator budgets remain 12 seconds and 8,192 updates. Reported budgets exclude the common generation of training arrays, preparation of policy supervision and the external calibration pass.


## Separate gain training

On the expanded population we trained 448 additional calibrators. The same 1,290,240 simulated windows from stage 1 were packed by seed and passed through each frozen proposal. These calibrators have an extra 12 seconds or 8,192 updates each, plus proposal inference. Rows are distant errors on the Even layout, in the same order of budgets as above. Both SignedRoot and SplitRoot use the same bounded monotone derivative model. They differ in how they fit it. Both use a single multiplier for all centered modes.

| Proposal | No adjustment | SignedRoot squared loss | SplitRoot soft label loss |
| --- | ---: | ---: | ---: |
| SignedMLP | 0.962619 / 0.966320 | 0.961218 / 0.965406 | 0.961242 / 0.965363 |
| Neighbor | 0.962629 / 0.966773 | 0.961200 / 0.965703 | 0.961226 / 0.965626 |
| SelfScale | 0.963005 / 0.967465 | 0.961220 / 0.966195 | 0.961312 / 0.966160 |

The time-budget difference between the three SignedRoot entries is only 0.000020. Gains over the input proposal do not establish superiority at equal cost. Maze and Plume remain above one for the three SplitRoot readers. See the [panel scores](report/disjoint/gain55a/scores.csv) and [receipt](report/disjoint/gain55a/summary.json).
