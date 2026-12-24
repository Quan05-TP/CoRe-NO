# Does teaching the finite differences identify the correction?

[Design](SECANT.md) · [Source](secant.py) · [All 96 receipts](results/secant/identity.csv) ·
[672 checkpoints](results/secant/curves.csv) · [Means](results/secant/means.csv).

Two layouts, two paired seeds. Use the same starts and draws for 32,768
steps of 128 quartets per family within each seed. All 96 final states
were verified on the cluster. Median utilization at checkpoints was
93%. All numbers are development-only skill points relative to a
zero increment, using the [same convention](EVOLUTION.md) as before.

| Hypothesis | Layer | Gauss | Plate | Pulse | PulseSign | NewSign |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Secant |34.77|35.31|21.80|14.25|10.66|6.82|
| Direct |34.66|35.34|21.74|14.35|3.38|−4.45|
| NoPair |34.25|35.10|22.13|14.22|3.16|−2.71|
| NoTeacher |34.52|35.42|21.61|14.07|9.67|6.85|
| NoMap |34.24|35.43|21.68|14.53|10.45|6.89|
| Static |34.46|34.95|21.59|14.19|8.71|6.81|
| Denoise |34.51|34.68|21.59|14.05|8.71|7.03|
| Strong |34.50|34.53|20.87|13.76|10.55|10.13|

The ordinary scores change by at most 0.11 point between Secant and
Direct but the NewSign difference is +11.27, positive for every
seed-layout pair. Removing contrast supervision alone costs 9.53
points there. Removing the fixed-context transfer constraint alone
improves the same score by 0.03. NoMap removes explicit split
supervision as well and changes it by +0.07. Thus direct contrast
learning explains much of the gain. Strong increases the weight of
the contrast and gains 3.31 points on NewSign over Secant (4/4)
while losing on all four ordinary means. More steps did not eliminate
the tradeoff. From 16,384 to 32,768 steps Secant improved all four
ordinary means but NewSign went from 7.04 to 6.82.

The learned displacement can redundantly encode the entire common
signal. [Measured innovations](RATES.md) eliminate this degree of
freedom by using actual temporal differences as the argument to the
linear action. [Response](RESPONSE.md) separately exposes a direct
prediction. Even when an aggregate score improves we need to test
the frozen action, the background alone and the same predictions
without teaching the map. Both designs are testable hypotheses.
