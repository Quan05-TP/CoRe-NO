# Does the optimal finite design reduce error on other fields?

[Earlier design calculation](README.md) · [Training](predict.py)
· [All 27 matched fits](study/regress.csv) · [Original layouts](../signal37/README.md)

**No consistent gain with both costs fixed.** Solving the finite
observation problem is insufficient for transfer. None of the seven
historical panels improves over Fixed under both budgets for every
seed of Equal 4 or Equal 8. Replacing eight reports eliminates
the original catalog ambiguity but reduces the vertical convection
skill from 7.50% to 4.87% at fixed steps. On the horizontal view
every design is worse on average than predicting no change.

These are exploratory historical replays. Each layout receives its
own fitted [reader](../aperture32/nonlinear.py), 2,679,600 parameters,
with the same simulations, draw order per seed and 75 scalars per
case. Four reflections share weights. Only the locations of the
measurements and the coordinate maps that read them change. The
regression loss, selection of EMA weights and two correlated clocks
are common. There is no supervision from the constructed triples.
Each random stratum has only two schedules. Both keep the same
pilot, the exact removals, the number of physical sites, counts of
readings at newly introduced sites and total readings added at
retained sites. Different layouts receive different information.
The controller has **no** access to the unmeasured H29 entries.

The cells show means across three seeds of percent error reduction
relative to holding the state constant. Errors average per-window
RMS over the central 16 changes. Include all earlier panels, including
the controls on grids from familiar simulators. H and V are two
related views. The measured clock includes setup. The first run of
Fixed took 2,560 steps in budget versus 3,328 in the next two.
Treat initialization cost and timing variation as limitations.
Use [regress.csv](study/regress.csv) for every seed and both random
schedules separately, all calibration and independent simulation
strata and the time and draw receipts.

|4,096 steps|Positions|Layer|Gauss|Periodic|Devito In|Devito Out|Roll H|Roll V|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Fixed|20|15.48|17.41|−.14|48.03|53.62|−1.14|7.50|
|Replace 2|22|16.03|17.28|−.10|48.51|52.46|−1.11|7.24|
|Replace 3|23|16.31|17.00|1.54|47.74|53.05|−1.02|7.28|
|Equal 4|20|15.30|17.62|−.98|48.24|52.59|−1.39|6.98|
|Random 4 mean|20|14.79|16.85|.55|48.34|53.20|−1.52|6.40|
|Equal 8|20|15.15|17.29|−1.27|48.95|52.65|−1.26|4.87|
|Random 8 mean|20|14.09|17.18|−2.36|48.24|52.83|−1.66|4.83|

|14 seconds|Positions|Layer|Gauss|Periodic|Devito In|Devito Out|Roll H|Roll V|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Fixed|20|14.32|16.33|−.79|46.13|48.92|−1.34|7.48|
|Replace 2|22|15.43|16.75|−.59|47.07|49.82|−1.16|7.57|
|Replace 3|23|15.62|16.40|.99|46.73|49.21|−1.11|7.46|
|Equal 4|20|14.76|16.85|−1.48|47.16|49.64|−1.35|6.71|
|Random 4 mean|20|14.32|16.37|.23|47.30|50.17|−1.46|6.54|
|Equal 8|20|14.49|16.84|−1.53|47.08|49.38|−1.26|5.03|
|Random 8 mean|20|13.75|16.77|−2.37|47.05|49.63|−1.64|5.08|

Replace 3 wins against Fixed in all three seeds under both clocks
only on Periodic and Roll H. Its advantage on Roll H still leaves
a negative skill and uses more physical sites. One of the two
eight-change random layouts beats Fixed at both clocks on Gauss in
all three seeds. These are unadjusted directional checks on dependent
comparisons. No significance or superiority claim is justified.

Run `predict.run(root, dest)` after the [construction](README.md).
Use the H32 simulation and previously disclosed H29 directory for
`root`. The design and stress tests use the same layout inventories in
`dest`. Keep earlier fits separate when changing any generator or cost.
