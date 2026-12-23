# Which examples can share a propagation rule?

[Sector](sector.py) infers a soft preference between the ordinary
eight orientations and four sign-adjusted wall reflections. It also
infers two sets of soft channel weights before and after the shared
network. These quantities depend on the 75 observations only. Fit
regularized angular likelihoods on each training population and use
the results as covariates. The reader receives no test source ID.
The per-view code is pooled within either family of orientations
before combining the fields. FastRate replaces the starting contrasts
by static texture, local time slope and bending innovations.

[NoSector](sector.py) ties the channel weights and retains the
learned reflection preference. Wall uses the signed views only.
[Registered](beacon.py) anchors mode coefficients to measured
temporal differences. For each normal frequency and wavenumber,
compute the projection using the actual times of differenced
station pairs and their interval-averaging factors. Propagate with
the opposite phase convention at the receiver and rotate the two
transverse basis functions in their common plane as a function
of depth. The independent term in its complex amplitude may still
ignore that clock. [Hybrid and Direct](MOTION.md) use the original
layout-dependent symmetries.

## Eight-source development

* [Long](sectorLong.json) and [short](sectorShort.json) results.
* [Clock](beaconLong.json) and [short clock](beaconShort.json) results.

On the long array Sector improves on NoSector from 10.77 to 12.99
and from 17.67 to 22.62 on Layer and Gauss. It drops from 6.62 to
2.04 on Heating. ClockShare restricts the readout to the two-band
propagation basis, yielding 11.13, 19.26 and 7.48 respectively.
On the short array Sector loses to NoSector on both waves and
Heating. All are single-seed historical scores. This does not
establish a causal effect of either the clock or the gating.

## Sixteen-source historical check

[Full training loop with smaller folds](broad.py) using seed 929419,
2,304 updates, batches of 128, width 112, three pooled layers (Flow
retains four). Every minibatch has eight examples per simulation
population and the same pairing structure. Simulated labels are
used for selection of a checkpoint by mean relative validation risk.
Same step budget with variable run time on a single CPU thread.
All six historical panels were available in development and are excluded
from the new evaluation. Report mean vector RMSE reductions in percent
against zero change. One point per model and layout.
[Long](broad22long.json) · [Short](broad22shortA.json).

|Layout|Method|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---|---:|---:|---:|---:|---:|---:|
|Long|Flow.Free|13.61|23.30|.65|−.66|6.98|10.78|
|Long|Hybrid|12.32|23.64|.50|−.89|4.67|7.17|
|Long|Sector|15.10|22.20|.79|−1.24|16.01|12.93|
|Long|FastRate|14.98|23.17|.59|−1.33|16.12|13.37|
|Long|NoSector|14.16|23.20|.55|−1.48|17.25|10.10|
|Long|Wall|13.48|20.71|.24|−1.43|17.76|11.61|
|Long|Registered|12.56|21.50|.94|−1.22|6.35|11.56|
|Long|Direct|13.08|24.73|.94|−1.21|6.28|9.27|
|Short|Flow.Free|10.08|18.84|.10|−.35|16.91|8.43|
|Short|Hybrid|9.47|17.52|.12|−.73|15.71|9.95|
|Short|Sector|14.42|20.60|.37|−.51|16.50|12.24|
|Short|FastRate|12.67|19.76|.43|−.62|14.96|11.97|
|Short|NoSector|12.59|20.37|.32|−.74|16.24|13.40|
|Short|Wall|12.61|18.39|.21|−.45|16.96|13.23|
|Short|Registered|10.21|16.41|−.03|−.54|11.42|9.46|
|Short|Direct|11.48|17.43|.18|−.70|14.77|11.32|

The first short launch mistakenly named an undefined arm and stopped
before fitting. The replacement uses exactly the long list.
Introducing the broader simulated populations improves transfer to
Ocean relative to the earlier screen, though the step counts per
population, seed and validation objective also differ. All methods
still lose to persistence in the maze condition.

~~~sh
python -Bm observatory.h22.broad SIM BLOCKS long.jsonl Twelve Flow.Free,Hybrid,Sector,FastRate,NoSector,Wall,Registered,Direct 2304 929419
python -Bm observatory.h22.broad SIM BLOCKS short.jsonl Thermal1Now Flow.Free,Hybrid,Sector,FastRate,NoSector,Wall,Registered,Direct 2304 929419
~~~
