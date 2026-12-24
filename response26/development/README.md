# How the hypothesis was selected

All data here were used for model development. They are ineligible for
a final test. Neither H25 nor H26 scored examples enter these tables.
[screening.csv](screening.csv) contains key metrics and per-run
trajectory hashes from 492 small-bank fits across twelve screens
(1,432 checkpoint rows, including repeated runs of controls). Blank
cells denote unavailable metrics. Method names are local to each
screen. Many names were reused while changing implementations.
These are an exploration record, not a matched leaderboard. The last
screen (product26) retained the observer code in this revision.

### Fixed sensor sets on small training samples

[product.csv](product.csv) reports the mean of the two seeds 1150741
and 1336357. Both fixed layouts are shown. Each fit used 6,144 sibling
quartets per simulated family. Each step samples 32 quartets per family.
The steps 1024, 2048 and 4096 represent 5.33, 10.67 and 21.33 expected
passes respectively. The design subset uses 768 other quartets per
family. The small bank exaggerates repetition compared with production.
At 32,768 steps and 128 quartets per family the full bank gives 2.91
expected passes on each wave family and 4.65 on plume. Time-locked
exposure must be measured. Sigmoid probabilities labelled brier are
the network head's score. Suffix law denotes the full uncalibrated
Gaussian forecast. No final combined decision calibration is fitted here.

Layer, Gauss, Plate and Pulse use the exposed 128, 128, 840 and 1,280
windows of the historical panel. PulseSign is a paired response. The
Old prefix uses another exposed H24 panel of 240, 240 and 3,200 windows
obtained by [retrospective.py](../retrospective.py). All ordinary skills
are 100 times one minus mean RMSE divided by mean Hold RMSE.
First-contrast columns ending in 1 and PulseSign use squared energy.
Here are selected **development** snapshots at 2048 steps.

|Layout|Estimator|OldLayer|OldGauss|OldDedalus|plume1|
|---|---|---:|---:|---:|---:|
|Twelve|Flow|22.73|20.12|6.65|4.85|
|Twelve|Strong.Symmetric|22.64|21.34|3.36|4.66|
|Twelve|Strong.Intensive|21.93|21.17|3.51|5.54|
|Thermal1Now|Flow|21.42|19.36|7.79|4.72|
|Thermal1Now|Strong.Symmetric|20.16|19.79|5.43|−6.62|
|Thermal1Now|Strong.Intensive|20.49|20.31|5.49|−0.29|

Flow is a compromise with an explicit conditional law and both spatial
and clock mechanisms. It loses on some Gaussian waves. It is vulnerable
to overtraining. Thermal1Now plume1 skill drops from 6.62 at 1024
to −14.24 at 4096, despite OldDedalus increasing from 5.13 to 8.06.
No extrapolation from these small exposure curves to a final win is
warranted.

### Small time differences

[local.csv](local.csv) tests the short-interval component separately
using [jets.py](../jets.py). The same field is sampled again at several
rates, so six rates do not multiply the number of realizations. The
ratios are 1, 1/4, 1/16, 1/64, 1/256 and 1/1024.
Quarter, mix and one use multipliers .25, .55 and 1 on a local increment
to estimate a future increment. Coincident uses multiplier 1 to predict
the increment during the observed interval. Slope gives the best
through-origin multiplier on the *evaluated prediction*, for diagnosis
only. At ridge .03, feature set rz, multiplier .55, and averaging the
five short rates equally, the rank 512 product map has skill 1.57 and
1.59 versus 0.56 and 0.61 for the linear map, for the two layouts.
The repeated simulator test gives 2.06 and 2.40 versus 0.52 and 0.57.
The same product map on OldDedalus alone gives −0.98 and −0.57.
This motivates conditioning on measured changes and testing separately
against turning off the local component. The simulator results are
not evidence for transfer to a new source. [lineage.csv](lineage.csv)
records the input and result hashes. [development.py](../development.py)
produces these tables from the development directory.
