# Development using previously observed cases only

These experiments use 132,864 simulation windows for training and
8,448 each for validation, design and calibration. Sources receive
equal batch weights. The [reduced bank](../h19/local.py) uses
`replacement="pulse_regular"` and contains 28,416 labeled space-time
patches in the fitting partition. The first 16 readings have no exact
matches across splits except for constant zero rows (eight in training,
one in design). No pilot in the 432, 1,200 or 66 additional exterior
rows matches a training, validation, design or calibration pilot, or
another additional pilot. Exact comparison does not exclude near matches.
The [separate provenance checks](DATA.md) have a different purpose.

## Acquisition

The decision space consists of [64 arrays](packets.py). Each begins
with 26 measurements including 16 mandatory readings. The next action
selects 24 and the last selects another 25. For each simulation in
the design and calibration folds, [cache](pilots.py) the predictions of
12 readers on all possible arrays. Average risks, never predictions.
Train the [second action](utility.py) on design and the first on the
realized results of that rule on calibration. Only the selected signal
is returned to the policy before the next choice. This is retrospective
selection from archives. It assumes the measurement values are
retrievable on request.

Percentage improvement vs predicting zero change averaged across readers.
Rows for learned acquisition average all 20 settings in
[menu_dev](menu_dev.py). Cases are six historical panels, in order
128, 128, 400, 96, 273 and 40. These means say nothing about seed stability.

|Rule|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Long, fixed 0|9.49|19.37|0.52|−2.00|17.53|3.99|
|Recent, fixed 9|8.77|17.29|0.57|−1.00|16.73|1.44|
|Fixed 2 selected on these data|9.83|19.24|0.49|−1.84|17.88|4.06|
|Fixed chosen on calibration|7.87|17.74|0.64|−1.00|17.32|2.38|
|One decision|9.16|18.66|0.71|−0.96|17.33|3.48|
|Binary|9.14|19.01|0.68|−1.42|17.04|3.25|
|Greedy initial, adaptive last|8.95|18.91|0.77|−1.06|18.00|3.37|
|Two decision values|8.81|18.75|0.78|−1.01|17.62|3.47|

Choosing two actions has so far transferred less well than fixed 0 on
both wave media and on forced heating. The design advantage on simulated
targets does not justify choosing a different array on each real system.

## Spatial symmetry and level

Six arrays (0, 9, 2, 18, 23, 55), two seeds (422173 and 745403),
8,192 updates per fit, 288 examples per update. [Gauge](gauge.py)
uses signed and unsigned reflections with shared weights. Average
percentage improvements over Hold from [the screen](gauge_dev.py).

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|pace-direct|9.39|19.37|0.68|−1.28|19.27|6.28|
|absolute-direct|10.16|20.79|0.61|−1.61|18.24|6.51|
|pace-phase|10.01|20.51|0.78|−1.18|19.68|3.46|
|pace-rigid|9.93|19.24|0.68|−1.21|20.47|5.03|
|common-direct|9.95|19.72|0.67|−1.36|19.36|6.79|
|equal-direct|9.91|19.88|0.60|−1.30|18.90|7.28|
|floor-direct|9.63|19.14|0.80|−1.48|19.11|4.00|
|absolute-phase|9.54|19.85|0.97|−1.38|18.45|3.84|

Using absolute level can inform some wave predictions, but loses
invariance to a common unknown scalar offset. The unsigned/signed
gate has no clear advantage on these data. In particular the
unconditional equal mixture has a larger mean gain on heating.

## Is the forecast preferable to predicting zero?

[Fit a joint law of directional projection and perpendicular norm](DECISION.md).
Average 10 model fits (five variants, same two seeds), fixed 0. The
[separate calibration](reliability.py) uses only simulated calibration
episodes, sampled uniformly over the 64 arrays. The Brier score is
smaller for each panel. There is little evidence that the calibrated
probabilities order the recoverable wave examples well. In particular
a lower Brier score does not imply a higher AUROC.

|Metric|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Raw Brier|.224|.200|.254|.297|.166|.259|
|Calibrated Brier|.222|.195|.248|.265|.165|.243|
|Raw AUROC|.515|.552|.538|.447|.742|.621|
|Calibrated AUROC|.513|.555|.539|.451|.750|.599|
|Gain when raw utility is positive|10.04|20.53|0.67|−1.90|19.41|5.43|
|Gain when calibrated utility is positive|10.05|20.52|0.65|−1.60|19.43|5.42|

The last two rows use zero predictions elsewhere and count all cases.


## Does learning products improve the first moment?

[Joint decoder](joint.py) with five dense targets on the last six
simulation sources. Estimate three factors. The first carries signed
predictions and all three contribute to the positive semidefinite
matrix of radially normalized second moments. Supervise the
facewise complex cross products at one quarter cycle per saved
frame and spatial cosine mode products between the last three
increments. The products are unchanged under simultaneous sign
reversal of every response. This property is covered by a
[test](tests_joint.py). A separate score is needed for direction.

24 fits on the same two seeds and six arrays at 4,608 updates,
288 samples per step. [Driver](joint_dev.py). First and Full
both receive signed dense supervision. First drops the moment loss.
Point uses the product of the point prediction alone.
Diagonal removes phase labels and uses only the diagonal of the
scale-time matrix. Shuffle circularly shifts product targets by
one row within the dense half of a batch, including six shifts across
simulation source boundaries. Stop blocks the direct gradient of the
moment loss to the signed output. Its shared trunk still gets gradients
from the remaining factors. Rigid removes depth-dependent scale rotation.

|Arm|Wall s|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|---:|
|First-pace-phase|100.95|11.517|20.769|.712|−.975|19.889|3.446|
|Full-pace-phase|101.56|11.922|20.368|.605|−.925|20.117|3.741|
|Phase-pace-phase|103.20|11.116|20.204|.648|−.889|19.494|4.203|
|Scale-pace-phase|101.26|11.547|20.762|.633|−1.045|19.492|3.396|
|Point-pace-phase|102.72|12.130|20.310|.724|−.998|19.756|4.663|
|First-pace-direct|36.09|11.550|20.801|.614|−1.224|20.133|6.401|
|Full-pace-direct|37.43|11.585|20.911|.611|−1.026|21.393|5.935|
|Full-pace-rigid|103.31|11.780|21.891|.637|−.828|19.536|3.389|
|Full-equal-phase|103.32|11.828|21.100|.542|−.947|20.279|3.697|
|Diagonal-pace-phase|103.09|11.673|20.789|.611|−1.053|20.236|4.182|
|Shuffle-pace-phase|101.68|11.918|20.850|.672|−.991|20.963|4.224|
|Stop-pace-phase|100.41|11.662|20.588|.585|−1.030|20.115|4.052|

The two-seed mean for Full-pace-phase exceeds Shuffle on only Layer
and Maze, with a difference of just .004 point on Layer. A physical
interpretation of the auxiliary loss as the cause of progress is
unsupported. The next [timed screen](timed.py) uses [a dictionary
shared across the batch](carrier.py) and a within-source permutation.
It scores the depth and cross-scale products directly.


## Time-matched exploratory reruns

Use 64 seconds per fit on one laptop RTX 4060 including model
creation, graph preparation, validation and data copies. Last
reached step can be just over 64 s, but only checks completed
inside the limit can be selected. Each batch has 288 rows.
Two development seeds (704731 and 899443) run the 16 methods
in opposite order. Keep all [individual results](timed.json).
The first six scores average percentage improvements in mean
per-case endpoint RMSE across both seeds and six layouts. A
final pair of columns uses a different metric, percentage
reductions in **squared** error of normalized phase products
on the long layout, averaged over the two historical wave
media. P is the product of the first factor only. Q uses
all supervised factors. The last two columns measure low
to high (LH) and high to low (HL) temporal products, from
the last observed interval to the second future interval
on the 40 historical forced heating cases. All references
are zero. Clock units here are saved frames.

|Arm|Steps|Chosen|Layer|Gauss|Pressure|Maze|Ocean|Heating|P 1→5|Q 1→5|LH|HL|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Full-pace-coherent|8144.00|5120.00|10.32|19.24|0.61|-1.08|18.69|5.54|7.09|17.61|3.39|1.63|
|First-pace-direct|11224.00|5824.00|10.85|20.39|0.74|-1.26|18.57|5.16|8.39|8.39|-8.85|-43.79|
|Full-pace-direct|8800.00|4736.00|11.00|20.09|0.77|-1.16|19.93|4.66|11.19|17.62|6.00|5.86|
|First-pace-coherent|10528.00|8512.00|11.57|19.31|0.84|-1.45|19.94|5.63|9.33|9.33|-13.86|-32.01|
|Point-pace-coherent|9608.00|7488.00|11.31|21.03|0.85|-1.46|18.70|6.30|10.06|10.06|9.73|-2.75|
|Shuffle-pace-coherent|7984.00|6016.00|11.63|20.05|0.79|-1.18|18.82|6.04|10.77|5.37|4.03|-0.12|
|Full-pace-fixed|7984.00|6464.00|12.30|21.52|0.96|-1.16|19.09|4.51|10.43|17.57|6.57|8.01|
|Full-pace-noscale|7992.00|5440.00|10.75|19.87|0.72|-1.09|19.78|4.38|10.55|16.11|2.69|6.45|
|Full-pace-reset|8016.00|5504.00|9.29|19.59|0.67|-1.02|19.35|3.39|6.19|13.24|5.51|5.26|
|Full-pace-static|8008.00|5120.00|10.59|19.90|0.66|-1.24|19.40|3.82|3.69|2.20|-5.37|-8.55|
|Full-pace-flat|8048.00|6080.00|10.10|18.62|0.41|-0.88|18.12|4.51|-11.70|-9.98|3.17|5.99|
|Full-pace-sharp|8160.00|5568.00|10.84|19.85|0.72|-1.13|18.67|4.18|7.80|14.31|2.18|6.42|
|Full-pace-separate|8168.00|5504.00|10.78|19.57|0.80|-1.01|18.79|3.98|8.95|17.10|3.25|3.46|
|Full-equal-coherent|8168.00|5440.00|11.04|19.57|0.62|-1.00|18.47|5.30|5.86|14.38|4.14|7.03|
|Full-pace-phase|2752.00|2496.00|10.54|20.42|0.56|-0.68|18.68|1.97|12.74|11.64|1.22|2.12|
|First-pace-phase|5072.00|4416.00|11.39|20.97|0.63|-0.97|19.80|3.43|11.73|11.73|-6.02|-11.50|


Shuffle now moves the products **only within a simulation source**.
Full recovers the depth statistic more accurately than Shuffle but loses
five of six mean endpoint comparisons. The signed first factor in Full
does worse on the same depth measurement than the signed factor in
Shuffle. The other two factors rescue estimates of the second moment.
A direct decoder with these labels matches Full on the depth statistic.
Removing longitudinal phase (flat, which also fixes the scale frame)
damages the depth statistic. Freezing scale rotation alone (fixed)
improves both wave endpoints. Every variant remains worse than a
zero increment on Maze. Two seeds and 40 old forced cases cannot
support a population claim. These fits use a mixture of arrays and a
different optimizer from the [fixed-layout replication](../h21/PROTOCOL.md).
No finding here changes its nomination rule.
