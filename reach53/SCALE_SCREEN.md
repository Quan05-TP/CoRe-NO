# Exterior spatial scale, exploratory screen

The archive used here is the **previously scored** clean CUT set. It has
9,436 windows on Wave, Rolls, Plume and Gas, with twelve layouts per
window. No trajectory from that archive enters a training minibatch.
The architecture was informed by diagnostics on these panels, so the
results are development evidence. Neither the original H53 endpoints
nor the CUT decision changes. No claim of a best method follows from
choosing a configuration on this set.

The first screen used the local RTX 4060, seed 545171, 524,288 source
packets from stage 10, learning rate 0.00054, 128 rows per batch, and
the same two checkpoints on each path. The timed stop is 50 s, including
initialization, with the last recorded state within the time limit. The
other stop is 8,192 updates. These are not the A800 budgets. Read
[all 800 rows](report/scale/results.csv), [digests](report/scale/evidence.json)
and [pitch/interval results](report/scale/intervals.csv). The last file
independently replicates the two relevant panel scores on CPU to a
tolerance of 0.00001 before splitting them into strata.

|Reader|Time|Time at 14|Updates|Updates at 14|
|---|---:|---:|---:|---:|
|RelayPlain|0.885375|0.970039|0.893344|0.972951|
|NoProductFocus|0.881637|0.972136|0.889329|0.975319|
|Compass|0.885401|0.972981|0.891598|0.974162|
|UnitLength|0.882540|0.972514|0.889782|0.976020|
|EdgeOnly|0.874983|0.970268|0.878685|0.969288|
|NoContrast|0.873448|0.968785|0.878265|0.970403|
|FixedLoss|0.877496|0.968116|0.884373|0.969962|
|HalfWeight|0.873754|0.969677|0.877020|0.969025|
|Wavelength|0.872216|0.970104|0.875817|0.968396|

The [directional readout](compass.py) supplies twelve signed exterior
estimates for each of two orthogonal low modes, on each chart and
each measured history. It is insufficient. [Scale normalization](wavelength.py)
appears more useful. The gap-14 acoustic change is concentrated at
the finest pitch. RelayPlain goes from 0.74304 to Wavelength at 0.69681
there, and both methods are around 1 at pitch 6. The shortest thermal
interval goes from 0.96238 to 0.98872 at equal time. Overall improvement
can conceal that regression. Simple variants can be competitive or
better. The three scales in Rolls are the native temporal interval
multipliers 1, 5, 20. In Wave they are native spatial pitches 1, 3, 6.
The step column is observation stride, with 0 indicating both strides.
The two budgets, the competing controls and the failures all matter.

## Reproduction

Run the first command for the five controls followed by the seven
Compass arms, and the next training command for the eight scale variants.
Keep the checkpoints from the controls. Generate the CUT data as in
[CUT_RUN](CUT_RUN.md) and use its previously scored panel directory DATA.

```sh
python -m reach53.compass_dev train RUN
python -m reach53.compass_dev score RUN --data DATA
W="Wavelength ScaleOnly EdgeOnly UnitLength NoContrast FixedLoss HalfWeight OutputOnly"
python -m reach53.compass_dev train RUN --models $W
python -m reach53.compass_dev score RUN --models NoProductFocus RelayPlain NoProduct PartitionFocus GatedOdd $W --data DATA --table waves
python -m reach53.scale_report RUN OUT
python -m reach53.scale_intervals RUN DATA OUT
```

These commands assume empty output directories and CUDA. Wall-clock
results depend on device load and order. The two timed parts in the
first run each had a short warmup. A repeat may use separate invocations
for controls and Compass. The second local run uses randomized order,
four new optimization seeds, and the same source rows and old panels.
It tests seed sensitivity only.


## Repeating the screen

The follow-up takes four new seeds and eight configurations on the
same four **development** panels. None of the twenty earlier fits are
included in the means. Order was shuffled within seed. The release has
[all runs](report/scale/replicates.csv), [input, order and weight hashes](report/scale/repeats.json)
and [the distance-14 breakdown](report/scale/repeated_intervals.csv).
Each macro uses equal panel weights. Time and updates refer to 50 s
and 8,192 updates on the same local RTX 4060 trajectory.

|Method|Time|Time at 14|Updates|Updates at 14|
|---|---:|---:|---:|---:|
|RelayPlain|0.884596|0.969411|0.894694|0.974322|
|NoProductFocus|0.881291|0.971145|0.889235|0.974547|
|UnitLength|0.881524|0.971295|0.889274|0.974961|
|EdgeOnly|0.873311|0.968077|0.878920|0.969246|
|NoContrast|0.873551|0.968809|0.877869|0.968991|
|FixedLoss|0.875087|0.966760|0.881987|0.968861|
|HalfWeight|0.872802|0.968324|0.876767|0.968103|
|Wavelength|0.873450|0.969169|0.876951|0.967938|

Choose the lower error per panel after averaging seeds. Wavelength gains
0.858% and 1.350% over the better of RelayPlain and NoProductFocus at
the two budgets. Each seed also wins in a within-seed comparison.
At 14 the gains are 0.025% (two of four seeds) and 0.611% (four of four).
Including the other five controls reverses the comparison to −0.118%
and −0.043% overall and −0.344% and −0.038% at 14. All four seed
contrasts are negative against this larger envelope in every setting.

The full errors on all layouts, restricted to Wavelength and RelayPlain,
were 0.79514 versus 0.80727 on time and 0.80118 versus 0.81917 on updates.
The spatial findings depend on the sampling scale. At gap 14 pressure
and pitch 1, the change from RelayPlain to Wavelength was 0.75503 to
0.69872 at equal time. At pitch 3 the respective errors were 0.99688
and 0.99697. Both exceeded 1 at pitch 6. On temperature at the shortest
interval, 0.95588 **increased** to 0.97654, with a similar regression at
equal updates. This is evidence for scale-aware inputs on a subset of
the data. It does not isolate the proposed output multiplier or establish
a uniform recovery law. The [prospective test](SCALE_TEST.md) retains
the original nominee.

```sh
python -m reach53.scale_repeat train REPEATS DATA REPORT
python -m reach53.scale_repeat report REPEATS DATA REPORT cuda
python -m reach53.branch_dev REPEATS DATA REPORT cuda
```

REPEATS is a sibling of the first training folder, to reuse the exact
source bank. The two report commands also accept cpu as the last argument.
All follow-up comparisons are on a previously scored set.


## Decision opportunity

The [audit](report/scale/opportunity.csv) includes all three gaps and
three frozen readers. There are four admissible actions within a gap.
The order is tight Mid, tight Past, wide Mid, wide Past. Readers keep
three frames and 25 stations. Mid reads −2, −1, 0 and Past reads −4,
−2, 0. The two layouts at each spacing are the original clean inputs,
with no change in information or reader training.

The table gives Wavelength at gap 14, time checkpoint. Fixed is the
best constant layout chosen after scoring separately per seed and panel,
then averaged. Time chooses the better constant spacing and uses the
true answer to vary the time step per window. Space does the converse.
Both is the minimum loss of all four outcomes in each window. The last
three columns all require the hidden answer and are **unattainable
controls** for ordinary deployment. The same caveat applies to per-seed
target-based choice of a constant.

|Panel|Fixed|Time|Space|Both|
|---|---:|---:|---:|---:|
|Wave|0.924963|0.895575|0.898455|0.871018|
|Rolls|0.923177|0.848336|0.877477|0.810389|
|Plume|1.000147|0.994781|0.995206|0.990387|
|Gas|0.998439|0.983282|0.983452|0.970724|

At this distance, even freely choosing among all four layouts could
reduce pressure error by at most 5.83% on this reader and temperature
error by 12.22%. The analogous ceiling on smoke is below one percent.
These ceilings conflate unpredictable error with the value of a decision.
Only an out-of-sample policy that cannot see the answers can show how
much of the opportunity is accessible.
