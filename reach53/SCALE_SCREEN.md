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
