# Replication separates capacity from validation choice

Three seeds, 929419, 934717 and 947803. The first seed overlaps
previous development screens. There are **three**, including that
replicate, per arm and layout. Hold the [CPU setup](SHARE.md) fixed
at 2,304 updates. Each method receives identical sampling indices
within a seed. Compare the fixed work point and selection on mean
relative error of the simulator validation sources. Different elapsed
times and operation counts. These are historical diagnostics outside
the blind evaluation. The studies use the original reduced bank prior
to [pilot repair](RESOLVABLE.md). The density of true velocity signals
and the availability of objective labels may vary across sources.

Every cell gives the mean over three independently trained readers.
In parentheses is the count of trials with a larger value than the
matched MuteRelay. There is no ensemble. The primary column is central
RMSE reduction vs the zero update in percentage points. D is the
depth-five signed quadrature and P the depth-one to depth-five product,
both measured by pooled squared error reduction vs zero in percent,
including the mean. The T contrast subtracts the score of the same
prediction with all spatial detail removed from the full score. The S
contrast subtracts the score with the sign of the spatial mean set
positive and texture left intact. These are increments of performance
in percentage points. They do not add up to the total. [Code](offset.py)
and [depth definitions](diagnose.py).

## Short array

[All results](steady22short.json).

### At 2,304 updates

|Method|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|MuteRelay|13.93|19.80|0.32|-0.46|14.75|14.11|
|Crest|13.23 (0)|20.02 (2)|0.25 (0)|-0.62 (1)|15.49 (3)|12.45 (1)|
|Accord|13.34 (0)|20.33 (2)|0.40 (3)|-0.58 (0)|15.40 (2)|13.72 (2)|
|Sharing|13.52 (1)|19.99 (2)|0.31 (2)|-0.45 (2)|15.72 (3)|12.88 (1)|

|Method|Layer D|Layer P|Gauss D|Gauss P|Heating D|Heating P|
|---|---:|---:|---:|---:|---:|---:|
|MuteRelay|17.64|11.92|18.19|15.46|19.47|11.46|
|Crest|14.04 (0)|9.61 (0)|18.48 (1)|15.54 (1)|17.00 (1)|11.62 (2)|
|Accord|15.17 (0)|10.04 (1)|18.01 (1)|15.96 (1)|16.27 (0)|9.41 (0)|
|Sharing|16.66 (0)|11.64 (1)|16.08 (1)|14.77 (1)|18.43 (1)|11.76 (1)|

|Method|Layer T|Layer S|Gauss T|Gauss S|Heating T|Heating S|
|---|---:|---:|---:|---:|---:|---:|
|MuteRelay|4.63|3.38|2.66|2.52|13.03|4.59|
|Crest|3.79 (0)|2.61 (1)|2.89 (2)|2.60 (2)|11.16 (0)|4.65 (2)|
|Accord|4.07 (0)|3.15 (1)|2.91 (2)|2.61 (1)|11.73 (1)|5.46 (2)|
|Sharing|4.44 (2)|3.03 (1)|2.59 (2)|2.78 (2)|11.30 (0)|5.18 (2)|

### Validation-selected checkpoint

|Method|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|MuteRelay|13.42|19.61|0.31|-0.47|15.44|12.97|
|Crest|13.26 (1)|20.46 (3)|0.26 (0)|-0.58 (1)|15.35 (1)|12.79 (1)|
|Accord|13.75 (2)|20.41 (2)|0.38 (3)|-0.59 (0)|15.39 (2)|13.45 (2)|
|Sharing|13.50 (1)|20.18 (2)|0.31 (1)|-0.43 (3)|15.68 (2)|12.96 (1)|

|Method|Layer D|Layer P|Gauss D|Gauss P|Heating D|Heating P|
|---|---:|---:|---:|---:|---:|---:|
|MuteRelay|16.84|10.03|17.18|14.83|18.51|10.35|
|Crest|13.82 (1)|9.61 (2)|18.66 (3)|15.95 (1)|17.65 (1)|11.90 (2)|
|Accord|15.64 (1)|9.94 (1)|17.63 (2)|15.64 (2)|16.45 (0)|9.51 (1)|
|Sharing|16.35 (1)|11.07 (2)|16.16 (1)|14.86 (1)|18.92 (1)|11.94 (3)|

|Method|Layer T|Layer S|Gauss T|Gauss S|Heating T|Heating S|
|---|---:|---:|---:|---:|---:|---:|
|MuteRelay|4.45|3.40|2.42|2.82|11.84|4.40|
|Crest|3.95 (0)|2.94 (1)|3.07 (3)|3.12 (1)|11.64 (1)|4.42 (2)|
|Accord|4.48 (2)|3.45 (2)|2.95 (2)|2.91 (1)|11.69 (1)|5.06 (2)|
|Sharing|4.61 (2)|2.97 (1)|2.60 (2)|3.08 (2)|11.34 (1)|5.14 (2)|

At equal steps all three alternatives lose to the carrier in all
three Layer depth-five comparisons. On Heating, Accord loses **all
three** D and P comparisons and still wins two endpoint comparisons.
Its average endpoint gain is .39 points lower at fixed work and .48
points higher after checkpoint selection. Crest wins all three Gauss
endpoint comparisons under selection but two at equal steps. Its
average terminal advantage there is .22 points. Do not infer from
these results that the propagation mechanism is already stable.

~~~sh
python -Bm observatory.h22.broad SIM BLOCKS short.jsonl Thermal1Now MuteRelay,Crest,Accord,Sharing 2304 929419,934717,947803
~~~


## Long array

[All results](steady22long.json).

### At 2,304 updates

|Method|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|MuteRelay|14.57|24.42|0.76|-1.30|17.19|11.55|
|Crest|14.22 (1)|23.69 (0)|0.33 (0)|-1.81 (0)|15.94 (0)|12.05 (2)|
|Accord|13.60 (1)|24.15 (0)|0.66 (1)|-1.57 (1)|16.74 (0)|13.51 (3)|
|Sharing|14.93 (3)|25.01 (2)|0.59 (0)|-1.53 (1)|16.13 (0)|10.94 (1)|

|Method|Layer D|Layer P|Gauss D|Gauss P|Heating D|Heating P|
|---|---:|---:|---:|---:|---:|---:|
|MuteRelay|19.38|11.58|21.26|19.34|13.48|9.54|
|Crest|20.35 (2)|12.59 (2)|20.49 (0)|18.43 (0)|14.33 (2)|10.10 (3)|
|Accord|17.84 (0)|11.90 (3)|21.86 (2)|20.57 (3)|15.15 (3)|9.95 (2)|
|Sharing|19.09 (1)|11.41 (1)|22.03 (2)|19.94 (2)|12.80 (1)|8.60 (0)|

|Method|Layer T|Layer S|Gauss T|Gauss S|Heating T|Heating S|
|---|---:|---:|---:|---:|---:|---:|
|MuteRelay|6.29|3.87|5.83|2.41|9.94|5.02|
|Crest|6.29 (1)|3.83 (2)|5.16 (1)|2.66 (3)|8.93 (0)|6.49 (3)|
|Accord|5.98 (2)|3.81 (2)|5.42 (0)|2.33 (1)|11.11 (3)|5.33 (2)|
|Sharing|6.42 (2)|4.03 (2)|5.67 (2)|2.35 (2)|9.20 (1)|6.16 (2)|

### Validation-selected checkpoint

|Method|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|MuteRelay|14.57|24.42|0.76|-1.30|17.19|11.55|
|Crest|14.09 (1)|23.71 (0)|0.36 (0)|-1.75 (0)|15.73 (0)|11.43 (2)|
|Accord|13.63 (1)|24.45 (1)|0.65 (1)|-1.57 (1)|16.12 (0)|12.89 (2)|
|Sharing|14.42 (2)|24.47 (1)|0.56 (0)|-1.53 (1)|16.35 (0)|11.17 (2)|

|Method|Layer D|Layer P|Gauss D|Gauss P|Heating D|Heating P|
|---|---:|---:|---:|---:|---:|---:|
|MuteRelay|19.38|11.58|21.26|19.34|13.48|9.54|
|Crest|20.24 (2)|12.09 (2)|20.57 (1)|18.31 (0)|13.78 (1)|10.28 (3)|
|Accord|17.44 (0)|11.01 (2)|21.89 (2)|20.11 (2)|14.78 (3)|9.87 (2)|
|Sharing|18.77 (1)|11.32 (1)|21.76 (2)|19.85 (2)|12.87 (1)|8.68 (0)|

|Method|Layer T|Layer S|Gauss T|Gauss S|Heating T|Heating S|
|---|---:|---:|---:|---:|---:|---:|
|MuteRelay|6.29|3.87|5.83|2.41|9.94|5.02|
|Crest|6.30 (1)|3.79 (2)|5.14 (1)|2.97 (3)|8.55 (0)|6.55 (3)|
|Accord|6.10 (2)|4.01 (2)|5.67 (1)|2.72 (2)|10.69 (2)|5.23 (2)|
|Sharing|6.31 (1)|4.07 (2)|5.70 (2)|2.31 (2)|9.31 (2)|6.29 (2)|

On the long design at equal work, Accord improves the Heating
endpoint by 1.96 points on average and leads in all three trials.
After validation it wins two of three with a mean increase of 1.34.
The three gains for the same method on the Gauss endpoint at equal
work are negative despite **three improvements** on the cross-depth
product. On Layer it improves the product in all three trials and
loses on depth-five signed phase in all three. Sharing beats MuteRelay
three times on the Layer endpoint at equal steps and only once in
that setting on the Heating endpoint. All three alternatives lose
every one of the Ocean comparisons against MuteRelay for both scoring
rules. No method tested above makes uniformly better predictions.
Improving an inter-depth relationship is consistent with both signs
being wrong, or with the final forecast having the wrong scale.

~~~sh
python -Bm observatory.h22.broad SIM BLOCKS long.jsonl Twelve MuteRelay,Crest,Accord,Sharing 2304 929419,934717,947803
~~~
