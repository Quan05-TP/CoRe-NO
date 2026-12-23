# Can the last packet be handled with an affine update?

[Historical test](README.md) with eight readers using a common seed.
No deployment data. Report percent reduction in mean vector RMSE vs
predicting zero change. Every method has an equal-step entry. Include
a second entry when the simulated validation checkpoint differs. Seconds
are training time including simulation validation. Concurrent CPU load
varies. The prefix and reversed forecasts are interventions on the same
trained predictor. Addition is the change in endpoint gain in percentage
points from applying the packet. External is the percent reduction
in latest exterior packet error over predicting zero exterior change.
Benefit rate is the percent of cases whose internal error decreases.

### Long design

[Records](packet23long.json)

|Reader|Step|Layer|Gauss|Pressure|Maze|Ocean|Heating|Seconds|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Transport|2304|13.18|20.95|0.13|-1.20|12.84|6.82|284.0|
|Transport|1920|12.95|20.03|0.06|-1.10|11.03|6.87|284.0|
|Full|2304|15.81|23.84|0.82|-1.37|17.75|11.64|274.6|
|Curved|2304|13.62|20.61|0.24|-1.17|12.31|7.90|259.9|
|Curved|1920|13.25|19.34|0.15|-1.17|10.44|8.07|259.9|
|Predict|2304|12.64|20.70|0.25|-0.82|6.85|5.12|219.0|
|Stationary|2304|13.88|21.12|0.19|-1.00|6.85|5.08|213.2|
|Stationary|1920|13.65|21.48|0.14|-1.10|6.01|4.27|213.2|
|NoLaw|2304|12.81|21.46|-0.04|-1.29|10.67|8.90|208.7|
|NoLaw|1920|13.26|20.52|0.03|-1.26|8.72|8.02|208.7|
|Scramble|2304|12.69|20.72|0.30|-1.01|9.73|7.55|212.0|
|Scramble|1920|12.84|20.61|0.21|-1.11|8.72|7.49|212.0|
|Inferred|2304|14.07|21.52|0.12|-0.70|8.05|7.55|253.8|

|Transport action|Panel|Prefix|Normal|Reversed|Addition|External|Benefit rate|
|---|---|---:|---:|---:|---:|---:|---:|
|terminal|Wave-Layer|12.50|13.18|10.35|0.68|26.29|57.81|
|terminal|Wave-Gauss|21.07|20.95|17.88|-0.13|23.77|54.69|
|terminal|ocean|4.99|12.84|-8.85|7.84|8.67|64.10|
|terminal|heating|3.72|6.82|-3.47|3.10|17.33|65.00|
|selected|Wave-Layer|12.31|12.95|10.17|0.65|25.68|57.81|
|selected|Wave-Gauss|20.73|20.03|17.83|-0.71|23.26|50.78|
|selected|ocean|3.85|11.03|-7.72|7.18|8.18|66.67|
|selected|heating|2.53|6.87|-6.29|4.34|16.53|62.50|

### Short design

[Records](packet23short.json)

|Reader|Step|Layer|Gauss|Pressure|Maze|Ocean|Heating|Seconds|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Transport|2304|12.27|19.63|0.27|-0.42|12.47|8.29|229.1|
|Full|2304|14.07|20.84|0.33|-0.53|15.07|13.19|218.0|
|Full|1920|12.89|19.87|0.30|-0.52|15.36|11.04|218.0|
|Curved|2304|11.67|19.49|0.21|-0.61|12.03|8.40|227.0|
|Predict|2304|12.16|19.60|0.15|-0.21|11.58|5.80|224.0|
|Stationary|2304|11.39|19.26|0.25|-0.29|11.93|8.07|258.8|
|NoLaw|2304|12.00|19.26|0.24|-0.17|10.84|4.73|240.0|
|Scramble|2304|11.61|18.96|0.25|-0.26|11.62|6.25|206.0|
|Inferred|2304|11.55|18.49|0.18|-0.19|10.68|6.17|225.8|

|Transport action|Panel|Prefix|Normal|Reversed|Addition|External|Benefit rate|
|---|---|---:|---:|---:|---:|---:|---:|
|terminal|Wave-Layer|11.67|12.27|10.59|0.60|53.39|59.38|
|terminal|Wave-Gauss|19.86|19.63|17.53|-0.23|48.73|54.69|
|terminal|ocean|12.06|12.47|11.06|0.41|22.58|57.51|
|terminal|heating|5.08|8.29|-0.02|3.22|21.65|70.00|
|selected|Wave-Layer|11.67|12.27|10.59|0.60|53.39|59.38|
|selected|Wave-Gauss|19.86|19.63|17.53|-0.23|48.73|54.69|
|selected|ocean|12.06|12.47|11.06|0.41|22.58|57.51|
|selected|heating|5.08|8.29|-0.02|3.22|21.65|70.00|

On both layouts the full nonlinear reader beats Transport on Layer,
Gauss, Ocean and Heating at simulator validation selection. On short Gauss
Transport predicts the exterior change much better than zero but the
revision of the hidden forecast has negative mean value. Its direction
is not universally wrong. A negative revision has an even worse score.
This is possible because either signed change can increase a norm.
Moreover the prefix of this reader was trained with the final objective.
Its score is not the risk of an optimal conditional predictor at either
time. No observation is proven useless by this result. Both layouts
are still worse than predicting zero in the maze.
