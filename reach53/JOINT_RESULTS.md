# Can a learned policy buy the right 27 measurements?

[Protocol](ARRAY_TEST.md) · [Mechanism](ARRAY.md) · [All alternatives](report/joint/scores.csv)
· [Comparisons](report/joint/contrasts.csv) · [Training costs](report/joint/costs.csv)

**No stable gain in the reserved comparison.** Out of four required
comparisons, none passed. The same Update reconstructor used the same
48 initial measurements, followed by one chosen block of 27. The deep
stratum pools all target pitches at a gap of 14 pitches. These are
ratios of sums of mixed RMS loss (80% centered and 20% raw) to the
corresponding sums for zero. The pointwise intervals are for excess
over the best aggregate competitor, reselected within each physical-unit
bootstrap. A positive excess favors the competitor.

|Panel|Budget|Bend|Best alternative|Excess [95% interval]|Wins|
|---|---|---:|---|---:|---:|
|Pressure|Time|0.918333|Balance 0.918326|+0.000006 [−0.000177, 0.002108]|3/8|
|Pressure|Updates|0.921708|East 0.920769|+0.000940 [0.000323, 0.002501]|1/8|
|Temperature|Time|0.955605|Back 0.954069|+0.001536 [0.000650, 0.003316]|1/8|
|Temperature|Updates|0.959069|Fixed 0.958495|+0.000574 [0.000090, 0.001226]|0/8|

A 48 + 27 architecture can sacrifice more than the policy can gain.
Replaying the original 75-value measurements on the earlier frozen
H53 readers gave 0.88565 on pressure at equal nominal clock type. Even
choosing separately for each window and seed using its target, Update
gave 0.88679. On temperature those values were 0.91654 and 0.87899.
The earlier readers had a different source and budget. This is a
diagnostic on identical trajectories. It is excluded from the
equal-budget comparison. [Historical replay](report/joint/replay.csv)

## Where does the apparent opportunity come from?

On temperature, [Bend ordered Wide](report/joint/orders.csv) 19,972
times in 27,648 deep purchases at the time checkpoint. Uniform
randomization can fail simply because it spends too much on unhelpful
actions. To test whether the particular ordering matters, keep the
empirical action frequencies and assign actions independently of
the window. For seed s with action histogram h and N windows, the
mean loss after uniformly permuting orders has exact expectation

    sum_i sum_a h[a] L[i,a] / N².

The table uses the same mixed-loss normalization in both columns.
For the last two columns, an oracle selects using the true losses of
the other seven seeds on the **same target window**, or with the true
loss of this seed. These are privileged diagnostics. They do not give
an achievable bound for a policy seeing the common 48 readings.

|Panel, time|Bend|Permuted|Seven-seed oracle|Own oracle|
|---|---:|---:|---:|---:|
|Pressure|0.91833|0.91917|0.89909|0.88679|
|Temperature|0.95561|0.95571|0.89866|0.87899|
|Smoke|1.00043|1.00038|0.99802|0.99480|

The pressure improvement over the frequency-matched assignment was
0.091% at equal time and 0.033% at fixed updates. Temperature gave
0.011% and 0.045%, smoke −0.005% and −0.008%. The improvement on the
thermal cases suggested by hindsight transfers partly across
seeds once the truth is known. Nothing in this comparison implies
that the exterior identifies the favorable action.

[Post-test probing](joint_audit.py) also grants access to losses from
other target groups. Use five folds holding whole trajectories, forcing
files or coefficient pairs out. Train an aggregate constant, ridge
regression on normalized space–time moments and nearest-neighbor
predictors with fixed neighborhoods. At equal time on temperature the
constant gave 0.95479, ridge 0.95522, 8-neighbor 0.95716 and 40-neighbor
0.95563. All had access to the same 48-measurement histories in their
test folds. These small probes cannot exclude a stronger decoder of
the same information. The fits and action frequencies are held fixed
during resampling, so use the intervals only descriptively.

Run `python -m reach53.joint_audit OUT DATA ANSWERS BLIND SHA256` after
the sealed score with the folders from [ARRAY_RUN](ARRAY_RUN.md). The
scores use every alternative only after opening the answers. See the
[Update](report/probes/Update.csv) and [Direct](report/probes/Direct.csv)
diagnostics for both clocks and every probe.
