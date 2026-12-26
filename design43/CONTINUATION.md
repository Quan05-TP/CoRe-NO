# A check of the phase and gradient reader

[Prospective protocol](DECISION.md) · [All development rows](continuation.csv)
· [Training code](screen.py) · [Previous pilots](SENSORS.md)

This check used role 1 and the four transport and three delayed
supplements. All are simulations used during development. The selection
of Coupling.Learned in the protocol stands. No role 2 results, real
recordings or thermal archive signals were used for this comparison.
The first seed runs eight candidates. The other two run only the first
three in the table. All three use the same source bank and draw order
within a seed. The fixed checkpoint uses 8,192 updates. The timed
one is the last eligible 128-update checkpoint in 48 seconds on
the local RTX 4060. Report the unweighted average of four family
means separately from each family.

|Fixed|Heat|Wave|Transport|Delayed|Average|
|---|---:|---:|---:|---:|---:|
|Coupling|0.52820|0.54059|0.76050|0.61105|0.61008|
|DensePolicy|0.53353|0.56017|0.76156|0.61537|0.61766|
|Focused|0.52418|0.53902|0.76603|0.60914|0.60959|

|Time|Heat|Wave|Transport|Delayed|Average|
|---|---:|---:|---:|---:|---:|
|Coupling|0.53133|0.54206|0.76100|0.61387|0.61206|
|DensePolicy|0.53290|0.55868|0.76233|0.61567|0.61740|
|Focused|0.52522|0.54099|0.76438|0.61178|0.61059|

Coupling beats the dense adaptive reader on the four-family average
in all three seeds at both budgets. Its advantage shrinks from 1.23%
to 0.86% under timing. It loses narrowly to Focused in the mean.
On the only seed with the NoLong intervention, removing the long
path improves the mean from 0.60959 to 0.60608 at equal steps and
from 0.61332 to 0.60646 at equal time. The evidence for the long
continuation is weak. The eight-seed comparison has to test whether
the apparent gain comes from the decoder, the sensing program or
some feature common to both. The average over simulated development
families cannot answer this question on measured data.

Reproduce from the repository root with a prepared local base path
and write standard output to `couple43.log`. Convert it using
`design43.pilot_log.table(folder, destination, ["couple43"])`.

```python
from design43 import screen as S
S.run(base, ["Coupling", "DensePolicy", "NoJet", "NoLong", "Focused",
             "NoPhaseJet", "OnTime", "OnSpace"])
for seed in (43541, 43543):
    S.run(base, ["Coupling", "Focused", "DensePolicy"], seed=seed)
```
