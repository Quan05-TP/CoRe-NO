# Can a pilot select a better use of the next 48 measurements?

**[Trajectory history correction](LINEAGE.md).** Earlier selections include at least 160 of the 200 acoustic episodes.

**The registered test failed.** The distant spatial reader lost against the strongest alternatives and the pilot did not show a repeatable advantage over using its own purchase frequencies without looking at the values. All [predictions](PREDICTIONS.md) and [observation decisions](report/apertureheld/proof/locked.json) were frozen before scoring. The [protocol](APERTURE_HOLDOUT.md) fixes the primary gap and cohorts. The [full decision](report/apertureheld/decision.json) is negative.

## At the primary distance of 14

Positive values denote a reduction in normalized centered RMS. Parentheses are paired 95% percentile intervals. Every bootstrap reselects the best eligible competitor separately on each panel. Identical observations apply to the reader comparisons. All policy comparisons use the same Chord reader and 75 scalar budget.

| Comparison | Equal time, gain % | Seeds won | Fixed steps, gain % | Seeds won |
| --- | ---: | ---: | ---: | ---: |
| Chord after Both vs 29 readers | −0.334 (−0.520, −0.215) | 0/8 | −0.358 (−0.507, −0.234) | 0/8 |
| Chord with Even vs 29 readers | −0.420 (−0.629, −0.294) | 0/8 | −0.346 (−0.507, −0.252) | 0/8 |
| Both vs 28 alternative decisions | −0.149 (−0.353, −0.053) | 1/8 | −0.092 (−0.270, −0.057) | 0/8 |
| Both vs always Even | +0.040 (−0.139, +0.214) | 3/8 | +0.010 (−0.120, +0.137) | 4/8 |
| Both vs matched frequency | +0.049 (−0.018, +0.120) | 7/8 | +0.019 (−0.020, +0.056) | 5/8 |

[Time comparisons](report/apertureheld/time/gap14/comparisons.csv) · [Update comparisons](report/apertureheld/fixed/gap14/comparisons.csv) · [Shared reader ranks](report/apertureheld/shared.csv) · [All distances](report/apertureheld/time/all/scores.csv)

One shared method across all panels is a less demanding target. Across distances Chord after Both ranks first of 30 at equal time, 0.013% ahead of PlainHead, and second at fixed updates, 0.205% behind SelfScale. At distance 14 the ranks fall to third and fifth. This makes a broad average a poor proxy for the central scientific question.

## What failed at a distance?

The table uses the timed checkpoint after Both. One is the risk of a zero spatial increment. The cosine compares the first two nonconstant spatial coefficients pooled over seeds and windows. A scalar chosen with the answers can correct the amplitude, but its best possible squared residual in this subspace, normalized by target energy, is one minus the squared cosine. This diagnostic uses pooled squares and differs from the main RMS criterion.

| Panel | Chord | Best rival | Low-mode cosine | Error among most confident 25% | Pilot risk rank correlation |
| --- | ---: | --- | ---: | ---: | ---: |
| Scatter | 0.9669 | PlainHead | 0.194 | 0.8713 | 0.224 |
| Maze | 1.0119 | Zero | 0.025 | 1.0181 | 0.010 |
| Plume | 1.0008 | TraceJ0 | 0.004 | 1.0012 | 0.006 |
| Thermal | 0.9908 | RawChart | 0.138 | 0.9484 | 0.163 |
| Rolls | 0.9564 | PlainHead | 0.248 | 0.8940 | 0.188 |

* [Pitch breakdown](report/apertureheld/geometry.csv). In Scatter, increasing the grid pitch from 1 to 3 to 6 at gap 14 lowers cosine from 0.470 to 0.030 to −0.043. The normalized error rises from 0.833 to 1.007 and 1.001. Varying pitch changes the physical distance as well as the scale of the target. In Rolls the table's pitch column is a temporal stride.
* [Risk ordering](report/apertureheld/coverage.csv). Under the learned pilot criterion, prioritizing windows does not reliably improve outcomes in Maze or Plume. Correlation is the mean seed-wise Spearman statistic on nonzero spatial targets. All errors, including zero-target windows, enter the sums. These observations diagnose this reader and this distribution. They do not prove impossibility of inference from the same exterior data.
* [Action counts](report/apertureheld/counts.csv). At this distance Both nearly ignores Angular, Dense and Back on Plume and Rolls. Comparing to a control with the same frequencies keeps schedule preference separate from using pilot values well. A hindsight policy sees the hidden outcome, so the gap to its performance does not by itself prove room for a realizable pilot policy.
* [Development runs](report/apertureheld/development.csv). The four-panel RIM screen used 32 full A800 fits, excluding interrupted local attempts. The APERTURE development reader screen shares 64 fits with the 128-reader panel. At gap 14 its averaged timed error was 0.9082 for RawChart versus 0.9113 for Chord. This does not isolate a gain from the derivative path.

## Scope and audit

There are 583 records and 14,406 windows. The [manifest](report/apertureheld/proof/manifest.json) has no repeated response blocks. Thermal has 175 validation records but only 50 distinct initial arrays. Sixty records match earlier initial arrays. The basename-only ID check also marked 70 earlier matches, which can include different split directories. They are a separate diagnostic. The repeated starts disqualify clean independence regardless. Dropping Thermal and reweighting the remaining families in the declared sensitivity analysis gives −0.401% and −0.477% against the adaptive reader envelope. All five cohorts remain reported.

There are eight training seeds. Each of the 128 reader fits has checkpoints at 50 seconds and 8,192 updates. Policy fits condition separately on each checkpoint for 128 more fits. Averaged over seeds, Chord used 30,464 updates in 49.96 seconds, or 13.69 seconds for 8,192 updates. Both on the timed reader used 27.98 seconds plus 7.19 seconds to generate common training outcomes. A fixed plan does not require that additional expense. See [costs](report/apertureheld/costs.csv), [training paths](report/apertureheld/proof/paths.csv) and [sealed prediction hashes](report/apertureheld/proof/sealed.json).
